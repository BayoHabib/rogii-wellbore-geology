#!/usr/bin/env python3
"""Audit a dense matcher checkpoint per well and TVT trajectory regime."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import fields
import json
import math
import os
import pathlib
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# RunPod checkpoints retain PosixPath instances inside their training metadata.
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    FrozenPhysicalDenoiser,
    make_dataset,
    move_batch,
)
from models.canonical_signal_data import split_real_well_typewell_grouped_fold  # noqa: E402
from models.dense_contextual_typewell_matcher import (  # noqa: E402
    DenseContextualMatcherConfig,
    DenseContextualTypewellMatcher,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--examples-per-quantile", type=int, default=2)
    parser.add_argument("--well-ids", default="")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def amp_context(device: torch.device):
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    valid = {field.name for field in fields(DenseContextualMatcherConfig)}
    config = DenseContextualMatcherConfig(
        **{key: value for key, value in checkpoint["model_config"].items() if key in valid}
    )
    model = DenseContextualTypewellMatcher(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def sign_turns(values: np.ndarray, eps: float = 0.5) -> int:
    difference = np.diff(values)
    sign = np.sign(difference)
    sign[np.abs(difference) <= eps] = 0
    sign = sign[sign != 0]
    return int(np.sum(sign[1:] != sign[:-1])) if len(sign) >= 2 else 0


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1.0e-6 or np.std(y) < 1.0e-6:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def characterize_regime(md: np.ndarray, true_tvt: np.ndarray, visible: np.ndarray) -> dict:
    future = ~visible
    if not np.any(visible) or np.sum(future) < 8:
        return {"regime": "unknown"}
    anchor = float(true_tvt[np.flatnonzero(visible)[-1]])
    md_future = md[future]
    delta = true_tvt[future] - anchor
    delta_range = float(np.ptp(delta))
    anchor_rmse = float(np.sqrt(np.mean(np.square(delta))))
    trend_corr = safe_corr(md_future, delta)
    turns = sign_turns(delta)
    regime = "mixed"
    if delta_range <= 12.0 and anchor_rmse <= 8.0:
        regime = "stable"
    elif delta[-1] >= 20.0 and trend_corr >= 0.55 and turns <= 2:
        regime = "drift_up"
    elif delta[-1] <= -20.0 and trend_corr <= -0.55 and turns <= 2:
        regime = "drift_down"
    elif delta_range >= 25.0 and turns >= 3:
        regime = "oscillatory"
    return {
        "regime": regime,
        "anchor_tvt": anchor,
        "anchor_rmse_ft": anchor_rmse,
        "delta_range_ft": delta_range,
        "delta_end_ft": float(delta[-1]),
        "trend_corr": trend_corr,
        "turns": turns,
    }


def forward_model(model, denoiser, batch, device):
    denoised = denoiser.reconstruct(batch, device, return_probabilities=True)
    with amp_context(device):
        output = model(
            batch["h_gr"],
            denoised["predicted_gr"].float(),
            batch["t_gr"],
            denoised["probabilities"].float(),
            batch["md"],
            batch["tvt_grid"],
            batch["trajectory_xy"],
            batch["visible_mask"],
            contextualize=True,
        )
    return output["local_logits"].float(), output["contextual_logits"].float()


def point_metrics(
    logits: torch.Tensor,
    tvt_grid: torch.Tensor,
    true_tvt: torch.Tensor,
    typewell_gr: torch.Tensor,
) -> dict[str, torch.Tensor]:
    distance = (tvt_grid[:, None, :] - true_tvt[:, :, None]).abs()
    probability = torch.softmax(logits, dim=-1)
    order = logits.argsort(dim=-1, descending=True)
    ordered_distance = torch.gather(distance, 2, order)
    within_2 = distance <= 2.0
    within_5 = distance <= 5.0
    best_true_score = logits.masked_fill(~within_5, -torch.inf).amax(dim=-1)
    rank_5 = 1 + (logits > best_true_score[..., None]).sum(dim=-1)

    nearest = distance.argmin(dim=-1)
    target_gr = torch.gather(
        typewell_gr[:, None, :].expand(-1, logits.shape[1], -1), 2, nearest[..., None]
    ).squeeze(-1)
    alias_mask = (
        (typewell_gr[:, None, :] - target_gr[..., None]).abs() <= 0.12
    ) & (distance >= 10.0)
    alias_score = logits.masked_fill(~alias_mask, -torch.inf).amax(dim=-1)
    alias_margin = alias_score - best_true_score
    map_tvt = torch.gather(
        tvt_grid[:, None, :].expand(-1, logits.shape[1], -1), 2, order[..., :1]
    ).squeeze(-1)
    entropy = -(probability * probability.clamp_min(1.0e-12).log()).sum(dim=-1)
    return {
        "map_error_ft": map_tvt - true_tvt,
        "min_top20_error_ft": ordered_distance[..., :20].amin(dim=-1),
        "min_top64_error_ft": ordered_distance[..., :64].amin(dim=-1),
        "rank_within_5ft": rank_5,
        "mass_2ft": (probability * within_2).sum(dim=-1),
        "mass_5ft": (probability * within_5).sum(dim=-1),
        "alias_margin": alias_margin,
        "alias_exists": alias_mask.any(dim=-1),
        "entropy": entropy,
    }


def aggregate_well(
    well: str,
    metrics: dict[str, np.ndarray],
    md: np.ndarray,
    true_tvt: np.ndarray,
    visible: np.ndarray,
) -> dict[str, object]:
    future = ~visible
    result: dict[str, object] = {"well_id": well, "n_future": int(future.sum())}
    result.update(characterize_regime(md, true_tvt, visible))
    map_error = metrics["map_error_ft"][future]
    result["map_rmse_ft"] = float(np.sqrt(np.mean(np.square(map_error))))
    result["map_mae_ft"] = float(np.mean(np.abs(map_error)))
    for top_k in (20, 64):
        errors = metrics[f"min_top{top_k}_error_ft"][future]
        result[f"r{top_k}_2"] = float(np.mean(errors <= 2.0))
        result[f"r{top_k}_5"] = float(np.mean(errors <= 5.0))
    rank = metrics["rank_within_5ft"][future]
    result["truth_rank_5ft_median"] = float(np.median(rank))
    result["truth_rank_5ft_p90"] = float(np.percentile(rank, 90))
    for name in ("mass_2ft", "mass_5ft", "entropy"):
        result[name] = float(np.mean(metrics[name][future]))
    alias_exists = metrics["alias_exists"][future]
    alias_margin = metrics["alias_margin"][future]
    result["alias_fraction"] = float(np.mean(alias_exists))
    result["alias_outranks_5ft_fraction"] = float(
        np.mean(alias_exists & np.isfinite(alias_margin) & (alias_margin > 0))
    )
    finite_alias = alias_margin[alias_exists & np.isfinite(alias_margin)]
    result["alias_margin_median"] = (
        float(np.median(finite_alias)) if len(finite_alias) else float("nan")
    )
    return result


def plot_summary(per_well: pd.DataFrame, out_dir: Path) -> None:
    order = ["stable", "drift_up", "drift_down", "oscillatory", "mixed"]
    present = [name for name in order if np.any(per_well["regime"] == name)]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    metrics = (
        ("r20_5", "R20 within 5 ft"),
        ("r20_2", "R20 within 2 ft"),
        ("map_rmse_ft", "Pointwise MAP RMSE (ft)"),
        ("alias_outranks_5ft_fraction", "Fraction where alias outranks true 5-ft band"),
    )
    for axis, (metric, title) in zip(axes.flat, metrics):
        values = [per_well.loc[per_well["regime"] == name, metric] for name in present]
        axis.boxplot(values, tick_labels=present, showfliers=False)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(out_dir / "metrics_by_regime.png", dpi=170)
    plt.close(figure)


def plot_case(case: dict, out_path: Path) -> None:
    md = case["md"]
    tvt = case["tvt"]
    true = case["true_tvt"]
    probability = case["probability"]
    order = np.argsort(-probability, axis=-1)[:, :20]
    candidates = tvt[order]
    figure, axes = plt.subplots(1, 2, figsize=(17, 5))
    axes[0].imshow(
        -np.log10(np.maximum(probability, 1.0e-8)).T,
        origin="lower",
        aspect="auto",
        extent=[md[0], md[-1], tvt[0], tvt[-1]],
        cmap="gray_r",
        vmin=0,
        vmax=5,
    )
    axes[0].plot(md, true, color="#16a34a", lw=1.3)
    axes[0].set_title("Local probability matrix and true TVT")
    for rank in range(candidates.shape[1]):
        axes[1].scatter(md, candidates[:, rank], s=2, alpha=0.18)
    axes[1].plot(md, true, color="black", lw=1.3)
    axes[1].set_title("Local top-20 candidates")
    figure.suptitle(
        f"{case['well_id']} | {case['regime']} | R20@5={case['r20_5']:.3f} | "
        f"MAP RMSE={case['map_rmse_ft']:.1f} ft"
    )
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    train_args = checkpoint["training_args"]
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_typewell_grouped_fold(
        paths,
        int(train_args["fold"]),
        int(train_args["n_folds"]),
        int(train_args["split_seed"]),
    )
    requested_wells = {value.strip() for value in args.well_ids.split(",") if value.strip()}
    if requested_wells:
        validation_paths = [path for path in validation_paths if path.stem in requested_wells]
        missing = requested_wells - {path.stem for path in validation_paths}
        if missing:
            raise ValueError(f"requested wells are not in validation fold: {sorted(missing)}")
    dataset_args = argparse.Namespace(**train_args)
    dataset = make_dataset(dataset_args, validation_paths, False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    denoiser = FrozenPhysicalDenoiser(args.denoiser_checkpoint, device)
    per_well_rows: list[dict[str, object]] = []
    cases: dict[str, dict] = {}
    for raw in loader:
        batch = move_batch(raw, device)
        local_logits, _ = forward_model(model, denoiser, batch, device)
        metrics_t = point_metrics(
            local_logits, batch["tvt_grid"], batch["true_tvt"], batch["t_gr"]
        )
        probability = torch.softmax(local_logits, dim=-1)
        metrics_np = {key: value.cpu().numpy() for key, value in metrics_t.items()}
        for index, well in enumerate(batch["well_id"]):
            md = batch["md"][index].cpu().numpy()
            tvt = batch["tvt_grid"][index].cpu().numpy()
            true = batch["true_tvt"][index].cpu().numpy()
            visible = batch["visible_mask"][index].bool().cpu().numpy()
            one_metrics = {key: value[index] for key, value in metrics_np.items()}
            row = aggregate_well(str(well), one_metrics, md, true, visible)
            per_well_rows.append(row)
            cases[str(well)] = {
                **row,
                "md": md,
                "tvt": tvt,
                "true_tvt": true,
                "probability": probability[index].cpu().numpy(),
            }

    per_well = pd.DataFrame(per_well_rows).sort_values("r20_5")
    per_well.to_csv(args.out_dir / "per_well_metrics.csv", index=False)
    regime = per_well.groupby("regime", observed=True).agg(
        n_wells=("well_id", "count"),
        n_points=("n_future", "sum"),
        r20_2_mean=("r20_2", "mean"),
        r20_5_mean=("r20_5", "mean"),
        r64_5_mean=("r64_5", "mean"),
        map_rmse_median=("map_rmse_ft", "median"),
        alias_outranks_mean=("alias_outranks_5ft_fraction", "mean"),
        truth_rank_p90_median=("truth_rank_5ft_p90", "median"),
    ).reset_index()
    regime.to_csv(args.out_dir / "metrics_by_regime.csv", index=False)
    plot_summary(per_well, args.out_dir)

    quantile_labels = ["best", "q25", "median", "q75", "worst"]
    ordered = per_well.sort_values("r20_5", ascending=False).reset_index(drop=True)
    centers = np.rint(np.linspace(0, len(ordered) - 1, len(quantile_labels))).astype(int)
    figure_dir = args.out_dir / "cases"
    figure_dir.mkdir(exist_ok=True)
    selected_rows = []
    for label, center in zip(quantile_labels, centers):
        start = min(max(0, center - args.examples_per_quantile // 2), len(ordered) - args.examples_per_quantile)
        chosen = ordered.iloc[start : start + args.examples_per_quantile]
        for _, row in chosen.iterrows():
            case = cases[str(row["well_id"])]
            plot_case(case, figure_dir / f"{label}_{row['well_id']}.png")
            selected_rows.append({"quantile": label, **row.to_dict()})
    pd.DataFrame(selected_rows).to_csv(args.out_dir / "selected_cases.csv", index=False)

    pooled_count = float(per_well["n_future"].sum())
    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_phase": str(checkpoint["phase"]),
        "n_wells": int(len(per_well)),
        "n_future": int(pooled_count),
        "pooled_r20_2": float(
            np.average(per_well["r20_2"], weights=per_well["n_future"])
        ),
        "pooled_r20_5": float(
            np.average(per_well["r20_5"], weights=per_well["n_future"])
        ),
        "pooled_r64_5": float(
            np.average(per_well["r64_5"], weights=per_well["n_future"])
        ),
        "median_well_r20_5": float(per_well["r20_5"].median()),
        "median_alias_outranks_fraction": float(
            per_well["alias_outranks_5ft_fraction"].median()
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(regime.to_string(index=False))


if __name__ == "__main__":
    main()
