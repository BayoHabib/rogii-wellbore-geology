#!/usr/bin/env python3
"""Test anchor-relative TVT readout using an already trained denoiser."""
from __future__ import annotations

import argparse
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
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    FrozenPhysicalDenoiser,
    make_dataset,
    move_batch,
)
from models.canonical_signal_data import split_real_well_typewell_grouped_fold  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--projection-scale", type=float, default=0.10)
    parser.add_argument(
        "--fusion-weights", type=float, nargs="+", default=(0.25, 0.5, 1.0, 2.0, 4.0)
    )
    parser.add_argument("--figure-count", type=int, default=6)
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--well-ids", nargs="*", default=())
    parser.add_argument("--window-batch-size", type=int, default=1)
    parser.add_argument(
        "--anchor-radii-ft", type=float, nargs="+", default=(25.0, 50.0, 100.0, 200.0)
    )
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def last_visible(values: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    indices = torch.arange(values.shape[1], device=values.device)[None].expand_as(values)
    last = indices.masked_fill(~visible.bool(), -1).amax(dim=1).clamp_min(0)
    return values[torch.arange(values.shape[0], device=values.device), last]


def interpolate_typewell(
    typewell: torch.Tensor, tvt_grid: torch.Tensor, target_tvt: torch.Tensor
) -> torch.Tensor:
    right = torch.searchsorted(tvt_grid.contiguous(), target_tvt[:, None]).clamp(
        1, tvt_grid.shape[1] - 1
    )
    left = right - 1
    low_tvt = torch.gather(tvt_grid, 1, left)
    high_tvt = torch.gather(tvt_grid, 1, right)
    fraction = (target_tvt[:, None] - low_tvt) / (high_tvt - low_tvt).clamp_min(1.0e-6)
    return (
        torch.gather(typewell, 1, left)
        + fraction * (torch.gather(typewell, 1, right) - torch.gather(typewell, 1, left))
    ).squeeze(1)


def candidate_metrics(
    score: torch.Tensor,
    tvt_grid: torch.Tensor,
    target_tvt: torch.Tensor,
    future: torch.Tensor,
) -> dict[str, float]:
    order = score.argsort(dim=-1, descending=True)
    distance = (
        tvt_grid[:, None, :].expand_as(score) - target_tvt[:, :, None]
    ).abs()
    ordered_distance = torch.gather(distance, 2, order)
    count = int(future.sum().cpu())
    result = {"count": float(count)}
    map_error = torch.gather(
        tvt_grid[:, None, :].expand_as(score), 2, order[..., :1]
    ).squeeze(-1) - target_tvt
    result["map_squared_error_sum"] = float(
        (map_error.square() * future).sum().cpu()
    )
    for top_k in (1, 5, 20, 64):
        nearest = ordered_distance[..., :top_k].amin(dim=-1)
        for tolerance in (1.0, 2.0, 5.0):
            result[f"r{top_k}_{int(tolerance)}_count"] = float(
                ((nearest <= tolerance) & future).sum().cpu()
            )
    return result


def merge_metrics(totals: dict[str, dict[str, float]], family: str, values: dict[str, float]):
    target = totals.setdefault(family, {})
    for key, value in values.items():
        target[key] = target.get(key, 0.0) + float(value)


def finalize_metrics(values: dict[str, float]) -> dict[str, float]:
    count = max(values["count"], 1.0)
    result = {
        "count": int(values["count"]),
        "map_rmse_ft": math.sqrt(values["map_squared_error_sum"] / count),
    }
    result.update(
        {
            key.removesuffix("_count"): value / count
            for key, value in values.items()
            if key.startswith("r")
        }
    )
    return result


def per_well_metrics(
    score: torch.Tensor,
    tvt_grid: torch.Tensor,
    target_tvt: torch.Tensor,
    future: torch.Tensor,
) -> dict[str, float]:
    return finalize_metrics(candidate_metrics(score[None], tvt_grid[None], target_tvt[None], future[None]))


def plot_case(record: dict[str, object], destination: Path) -> None:
    md = np.asarray(record["md"])
    true_delta = np.asarray(record["true_tvt"]) - float(record["anchor_tvt"])
    future = np.asarray(record["future"], dtype=bool)
    delta_grid = np.asarray(record["tvt_grid"]) - float(record["anchor_tvt"])
    figure, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    families = ("latent", "projection", "fused")
    titles = (
        "Distribution latente du denoiser",
        "Projection GR_recon sur le Typewell relatif",
        (
            f"Fusion ancree, rayon={record['best_radius']:g} ft, "
            f"poids={record['best_weight']:g}"
        ),
    )
    for axis, family, title in zip(axes, families, titles):
        score = np.asarray(record[f"{family}_score"])
        order = np.argsort(-score, axis=-1)[:, :20]
        candidates = delta_grid[order]
        for rank in range(candidates.shape[1]):
            axis.scatter(md[future], candidates[future, rank], s=3, alpha=0.18)
        axis.plot(md[future], true_delta[future], color="black", lw=1.2)
        axis.axhline(0.0, color="#d1495b", ls="--", lw=0.8)
        axis.set_ylabel("Delta TVT (ft)")
        axis.set_title(title)
    axes[-1].set_xlabel("MD (ft)")
    figure.suptitle(
        f"{record['well_id']} | ancre={record['anchor_tvt']:.1f} ft | "
        f"fusion R20@5={record['fused_r20_5']:.3f}"
    )
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    denoiser = FrozenPhysicalDenoiser(args.checkpoint, device)
    denoiser.training_args["validation_window_batch_size"] = int(args.window_batch_size)
    train_args = denoiser.training_args
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_typewell_grouped_fold(
        paths,
        int(train_args["fold"]),
        int(train_args["n_folds"]),
        int(train_args.get("split_seed", train_args["seed"])),
    )
    if args.well_ids:
        requested = {str(value) for value in args.well_ids}
        validation_paths = [
            path for path in validation_paths if path.stem in requested
        ]
        missing = requested - {path.stem for path in validation_paths}
        if missing:
            raise ValueError(f"requested wells are not in validation fold: {sorted(missing)}")
    if args.max_wells > 0:
        validation_paths = validation_paths[: args.max_wells]
    dataset = make_dataset(argparse.Namespace(**train_args), validation_paths, False)
    if args.batch_size != 1 and (
        "md_step_ft" in train_args or "tvt_step_ft" in train_args
    ):
        raise ValueError("physical full-well audit requires --batch-size 1")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    totals: dict[str, dict[str, float]] = {}
    rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    maximum_identity_error = 0.0
    weights = [float(value) for value in args.fusion_weights]
    radii = [float(value) for value in args.anchor_radii_ft]
    anchor_coverage = {
        radius: {"covered": 0.0, "count": 0.0} for radius in radii
    }
    for raw in loader:
        batch = move_batch(raw, device)
        output = denoiser.reconstruct(batch, device, return_probabilities=True)
        predicted = output["predicted_gr"].float()
        probability = output["probabilities"].float().clamp_min(1.0e-10)
        anchor_tvt = last_visible(batch["true_tvt"], batch["visible_mask"])
        anchor_clean = interpolate_typewell(batch["t_gr"], batch["tvt_grid"], anchor_tvt)
        relative_readout = predicted - anchor_clean[:, None]
        relative_typewell = batch["t_gr"][:, None, :] - anchor_clean[:, None, None]
        relative_mismatch = (relative_typewell - relative_readout[:, :, None]).abs()
        absolute_mismatch = (
            batch["t_gr"][:, None, :] - predicted[:, :, None]
        ).abs()
        maximum_identity_error = max(
            maximum_identity_error,
            float((relative_mismatch - absolute_mismatch).abs().amax().cpu()),
        )
        latent_score = probability.log()
        projection_score = -relative_mismatch / float(args.projection_scale)
        scores = {
            "latent": latent_score,
            "projection": projection_score,
            "oracle_clean": -(
                batch["t_gr"][:, None, :] - batch["clean_gr"][:, :, None]
            ).abs() / float(args.projection_scale),
        }
        for weight in weights:
            scores[f"fused_{weight:g}"] = latent_score + weight * projection_score
        future = batch["future_mask"].bool()
        relative_tvt = (
            batch["tvt_grid"][:, None, :] - anchor_tvt[:, None, None]
        ).abs()
        true_relative_tvt = (batch["true_tvt"] - anchor_tvt[:, None]).abs()
        anchored_rows_by_family: dict[str, list[dict[str, float]]] = {}
        for radius in radii:
            local_support = relative_tvt <= radius
            anchor_coverage[radius]["covered"] += float(
                ((true_relative_tvt <= radius) & future).sum().cpu()
            )
            anchor_coverage[radius]["count"] += float(future.sum().cpu())
            for weight in weights:
                family = f"anchor_{radius:g}_fused_{weight:g}"
                anchored_score = (
                    latent_score + weight * projection_score
                ).masked_fill(~local_support, -torch.inf)
                merge_metrics(
                    totals,
                    family,
                    candidate_metrics(
                        anchored_score,
                        batch["tvt_grid"],
                        batch["true_tvt"],
                        future,
                    ),
                )
                anchored_rows_by_family[family] = [
                    per_well_metrics(
                        anchored_score[index],
                        batch["tvt_grid"][index],
                        batch["true_tvt"][index],
                        future[index],
                    )
                    for index in range(anchored_score.shape[0])
                ]
        for family, score in scores.items():
            merge_metrics(
                totals,
                family,
                candidate_metrics(score, batch["tvt_grid"], batch["true_tvt"], future),
            )

        for index, well in enumerate(batch["well_id"]):
            family_rows = {
                family: per_well_metrics(
                    score[index], batch["tvt_grid"][index], batch["true_tvt"][index],
                    future[index],
                )
                for family, score in scores.items()
            }
            family_rows.update(
                {
                    family: metrics[index]
                    for family, metrics in anchored_rows_by_family.items()
                }
            )
            best_weight = max(
                weights, key=lambda value: family_rows[f"fused_{value:g}"]["r20_5"]
            )
            row: dict[str, object] = {
                "well_id": str(well),
                "anchor_tvt": float(anchor_tvt[index].cpu()),
                "anchor_clean_gr": float(anchor_clean[index].cpu()),
                "best_weight_per_well": best_weight,
            }
            for family, metrics in family_rows.items():
                row.update({f"{family}_{key}": value for key, value in metrics.items()})
            rows.append(row)
            records.append(
                {
                    **row,
                    "best_weight": best_weight,
                    "fused_r20_5": family_rows[f"fused_{best_weight:g}"]["r20_5"],
                    "md": batch["md"][index].cpu().numpy(),
                    "true_tvt": batch["true_tvt"][index].cpu().numpy(),
                    "tvt_grid": batch["tvt_grid"][index].cpu().numpy(),
                    "future": future[index].cpu().numpy(),
                    "latent_score": latent_score[index].cpu().numpy(),
                    "projection_score": projection_score[index].cpu().numpy(),
                    "fused_score": scores[f"fused_{best_weight:g}"][index].cpu().numpy(),
                }
            )

    summary = {family: finalize_metrics(values) for family, values in totals.items()}
    best_global_weight = max(weights, key=lambda value: summary[f"fused_{value:g}"]["r20_5"])
    best_anchor_radius, best_anchor_weight = max(
        ((radius, weight) for radius in radii for weight in weights),
        key=lambda pair: summary[
            f"anchor_{pair[0]:g}_fused_{pair[1]:g}"
        ]["r20_5"],
    )
    payload = {
        "checkpoint_epoch": int(denoiser.checkpoint_epoch),
        "n_wells": len(rows),
        "projection_identity_max_error": maximum_identity_error,
        "projection_scale": float(args.projection_scale),
        "best_global_fusion_weight_by_r20_5": best_global_weight,
        "best_anchor_radius_ft_by_r20_5": best_anchor_radius,
        "best_anchor_fusion_weight_by_r20_5": best_anchor_weight,
        "anchor_true_path_coverage": {
            f"{radius:g}ft": (
                values["covered"] / max(values["count"], 1.0)
            )
            for radius, values in anchor_coverage.items()
        },
        "metrics": summary,
    }
    pd.DataFrame(rows).to_csv(args.out_dir / "per_well_metrics.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    order = np.argsort([row[f"fused_{best_global_weight:g}_r20_5"] for row in rows])
    chosen = np.unique(
        order[np.linspace(0, len(order) - 1, min(args.figure_count, len(order))).round().astype(int)]
    )
    figure_dir = args.out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    for index in chosen:
        record = records[int(index)]
        record["best_weight"] = best_anchor_weight
        record["best_radius"] = best_anchor_radius
        local_support = (
            np.abs(np.asarray(record["tvt_grid"]) - float(record["anchor_tvt"]))
            <= best_anchor_radius
        )
        record["fused_score"] = np.where(
            local_support[None],
            record["latent_score"] + best_anchor_weight * record["projection_score"],
            -np.inf,
        )
        anchor_family = f"anchor_{best_anchor_radius:g}_fused_{best_anchor_weight:g}"
        record["fused_r20_5"] = rows[int(index)][f"{anchor_family}_r20_5"]
        plot_case(record, figure_dir / f"{record['well_id']}.png")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
