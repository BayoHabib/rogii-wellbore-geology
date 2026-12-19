#!/usr/bin/env python3
"""Audit a canonical GR denoiser and separate signal, anchor, and split effects."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
)
from models.canonical_signal_denoiser import (  # noqa: E402
    CanonicalSignalDenoiser,
    CanonicalSignalDenoiserConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def make_dataset(paths: list[Path], args: argparse.Namespace) -> CanonicalSignalRealWellDataset:
    return CanonicalSignalRealWellDataset(
        paths=paths,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=1,
        generate_synthetic_variants=False,
        seed=424365,
    )


def normalized_rows(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    return centered / np.linalg.norm(centered, axis=1, keepdims=True).clip(1.0e-8)


def future_rmse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    weights = (1.0 - mask.float()).clamp(0.0, 1.0)
    mse = ((prediction.float() - target.float()).square() * weights).sum(1)
    mse = mse / weights.sum(1).clamp_min(1.0)
    return mse.sqrt().cpu().numpy()


def forward(model, batch, typewell=None, observed=None, mask=None, position=None):
    return model(
        batch["h_gr"] if observed is None else observed,
        batch["t_gr"] if typewell is None else typewell,
        batch["visible_position"] if position is None else position,
        batch["visible_mask"] if mask is None else mask,
    )["predicted_gr"]


@torch.inference_mode()
def evaluate(model, loader, device: torch.device) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    model.eval()
    rows: list[dict[str, object]] = []
    curves: dict[str, list[np.ndarray]] = {
        name: [] for name in (
            "observed", "target", "standard", "no_anchor", "shuffled_anchor",
            "zero_observed", "anchor_constant", "smooth_5", "smooth_17",
        )
    }
    rng = torch.Generator(device="cpu").manual_seed(71821)
    for raw in loader:
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in raw.items()
        }
        prediction = forward(model, batch)
        zeros_mask = torch.zeros_like(batch["visible_mask"])
        zeros_position = torch.zeros_like(batch["visible_position"])
        no_anchor = forward(model, batch, mask=zeros_mask, position=zeros_position)

        size = batch["t_gr"].shape[0]
        if size > 1:
            permutation = torch.randperm(size, generator=rng).to(device)
            if torch.any(permutation == torch.arange(size, device=device)):
                permutation = torch.roll(torch.arange(size, device=device), 1)
            shuffled = forward(model, batch, typewell=batch["t_gr"][permutation])
        else:
            shuffled = torch.full_like(prediction, float("nan"))
        zero_observed = forward(model, batch, observed=torch.zeros_like(batch["h_gr"]))
        visible_count = batch["visible_mask"].sum(1).long().clamp_min(1)
        anchor_value = batch["clean_gr"].gather(1, (visible_count - 1).unsqueeze(1))
        anchor_constant = anchor_value.expand_as(batch["clean_gr"])

        def smooth_observed(kernel: int) -> torch.Tensor:
            radius = kernel // 2
            padded = F.pad(batch["h_gr"].unsqueeze(1), (radius, radius), mode="replicate")
            return F.avg_pool1d(padded, kernel_size=kernel, stride=1)[:, 0]

        smooth_5 = smooth_observed(5)
        smooth_17 = smooth_observed(17)

        variants = {
            "baseline_rmse": batch["h_gr"],
            "standard_rmse": prediction,
            "no_anchor_rmse": no_anchor,
            "shuffled_anchor_rmse": shuffled,
            "zero_observed_rmse": zero_observed,
            "anchor_constant_rmse": anchor_constant,
            "smooth_5_rmse": smooth_5,
            "smooth_17_rmse": smooth_17,
        }
        rmses = {
            name: future_rmse(value, batch["clean_gr"], batch["visible_mask"])
            for name, value in variants.items()
        }
        target_np = batch["clean_gr"].float().cpu().numpy()
        prediction_np = prediction.float().cpu().numpy()
        visible_np = batch["visible_mask"].float().cpu().numpy()
        for index, well_id in enumerate(batch["well_id"]):
            target = target_np[index]
            future = visible_np[index] < 0.5
            target_future = target[future]
            prediction_future = prediction_np[index, future]
            target_scale = float(np.std(target_future))
            prediction_scale = float(np.std(prediction_future))
            correlation = float(np.corrcoef(target_future, prediction_future)[0, 1])
            rows.append(
                {
                    "well_id": well_id,
                    **{name: float(values[index]) for name, values in rmses.items()},
                    "target_std": float(np.std(target)),
                    "target_roughness": float(np.mean(np.abs(np.diff(target)))),
                    "shape_correlation": correlation,
                    "amplitude_ratio": prediction_scale / max(target_scale, 1.0e-8),
                }
            )
        for name, tensor in (
            ("observed", batch["h_gr"]),
            ("target", batch["clean_gr"]),
            ("standard", prediction),
            ("no_anchor", no_anchor),
            ("shuffled_anchor", shuffled),
            ("zero_observed", zero_observed),
            ("anchor_constant", anchor_constant),
            ("smooth_5", smooth_5),
            ("smooth_17", smooth_17),
        ):
            curves[name].append(tensor.float().cpu().numpy())
    return rows, {name: np.concatenate(parts) for name, parts in curves.items()}


def pooled_rmse(curve: np.ndarray, target: np.ndarray, visible_mask: np.ndarray) -> float:
    future = np.clip(1.0 - visible_mask, 0.0, 1.0)
    return float(np.sqrt(np.nansum((curve - target) ** 2 * future) / np.sum(future)))


def quantiles(values: np.ndarray) -> dict[str, float]:
    levels = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)
    return {f"q{int(level * 100):02d}": float(np.nanquantile(values, level)) for level in levels}


def add_typewell_similarity(
    rows: list[dict[str, object]], train_dataset, validation_dataset
) -> dict[str, float]:
    train = np.stack([np.asarray(case["t_gr"], np.float32) for case in train_dataset.cases])
    validation = np.stack([np.asarray(case["t_gr"], np.float32) for case in validation_dataset.cases])
    similarities = normalized_rows(validation) @ normalized_rows(train).T
    nearest = similarities.max(axis=1)
    exactish = (similarities >= 0.99999).sum(axis=1)
    for row, similarity, count in zip(rows, nearest, exactish):
        row["nearest_train_typewell_correlation"] = float(similarity)
        row["near_exact_train_typewell_count"] = int(count)
    return {
        "nearest_train_typewell_correlation_median": float(np.median(nearest)),
        "nearest_train_typewell_correlation_q90": float(np.quantile(nearest, 0.90)),
        "validation_with_near_exact_train_typewell": int(np.sum(exactish > 0)),
    }


def save_plots(rows: list[dict[str, object]], curves: dict[str, np.ndarray], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("baseline_rmse", "smooth_5_rmse", "anchor_constant_rmse", "standard_rmse", "no_anchor_rmse", "zero_observed_rmse")
    labels = ("GR_h", "moyenne mobile 5", "ancre constante", "modele", "sans ancre", "GR_h nul")
    data = {name: np.asarray([row[name] for row in rows], dtype=float) for name in names}
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    axes[0].boxplot([data[name][np.isfinite(data[name])] for name in names], tick_labels=labels, showfliers=False)
    axes[0].set_ylabel("RMSE futur par puits")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_title("Distribution et ablations")
    axes[1].scatter(data["baseline_rmse"], data["standard_rmse"], s=16, alpha=0.65)
    limit = float(np.nanmax([data["baseline_rmse"], data["standard_rmse"]]))
    axes[1].plot([0, limit], [0, limit], color="black", lw=0.8)
    axes[1].set_xlabel("RMSE GR_h")
    axes[1].set_ylabel("RMSE modele")
    axes[1].set_title("Gain par puits")
    similarity = np.asarray([row["nearest_train_typewell_correlation"] for row in rows])
    axes[2].scatter(similarity, data["standard_rmse"], s=16, alpha=0.65)
    axes[2].set_xlabel("Correlation max Typewell validation/train")
    axes[2].set_ylabel("RMSE modele")
    axes[2].set_title("Sensibilite au support Typewell")
    figure.tight_layout()
    figure.savefig(out_dir / "audit_summary.png", dpi=160)
    plt.close(figure)

    order = np.argsort(data["standard_rmse"])
    selected = np.unique(order[np.linspace(0, len(order) - 1, 6).round().astype(int)])
    figure, axes = plt.subplots(len(selected), 2, figsize=(18, 3.0 * len(selected)), squeeze=False)
    for axis_row, index in enumerate(selected):
        md = np.arange(curves["target"].shape[1])
        row = rows[index]
        axes[axis_row, 0].plot(md, curves["observed"][index], color="0.7", lw=0.7, label="GR_h")
        axes[axis_row, 0].plot(md, curves["target"][index], color="black", lw=1.1, label="GR_syn clair")
        axes[axis_row, 0].plot(md, curves["standard"][index], color="#c43c39", lw=0.9, label="prediction")
        axes[axis_row, 0].set_title(
            f"{row['well_id']} | RMSE {row['baseline_rmse']:.3f} -> {row['standard_rmse']:.3f}"
        )
        axes[axis_row, 0].legend(fontsize=7, ncol=3)
        axes[axis_row, 1].plot(md, curves["target"][index], color="black", lw=1.1, label="cible")
        axes[axis_row, 1].plot(md, curves["no_anchor"][index], lw=0.8, label="sans ancre")
        axes[axis_row, 1].plot(md, curves["shuffled_anchor"][index], lw=0.8, label="ancre melangee")
        axes[axis_row, 1].plot(md, curves["zero_observed"][index], lw=0.8, label="GR_h nul")
        axes[axis_row, 1].set_title("Ablations")
        axes[axis_row, 1].legend(fontsize=7, ncol=4)
    figure.tight_layout()
    figure.savefig(out_dir / "audit_error_quantiles.png", dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    train_dataset = make_dataset(train_paths, args)
    validation_dataset = make_dataset(validation_paths, args)
    loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config_values = dict(checkpoint["model_config"])
    config_values["channels"] = tuple(config_values["channels"])
    model = CanonicalSignalDenoiser(CanonicalSignalDenoiserConfig(**config_values)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    rows, curves = evaluate(model, loader, device)
    split_summary = add_typewell_similarity(rows, train_dataset, validation_dataset)
    visible_masks = np.stack([np.asarray(case["visible_mask"], np.float32) for case in validation_dataset.cases])
    metrics = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "validation_wells": len(rows),
        "pooled": {
            name: pooled_rmse(curves[curve_name], curves["target"], visible_masks)
            for name, curve_name in (
                ("baseline_rmse", "observed"),
                ("standard_rmse", "standard"),
                ("no_anchor_rmse", "no_anchor"),
                ("shuffled_anchor_rmse", "shuffled_anchor"),
                ("zero_observed_rmse", "zero_observed"),
                ("anchor_constant_rmse", "anchor_constant"),
                ("smooth_5_rmse", "smooth_5"),
                ("smooth_17_rmse", "smooth_17"),
            )
        },
        "per_well_quantiles": {
            name: quantiles(np.asarray([row[name] for row in rows], dtype=float))
            for name in (
                "baseline_rmse", "standard_rmse", "no_anchor_rmse", "shuffled_anchor_rmse",
                "zero_observed_rmse", "anchor_constant_rmse", "smooth_5_rmse", "smooth_17_rmse",
            )
        },
        "wells_improved": int(sum(row["standard_rmse"] < row["baseline_rmse"] for row in rows)),
        "wells_better_than_anchor_constant": int(sum(row["standard_rmse"] < row["anchor_constant_rmse"] for row in rows)),
        "shape_correlation_quantiles": quantiles(np.asarray([row["shape_correlation"] for row in rows])),
        "amplitude_ratio_quantiles": quantiles(np.asarray([row["amplitude_ratio"] for row in rows])),
        **split_summary,
    }
    fieldnames = list(rows[0])
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_plots(rows, curves, args.out_dir)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
