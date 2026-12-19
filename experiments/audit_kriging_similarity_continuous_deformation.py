#!/usr/bin/env python3
"""Deform structural-kriging paths into denoiser similarity mass.

The hidden TVT is never used by the optimizer.  It is read only after the
deformation has converged to compute diagnostic metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory  # noqa: E402
from audit_masked_canonical_denoiser_run import load_model, predict  # noqa: E402
from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
    split_real_well_typewell_grouped_fold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--denoiser-run",
        type=Path,
        default=ROOT / "outputs/conditional_grouped_warp_denoiser_fold0_100ep",
    )
    parser.add_argument(
        "--kriging-config",
        type=Path,
        default=ROOT / "outputs/structural_kriging_blend_tail_clip003_full/config.json",
    )
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs/kriging_similarity_continuous_deformation_fold0",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--control-spacing-ft", type=float, default=200.0)
    parser.add_argument("--release-start-ft", type=float, default=400.0)
    parser.add_argument("--release-width-ft", type=float, default=400.0)
    parser.add_argument("--max-displacement-ft", type=float, default=20.0)
    parser.add_argument("--far-tether", type=float, default=0.04)
    parser.add_argument("--tether-scale-ft", type=float, default=40.0)
    parser.add_argument("--prior-sigma-start-ft", type=float, default=6.0)
    parser.add_argument("--prior-sigma-rate", type=float, default=0.012)
    parser.add_argument("--prior-sigma-max-ft", type=float, default=20.0)
    parser.add_argument("--slope-scale", type=float, default=0.025)
    parser.add_argument("--similarity-weight", type=float, default=1.0)
    parser.add_argument("--tether-weight", type=float, default=0.15)
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--slope-weight", type=float, default=0.08)
    parser.add_argument("--curvature-weight", type=float, default=0.025)
    parser.add_argument("--tv-sigmas", default="12,6,3")
    parser.add_argument("--md-sigma", type=float, default=1.5)
    parser.add_argument("--steps-per-stage", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=1.5)
    parser.add_argument("--plot-wells", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1931)
    return parser.parse_args()


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def interpolate_rows(
    source_md: np.ndarray, values: np.ndarray, query_md: np.ndarray
) -> np.ndarray:
    """Linear interpolation along axis zero without a Python loop over TVT."""
    source_md = np.asarray(source_md, dtype=np.float64)
    query_md = np.asarray(query_md, dtype=np.float64)
    right = np.searchsorted(source_md, query_md, side="right")
    right = np.clip(right, 1, len(source_md) - 1)
    left = right - 1
    denominator = np.maximum(source_md[right] - source_md[left], 1.0e-8)
    alpha = ((query_md - source_md[left]) / denominator).astype(np.float32)
    return (
        values[left] * (1.0 - alpha[:, None]) + values[right] * alpha[:, None]
    ).astype(np.float32)


def smooth_control_basis(md: np.ndarray, spacing_ft: float) -> np.ndarray:
    """Normalized local radial controls defining a smooth continuous curve."""
    span = max(float(md[-1] - md[0]), 1.0)
    count = max(4, int(math.ceil(span / max(spacing_ft, 1.0))) + 1)
    controls = np.linspace(float(md[0]), float(md[-1]), count)
    width = max(float(spacing_ft), 1.0)
    basis = np.exp(-0.5 * np.square((md[:, None] - controls[None, :]) / width))
    basis /= np.maximum(basis.sum(axis=1, keepdims=True), 1.0e-12)
    return np.asarray(basis, dtype=np.float32)


def gaussian_kernel1d(sigma: float, device: torch.device) -> torch.Tensor:
    if sigma <= 0:
        return torch.ones(1, device=device)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coordinate = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (coordinate / sigma).square())
    return kernel / kernel.sum()


def smooth_probability_matrix(
    probability: torch.Tensor, md_sigma: float, tvt_sigma: float
) -> torch.Tensor:
    """Separable Gaussian smoothing of an MD x TVT probability matrix on GPU."""
    image = probability[None, None]
    if md_sigma > 0:
        kernel = gaussian_kernel1d(md_sigma, probability.device)
        radius = kernel.numel() // 2
        image = F.pad(image, (0, 0, radius, radius), mode="replicate")
        image = F.conv2d(image, kernel[:, None][None, None])
    if tvt_sigma > 0:
        kernel = gaussian_kernel1d(tvt_sigma, probability.device)
        radius = kernel.numel() // 2
        image = F.pad(image, (radius, radius, 0, 0), mode="replicate")
        image = F.conv2d(image, kernel[None, :][None, None])
    smoothed = image[0, 0]
    return smoothed / smoothed.sum(dim=1, keepdim=True).clamp_min(1.0e-12)


def rowwise_probability(
    probabilities: torch.Tensor, tvt_grid: torch.Tensor, path: torch.Tensor
) -> torch.Tensor:
    """Sample each probability row at its continuous physical TVT position."""
    right = torch.searchsorted(tvt_grid.contiguous(), path.contiguous())
    right = right.clamp(1, tvt_grid.numel() - 1)
    left = right - 1
    lo = tvt_grid[left]
    hi = tvt_grid[right]
    alpha = ((path - lo) / (hi - lo).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    rows = torch.arange(path.numel(), device=path.device)
    return probabilities[rows, left] * (1.0 - alpha) + probabilities[rows, right] * alpha


def robust_zero_penalty(value: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(value, torch.zeros_like(value), beta=1.0, reduction="mean")


def optimize_path(
    md: np.ndarray,
    kriging_path: np.ndarray,
    probabilities: np.ndarray,
    tvt_grid: np.ndarray,
    anchor_md: float,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float], np.ndarray, np.ndarray]:
    distance = np.maximum(md - float(anchor_md), 0.0)
    release = smoothstep(
        (distance - args.release_start_ft) / max(args.release_width_ft, 1.0e-6)
    ).astype(np.float32)

    p = np.maximum(np.asarray(probabilities, dtype=np.float32), 1.0e-12)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1.0e-12)
    entropy = -np.sum(p * np.log(p), axis=1) / math.log(p.shape[1])
    confidence = (0.25 + 0.75 * np.clip(1.0 - entropy, 0.0, 1.0)).astype(np.float32)
    similarity_weight = (release * confidence).astype(np.float32)
    tether_weight = ((1.0 - release) + float(args.far_tether)).astype(np.float32)
    prior_sigma = np.clip(
        args.prior_sigma_start_ft
        + args.prior_sigma_rate * np.maximum(distance - args.release_start_ft, 0.0),
        args.prior_sigma_start_ft,
        args.prior_sigma_max_ft,
    ).astype(np.float32)
    basis = smooth_control_basis(md, args.control_spacing_ft)

    t_md = torch.as_tensor(md, dtype=torch.float32, device=device)
    t_krig = torch.as_tensor(kriging_path, dtype=torch.float32, device=device)
    t_grid = torch.as_tensor(tvt_grid, dtype=torch.float32, device=device)
    t_basis = torch.as_tensor(basis, device=device)
    t_release = torch.as_tensor(release, device=device)
    t_sim_weight = torch.as_tensor(similarity_weight, device=device)
    t_tether_weight = torch.as_tensor(tether_weight, device=device)
    t_prior_sigma = torch.as_tensor(prior_sigma, device=device)
    t_probability_raw = torch.as_tensor(p, device=device)
    coefficients = torch.nn.Parameter(torch.zeros(basis.shape[1], device=device))
    optimizer = torch.optim.Adam([coefficients], lr=float(args.learning_rate))
    tv_sigmas = [float(value) for value in args.tv_sigmas.split(",") if value.strip()]
    history: list[float] = []

    for tv_sigma in tv_sigmas:
        t_probability = smooth_probability_matrix(
            t_probability_raw, float(args.md_sigma), tv_sigma
        )
        for _ in range(int(args.steps_per_stage)):
            optimizer.zero_grad(set_to_none=True)
            displacement = t_release * (t_basis @ coefficients)
            path = t_krig + displacement
            sampled = rowwise_probability(t_probability, t_grid, path).clamp_min(1.0e-9)
            sim_loss = -(t_sim_weight * sampled.log()).sum() / t_sim_weight.sum().clamp_min(1.0)
            tether_loss = (
                t_tether_weight * (displacement / args.tether_scale_ft).square()
            ).mean()
            prior_loss = (
                t_sim_weight * 0.5 * (displacement / t_prior_sigma).square()
            ).sum() / t_sim_weight.sum().clamp_min(1.0)
            delta_md = (t_md[1:] - t_md[:-1]).clamp_min(1.0e-3)
            slope = (displacement[1:] - displacement[:-1]) / delta_md
            slope_loss = robust_zero_penalty(slope / args.slope_scale)
            if slope.numel() > 1:
                curvature = (slope[1:] - slope[:-1]) / (
                    0.5 * (delta_md[1:] + delta_md[:-1])
                )
                curvature_loss = robust_zero_penalty(
                    curvature / max(args.slope_scale / args.control_spacing_ft, 1.0e-6)
                )
            else:
                curvature_loss = path.new_zeros(())
            loss = (
                args.similarity_weight * sim_loss
                + args.tether_weight * tether_loss
                + args.prior_weight * prior_loss
                + args.slope_weight * slope_loss
                + args.curvature_weight * curvature_loss
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                coefficients.clamp_(-args.max_displacement_ft, args.max_displacement_ft)
            history.append(float(loss.detach().cpu()))

    with torch.no_grad():
        displacement = t_release * (t_basis @ coefficients)
        path = (t_krig + displacement).clamp(float(t_grid[0]), float(t_grid[-1]))
        original_mass = rowwise_probability(t_probability_raw, t_grid, t_krig)
        corrected_mass = rowwise_probability(t_probability_raw, t_grid, path)
    diagnostics = {
        "objective_initial": history[0] if history else float("nan"),
        "objective_final": history[-1] if history else float("nan"),
        "mean_log_mass_kriging": float(original_mass.clamp_min(1e-9).log().mean().cpu()),
        "mean_log_mass_corrected": float(corrected_mass.clamp_min(1e-9).log().mean().cpu()),
        "mean_confidence": float(np.mean(confidence)),
        "control_count": int(basis.shape[1]),
    }
    return path.cpu().numpy(), diagnostics, release, confidence


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    valid = np.isfinite(prediction) & np.isfinite(target)
    return float(np.sqrt(np.mean(np.square(prediction[valid] - target[valid]))))


def load_kriging_config(path: Path) -> AuditConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    return AuditConfig(**{key: value for key, value in payload.items() if key in fields})


def json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def pooled_band_metrics(records: list[dict], lower: float, upper: float) -> dict[str, float]:
    selected = []
    for record in records:
        mask = (record["distance"] >= lower) & (record["distance"] < upper)
        if mask.any():
            selected.append((record, mask))
    if not selected:
        return {"count": 0, "kriging_rmse": float("nan"), "corrected_rmse": float("nan")}
    true = np.concatenate([record["true"][mask] for record, mask in selected])
    kriging = np.concatenate([record["kriging"][mask] for record, mask in selected])
    corrected = np.concatenate([record["corrected"][mask] for record, mask in selected])
    return {
        "count": int(len(true)),
        "kriging_rmse": rmse(kriging, true),
        "corrected_rmse": rmse(corrected, true),
    }


def save_figures(records: list[dict], out_dir: Path, count: int) -> None:
    if not records or count <= 0:
        return
    order = np.argsort([record["rmse_delta"] for record in records])
    half = max(1, count // 2)
    indices = np.unique(np.r_[order[:half], order[-half:]])
    for rank, index in enumerate(indices):
        record = records[int(index)]
        md = record["md"]
        tvt_grid = record["tvt_grid"]
        probability = record["probabilities"]
        image = -np.log10(np.maximum(probability, 1.0e-8)).T
        figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
        axes[0].imshow(
            image,
            origin="lower",
            aspect="auto",
            extent=[md[0], md[-1], tvt_grid[0], tvt_grid[-1]],
            cmap="gray_r",
            vmin=0.0,
            vmax=5.0,
        )
        axes[0].plot(md, record["true"], color="#16a34a", lw=1.3, label="TVT true (audit)")
        axes[0].plot(md, record["kriging"], color="#dc2626", lw=1.0, label="RBF kriging")
        axes[0].plot(md, record["corrected"], color="#2563eb", lw=1.2, label="deformed")
        axes[0].set_ylabel("TVT (ft)")
        axes[0].set_title(
            f"{record['well_id']} | RMSE {record['kriging_rmse']:.2f} -> "
            f"{record['corrected_rmse']:.2f} ft | delta {record['rmse_delta']:+.2f}"
        )
        axes[0].legend(ncol=3, fontsize=8)
        axes[1].plot(md, record["corrected"] - record["kriging"], color="#2563eb", label="deformation")
        axes[1].plot(md, record["corrected"] - record["true"], color="#16a34a", alpha=0.8, label="error corrected")
        axes[1].plot(md, record["kriging"] - record["true"], color="#dc2626", alpha=0.7, label="error kriging")
        axes[1].fill_between(md, 0.0, record["release"] * 20.0, color="0.7", alpha=0.25, label="release x20")
        axes[1].axhline(0.0, color="black", lw=0.6)
        axes[1].set_xlabel("MD (ft)")
        axes[1].set_ylabel("Difference (ft)")
        axes[1].legend(ncol=4, fontsize=8)
        figure.tight_layout()
        figure.savefig(out_dir / f"case_{rank:02d}_{record['well_id']}.png", dpi=150)
        plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    # Linux checkpoints contain PosixPath training arguments; make them readable on Windows.
    if os.name == "nt":
        import pathlib

        pathlib.PosixPath = pathlib.WindowsPath
    model, checkpoint = load_model(args.denoiser_run / "best_rmse_model.pt", device)
    training_args = checkpoint["training_args"]
    paths = sorted(args.npz_root.glob("*.npz"))
    if training_args.get("split_mode", "well") == "typewell-exact":
        _, validation_paths = split_real_well_typewell_grouped_fold(
            paths,
            int(training_args["fold"]),
            int(training_args["n_folds"]),
            int(training_args.get("split_seed", training_args["seed"])),
        )
    else:
        _, validation_paths = split_real_well_fold(
            paths, int(training_args["fold"]), int(training_args["n_folds"])
        )
    if args.max_wells > 0:
        validation_paths = validation_paths[: args.max_wells]
    cases = CanonicalSignalRealWellDataset(
        validation_paths,
        int(training_args["n_md"]),
        int(training_args["n_tvt"]),
        float(training_args["visible_frac"]),
        1,
        False,
        int(training_args["seed"]),
    )
    predictions = predict(model, cases, device, training_args)
    kriging_config = load_kriging_config(args.kriging_config)

    records = []
    rows = []
    path_by_stem = {path.stem: path for path in validation_paths}
    for well_id, denoiser in predictions.items():
        path = path_by_stem.get(well_id)
        if path is None:
            continue
        with np.load(path, allow_pickle=False) as data:
            baseline = build_kriging_trajectory(data, kriging_config)
        if baseline is None:
            continue
        eval_idx = baseline["eval_idx"]
        md = baseline["md"][eval_idx].astype(np.float32)
        true_tvt = baseline["tvt"][eval_idx].astype(np.float32)
        kriging_path = np.asarray(baseline["tvt_krig"], dtype=np.float32)
        probability = interpolate_rows(
            denoiser["md"], denoiser["probabilities"], md
        )
        probability = np.maximum(probability, 1.0e-12)
        probability /= probability.sum(axis=1, keepdims=True)
        corrected, diagnostics, release, confidence = optimize_path(
            md,
            kriging_path,
            probability,
            denoiser["tvt_grid"],
            baseline["anchor_md"],
            args,
            device,
        )
        kriging_rmse = rmse(kriging_path, true_tvt)
        corrected_rmse = rmse(corrected, true_tvt)
        distance = md - float(baseline["anchor_md"])
        row = {
            "well_id": well_id,
            "points": int(len(md)),
            "kriging_rmse": kriging_rmse,
            "corrected_rmse": corrected_rmse,
            "rmse_delta": corrected_rmse - kriging_rmse,
            "mean_abs_displacement": float(np.mean(np.abs(corrected - kriging_path))),
            "p90_abs_displacement": float(np.quantile(np.abs(corrected - kriging_path), 0.90)),
            **diagnostics,
        }
        rows.append(row)
        records.append(
            {
                **row,
                "md": md,
                "distance": distance,
                "true": true_tvt,
                "kriging": kriging_path,
                "corrected": corrected,
                "probabilities": probability,
                "tvt_grid": denoiser["tvt_grid"],
                "release": release,
                "confidence": confidence,
            }
        )
        print(
            f"{len(rows):03d}/{len(predictions):03d} {well_id}: "
            f"{kriging_rmse:.2f} -> {corrected_rmse:.2f} ft",
            flush=True,
        )

    if not records:
        raise RuntimeError("No common valid well between denoiser and kriging audit")
    all_true = np.concatenate([record["true"] for record in records])
    all_kriging = np.concatenate([record["kriging"] for record in records])
    all_corrected = np.concatenate([record["corrected"] for record in records])
    deltas = np.asarray([row["rmse_delta"] for row in rows])
    summary = {
        "device": str(device),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "wells": len(records),
        "points": int(len(all_true)),
        "pooled_kriging_rmse": rmse(all_kriging, all_true),
        "pooled_corrected_rmse": rmse(all_corrected, all_true),
        "well_mean_kriging_rmse": float(np.mean([row["kriging_rmse"] for row in rows])),
        "well_mean_corrected_rmse": float(np.mean([row["corrected_rmse"] for row in rows])),
        "wells_improved": int(np.sum(deltas < 0.0)),
        "wells_deteriorated": int(np.sum(deltas > 0.0)),
        "median_rmse_delta": float(np.median(deltas)),
        "mean_log_mass_gain": float(
            np.mean(
                [row["mean_log_mass_corrected"] - row["mean_log_mass_kriging"] for row in rows]
            )
        ),
        "distance_bands": {
            "0_400": pooled_band_metrics(records, 0.0, 400.0),
            "400_1200": pooled_band_metrics(records, 400.0, 1200.0),
            "1200_plus": pooled_band_metrics(records, 1200.0, float("inf")),
        },
        "optimizer": {
            key: value
            for key, value in vars(args).items()
            if key not in {"denoiser_run", "kriging_config", "npz_root", "out_dir"}
        },
        "kriging": asdict(kriging_config),
    }
    with (args.out_dir / "per_well_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=json_value), encoding="utf-8"
    )
    save_figures(records, args.out_dir, args.plot_wells)
    print(json.dumps(summary, indent=2, default=json_value), flush=True)


if __name__ == "__main__":
    main()
