#!/usr/bin/env python3
"""Audit feasibility and identifiability of differentiable TVT reconstruction."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (
    make_physical_real_case,
    split_real_well_typewell_grouped_fold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def differentiable_linear_interpolation(
    grid: torch.Tensor, values: torch.Tensor, query: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Piecewise-linear interpolation differentiable with respect to query."""
    if grid.ndim != 1 or values.ndim != 1 or grid.shape != values.shape:
        raise ValueError("grid and values must be aligned 1D tensors")
    if grid.numel() < 2 or not bool(torch.all(grid[1:] > grid[:-1])):
        raise ValueError("grid must be strictly increasing")
    valid = (query >= grid[0]) & (query <= grid[-1])
    clamped = query.clamp(grid[0], grid[-1])
    right = torch.searchsorted(grid, clamped, right=True).clamp(1, grid.numel() - 1)
    left = right - 1
    x0 = grid[left]
    x1 = grid[right]
    weight = (clamped - x0) / (x1 - x0).clamp_min(torch.finfo(grid.dtype).eps)
    interpolated = values[left] + weight * (values[right] - values[left])
    return interpolated, valid


def differentiability_audit() -> dict[str, float | bool]:
    dtype = torch.float64
    grid = torch.linspace(-20.0, 20.0, 401, dtype=dtype)
    values = torch.sin(grid / 3.0) + 0.2 * torch.cos(grid / 0.7)
    md = torch.tensor([0.0, 0.7, 1.9, 3.4, 5.0, 8.2], dtype=dtype)
    delta_md = torch.diff(md, prepend=md[:1])
    raw_velocity = torch.zeros_like(md, requires_grad=True)
    velocity = 0.5 * torch.tanh(raw_velocity)
    tvt = 1.25 + torch.cumsum(delta_md * velocity, dim=0)
    reconstructed, valid = differentiable_linear_interpolation(grid, values, tvt)
    target = torch.linspace(0.1, 0.4, len(md), dtype=dtype)
    loss = torch.nn.functional.smooth_l1_loss(reconstructed, target)
    loss.backward()
    gradient = raw_velocity.grad
    finite = gradient is not None and bool(torch.isfinite(gradient).all())
    result: dict[str, float | bool] = {
        "loss": float(loss.detach()),
        "all_queries_valid": bool(valid.all()),
        "gradient_exists": gradient is not None,
        "gradient_finite": finite,
        "gradient_l1": float(gradient.abs().sum()) if gradient is not None else 0.0,
        "anchor_exact": bool(torch.isclose(tvt[0], torch.tensor(1.25, dtype=dtype))),
    }

    # Small reconstruction-only overfit through integrated velocity.
    fit_md = torch.linspace(0.0, 256.0, 257, dtype=dtype)
    fit_delta = torch.diff(fit_md, prepend=fit_md[:1])
    true_velocity = 0.025 * torch.sin(2.0 * torch.pi * fit_md / 180.0) + 0.008
    true_tvt = 2.0 + torch.cumsum(fit_delta * true_velocity, dim=0)
    target_gr, _ = differentiable_linear_interpolation(grid, values, true_tvt)
    fit_raw = torch.nn.Parameter(torch.zeros_like(fit_md))
    optimizer = torch.optim.Adam([fit_raw], lr=0.03)
    initial_loss = None
    for _ in range(400):
        optimizer.zero_grad(set_to_none=True)
        fit_velocity = 0.08 * torch.tanh(fit_raw)
        fit_tvt = 2.0 + torch.cumsum(fit_delta * fit_velocity, dim=0)
        fit_gr, _ = differentiable_linear_interpolation(grid, values, fit_tvt)
        fit_loss = torch.nn.functional.smooth_l1_loss(fit_gr, target_gr)
        fit_loss = fit_loss + 1.0e-4 * torch.diff(fit_velocity).square().mean()
        if initial_loss is None:
            initial_loss = float(fit_loss.detach())
        fit_loss.backward()
        optimizer.step()
    result.update(
        {
            "synthetic_initial_gr_loss": float(initial_loss),
            "synthetic_final_gr_loss": float(fit_loss.detach()),
            "synthetic_final_tvt_rmse_ft": float(
                torch.sqrt(torch.mean((fit_tvt.detach() - true_tvt) ** 2))
            ),
        }
    )
    return result


def anchored_candidate_paths(
    truth: np.ndarray, md: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    if count < 2:
        raise ValueError("candidate count must be at least two")
    x = (md - md[0]) / max(float(md[-1] - md[0]), 1.0e-6)
    paths = np.empty((count, len(md)), dtype=np.float32)
    paths[0] = truth
    knot_x = np.linspace(0.0, 1.0, 9)
    for row in range(1, count):
        fraction = row / max(count - 1, 1)
        if fraction <= 0.50:
            endpoint_scale, bow_scale, oscillation_scale, local_scale = 15.0, 8.0, 3.0, 1.5
        elif fraction <= 0.80:
            endpoint_scale, bow_scale, oscillation_scale, local_scale = 40.0, 18.0, 6.0, 3.0
        else:
            endpoint_scale, bow_scale, oscillation_scale, local_scale = 80.0, 30.0, 10.0, 5.0
        endpoint = rng.uniform(-endpoint_scale, endpoint_scale)
        bow = rng.uniform(-bow_scale, bow_scale) * 4.0 * x * (1.0 - x)
        frequency = int(rng.integers(1, 7))
        oscillation = rng.uniform(0.0, oscillation_scale) * np.sin(
            2.0 * np.pi * frequency * x
        )
        controls = rng.normal(0.0, local_scale, len(knot_x))
        controls[0] = 0.0
        controls -= x[-1] * controls[-1] * knot_x
        local = np.interp(x, knot_x, controls)
        paths[row] = truth + endpoint * x + bow + oscillation + local

    # Deterministic hard aliases: continuous ramp into a small TVT translation.
    ramp = np.clip(x / 0.02, 0.0, 1.0)
    hard_offsets = (-12.0, -8.0, -5.0, -3.0, -2.0, -1.0, -0.5,
                    0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
    for row, offset in enumerate(hard_offsets, start=1):
        if row >= count:
            break
        paths[row] = truth + float(offset) * ramp
    return paths


def normalize_rows(values: np.ndarray) -> np.ndarray:
    center = np.mean(values, axis=1, keepdims=True)
    scale = np.std(values, axis=1, keepdims=True)
    return (values - center) / np.maximum(scale, 1.0e-5)


def huber_rows(delta: np.ndarray, beta: float = 0.5) -> np.ndarray:
    absolute = np.abs(delta)
    loss = np.where(
        absolute < beta,
        0.5 * absolute**2 / beta,
        absolute - 0.5 * beta,
    )
    return np.mean(loss, axis=1)


def block_pool(values: np.ndarray, factor: int) -> np.ndarray:
    usable = (values.shape[1] // factor) * factor
    if usable < factor:
        return values
    return values[:, :usable].reshape(values.shape[0], -1, factor).mean(axis=2)


def reconstruction_scores(
    candidates: np.ndarray, reference: np.ndarray
) -> dict[str, np.ndarray]:
    candidate_z = normalize_rows(candidates)
    reference_z = normalize_rows(reference[None])[0]
    value = huber_rows(candidate_z - reference_z[None])
    ncc = 1.0 - np.mean(candidate_z * reference_z[None], axis=1)
    candidate_grad = normalize_rows(np.diff(candidate_z, axis=1))
    reference_grad = normalize_rows(np.diff(reference_z[None], axis=1))[0]
    gradient = huber_rows(candidate_grad - reference_grad[None])
    multiscale = np.zeros(len(candidates), dtype=np.float64)
    for factor in (2, 4, 8):
        pooled_candidates = normalize_rows(block_pool(candidates, factor))
        pooled_reference = normalize_rows(block_pool(reference[None], factor))[0]
        multiscale += 1.0 - np.mean(
            pooled_candidates * pooled_reference[None], axis=1
        )
    multiscale /= 3.0
    combined = value + ncc + 0.25 * gradient + 0.5 * multiscale
    return {
        "value": value,
        "ncc": ncc,
        "gradient": gradient,
        "multiscale": multiscale,
        "combined": combined,
    }


def rank_of_truth(scores: np.ndarray) -> int:
    return int(np.sum(scores[1:] < scores[0]) + 1)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_typewell_grouped_fold(
        all_paths, args.fold, args.n_folds, args.split_seed
    )
    if args.limit > 0:
        validation_paths = validation_paths[: args.limit]

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for well_index, path in enumerate(validation_paths):
        try:
            case = make_physical_real_case(path, 1.0, 0.5, 0.05)
            future = np.asarray(case["future_mask"], dtype=bool)
            md = np.asarray(case["md"], dtype=np.float64)[future]
            truth = np.asarray(case["true_tvt"], dtype=np.float64)[future]
            observed = np.asarray(case["h_gr"], dtype=np.float64)[future]
            tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float64)
            typewell = np.asarray(case["t_gr"], dtype=np.float64)
            rng = np.random.default_rng(args.seed + 1009 * well_index)
            paths = anchored_candidate_paths(truth, md, args.candidates, rng)
            clipped = np.clip(paths, tvt_grid[0], tvt_grid[-1])
            projected = np.empty_like(clipped, dtype=np.float64)
            for row in range(len(clipped)):
                projected[row] = np.interp(clipped[row], tvt_grid, typewell)
            canonical_reference = projected[0].copy()
            observed_scores = reconstruction_scores(projected, observed)
            canonical_scores = reconstruction_scores(projected, canonical_reference)
            tvt_rmse = np.sqrt(np.mean((paths - truth[None]) ** 2, axis=1))
            row: dict[str, object] = {
                "well_id": path.stem,
                "future_points": int(len(md)),
                "future_span_ft": float(md[-1] - md[0]),
                "visible_is_prefix": bool(
                    np.all(np.diff(np.flatnonzero(np.asarray(case["visible_mask"]) > 0)) == 1)
                ),
                "typewell_strictly_increasing": bool(np.all(np.diff(tvt_grid) > 0)),
            }
            for name, scores in observed_scores.items():
                selected = int(np.argmin(scores))
                row[f"observed_{name}_truth_rank"] = rank_of_truth(scores)
                row[f"observed_{name}_selected_tvt_rmse_ft"] = float(tvt_rmse[selected])
            row["canonical_combined_truth_rank"] = rank_of_truth(
                canonical_scores["combined"]
            )
            rows.append(row)
        except Exception as error:  # audit must report malformed wells explicitly
            failures.append({"well_id": path.stem, "error": repr(error)})

    if not rows:
        raise RuntimeError("no validation well could be audited")
    total_points = sum(int(row["future_points"]) for row in rows)
    metrics = {}
    for name in ("value", "ncc", "gradient", "multiscale", "combined"):
        rank_key = f"observed_{name}_truth_rank"
        rmse_key = f"observed_{name}_selected_tvt_rmse_ft"
        metrics[name] = {
            "truth_top1_fraction": float(
                np.mean([int(row[rank_key]) == 1 for row in rows])
            ),
            "truth_top5_fraction": float(
                np.mean([int(row[rank_key]) <= 5 for row in rows])
            ),
            "median_truth_rank": float(np.median([int(row[rank_key]) for row in rows])),
            "pooled_selected_tvt_rmse_ft": math.sqrt(
                sum(
                    float(row[rmse_key]) ** 2 * int(row["future_points"])
                    for row in rows
                )
                / total_points
            ),
        }
    summary = {
        "validation_wells_expected": len(validation_paths),
        "validation_wells_audited": len(rows),
        "candidate_count": int(args.candidates),
        "candidate_zero_is_exact_truth": True,
        "differentiability": differentiability_audit(),
        "data_compatibility": {
            "visible_prefix_fraction": float(
                np.mean([bool(row["visible_is_prefix"]) for row in rows])
            ),
            "strict_typewell_fraction": float(
                np.mean([bool(row["typewell_strictly_increasing"]) for row in rows])
            ),
            "failures": failures,
        },
        "observed_gr_identifiability": metrics,
        "canonical_control_truth_top1_fraction": float(
            np.mean([int(row["canonical_combined_truth_rank"]) == 1 for row in rows])
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    names = list(metrics)
    top1 = [metrics[name]["truth_top1_fraction"] for name in names]
    pooled = [metrics[name]["pooled_selected_tvt_rmse_ft"] for name in names]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(names, top1, color="#2563eb")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("truth selected fraction")
    axes[0].set_title("Exact truth recognition from observed GR")
    axes[1].bar(names, pooled, color="#dc2626")
    axes[1].set_ylabel("pooled selected TVT RMSE (ft)")
    axes[1].set_title("TVT error after GR-loss selection")
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(args.out_dir / "identifiability.png", dpi=170)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
