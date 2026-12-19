#!/usr/bin/env python3
"""Audit global-TVT translation tubes around complete PF trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.score_full_pf_curves_by_canonical_readout import build_base  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pf-scores", type=Path, required=True)
    parser.add_argument("--well-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--maximum-offset-ft", type=float, default=8.0)
    parser.add_argument("--offset-step-ft", type=float, default=0.25)
    parser.add_argument("--radii-ft", type=float, nargs="+", default=(0.5, 1.0, 2.0, 3.0, 5.0, 8.0))
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--curve-batch-size", type=int, default=32)
    parser.add_argument("--plot-radius-ft", type=float, default=2.0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def interpolate_typewell(
    positions: torch.Tensor,
    typewell_tvt: torch.Tensor,
    typewell_gr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = (positions >= typewell_tvt[0]) & (positions <= typewell_tvt[-1])
    bounded = positions.clamp(typewell_tvt[0], typewell_tvt[-1])
    right = torch.searchsorted(typewell_tvt.contiguous(), bounded.contiguous())
    right = right.clamp(1, typewell_tvt.numel() - 1)
    left = right - 1
    x0, x1 = typewell_tvt[left], typewell_tvt[right]
    y0, y1 = typewell_gr[left], typewell_gr[right]
    alpha = (bounded - x0) / (x1 - x0).clamp_min(1.0e-6)
    return y0 + alpha * (y1 - y0), valid


def smooth_rows(values: torch.Tensor, width: int) -> torch.Tensor:
    if width <= 1:
        return values
    padding = width // 2
    flat = values.reshape(-1, 1, values.shape[-1])
    flat = F.pad(flat, (padding, padding), mode="replicate")
    return F.avg_pool1d(flat, width, stride=1).reshape(values.shape)


def shape_error(
    candidates: torch.Tensor,
    reference: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    weights = valid.to(candidates.dtype)
    count = weights.sum(dim=-1).clamp_min(1.0)
    candidate_mean = (candidates * weights).sum(dim=-1) / count
    reference_rows = reference.expand_as(candidates)
    reference_mean = (reference_rows * weights).sum(dim=-1) / count
    candidate_centered = (candidates - candidate_mean[..., None]) * weights
    reference_centered = (reference_rows - reference_mean[..., None]) * weights
    candidate_std = torch.sqrt(
        candidate_centered.square().sum(dim=-1) / count
    ).clamp_min(1.0e-4)
    reference_std = torch.sqrt(
        reference_centered.square().sum(dim=-1) / count
    ).clamp_min(1.0e-4)
    difference = (
        candidate_centered / candidate_std[..., None]
        - reference_centered / reference_std[..., None]
    ) * weights
    error = torch.sqrt(difference.square().sum(dim=-1) / count)
    return error.masked_fill(count < 0.95 * candidates.shape[-1], float("inf"))


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    archive = np.load(args.pf_scores, allow_pickle=False)
    md = np.asarray(archive["md"], dtype=np.float32)
    paths = np.asarray(archive["paths"], dtype=np.float32)
    truth = np.asarray(archive["truth"], dtype=np.float32)
    reference = torch.as_tensor(
        np.asarray(archive["reconstructed_gr"], dtype=np.float32), device=device
    )[None, None]
    reconstruction_valid = torch.as_tensor(
        np.asarray(
            archive["reconstruction_valid"]
            if "reconstruction_valid" in archive.files
            else np.ones(len(md), dtype=bool),
            dtype=bool,
        ),
        device=device,
    )
    base = build_base(args.well_npz)
    sample = base[0]
    typewell_tvt = sample["tvt_grid"].to(device=device, dtype=torch.float32)
    typewell_gr = sample["t_gr"].to(device=device, dtype=torch.float32)
    offsets = torch.arange(
        -float(args.maximum_offset_ft),
        float(args.maximum_offset_ft) + 0.5 * float(args.offset_step_ft),
        float(args.offset_step_ft),
        device=device,
    )
    step_md = max(float(np.median(np.diff(md))), 1.0e-6)
    smooth_width = max(1, int(round(float(args.smooth_ft) / step_md)))
    if smooth_width % 2 == 0:
        smooth_width += 1
    all_paths = np.concatenate([paths, truth[None]], axis=0)
    all_errors: list[torch.Tensor] = []
    batch_size = max(1, int(args.curve_batch_size))
    for first in range(0, len(all_paths), batch_size):
        current = torch.as_tensor(
            all_paths[first : first + batch_size], device=device
        )
        positions = current[:, None] + offsets[None, :, None]
        projected, valid = interpolate_typewell(
            positions, typewell_tvt, typewell_gr
        )
        valid = valid & reconstruction_valid[None, None]
        projected = smooth_rows(projected, smooth_width)
        all_errors.append(shape_error(projected, reference, valid).cpu())
    errors = torch.cat(all_errors).numpy()
    tvt_error = np.sqrt(np.mean((paths - truth[None]) ** 2, axis=1))
    truth_index = len(paths)
    rows = []
    plot_payload = None
    offsets_np = offsets.cpu().numpy()
    for radius in sorted(set(float(value) for value in args.radii_ft)):
        allowed = np.abs(offsets_np) <= radius + 1.0e-6
        local = errors[:, allowed]
        allowed_offsets = offsets_np[allowed]
        best_local = np.argmin(local, axis=1)
        tube_error = local[np.arange(len(local)), best_local]
        best_offset = allowed_offsets[best_local]
        selected = int(np.argmin(tube_error[:truth_index]))
        corrected = paths[selected] + best_offset[selected]
        corrected_rmse = float(np.sqrt(np.mean((corrected - truth) ** 2)))
        tvt_residual = paths - truth[None]
        residual_mean = tvt_residual.mean(axis=1)
        residual_square_mean = (tvt_residual * tvt_residual).mean(axis=1)
        oracle_corrected = np.sqrt(
            np.maximum(
                residual_square_mean[:, None]
                + 2.0 * residual_mean[:, None] * allowed_offsets[None]
                + allowed_offsets[None] ** 2,
                0.0,
            )
        )
        oracle_curve, oracle_offset_index = np.unravel_index(
            int(np.argmin(oracle_corrected)), oracle_corrected.shape
        )
        row = {
            "radius_ft": radius,
            "selected_index": selected,
            "selected_offset_ft": float(best_offset[selected]),
            "selected_original_rmse_ft": float(tvt_error[selected]),
            "selected_corrected_rmse_ft": corrected_rmse,
            "truth_rank": int(
                np.sum(tube_error[:truth_index] < tube_error[truth_index]) + 1
            ),
            "oracle_curve_index": int(oracle_curve),
            "oracle_offset_ft": float(allowed_offsets[oracle_offset_index]),
            "oracle_corrected_rmse_ft": float(
                oracle_corrected[oracle_curve, oracle_offset_index]
            ),
        }
        rows.append(row)
        if abs(radius - float(args.plot_radius_ft)) < 1.0e-6:
            plot_payload = (row, corrected, tube_error)

    summary = {
        "well_id": args.well_npz.stem,
        "curves": len(paths),
        "offset_step_ft": float(args.offset_step_ft),
        "smooth_ft": float(args.smooth_ft),
        "results": rows,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "tube_scores.npz",
        offsets=offsets_np,
        errors=errors,
        tvt_error=tvt_error,
        paths=paths,
        truth=truth,
        md=md,
    )
    if plot_payload is None:
        nearest = min(rows, key=lambda row: abs(row["radius_ft"] - args.plot_radius_ft))
        allowed = np.abs(offsets_np) <= nearest["radius_ft"] + 1.0e-6
        local = errors[:, allowed]
        best_local = np.argmin(local, axis=1)
        tube_error = local[np.arange(len(local)), best_local]
        selected = int(nearest["selected_index"])
        corrected = paths[selected] + float(nearest["selected_offset_ft"])
        plot_payload = (nearest, corrected, tube_error)
    row, corrected, tube_error = plot_payload
    figure, axes = plt.subplots(2, 1, figsize=(15, 9))
    axes[0].plot(md, truth, color="black", lw=1.7, label="truth")
    axes[0].plot(md, paths[int(row["selected_index"])], color="#f59e0b", lw=0.8, label="selected original")
    axes[0].plot(md, corrected, color="#dc2626", lw=1.0, label=f"tube corrected ({row['selected_offset_ft']:+.2f} ft)")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(loc="best")
    axes[0].set_title(f"Global translation tube, radius {row['radius_ft']:.2f} ft")
    axes[1].scatter(tvt_error, tube_error[:truth_index], s=8, alpha=0.35)
    axes[1].scatter(0.0, tube_error[truth_index], marker="*", s=150, color="red", label="truth injected")
    axes[1].set_xlabel("original full-curve TVT RMSE (ft)")
    axes[1].set_ylabel("tube shape error")
    axes[1].legend(loc="best")
    figure.tight_layout()
    figure.savefig(args.out_dir / "diagnostic.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
