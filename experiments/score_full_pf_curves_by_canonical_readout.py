#!/usr/bin/env python3
"""Rank complete PF curves by canonical-GR reconstruction error."""

from __future__ import annotations

import argparse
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

from experiments.train_multiresolution_typewell_matcher import (  # noqa: E402
    amp_context,
    amp_dtype,
    model_forward,
)
from models.canonical_signal_data import CanonicalSignalRealWellDataset  # noqa: E402
from models.masked_canonical_patch_data import (  # noqa: E402
    MaskedCanonicalPatchDataset,
    collate_canonical_patches,
)
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--well-npz", type=Path, required=True)
    parser.add_argument("--bank-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--patch-batch-size", type=int, default=4)
    parser.add_argument("--patch-stride-ft", type=float, default=64.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    return parser.parse_args()


def build_base(path: Path) -> CanonicalSignalRealWellDataset:
    return CanonicalSignalRealWellDataset(
        paths=[path],
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=1,
        generate_synthetic_variants=False,
        seed=101934,
        md_step_ft=1.0,
        tvt_step_ft=0.5,
    )


def patch_at(base: CanonicalSignalRealWellDataset, start_md: float):
    dataset = MaskedCanonicalPatchDataset(
        base,
        patch_length=257,
        core_length=129,
        anchor_length=129,
        patch_width_ft=256.0,
        core_width_ft=128.0,
        anchor_width_ft=128.0,
        training=False,
        allow_synthetic_canonical_context=False,
        seed=201934,
        fixed_patch_start_md=start_md,
    )
    return dataset[0]


def patch_starts(
    prediction_start: float,
    prediction_end: float,
    well_start: float,
    well_end: float,
    stride: float,
) -> list[float]:
    halo = 64.0
    core_starts = np.arange(
        prediction_start, prediction_end + max(stride, 1.0e-6), stride
    )
    starts = np.clip(core_starts - halo, well_start, well_end - 256.0)
    starts = np.concatenate([starts, [well_end - 256.0]])
    return sorted(set(float(value) for value in np.round(starts, 5)))


def project_curves(
    paths: np.ndarray, typewell_tvt: np.ndarray, typewell_gr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    projected = np.empty(paths.shape, dtype=np.float32)
    valid = (paths >= typewell_tvt[0]) & (paths <= typewell_tvt[-1])
    for index, path in enumerate(paths):
        projected[index] = np.interp(
            path, typewell_tvt, typewell_gr
        ).astype(np.float32)
    return projected, valid


def moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values
    padding = width // 2
    padded = np.pad(values, ((0, 0), (padding, padding)), mode="edge")
    cumulative = np.cumsum(padded, axis=-1, dtype=np.float64)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)))
    return ((cumulative[:, width:] - cumulative[:, :-width]) / width).astype(
        np.float32
    )


def reconstruction_components(
    projected: np.ndarray,
    reconstructed: np.ndarray,
    common: np.ndarray,
) -> dict[str, np.ndarray]:
    """Keep residual, waveform shape, and amplitude calibration independent."""
    weights = common.astype(np.float64)
    count = weights.sum(axis=1).clip(min=1.0)
    reconstruction = np.broadcast_to(reconstructed[None], projected.shape)
    projected_valid = np.where(common, projected, 0.0)
    reconstruction_valid = np.where(common, reconstruction, 0.0)
    projected_mean = projected_valid.sum(axis=1) / count
    reconstructed_mean = reconstruction_valid.sum(axis=1) / count
    projected_centered = np.where(
        common, projected - projected_mean[:, None], 0.0
    )
    reconstructed_centered = (
        np.where(common, reconstruction - reconstructed_mean[:, None], 0.0)
    )
    projected_std = np.sqrt(
        (projected_centered * projected_centered).sum(axis=1) / count
    ).clip(min=1.0e-4)
    reconstructed_std = np.sqrt(
        (reconstructed_centered * reconstructed_centered).sum(axis=1) / count
    ).clip(min=1.0e-4)

    residual = np.where(common, projected - reconstruction, 0.0)
    raw_rmse = np.sqrt((residual * residual).sum(axis=1) / count)
    projected_shape = projected_centered / projected_std[:, None]
    reconstructed_shape = reconstructed_centered / reconstructed_std[:, None]
    shape_rmse = np.sqrt(
        (((projected_shape - reconstructed_shape) * weights) ** 2).sum(axis=1)
        / count
    )
    offset_error = np.abs(projected_mean - reconstructed_mean) / reconstructed_std
    scale_error = np.abs(np.log(projected_std / reconstructed_std))
    calibration_error = np.sqrt(offset_error * offset_error + scale_error * scale_error)
    return {
        "raw_rmse": raw_rmse.astype(np.float32),
        "shape_rmse": shape_rmse.astype(np.float32),
        "calibration_error": calibration_error.astype(np.float32),
        "offset_error": offset_error.astype(np.float32),
        "scale_error": scale_error.astype(np.float32),
    }


@torch.inference_mode()
def reconstruct_full_signal(
    model: MultiResolutionTypewellMatcher,
    base: CanonicalSignalRealWellDataset,
    score_md: np.ndarray,
    starts: list[float],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype | None,
) -> tuple[np.ndarray, np.ndarray]:
    weighted = np.zeros(len(score_md), dtype=np.float64)
    total_weight = np.zeros(len(score_md), dtype=np.float64)
    samples = [patch_at(base, start) for start in starts]
    for first in range(0, len(samples), max(int(batch_size), 1)):
        batch = collate_canonical_patches(samples[first : first + batch_size])
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        with amp_context(device, dtype):
            output = model_forward(model, batch, compute_texture=False)
        for row in range(output["typewell_projected_readout"].shape[0]):
            md = batch["md"][row].float().cpu().numpy()
            core = batch["supervision_region"][row].bool().cpu().numpy()
            hidden = ~batch["canonical_mask"][row].bool().cpu().numpy()
            use = core & hidden
            if int(use.sum()) < 2:
                continue
            local_md = md[use]
            local_prediction = (
                output["typewell_projected_readout"][row, use].float().cpu().numpy()
            )
            target = (score_md >= local_md[0]) & (score_md <= local_md[-1])
            if not np.any(target):
                continue
            center = 0.5 * (local_md[0] + local_md[-1])
            half_width = max(0.5 * (local_md[-1] - local_md[0]), 1.0)
            phase = np.clip(np.abs(score_md[target] - center) / half_width, 0.0, 1.0)
            weight = 0.05 + 0.95 * np.cos(0.5 * np.pi * phase) ** 2
            prediction = np.interp(score_md[target], local_md, local_prediction)
            weighted[target] += weight * prediction
            total_weight[target] += weight
    valid = total_weight > 0.0
    reconstruction = np.full(len(score_md), np.nan, dtype=np.float32)
    reconstruction[valid] = (weighted[valid] / total_weight[valid]).astype(np.float32)
    return reconstruction, valid


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    dtype = amp_dtype(args.amp) if device.type == "cuda" else None
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MultiResolutionTypewellMatcher(
        MultiResolutionMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    bank = np.load(args.bank_npz, allow_pickle=False)
    score_md = np.asarray(bank["md"], dtype=np.float32)
    paths = np.asarray(bank["paths"], dtype=np.float32)
    truth = np.asarray(bank["true_tvt"], dtype=np.float32)
    base = build_base(args.well_npz)
    sample = base[0]
    case_md = np.asarray(base.cases[0]["md"], dtype=np.float32)
    starts = patch_starts(
        float(score_md[0]),
        float(score_md[-1]),
        float(case_md[0]),
        float(case_md[-1]),
        float(args.patch_stride_ft),
    )
    reconstructed, reconstruction_valid = reconstruct_full_signal(
        model,
        base,
        score_md,
        starts,
        args.patch_batch_size,
        device,
        dtype,
    )
    typewell_tvt = sample["tvt_grid"].numpy().astype(np.float32)
    typewell_gr = sample["t_gr"].numpy().astype(np.float32)
    all_paths = np.concatenate([paths, truth[None]], axis=0)
    projected, projection_valid = project_curves(
        all_paths, typewell_tvt, typewell_gr
    )
    common = projection_valid & reconstruction_valid[None]
    coverage = common.mean(axis=1)
    components = reconstruction_components(projected, reconstructed, common)
    rmse = components["raw_rmse"]
    shape_rmse = components["shape_rmse"]
    calibration_error = components["calibration_error"]
    for values in (rmse, shape_rmse, calibration_error):
        values[coverage < 0.95] = np.inf
    multiscale = np.zeros_like(rmse)
    for width in (1, 9, 17):
        filtered_projection = moving_average(projected, width)
        filtered_reconstruction = moving_average(reconstructed[None], width)[0]
        delta = filtered_projection - filtered_reconstruction[None]
        scale_mse = np.sum(np.where(common, delta * delta, 0.0), axis=1) / np.maximum(
            common.sum(axis=1), 1
        )
        multiscale += np.sqrt(scale_mse) / 3.0
    multiscale[coverage < 0.95] = np.inf

    tvt_error = np.sqrt(np.mean((all_paths - truth[None]) ** 2, axis=1))
    operational_count = len(paths)
    selected = int(np.argmin(rmse[:operational_count]))
    selected_shape = int(np.argmin(shape_rmse[:operational_count]))
    selected_calibration = int(np.argmin(calibration_error[:operational_count]))
    selected_multiscale = int(np.argmin(multiscale[:operational_count]))
    truth_index = operational_count
    truth_rank = int(np.sum(rmse[:operational_count] < rmse[truth_index]) + 1)
    truth_shape_rank = int(
        np.sum(shape_rmse[:operational_count] < shape_rmse[truth_index]) + 1
    )
    truth_calibration_rank = int(
        np.sum(
            calibration_error[:operational_count]
            < calibration_error[truth_index]
        )
        + 1
    )
    truth_rank_multiscale = int(
        np.sum(multiscale[:operational_count] < multiscale[truth_index]) + 1
    )
    baseline = int(np.argmax(np.asarray(bank["matching_scores"])))
    oracle = int(np.argmin(tvt_error[:operational_count]))
    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "well_id": args.well_npz.stem,
        "candidate_count": operational_count,
        "prediction_md_start": float(score_md[0]),
        "prediction_md_end": float(score_md[-1]),
        "prediction_length_ft": float(score_md[-1] - score_md[0]),
        "patch_count": len(starts),
        "reconstruction_coverage": float(reconstruction_valid.mean()),
        "truth_reconstruction_rmse": float(rmse[truth_index]),
        "truth_reconstruction_rank": truth_rank,
        "truth_shape_rank": truth_shape_rank,
        "truth_calibration_rank": truth_calibration_rank,
        "truth_multiscale_rank": truth_rank_multiscale,
        "selected_curve_index": selected,
        "selected_curve_tvt_rmse_ft": float(tvt_error[selected]),
        "selected_shape_index": selected_shape,
        "selected_shape_tvt_rmse_ft": float(tvt_error[selected_shape]),
        "selected_calibration_index": selected_calibration,
        "selected_calibration_tvt_rmse_ft": float(
            tvt_error[selected_calibration]
        ),
        "selected_multiscale_index": selected_multiscale,
        "selected_multiscale_tvt_rmse_ft": float(tvt_error[selected_multiscale]),
        "bank_oracle_index": oracle,
        "bank_oracle_tvt_rmse_ft": float(tvt_error[oracle]),
        "baseline_index": baseline,
        "baseline_tvt_rmse_ft": float(tvt_error[baseline]),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "scores.npz",
        md=score_md,
        reconstructed_gr=reconstructed,
        projected_gr=projected,
        paths=all_paths,
        reconstruction_rmse=rmse,
        shape_rmse=shape_rmse,
        calibration_error=calibration_error,
        offset_error=components["offset_error"],
        scale_error=components["scale_error"],
        multiscale_error=multiscale,
        tvt_error=tvt_error,
    )

    figure, axes = plt.subplots(4, 1, figsize=(15, 16), sharex=False)
    truth_projected = projected[truth_index]
    axes[0].plot(score_md, truth_projected, color="black", lw=1.0, label="Typewell(TVT true)")
    axes[0].plot(score_md, reconstructed, color="#2563eb", lw=0.9, label="canonical readout")
    axes[0].plot(score_md, projected[selected], color="#dc2626", lw=0.8, alpha=0.8, label="selected projection")
    axes[0].set_ylabel("normalized GR")
    axes[0].legend(loc="best")
    axes[0].set_title("Canonical reconstruction and projected full curves")
    axes[1].plot(score_md, truth, color="black", lw=1.5, label="truth")
    axes[1].plot(score_md, paths[selected], color="#dc2626", lw=1.0, label="reconstruction selected")
    axes[1].plot(score_md, paths[baseline], color="#7c3aed", lw=0.8, label="PF baseline")
    axes[1].plot(score_md, paths[oracle], color="#16a34a", lw=0.8, label="bank oracle")
    axes[1].set_ylabel("TVT (ft)")
    axes[1].legend(loc="best")
    for values, label, color in (
        (rmse, "raw residual", "#2563eb"),
        (shape_rmse, "shape", "#16a34a"),
        (calibration_error, "calibration", "#f59e0b"),
    ):
        axes[2].scatter(
            tvt_error[:operational_count], values[:operational_count],
            s=10, alpha=0.45, label=label, color=color,
        )
    axes[2].set_xlabel("full-curve TVT RMSE (ft)")
    axes[2].set_ylabel("independent component error")
    axes[2].legend(loc="best")
    labels = ["raw", "shape", "calibration", "multiscale"]
    selected_errors = [
        tvt_error[selected], tvt_error[selected_shape],
        tvt_error[selected_calibration], tvt_error[selected_multiscale],
    ]
    axes[3].bar(labels, selected_errors, color=["#2563eb", "#16a34a", "#f59e0b", "#7c3aed"])
    axes[3].axhline(tvt_error[baseline], color="black", ls="--", label="PF baseline")
    axes[3].axhline(tvt_error[oracle], color="#dc2626", ls=":", label="bank oracle")
    axes[3].set_ylabel("selected TVT RMSE (ft)")
    axes[3].set_title("Atomic score ablation")
    axes[3].legend(loc="best")
    figure.tight_layout()
    figure.savefig(args.out_dir / "diagnostic.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
