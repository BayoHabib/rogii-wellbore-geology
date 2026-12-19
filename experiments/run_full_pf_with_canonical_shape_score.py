#!/usr/bin/env python3
"""Run one complete PF and rerank its terminal lineages by canonical shape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.score_full_pf_curves_by_canonical_readout import (  # noqa: E402
    build_base,
    moving_average,
    patch_starts,
    project_curves,
    reconstruct_full_signal,
    reconstruction_components,
)
from experiments.train_multiresolution_typewell_matcher import (  # noqa: E402
    amp_dtype,
)
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import reconstruct_pf_lineages  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--well-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--patch-batch-size", type=int, default=2)
    parser.add_argument("--patch-stride-ft", type=float, default=64.0)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    return parser.parse_args()


def smooth_width(md: np.ndarray, width_ft: float) -> int:
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    width = max(1, int(round(float(width_ft) / step)))
    return width if width % 2 else width + 1


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    dtype = amp_dtype(args.amp) if device.type == "cuda" else None
    case = load_pf_real_case(args.well_npz)
    visible = np.asarray(case["visible"], dtype=bool)
    anchor_index = int(np.flatnonzero(visible)[-1])
    anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
    generator = torch.Generator(device=device).manual_seed(args.seed)
    pf_config = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        include_anchor_candidate=True,
        store_segment_particles=True,
    )
    started = time.perf_counter()
    pf = run_segment_typewell_particle_filter(
        case["md"],
        case["z"],
        case["gr"],
        case["typewell_tvt"],
        case["typewell_gr"],
        case["input_tvt"],
        visible,
        cfg=pf_config,
        device=device,
        generator=generator,
    )
    lineages, cumulative_pf_score = reconstruct_pf_lineages(pf, anchor_tvt)
    paths = lineages.float().numpy()
    future_md = np.asarray(case["md"], dtype=np.float32)[anchor_index:]
    truth = np.asarray(case["true_tvt"], dtype=np.float32)[anchor_index:]
    if paths.shape[1] != len(future_md):
        raise RuntimeError("PF lineage and future MD lengths differ")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MultiResolutionTypewellMatcher(
        MultiResolutionMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    base = build_base(args.well_npz)
    case_md = np.asarray(base.cases[0]["md"], dtype=np.float32)
    starts = patch_starts(
        float(future_md[0]),
        float(future_md[-1]),
        float(case_md[0]),
        float(case_md[-1]),
        float(args.patch_stride_ft),
    )
    reconstructed, reconstruction_valid = reconstruct_full_signal(
        model,
        base,
        future_md,
        starts,
        args.patch_batch_size,
        device,
        dtype,
    )
    sample = base[0]
    all_paths = np.concatenate([paths, truth[None]], axis=0)
    projected, projection_valid = project_curves(
        all_paths,
        sample["tvt_grid"].numpy().astype(np.float32),
        sample["t_gr"].numpy().astype(np.float32),
    )
    if not np.all(reconstruction_valid):
        valid_index = np.flatnonzero(reconstruction_valid)
        reconstructed = np.interp(
            np.arange(len(reconstructed)), valid_index, reconstructed[valid_index]
        ).astype(np.float32)
    width = smooth_width(future_md, args.smooth_ft)
    reconstructed_smooth = moving_average(reconstructed[None], width)[0]
    projected_smooth = moving_average(projected, width)
    common = projection_valid & reconstruction_valid[None]
    components = reconstruction_components(
        projected_smooth, reconstructed_smooth, common
    )
    shape_error = components["shape_rmse"]
    operational_count = len(paths)
    selected_shape = int(np.argmin(shape_error[:operational_count]))
    selected_pf = int(torch.argmax(cumulative_pf_score).item())
    tvt_error = np.sqrt(np.mean((all_paths - truth[None]) ** 2, axis=1))
    oracle = int(np.argmin(tvt_error[:operational_count]))
    truth_index = operational_count
    truth_rank = int(
        np.sum(shape_error[:operational_count] < shape_error[truth_index]) + 1
    )
    online_pf = np.asarray(pf.tvt_map, dtype=np.float32)[anchor_index:]
    online_pf_rmse = float(np.sqrt(np.mean((online_pf - truth) ** 2)))
    rounded_descriptors = np.round(
        np.stack(
            [
                np.interp(
                    np.linspace(0, len(path) - 1, 64), np.arange(len(path)), path
                )
                for path in paths
            ]
        ),
        2,
    )
    unique_lineages = int(np.unique(rounded_descriptors, axis=0).shape[0])
    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "well_id": args.well_npz.stem,
        "particles": int(args.particles),
        "unique_terminal_lineages": unique_lineages,
        "segments": len(pf.segment_start_index),
        "prediction_length_ft": float(future_md[-1] - future_md[0]),
        "smooth_ft": float(args.smooth_ft),
        "truth_shape_rank": truth_rank,
        "shape_selected_index": selected_shape,
        "shape_selected_rmse_ft": float(tvt_error[selected_shape]),
        "pf_lineage_selected_index": selected_pf,
        "pf_lineage_selected_rmse_ft": float(tvt_error[selected_pf]),
        "pf_online_rmse_ft": online_pf_rmse,
        "bank_oracle_index": oracle,
        "bank_oracle_rmse_ft": float(tvt_error[oracle]),
        "elapsed_sec": time.perf_counter() - started,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "full_pf_shape_scores.npz",
        md=future_md,
        paths=paths,
        truth=truth,
        reconstructed_gr=reconstructed_smooth,
        reconstruction_valid=reconstruction_valid,
        projected_gr=projected_smooth,
        shape_error=shape_error,
        tvt_error=tvt_error,
        cumulative_pf_score=cumulative_pf_score.numpy(),
    )

    figure, axes = plt.subplots(3, 1, figsize=(15, 13))
    axes[0].plot(future_md, truth, color="black", lw=1.7, label="truth")
    axes[0].plot(future_md, online_pf, color="#7c3aed", lw=0.9, label="PF online")
    axes[0].plot(future_md, paths[selected_pf], color="#f59e0b", lw=0.9, label="PF lineage score")
    axes[0].plot(future_md, paths[selected_shape], color="#dc2626", lw=1.1, label="canonical shape")
    axes[0].plot(future_md, paths[oracle], color="#16a34a", lw=0.8, label="lineage oracle")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(loc="best", ncol=3)
    axes[0].set_title("Complete PF terminal-lineage selection")
    axes[1].plot(future_md, reconstructed_smooth, color="#2563eb", lw=0.9, label="canonical readout")
    axes[1].plot(future_md, projected_smooth[selected_shape], color="#dc2626", lw=0.8, label="selected projection")
    axes[1].plot(future_md, projected_smooth[truth_index], color="black", lw=0.8, label="truth projection")
    axes[1].set_ylabel("normalized GR")
    axes[1].legend(loc="best")
    axes[2].scatter(tvt_error[:operational_count], shape_error[:operational_count], s=8, alpha=0.35)
    axes[2].scatter(tvt_error[truth_index], shape_error[truth_index], marker="*", s=150, color="red", label="truth injected")
    axes[2].set_xlabel("full-curve TVT RMSE (ft)")
    axes[2].set_ylabel("shape error")
    axes[2].legend(loc="best")
    figure.tight_layout()
    figure.savefig(args.out_dir / "diagnostic.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
