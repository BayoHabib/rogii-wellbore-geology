#!/usr/bin/env python3
"""Run the segment-wise Typewell particle filter on real ROGII wells."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    estimate_visible_structural_rate,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)
from models.neural_signal_comparator import NeuralSignalComparator, SignalComparatorConfig  # noqa: E402
from models.geological_pf_comparator import geological_pf_comparator_from_checkpoint  # noqa: E402
from models.masked_canonical_patch_data import build_physical_anchor  # noqa: E402
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalTypewellDenoiser,
    physical_overlapping_canonical_reconstruction,
)
from experiments.run_anisotropic_unet_alignment import robust_z  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/segment_typewell_pf_real_v1"))
    parser.add_argument("--well-ids", nargs="*", default=())
    parser.add_argument("--max-wells", type=int, default=6)
    parser.add_argument(
        "--selection",
        choices=("quantiles", "easiest", "hardest"),
        default="quantiles",
        help="Automatic well selection when --well-ids is not provided.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--segment-overlap-ft", type=float, default=0.0)
    parser.add_argument(
        "--adaptive-segment-ft",
        type=float,
        nargs="*",
        default=(),
        help="Optional local window curriculum, e.g. 16 32 64 ft.",
    )
    parser.add_argument("--adaptive-information-threshold", type=float, default=0.20)
    parser.add_argument(
        "--include-anchor-candidate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the constant-anchor path as a persistent PF candidate.",
    )
    parser.add_argument("--likelihood-scale", type=float, default=8.0)
    parser.add_argument("--local-matching-weight", type=float, default=1.0)
    parser.add_argument("--global-ncc-weight", type=float, default=0.0)
    parser.add_argument("--global-context-before-anchor-ft", type=float, default=128.0)
    parser.add_argument("--global-anchor-mass", type=float, default=0.30)
    parser.add_argument("--global-minimum-valid-fraction", type=float, default=0.90)
    parser.add_argument("--standardized-rmse-weight", type=float, default=0.0)
    parser.add_argument("--raw-gr-rmse-weight", type=float, default=0.0)
    parser.add_argument("--self-correlation-weight", type=float, default=0.0)
    parser.add_argument("--self-correlation-autocorrelation-weight", type=float, default=0.0)
    parser.add_argument("--anchor-autocorrelation-prior-weight", type=float, default=0.0)
    parser.add_argument("--anchor-autocorrelation-threshold", type=float, default=0.70)
    parser.add_argument("--anchor-autocorrelation-full", type=float, default=0.90)
    parser.add_argument("--anchor-autocorrelation-memory-segments", type=float, default=0.0)
    parser.add_argument("--anchor-deviation-scale-ft", type=float, default=5.0)
    parser.add_argument("--anchor-matching-floor", type=float, default=0.25)
    parser.add_argument("--neural-comparator-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--neural-comparator-mode",
        choices=("none", "additive", "screen", "pf_residual"),
        default="none",
    )
    parser.add_argument("--neural-comparator-weight", type=float, default=0.0)
    parser.add_argument("--neural-comparator-topk", type=int, default=256)
    parser.add_argument("--neural-comparator-batch-size", type=int, default=1024)
    parser.add_argument("--neural-comparator-resample-points", type=int, default=256)
    parser.add_argument("--neural-comparator-base-margin", type=float, default=0.05)
    parser.add_argument("--neural-comparator-residual-clip", type=float, default=0.05)
    parser.add_argument("--denoiser-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--denoiser-latent-mode",
        choices=("additive", "pf_residual"),
        default="additive",
    )
    parser.add_argument("--denoiser-latent-weight", type=float, default=0.0)
    parser.add_argument("--denoiser-latent-topk", type=int, default=256)
    parser.add_argument("--denoiser-latent-base-margin", type=float, default=0.05)
    parser.add_argument("--denoiser-latent-residual-clip", type=float, default=0.05)
    parser.add_argument("--denoiser-window-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def finite_unique(values: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    valid = np.isfinite(values)
    for array in arrays:
        valid &= np.isfinite(array)
    order = np.argsort(values[valid], kind="stable")
    x = values[valid][order]
    kept = np.r_[True, np.diff(x) > 0.0]
    result = [x[kept]]
    result.extend(array[valid][order][kept] for array in arrays)
    return tuple(result)


def load_case(path: Path) -> dict[str, np.ndarray | str]:
    with np.load(path, allow_pickle=False) as archive:
        md = np.asarray(archive["h_MD"], dtype=np.float64)
        z = np.asarray(archive["h_Z"], dtype=np.float64)
        gr = np.asarray(archive["h_GR"], dtype=np.float64)
        true_tvt = np.asarray(archive["h_TVT"], dtype=np.float64)
        input_tvt = np.asarray(archive["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(archive["h_visible_mask"], dtype=bool) & np.isfinite(input_tvt)
        tw_tvt = np.asarray(archive["t_TVT"], dtype=np.float64)
        tw_gr = np.asarray(archive["t_GR"], dtype=np.float64)
        well_id = str(archive["well_id"].item())
    finite_h = np.isfinite(md) & np.isfinite(z) & np.isfinite(gr) & np.isfinite(true_tvt)
    order = np.argsort(md[finite_h], kind="stable")
    original = np.flatnonzero(finite_h)[order]
    kept = np.r_[True, np.diff(md[original]) > 0.0]
    original = original[kept]
    md, z, gr, true_tvt = md[original], z[original], gr[original], true_tvt[original]
    input_tvt, visible = input_tvt[original], visible[original]
    tw_tvt, tw_gr = finite_unique(tw_tvt, tw_gr)
    return {
        "well_id": well_id,
        "md": md.astype(np.float32),
        "z": z.astype(np.float32),
        "gr": gr.astype(np.float32),
        "true_tvt": true_tvt.astype(np.float32),
        "input_tvt": input_tvt.astype(np.float32),
        "visible": visible,
        "typewell_tvt": tw_tvt.astype(np.float32),
        "typewell_gr": tw_gr.astype(np.float32),
    }


def rmse(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(prediction) & np.isfinite(target)
    return float(np.sqrt(np.mean(np.square(prediction[valid] - target[valid])))) if valid.any() else float("nan")


def mae(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(prediction) & np.isfinite(target)
    return float(np.mean(np.abs(prediction[valid] - target[valid]))) if valid.any() else float("nan")


def case_difficulty(path: Path) -> tuple[str, float]:
    case = load_case(path)
    visible = np.asarray(case["visible"], dtype=bool)
    future = ~visible
    if not visible.any() or not future.any():
        return str(case["well_id"]), float("nan")
    true = np.asarray(case["true_tvt"])
    anchor = float(np.asarray(case["input_tvt"])[np.flatnonzero(visible)[-1]])
    return str(case["well_id"]), rmse(np.full_like(true, anchor), true, future)


def select_paths(
    paths: list[Path],
    well_ids: tuple[str, ...],
    max_wells: int,
    selection: str = "quantiles",
) -> list[Path]:
    lookup = {path.stem: path for path in paths}
    if well_ids:
        missing = [well for well in well_ids if well not in lookup]
        if missing:
            raise FileNotFoundError(f"unknown well ids: {missing}")
        return [lookup[well] for well in well_ids]
    scored = [(path, case_difficulty(path)[1]) for path in paths]
    scored = [(path, score) for path, score in scored if np.isfinite(score)]
    scored.sort(key=lambda item: item[1])
    count = min(max(1, int(max_wells)), len(scored))
    if selection == "easiest":
        return [path for path, _ in scored[:count]]
    if selection == "hardest":
        return [path for path, _ in scored[-count:]]
    positions = np.unique(np.linspace(0, len(scored) - 1, count).round().astype(int))
    return [scored[int(position)][0] for position in positions]


def structural_baseline(case: dict[str, np.ndarray | str]) -> np.ndarray:
    md = torch.as_tensor(case["md"], dtype=torch.float32)
    z = torch.as_tensor(case["z"], dtype=torch.float32)
    visible_tvt = torch.as_tensor(case["input_tvt"], dtype=torch.float32)
    visible_mask = torch.as_tensor(case["visible"], dtype=torch.bool)
    anchor_index = int(torch.nonzero(visible_mask, as_tuple=False)[-1].item())
    rate = float(estimate_visible_structural_rate(md, z, visible_tvt, visible_mask))
    anchor_u = float(visible_tvt[anchor_index] + z[anchor_index])
    u = anchor_u + rate * (md - md[anchor_index])
    prediction = (u - z).numpy()
    prediction[visible_mask.numpy()] = visible_tvt[visible_mask].numpy()
    return prediction


def project_for_plot(case: dict[str, np.ndarray | str], tvt: np.ndarray) -> np.ndarray:
    projected, _ = interpolate_typewell_path(
        torch.as_tensor(tvt),
        torch.as_tensor(case["typewell_tvt"]),
        torch.as_tensor(case["typewell_gr"]),
    )
    return projected.numpy()


def load_neural_comparator(path: Path | None, device: torch.device):
    if path is None:
        return None
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "encoder" in payload and "encoder_config" in payload:
        model = geological_pf_comparator_from_checkpoint(payload)
    else:
        model = NeuralSignalComparator(SignalComparatorConfig())
        model.load_state_dict(payload["model"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_canonical_denoiser(path: Path | None, device: torch.device):
    if path is None:
        return None, None
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = MaskedCanonicalTypewellDenoiser(
        MaskedCanonicalDenoiserConfig(**checkpoint["model_config"])
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


@torch.inference_mode()
def reconstruct_denoiser_latent(case, model, checkpoint, device, window_batch_size):
    """Build inference-only P(TVT|MD) from raw GR and the visible anchor."""
    training_args = checkpoint["training_args"]
    md_np = np.asarray(case["md"], dtype=np.float32)
    observed_np = robust_z(np.asarray(case["gr"], dtype=np.float32))
    native_tvt = np.asarray(case["typewell_tvt"], dtype=np.float32)
    native_gr = np.asarray(case["typewell_gr"], dtype=np.float32)
    tvt_axis_np = np.linspace(
        float(native_tvt[0]),
        float(native_tvt[-1]),
        int(training_args["n_tvt"]),
        dtype=np.float32,
    )
    typewell_np = robust_z(np.interp(tvt_axis_np, native_tvt, native_gr))
    visible_np = np.asarray(case["visible"], dtype=bool)
    visible_tvt_np = np.asarray(case["input_tvt"], dtype=np.float32)
    known_np = np.zeros_like(observed_np)
    known_np[visible_np] = np.interp(
        visible_tvt_np[visible_np], tvt_axis_np, typewell_np
    ).astype(np.float32)

    observed = torch.from_numpy(observed_np)
    known = torch.from_numpy(known_np)
    visible = torch.from_numpy(visible_np.astype(np.float32))
    anchor = build_physical_anchor(
        observed,
        known,
        visible,
        md_np,
        int(training_args["anchor_samples"]),
        float(training_args["anchor_width_ft"]),
    )
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with amp:
        output = physical_overlapping_canonical_reconstruction(
            model,
            torch.from_numpy(md_np).to(device)[None],
            observed.to(device)[None],
            torch.from_numpy(typewell_np).to(device)[None],
            known.to(device)[None],
            visible.to(device)[None],
            anchor[0].to(device)[None],
            anchor[1].to(device)[None],
            anchor[2].to(device)[None],
            patch_width_ft=float(training_args["patch_width_ft"]),
            core_width_ft=float(training_args["core_width_ft"]),
            stride_ft=float(training_args["inference_stride_ft"]),
            patch_samples=int(training_args["patch_samples"]),
            window_batch_size=int(window_batch_size),
            return_probabilities=True,
        )
    probabilities = output["probabilities"][0].float().clamp_min(1.0e-8)
    entropy = output["entropy"][0].float()
    confidence = 1.0 - entropy / np.log(float(probabilities.shape[-1]))
    return {
        "log_probabilities": probabilities.log(),
        "tvt_axis": torch.from_numpy(tvt_axis_np).to(device),
        "confidence": confidence.clamp(0.0, 1.0),
        "predicted_gr": output["predicted_gr"][0].float().cpu().numpy(),
        "observed_gr": observed_np,
    }


def save_diagnostic(
    out_dir: Path,
    case: dict[str, np.ndarray | str],
    result,
    anchor_prediction: np.ndarray,
    structural_prediction: np.ndarray,
    denoiser_output: dict[str, object] | None = None,
) -> None:
    well_id = str(case["well_id"])
    md = np.asarray(case["md"])
    z = np.asarray(case["z"])
    gr = np.asarray(case["gr"])
    true = np.asarray(case["true_tvt"])
    visible = np.asarray(case["visible"], dtype=bool)
    map_prediction = result.tvt_map.numpy()
    mean_prediction = result.tvt_mean.numpy()
    neural_screen_prediction = (
        result.tvt_neural_screen.numpy() if result.tvt_neural_screen is not None else None
    )
    std = result.tvt_std.numpy()
    projected_map = project_for_plot(case, map_prediction)
    projected_true = project_for_plot(case, true)
    table = pd.DataFrame(
        {
            "well_id": well_id,
            "MD": md,
            "Z": z,
            "GR_h": gr,
            "TVT_true": true,
            "visible": visible,
            "anchor_hold": anchor_prediction,
            "structural_visible": structural_prediction,
            "PF_map": map_prediction,
            "PF_mean": mean_prediction,
            "PF_neural_screen": neural_screen_prediction if neural_screen_prediction is not None else np.nan,
            "PF_std": std,
            "GR_typewell_at_true": projected_true,
            "GR_typewell_at_map": projected_map,
            "GR_h_normalized": (
                denoiser_output["observed_gr"] if denoiser_output is not None else np.nan
            ),
            "GR_recon": (
                denoiser_output["predicted_gr"] if denoiser_output is not None else np.nan
            ),
        }
    )
    table.to_csv(out_dir / f"{well_id}_path.csv", index=False)
    reference_start = result.segment_self_reference_start_index.numpy()
    reference_md = np.full(len(reference_start), np.nan, dtype=float)
    has_reference = reference_start >= 0
    reference_md[has_reference] = md[reference_start[has_reference]]
    segment_table = pd.DataFrame(
        {
            "well_id": well_id,
            "segment_start_MD": md[result.segment_start_index.numpy()],
            "segment_end_MD": md[result.segment_end_index.numpy()],
            "ESS": result.segment_ess.numpy(),
            "best_score": result.segment_best_score.numpy(),
            "local_best_score": result.segment_local_best_score.numpy(),
            "local_mean_score": result.segment_local_mean_score.numpy(),
            "global_best_NCC": result.segment_global_best_ncc.numpy(),
            "global_mean_NCC": result.segment_global_mean_ncc.numpy(),
            "denoiser_best_score": result.segment_denoiser_best_score.numpy(),
            "denoiser_mean_score": result.segment_denoiser_mean_score.numpy(),
            "self_reverse_correlation": result.segment_self_correlation.numpy(),
            "self_forward_correlation": result.segment_self_forward_correlation.numpy(),
            "self_confidence": result.segment_self_confidence.numpy(),
            "self_reference_start_MD": reference_md,
            "self_direction": result.segment_self_direction.numpy(),
            "self_orientation": result.segment_self_orientation.numpy(),
            "GR_h_autocorrelation": result.segment_gr_autocorrelation.numpy(),
        }
    )
    segment_table.to_csv(out_dir / f"{well_id}_segments.csv", index=False)

    figure, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True, constrained_layout=True)
    axes[0].plot(md, z, color="black", lw=1.0)
    axes[0].set_ylabel("Z")
    axes[0].set_title(f"{well_id}: trajectoire et inversion segmentaire")
    axes[1].plot(md, true, color="black", lw=1.4, label="TVT vrai (audit)")
    axes[1].plot(md, anchor_prediction, color="0.55", lw=0.9, label="ancre constante")
    axes[1].plot(md, structural_prediction, color="#00798c", lw=1.0, label="extrapolation U visible")
    axes[1].plot(md, map_prediction, color="#d1495b", lw=1.1, label="PF MAP")
    axes[1].plot(md, mean_prediction, color="#f4a261", lw=0.8, alpha=0.85, label="PF moyenne")
    if neural_screen_prediction is not None:
        axes[1].plot(
            md, neural_screen_prediction, color="#6a4c93", lw=0.9,
            label="PF neural screen"
        )
    finite = np.isfinite(mean_prediction) & np.isfinite(std)
    axes[1].fill_between(
        md[finite], mean_prediction[finite] - 2.0 * std[finite], mean_prediction[finite] + 2.0 * std[finite],
        color="#f4a261", alpha=0.16, linewidth=0,
    )
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best", ncol=3, fontsize=8)
    axes[2].plot(md, gr, color="#2a9d8f", lw=0.8, label="GR_h")
    axes[2].plot(md, projected_map, color="#d1495b", lw=0.8, alpha=0.9, label="Typewell(TVT PF)")
    axes[2].plot(md, projected_true, color="black", lw=0.7, alpha=0.65, label="Typewell(TVT vrai)")
    axes[2].set_ylabel("GR")
    axes[2].legend(loc="best", ncol=3, fontsize=8)
    segment_md = md[result.segment_end_index.numpy()]
    axes[3].plot(segment_md, result.segment_ess.numpy(), marker="o", ms=3, label="ESS")
    score_axis = axes[3].twinx()
    score_axis.plot(segment_md, result.segment_best_score.numpy(), color="#6a4c93", marker=".", label="score MAP")
    score_axis.plot(
        segment_md,
        result.segment_global_best_ncc.numpy(),
        color="#e76f51",
        marker=".",
        alpha=0.85,
        label="NCC globale MAP",
    )
    self_correlation = result.segment_self_correlation.numpy()
    self_forward = result.segment_self_forward_correlation.numpy()
    gr_autocorrelation = result.segment_gr_autocorrelation.numpy()
    has_self = np.isfinite(self_correlation)
    if has_self.any():
        score_axis.scatter(
            segment_md[has_self], self_correlation[has_self], marker="v", s=32,
            color="#2a9d8f", label="GR_h inverse",
        )
        score_axis.scatter(
            segment_md[has_self], self_forward[has_self], marker="x", s=28,
            color="0.35", label="GR_h direct",
        )
    has_autocorrelation = np.isfinite(gr_autocorrelation)
    if has_autocorrelation.any():
        score_axis.scatter(
            segment_md[has_autocorrelation], gr_autocorrelation[has_autocorrelation],
            marker="+", s=34, color="#e76f51", label="GR_h signed autocorr",
        )
    axes[3].set_ylabel("ESS")
    score_axis.set_ylabel("score")
    axes[3].set_xlabel("MD")
    axes[3].axvline(md[np.flatnonzero(visible)[-1]], color="black", ls="--", lw=0.8)
    score_axis.legend(loc="best", fontsize=7)
    figure.savefig(out_dir / f"{well_id}_diagnostic.png", dpi=160)
    plt.close(figure)


def recover_existing_metrics(out_dir: Path, selected: list[Path]) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for path in selected:
        table_path = out_dir / f"{path.stem}_path.csv"
        if not table_path.exists():
            continue
        table = pd.read_csv(table_path)
        future = ~table["visible"].astype(bool).to_numpy()
        target = table["TVT_true"].to_numpy(float)
        for method, column in {
            "anchor_hold": "anchor_hold",
            "structural_visible": "structural_visible",
            "pf_map": "PF_map",
            "pf_mean": "PF_mean",
        }.items():
            prediction = table[column].to_numpy(float)
            rows.append(
                {
                    "well_id": path.stem,
                    "method": method,
                    "n_eval": int(future.sum()),
                    "rmse": rmse(prediction, target, future),
                    "mae": mae(prediction, target, future),
                    "elapsed_sec": 0.0,
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    selected = select_paths(paths, tuple(args.well_ids), args.max_wells, args.selection)
    cfg = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        segment_overlap_ft=args.segment_overlap_ft,
        adaptive_segment_lengths_ft=tuple(args.adaptive_segment_ft),
        adaptive_information_threshold=args.adaptive_information_threshold,
        include_anchor_candidate=args.include_anchor_candidate,
        likelihood_scale=args.likelihood_scale,
        local_matching_weight=args.local_matching_weight,
        global_ncc_weight=args.global_ncc_weight,
        global_context_before_anchor_ft=args.global_context_before_anchor_ft,
        global_anchor_mass=args.global_anchor_mass,
        global_minimum_valid_fraction=args.global_minimum_valid_fraction,
        standardized_rmse_weight=args.standardized_rmse_weight,
        raw_gr_rmse_weight=args.raw_gr_rmse_weight,
        self_correlation_weight=args.self_correlation_weight,
        self_correlation_autocorrelation_weight=args.self_correlation_autocorrelation_weight,
        anchor_autocorrelation_prior_weight=args.anchor_autocorrelation_prior_weight,
        anchor_autocorrelation_threshold=args.anchor_autocorrelation_threshold,
        anchor_autocorrelation_full=args.anchor_autocorrelation_full,
        anchor_autocorrelation_memory_segments=args.anchor_autocorrelation_memory_segments,
        anchor_deviation_scale_ft=args.anchor_deviation_scale_ft,
        anchor_matching_floor=args.anchor_matching_floor,
        neural_comparator_mode=args.neural_comparator_mode,
        neural_comparator_weight=args.neural_comparator_weight,
        neural_comparator_topk=args.neural_comparator_topk,
        neural_comparator_batch_size=args.neural_comparator_batch_size,
        neural_comparator_resample_points=args.neural_comparator_resample_points,
        neural_comparator_base_margin=args.neural_comparator_base_margin,
        neural_comparator_residual_clip=args.neural_comparator_residual_clip,
        denoiser_latent_mode=args.denoiser_latent_mode,
        denoiser_latent_weight=args.denoiser_latent_weight,
        denoiser_latent_topk=args.denoiser_latent_topk,
        denoiser_latent_base_margin=args.denoiser_latent_base_margin,
        denoiser_latent_residual_clip=args.denoiser_latent_residual_clip,
    )
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    neural_comparator = load_neural_comparator(args.neural_comparator_checkpoint, device)
    if args.denoiser_latent_weight != 0.0 and args.denoiser_checkpoint is None:
        raise ValueError("--denoiser-checkpoint is required when latent weight is non-zero")
    denoiser, denoiser_checkpoint = load_canonical_denoiser(
        args.denoiser_checkpoint, device
    )
    metric_rows: list[dict[str, float | int | str]] = []
    partial_path = args.out_dir / "metrics_partial.csv"
    if args.resume and partial_path.exists():
        metric_rows = pd.read_csv(partial_path).to_dict("records")
    elif args.resume:
        metric_rows = recover_existing_metrics(args.out_dir, selected)
    completed = {str(row["well_id"]) for row in metric_rows}
    started = time.perf_counter()
    print(f"device={device} particles={args.particles} wells={len(selected)}", flush=True)
    for path in selected:
        case = load_case(path)
        if str(case["well_id"]) in completed:
            print(f"{case['well_id']}: already completed", flush=True)
            continue
        visible = np.asarray(case["visible"], dtype=bool)
        future = ~visible
        anchor_index = int(np.flatnonzero(visible)[-1])
        anchor_value = float(np.asarray(case["input_tvt"])[anchor_index])
        anchor_prediction = np.full_like(np.asarray(case["true_tvt"]), anchor_value)
        anchor_prediction[visible] = np.asarray(case["input_tvt"])[visible]
        structural_prediction = structural_baseline(case)
        well_seed = (
            int(args.seed)
            + int.from_bytes(
                hashlib.blake2b(str(case["well_id"]).encode("ascii"), digest_size=8).digest(),
                byteorder="little",
            )
        ) % (2**63 - 1)
        generator = torch.Generator(device=device).manual_seed(well_seed)
        well_start = time.perf_counter()
        denoiser_output = None
        if denoiser is not None and args.denoiser_latent_weight != 0.0:
            denoiser_output = reconstruct_denoiser_latent(
                case,
                denoiser,
                denoiser_checkpoint,
                device,
                args.denoiser_window_batch_size,
            )
        result = run_segment_typewell_particle_filter(
            case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
            case["input_tvt"], visible, cfg=cfg, device=device, generator=generator,
            neural_comparator=neural_comparator,
            denoiser_log_probabilities=(
                denoiser_output["log_probabilities"] if denoiser_output is not None else None
            ),
            denoiser_tvt_axis=(
                denoiser_output["tvt_axis"] if denoiser_output is not None else None
            ),
        )
        elapsed = time.perf_counter() - well_start
        predictions = {
            "anchor_hold": anchor_prediction,
            "structural_visible": structural_prediction,
            "pf_map": result.tvt_map.numpy(),
            "pf_mean": result.tvt_mean.numpy(),
        }
        if result.tvt_neural_screen is not None:
            predictions["pf_neural_screen"] = result.tvt_neural_screen.numpy()
        for method, prediction in predictions.items():
            metric_rows.append(
                {
                    "well_id": str(case["well_id"]),
                    "method": method,
                    "n_eval": int(future.sum()),
                    "rmse": rmse(prediction, np.asarray(case["true_tvt"]), future),
                    "mae": mae(prediction, np.asarray(case["true_tvt"]), future),
                    "elapsed_sec": elapsed if method.startswith("pf_") else 0.0,
                }
            )
        save_diagnostic(
            args.out_dir,
            case,
            result,
            anchor_prediction,
            structural_prediction,
            denoiser_output,
        )
        pd.DataFrame(metric_rows).to_csv(partial_path, index=False)
        current = [row for row in metric_rows if row["well_id"] == str(case["well_id"])]
        print(
            f"{case['well_id']}: " + " ".join(f"{row['method']}={row['rmse']:.2f}" for row in current)
            + f" time={elapsed:.2f}s",
            flush=True,
        )
        del result
        if device.type == "cuda":
            torch.cuda.empty_cache()
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    aggregate = []
    for method, group in metrics.groupby("method", sort=False):
        count = group["n_eval"].to_numpy(float)
        error = group["rmse"].to_numpy(float)
        aggregate.append(
            {
                "method": method,
                "wells": int(len(group)),
                "samples": int(count.sum()),
                "pooled_rmse": float(np.sqrt(np.sum(count * error**2) / np.sum(count))),
                "mean_well_rmse": float(error.mean()),
            }
        )
    summary = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "elapsed_sec": time.perf_counter() - started,
        "mean_pf_elapsed_sec": float(
            metrics.loc[metrics["method"] == "pf_map", "elapsed_sec"].mean()
        ),
        "peak_cuda_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            if device.type == "cuda" else None
        ),
        "configuration": vars(args),
        "aggregate": aggregate,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
