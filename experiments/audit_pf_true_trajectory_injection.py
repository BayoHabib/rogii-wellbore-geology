#!/usr/bin/env python3
"""Inject the true TVT segment into PF candidates and rank it with matchers."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_segment_typewell_particle_filter_real import (  # noqa: E402
    load_case,
    load_canonical_denoiser,
    reconstruct_denoiser_latent,
)
from models.neural_signal_comparator import NeuralSignalComparator, SignalComparatorConfig  # noqa: E402
from models.geological_pf_comparator import geological_pf_comparator_from_checkpoint  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    _combine_pf_score_with_bounded_neural_residual,
    _score_denoiser_latent_paths,
    _score_neural_comparator_segments,
    _score_projected_segments,
    _segment_end_indices,
    estimate_visible_structural_rate,
    interpolate_typewell_path,
)
from models.gr_typewell_particle_filter import resolve_pf_device, systematic_resample  # noqa: E402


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


def rank_of_last(scores: torch.Tensor) -> int:
    true_score = scores[-1]
    return int((scores > true_score).sum().item()) + 1


@torch.inference_mode()
def audit_case(
    case: dict[str, np.ndarray | str],
    cfg: SegmentParticleFilterConfig,
    device: torch.device,
    generator: torch.Generator,
    neural_comparator,
    denoiser_output=None,
) -> tuple[pd.DataFrame, np.ndarray]:
    md = torch.as_tensor(case["md"], device=device, dtype=torch.float32)
    z = torch.as_tensor(case["z"], device=device, dtype=torch.float32)
    h_gr = torch.as_tensor(case["gr"], device=device, dtype=torch.float32)
    true_tvt = torch.as_tensor(case["true_tvt"], device=device, dtype=torch.float32)
    tw_tvt = torch.as_tensor(case["typewell_tvt"], device=device, dtype=torch.float32)
    tw_gr = torch.as_tensor(case["typewell_gr"], device=device, dtype=torch.float32)
    visible = torch.as_tensor(case["input_tvt"], device=device, dtype=torch.float32)
    mask = torch.as_tensor(case["visible"], device=device, dtype=torch.bool)
    anchor_index = int(torch.nonzero(mask & torch.isfinite(visible), as_tuple=False)[-1].item())
    count = int(cfg.n_particles)
    anchor_u = visible[anchor_index] + z[anchor_index]
    initial_rate = estimate_visible_structural_rate(md, z, visible, mask)
    particle_u = anchor_u + float(cfg.initial_u_sigma_ft) * torch.randn(count, device=device, generator=generator)
    particle_rate = initial_rate + float(cfg.initial_rate_sigma) * torch.randn(count, device=device, generator=generator)
    particle_rate = particle_rate.clamp(-float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate))
    log_weights = torch.full((count,), -torch.log(torch.tensor(float(count), device=device)), device=device)
    cumulative_log_score = torch.zeros(count, device=device)
    cumulative_true_pf_score = torch.tensor(0.0, device=device)
    cumulative_neural_score = torch.zeros(count, device=device)
    cumulative_true_neural_score = torch.tensor(0.0, device=device)
    cumulative_denoiser_score = torch.zeros(count, device=device)
    cumulative_true_denoiser_score = torch.tensor(0.0, device=device)
    cumulative_combined_score = torch.zeros(count, device=device)
    cumulative_true_combined_score = torch.tensor(0.0, device=device)
    denoiser_log_probabilities = (
        denoiser_output["log_probabilities"] if denoiser_output is not None else None
    )
    denoiser_tvt_axis = denoiser_output["tvt_axis"] if denoiser_output is not None else None
    previous_projected, _ = interpolate_typewell_path(particle_u - z[anchor_index], tw_tvt, tw_gr)
    rows: list[dict[str, float | int | str]] = []
    stitched_true_screen = torch.full_like(true_tvt, torch.nan)
    stitched_true_screen[mask] = visible[mask]
    particle_tvt_history = torch.full((count, md.numel()), torch.nan, device=device)
    particle_tvt_history[:, mask] = visible[mask][None, :]
    best_pf_cumulative_path = torch.full_like(true_tvt, torch.nan)
    best_neural_cumulative_path = torch.full_like(true_tvt, torch.nan)
    best_pf_cumulative_path[mask] = visible[mask]
    best_neural_cumulative_path[mask] = visible[mask]

    for segment_number, (start, end) in enumerate(_segment_end_indices(md, anchor_index, cfg.segment_length_ft)):
        weights = torch.exp(log_weights)
        current_ess = 1.0 / weights.square().sum().clamp_min(1.0e-12)
        if segment_number > 0 and bool(current_ess < float(cfg.ess_threshold) * count):
            parent = systematic_resample(weights, generator=generator)
            particle_u = particle_u[parent]
            particle_rate = particle_rate[parent]
            previous_projected = previous_projected[parent]
            cumulative_log_score = cumulative_log_score[parent]
            cumulative_neural_score = cumulative_neural_score[parent]
            cumulative_denoiser_score = cumulative_denoiser_score[parent]
            cumulative_combined_score = cumulative_combined_score[parent]
            particle_tvt_history = particle_tvt_history[parent]
            particle_u = particle_u + float(cfg.roughening_u_ft) * torch.randn(count, device=device, generator=generator)
            particle_rate = particle_rate + float(cfg.roughening_rate) * torch.randn(count, device=device, generator=generator)
            log_weights.fill_(-torch.log(torch.tensor(float(count), device=device)))

        index = torch.arange(start + 1, end + 1, device=device)
        step = md[index] - md[index - 1]
        phase = torch.cumsum(step, dim=0) / step.sum().clamp_min(1.0e-6)
        target_rate = float(cfg.rate_persistence) * particle_rate + float(cfg.rate_noise) * torch.randn(
            count, device=device, generator=generator
        )
        if cfg.jump_probability > 0.0:
            jump = torch.rand(count, device=device, generator=generator) < float(cfg.jump_probability)
            target_rate = target_rate + jump * float(cfg.jump_rate_sigma) * torch.randn(
                count, device=device, generator=generator
            )
        curvature = float(cfg.curvature_noise) * torch.randn(count, device=device, generator=generator)
        rate_path = (
            particle_rate[:, None]
            + (target_rate - particle_rate)[:, None] * phase[None, :]
            + curvature[:, None] * torch.sin(torch.pi * phase)[None, :]
        ).clamp(-float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate))
        previous_rate = torch.cat([particle_rate[:, None], rate_path[:, :-1]], dim=1)
        u_path = particle_u[:, None] + torch.cumsum(
            0.5 * (previous_rate + rate_path) * step[None, :], dim=1
        )
        tvt_path = u_path - z[index][None, :]
        projected, valid = interpolate_typewell_path(tvt_path, tw_tvt, tw_gr)
        true_path = true_tvt[index][None, :]
        true_projected, true_valid = interpolate_typewell_path(true_path, tw_tvt, tw_gr)
        injected_projected = torch.cat([projected, true_projected], dim=0)
        injected_valid = torch.cat([valid, true_valid], dim=0)
        injected_previous = torch.cat(
            [
                previous_projected,
                interpolate_typewell_path(true_tvt[start : start + 1], tw_tvt, tw_gr)[0],
            ],
            dim=0,
        )
        base_scores = _score_projected_segments(
            h_gr[start],
            h_gr[index],
            injected_previous,
            injected_projected,
            injected_valid,
            float(torch.median(step).item()),
            cfg,
        )
        denoiser_scores = None
        combined_scores = base_scores
        generated_combined_scores = base_scores[:-1]
        if denoiser_log_probabilities is not None:
            injected_tvt = torch.cat([tvt_path, true_path], dim=0)
            denoiser_scores = _score_denoiser_latent_paths(
                injected_tvt,
                denoiser_log_probabilities[index],
                denoiser_tvt_axis,
            )
            if cfg.denoiser_latent_mode == "additive":
                combined_scores = base_scores + float(cfg.denoiser_latent_weight) * denoiser_scores
                generated_combined_scores = combined_scores[:-1]
            else:
                keep = max(1, min(int(cfg.denoiser_latent_topk), count + 1))
                candidate_index = torch.topk(base_scores, k=keep, largest=True, sorted=False).indices
                combined_scores = _combine_pf_score_with_bounded_neural_residual(
                    base_scores,
                    denoiser_scores[candidate_index],
                    candidate_index,
                    weight=float(cfg.denoiser_latent_weight),
                    base_margin=float(cfg.denoiser_latent_base_margin),
                    residual_clip=float(cfg.denoiser_latent_residual_clip),
                )
                generated_keep = max(1, min(int(cfg.denoiser_latent_topk), count))
                generated_index = torch.topk(
                    base_scores[:-1], k=generated_keep, largest=True, sorted=False
                ).indices
                generated_combined_scores = _combine_pf_score_with_bounded_neural_residual(
                    base_scores[:-1],
                    denoiser_scores[:-1][generated_index],
                    generated_index,
                    weight=float(cfg.denoiser_latent_weight),
                    base_margin=float(cfg.denoiser_latent_base_margin),
                    residual_clip=float(cfg.denoiser_latent_residual_clip),
                )
        neural_scores = None
        if neural_comparator is not None:
            neural_scores = _score_neural_comparator_segments(
                h_gr[index], injected_projected, injected_valid, neural_comparator, cfg
            )
        pf_rank = rank_of_last(base_scores)
        pf_best = int(torch.argmax(base_scores).item())
        particle_tvt_history[:, index] = tvt_path
        cumulative_true_pf_score = cumulative_true_pf_score + float(cfg.likelihood_scale) * base_scores[-1]
        candidate_cumulative_pf = cumulative_log_score + float(cfg.likelihood_scale) * base_scores[:-1]
        cumulative_pf_rank = rank_of_last(torch.cat([candidate_cumulative_pf, cumulative_true_pf_score[None]]))
        segment_path_rmse = torch.sqrt((tvt_path - true_path).square().mean(dim=-1))
        segment_path_max_error = (tvt_path - true_path).abs().amax(dim=-1)
        if denoiser_scores is not None:
            denoiser_rank = rank_of_last(denoiser_scores)
            combined_rank = rank_of_last(combined_scores)
            cumulative_true_denoiser_score += denoiser_scores[-1]
            cumulative_denoiser_score += denoiser_scores[:-1]
            cumulative_denoiser_rank = rank_of_last(
                torch.cat([cumulative_denoiser_score, cumulative_true_denoiser_score[None]])
            )
            cumulative_true_combined_score += float(cfg.likelihood_scale) * combined_scores[-1]
            cumulative_combined_score += float(cfg.likelihood_scale) * generated_combined_scores
            cumulative_combined_rank = rank_of_last(
                torch.cat([cumulative_combined_score, cumulative_true_combined_score[None]])
            )
        else:
            denoiser_rank = combined_rank = -1
            cumulative_denoiser_rank = cumulative_combined_rank = -1
        best_pf_cumulative_path = particle_tvt_history[int(torch.argmax(candidate_cumulative_pf).item())]
        if neural_scores is not None:
            neural_rank = rank_of_last(neural_scores)
            neural_best = int(torch.argmax(neural_scores).item())
            cumulative_true_neural_score = cumulative_true_neural_score + neural_scores[-1]
            cumulative_neural_score = cumulative_neural_score + neural_scores[:-1]
            cumulative_neural_rank = rank_of_last(torch.cat([cumulative_neural_score, cumulative_true_neural_score[None]]))
            best_neural_cumulative_path = particle_tvt_history[int(torch.argmax(cumulative_neural_score).item())]
            stitched_true_screen[index] = true_path[0] if neural_best == count else tvt_path[neural_best]
        else:
            neural_rank = -1
            neural_best = -1
            cumulative_neural_rank = -1
        rows.append(
            {
                "well_id": str(case["well_id"]),
                "segment": segment_number,
                "start_md": float(md[start].item()),
                "end_md": float(md[end].item()),
                "candidates": count + 1,
                "pf_true_rank": pf_rank,
                "pf_true_top1": int(pf_rank == 1),
                "pf_true_score": float(base_scores[-1].item()),
                "pf_best_score": float(base_scores[pf_best].item()),
                "pf_cumulative_true_rank": cumulative_pf_rank,
                "pf_cumulative_true_score": float(cumulative_true_pf_score.item()),
                "pf_cumulative_best_score": float((cumulative_log_score + float(cfg.likelihood_scale) * base_scores[:-1]).max().item()),
                "generated_min_segment_rmse_ft": float(segment_path_rmse.min().item()),
                "generated_min_segment_max_error_ft": float(segment_path_max_error.min().item()),
                "generated_within_2ft": int(bool((segment_path_rmse <= 2.0).any())),
                "generated_within_5ft": int(bool((segment_path_rmse <= 5.0).any())),
                "denoiser_true_rank": denoiser_rank,
                "denoiser_cumulative_true_rank": cumulative_denoiser_rank,
                "combined_true_rank": combined_rank,
                "combined_true_top1": int(combined_rank == 1),
                "combined_cumulative_true_rank": cumulative_combined_rank,
                "neural_true_rank": neural_rank,
                "neural_true_top1": int(neural_rank == 1),
                "neural_true_score": float(neural_scores[-1].item()) if neural_scores is not None else float("nan"),
                "neural_best_score": float(neural_scores[neural_best].item()) if neural_scores is not None else float("nan"),
                "neural_cumulative_true_rank": cumulative_neural_rank,
                "neural_cumulative_true_score": float(cumulative_true_neural_score.item()) if neural_scores is not None else float("nan"),
                "neural_cumulative_best_score": float(cumulative_neural_score.max().item()) if neural_scores is not None else float("nan"),
            }
        )
        score = generated_combined_scores
        log_weights = log_weights + float(cfg.likelihood_scale) * score
        log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
        cumulative_log_score = cumulative_log_score + float(cfg.likelihood_scale) * score
        particle_u = u_path[:, -1]
        particle_rate = rate_path[:, -1]
        previous_projected = projected[:, -1]
    paths = np.stack(
        [
            stitched_true_screen.detach().cpu().numpy(),
            best_pf_cumulative_path.detach().cpu().numpy(),
            best_neural_cumulative_path.detach().cpu().numpy(),
        ],
        axis=0,
    )
    return pd.DataFrame(rows), paths


def plot_audit(case: dict[str, np.ndarray | str], rows: pd.DataFrame, paths: np.ndarray, out_path: Path) -> None:
    md = np.asarray(case["md"])
    true_tvt = np.asarray(case["true_tvt"])
    visible = np.asarray(case["visible"], dtype=bool)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=False, constrained_layout=True)
    axes[0].plot(md, true_tvt, color="black", lw=1.2, label="TVT vrai")
    axes[0].plot(md, paths[0], color="#6a4c93", lw=0.8, alpha=0.45, label="top neural local")
    axes[0].plot(md, paths[1], color="#1f77b4", lw=1.0, label="top PF cumulatif")
    axes[0].plot(md, paths[2], color="#ff7f0e", lw=1.0, label="top neural cumulatif")
    axes[0].axvline(md[np.flatnonzero(visible)[-1]], color="black", ls="--", lw=0.8)
    axes[0].set_ylabel("TVT")
    axes[0].legend(fontsize=8)
    axes[0].set_title(str(case["well_id"]))
    axes[1].plot(rows["end_md"], rows["pf_true_rank"], marker="o", label="rang vrai score PF")
    if (rows["denoiser_true_rank"] >= 0).any():
        axes[1].plot(
            rows["end_md"], rows["denoiser_true_rank"], marker="o", label="rang vrai latent"
        )
        axes[1].plot(
            rows["end_md"], rows["combined_true_rank"], marker="o", label="rang vrai combine"
        )
    if (rows["neural_true_rank"] >= 0).any():
        axes[1].plot(rows["end_md"], rows["neural_true_rank"], marker="o", label="rang vrai matcher neural")
    axes[1].invert_yaxis()
    axes[1].set_ylabel("rang de la vraie trajectoire")
    axes[1].set_xlabel("MD fin segment")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--well-id", default="1b1eba53")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--denoiser-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--denoiser-latent-mode", choices=("additive", "pf_residual"), default="pf_residual"
    )
    parser.add_argument("--denoiser-latent-weight", type=float, default=1.0)
    parser.add_argument("--denoiser-latent-topk", type=int, default=256)
    parser.add_argument("--denoiser-latent-base-margin", type=float, default=0.05)
    parser.add_argument("--denoiser-latent-residual-clip", type=float, default=0.02)
    parser.add_argument("--denoiser-window-batch-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--particles", type=int, default=1024)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--neural-comparator-batch-size", type=int, default=512)
    parser.add_argument("--neural-comparator-resample-points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_pf_device(args.device)
    case = load_case(args.npz_root / f"{args.well_id}.npz")
    cfg = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        neural_comparator_batch_size=args.neural_comparator_batch_size,
        neural_comparator_resample_points=args.neural_comparator_resample_points,
        denoiser_latent_mode=args.denoiser_latent_mode,
        denoiser_latent_weight=args.denoiser_latent_weight,
        denoiser_latent_topk=args.denoiser_latent_topk,
        denoiser_latent_base_margin=args.denoiser_latent_base_margin,
        denoiser_latent_residual_clip=args.denoiser_latent_residual_clip,
    )
    neural = load_neural_comparator(args.checkpoint, device)
    denoiser, denoiser_checkpoint = load_canonical_denoiser(
        args.denoiser_checkpoint, device
    )
    denoiser_output = (
        reconstruct_denoiser_latent(
            case,
            denoiser,
            denoiser_checkpoint,
            device,
            args.denoiser_window_batch_size,
        )
        if denoiser is not None
        else None
    )
    generator = torch.Generator(device=device).manual_seed(int(args.seed))
    rows, paths = audit_case(case, cfg, device, generator, neural, denoiser_output)
    rows.to_csv(args.out_dir / f"{args.well_id}_true_injection_segments.csv", index=False)
    path_df = pd.DataFrame(
        {
            "md": np.asarray(case["md"], dtype=float),
            "true_tvt": np.asarray(case["true_tvt"], dtype=float),
            "local_neural_screen_tvt": paths[0],
            "cumulative_pf_tvt": paths[1],
            "cumulative_neural_tvt": paths[2],
        }
    )
    path_df.to_csv(args.out_dir / f"{args.well_id}_aggregated_paths.csv", index=False)
    plot_audit(case, rows, paths, args.out_dir / f"{args.well_id}_true_injection_audit.png")
    summary = {
        "well_id": args.well_id,
        "segments": int(len(rows)),
        "particles": int(args.particles),
        "pf_top1_rate": float(rows["pf_true_top1"].mean()),
        "pf_median_true_rank": float(rows["pf_true_rank"].median()),
        "neural_top1_rate": float(rows["neural_true_top1"].mean()) if args.checkpoint else None,
        "neural_median_true_rank": float(rows["neural_true_rank"].median()) if args.checkpoint else None,
        "generated_within_2ft_rate": float(rows["generated_within_2ft"].mean()),
        "generated_within_5ft_rate": float(rows["generated_within_5ft"].mean()),
        "generated_median_min_segment_rmse_ft": float(
            rows["generated_min_segment_rmse_ft"].median()
        ),
        "denoiser_top1_rate": (
            float((rows["denoiser_true_rank"] == 1).mean()) if args.denoiser_checkpoint else None
        ),
        "denoiser_median_true_rank": (
            float(rows["denoiser_true_rank"].median()) if args.denoiser_checkpoint else None
        ),
        "combined_top1_rate": (
            float(rows["combined_true_top1"].mean()) if args.denoiser_checkpoint else None
        ),
        "combined_median_true_rank": (
            float(rows["combined_true_rank"].median()) if args.denoiser_checkpoint else None
        ),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
