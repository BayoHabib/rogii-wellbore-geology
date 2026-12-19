#!/usr/bin/env python3
"""Evaluate neural aggregation of PF trajectory candidates on one real well."""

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
    rmse,
    structural_baseline,
)
from models.gr_typewell_particle_filter import resolve_pf_device, systematic_resample  # noqa: E402
from models.neural_signal_comparator import NeuralSignalComparator, SignalComparatorConfig  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    _score_neural_comparator_segments,
    _score_projected_segments,
    _segment_end_indices,
    estimate_visible_structural_rate,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--well-id", default="1b1eba53")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--segment-ft", type=float, default=100.0)
    parser.add_argument("--neural-comparator-batch-size", type=int, default=512)
    parser.add_argument("--temperatures", nargs="*", type=float, default=(1.0, 2.0, 5.0, 10.0))
    parser.add_argument("--topk", nargs="*", type=int, default=(16, 32, 64, 128, 256))
    parser.add_argument("--inject-anchor-candidate", action="store_true")
    parser.add_argument("--inject-reference-candidates", action="store_true")
    parser.add_argument("--seed", type=int, default=20260721)
    return parser.parse_args()


def load_neural_comparator(path: Path, device: torch.device) -> NeuralSignalComparator:
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = NeuralSignalComparator(SignalComparatorConfig())
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def weighted_path(paths: torch.Tensor, scores: torch.Tensor, temperature: float, topk: int | None) -> torch.Tensor:
    finite = torch.isfinite(paths).all(dim=1) & torch.isfinite(scores)
    if not bool(finite.any()):
        return torch.full((paths.shape[1],), torch.nan, device=paths.device, dtype=paths.dtype)
    candidate_paths = paths[finite]
    candidate_scores = scores[finite]
    if topk is not None:
        keep = min(int(topk), candidate_scores.numel())
        _, idx = torch.topk(candidate_scores, k=keep, largest=True, sorted=False)
        candidate_paths = candidate_paths[idx]
        candidate_scores = candidate_scores[idx]
    alpha = torch.softmax(candidate_scores / max(float(temperature), 1.0e-6), dim=0)
    return (alpha[:, None] * candidate_paths).sum(dim=0)


def build_reference_candidate_paths(
    md: torch.Tensor,
    z: torch.Tensor,
    visible: torch.Tensor,
    mask: torch.Tensor,
    anchor_index: int,
    rates: tuple[float, ...] = (-0.03, -0.015, 0.0, 0.015, 0.03),
) -> tuple[torch.Tensor, list[str]]:
    anchor_tvt = visible[anchor_index]
    anchor_u = anchor_tvt + z[anchor_index]
    names: list[str] = []
    paths: list[torch.Tensor] = []
    anchor = torch.full_like(md, anchor_tvt)
    anchor[mask] = visible[mask]
    paths.append(anchor)
    names.append("ref_anchor")
    structural_rate = estimate_visible_structural_rate(md, z, visible, mask)
    structural = anchor_u + structural_rate * (md - md[anchor_index]) - z
    structural[mask] = visible[mask]
    paths.append(structural)
    names.append("ref_structural")
    for rate in rates:
        path = anchor_u + float(rate) * (md - md[anchor_index]) - z
        path[mask] = visible[mask]
        paths.append(path)
        names.append(f"ref_u_rate_{rate:+.3f}")
    return torch.stack(paths, dim=0), names


@torch.inference_mode()
def evaluate_aggregation(
    case: dict[str, np.ndarray | str],
    cfg: SegmentParticleFilterConfig,
    device: torch.device,
    generator: torch.Generator,
    neural_comparator: NeuralSignalComparator,
    temperatures: list[float],
    topks: list[int],
    inject_anchor_candidate: bool,
    inject_reference_candidates: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    reference_paths, reference_names = build_reference_candidate_paths(
        md, z, visible, mask, anchor_index
    )
    if inject_anchor_candidate and not inject_reference_candidates:
        reference_paths = reference_paths[:1]
        reference_names = reference_names[:1]
    if not inject_anchor_candidate and not inject_reference_candidates:
        reference_paths = reference_paths[:0]
        reference_names = []
    reference_count = int(reference_paths.shape[0])

    anchor_u = visible[anchor_index] + z[anchor_index]
    initial_rate = estimate_visible_structural_rate(md, z, visible, mask)
    particle_u = anchor_u + float(cfg.initial_u_sigma_ft) * torch.randn(count, device=device, generator=generator)
    particle_rate = initial_rate + float(cfg.initial_rate_sigma) * torch.randn(count, device=device, generator=generator)
    particle_rate = particle_rate.clamp(-float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate))
    log_weights = torch.full((count,), -torch.log(torch.tensor(float(count), device=device)), device=device)
    cumulative_pf = torch.zeros(count, device=device)
    cumulative_neural = torch.zeros(count, device=device)
    cumulative_reference_pf = torch.zeros(reference_count, device=device)
    cumulative_reference_neural = torch.zeros(reference_count, device=device)
    particle_tvt_history = torch.full((count, md.numel()), torch.nan, device=device)
    particle_tvt_history[:, mask] = visible[mask][None, :]
    previous_projected, _ = interpolate_typewell_path(particle_u - z[anchor_index], tw_tvt, tw_gr)

    rows: list[dict[str, float | int]] = []
    for segment_number, (start, end) in enumerate(_segment_end_indices(md, anchor_index, cfg.segment_length_ft)):
        weights = torch.exp(log_weights)
        current_ess = 1.0 / weights.square().sum().clamp_min(1.0e-12)
        if segment_number > 0 and bool(current_ess < float(cfg.ess_threshold) * count):
            parent = systematic_resample(weights, generator=generator)
            particle_u = particle_u[parent]
            particle_rate = particle_rate[parent]
            previous_projected = previous_projected[parent]
            cumulative_pf = cumulative_pf[parent]
            cumulative_neural = cumulative_neural[parent]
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
        has_reference = reference_count > 0
        if has_reference:
            reference_segment_tvt = reference_paths[:, index]
            reference_projected, reference_valid = interpolate_typewell_path(reference_segment_tvt, tw_tvt, tw_gr)
            reference_previous, _ = interpolate_typewell_path(reference_paths[:, start], tw_tvt, tw_gr)
            tvt_path_scored = torch.cat([tvt_path, reference_segment_tvt], dim=0)
            projected_scored = torch.cat([projected, reference_projected], dim=0)
            valid_scored = torch.cat([valid, reference_valid], dim=0)
            previous_projected_scored = torch.cat(
                [previous_projected, reference_previous], dim=0
            )
        else:
            tvt_path_scored = tvt_path
            projected_scored = projected
            valid_scored = valid
            previous_projected_scored = previous_projected
        base_scores = _score_projected_segments(
            h_gr[start],
            h_gr[index],
            previous_projected_scored,
            projected_scored,
            valid_scored,
            float(torch.median(step).item()),
            cfg,
        )
        neural_scores = _score_neural_comparator_segments(
            h_gr[index], projected_scored, valid_scored, neural_comparator, cfg
        )
        particle_tvt_history[:, index] = tvt_path
        if has_reference:
            cumulative_reference_pf = cumulative_reference_pf + float(cfg.likelihood_scale) * base_scores[count:]
            cumulative_reference_neural = cumulative_reference_neural + neural_scores[count:]
            history_scored = torch.cat([particle_tvt_history, reference_paths], dim=0)
            cumulative_pf_scored = torch.cat(
                [cumulative_pf + float(cfg.likelihood_scale) * base_scores[:count], cumulative_reference_pf]
            )
            cumulative_neural_scored = torch.cat(
                [cumulative_neural + neural_scores[:count], cumulative_reference_neural]
            )
        else:
            history_scored = particle_tvt_history
            cumulative_pf_scored = cumulative_pf + float(cfg.likelihood_scale) * base_scores
            cumulative_neural_scored = cumulative_neural + neural_scores
        cumulative_pf = cumulative_pf_scored[:count]
        cumulative_neural = cumulative_neural_scored[:count]
        log_weights = log_weights + float(cfg.likelihood_scale) * base_scores[:count]
        log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
        particle_u = u_path[:, -1]
        particle_rate = rate_path[:, -1]
        previous_projected = projected[:, -1]
        true_segment = true_tvt[index]
        rows.append(
            {
                "segment": segment_number,
                "start_md": float(md[start].item()),
                "end_md": float(md[end].item()),
                "pf_best_score": float(base_scores.max().item()),
                "neural_best_score": float(neural_scores.max().item()),
                "pf_entropy": float(-(torch.softmax(base_scores, dim=0) * torch.log_softmax(base_scores, dim=0)).sum().item()),
                "neural_entropy": float(-(torch.softmax(neural_scores, dim=0) * torch.log_softmax(neural_scores, dim=0)).sum().item()),
                "pf_reference_selected": int(reference_count > 0 and int(torch.argmax(base_scores).item()) >= count),
                "neural_reference_selected": int(reference_count > 0 and int(torch.argmax(neural_scores).item()) >= count),
                "pf_reference_name": reference_names[int(torch.argmax(base_scores).item()) - count] if reference_count > 0 and int(torch.argmax(base_scores).item()) >= count else "",
                "neural_reference_name": reference_names[int(torch.argmax(neural_scores).item()) - count] if reference_count > 0 and int(torch.argmax(neural_scores).item()) >= count else "",
                "pf_segment_rmse": float(torch.sqrt(torch.mean((tvt_path_scored[torch.argmax(base_scores)] - true_segment).square())).item()),
                "neural_segment_rmse": float(torch.sqrt(torch.mean((tvt_path_scored[torch.argmax(neural_scores)] - true_segment).square())).item()),
            }
        )

    future = (~mask).detach().cpu().numpy()
    true_np = np.asarray(case["true_tvt"], dtype=np.float32)
    visible_np = np.asarray(case["input_tvt"], dtype=np.float32)
    paths: dict[str, np.ndarray] = {}
    paths["pf_cum_argmax"] = history_scored[int(torch.argmax(cumulative_pf_scored).item())].detach().cpu().numpy()
    paths["neural_cum_argmax"] = history_scored[int(torch.argmax(cumulative_neural_scored).item())].detach().cpu().numpy()
    for temperature in temperatures:
        paths[f"neural_softmax_T{temperature:g}"] = weighted_path(
            history_scored, cumulative_neural_scored, temperature, None
        ).detach().cpu().numpy()
        for topk in topks:
            paths[f"neural_top{topk}_T{temperature:g}"] = weighted_path(
                history_scored, cumulative_neural_scored, temperature, topk
            ).detach().cpu().numpy()
    metric_rows = []
    for name, path in paths.items():
        metric_rows.append(
            {
                "method": name,
                "rmse": rmse(path, true_np, future),
                "mae": float(np.nanmean(np.abs(path[future] - true_np[future]))),
            }
        )
    path_table = pd.DataFrame({"md": np.asarray(case["md"]), "true_tvt": true_np, "visible": future == 0})
    for name, path in paths.items():
        path_table[name] = path
    return pd.DataFrame(rows), pd.DataFrame(metric_rows).sort_values("rmse"), path_table


def plot_paths(path_table: pd.DataFrame, metrics: pd.DataFrame, out_path: Path, well_id: str) -> None:
    best_names = metrics["method"].head(5).tolist()
    fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
    ax.plot(path_table["md"], path_table["true_tvt"], color="black", lw=1.6, label="TVT vrai")
    colors = ["#ff7f0e", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    for color, name in zip(colors, best_names):
        row = metrics.loc[metrics["method"] == name].iloc[0]
        ax.plot(path_table["md"], path_table[name], lw=1.0, color=color, label=f"{name} RMSE={row.rmse:.2f}")
    ax.set_title(f"{well_id} - agregation de trajectoires PF par comparateur neural")
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_pf_device(args.device)
    case = load_case(args.npz_root / f"{args.well_id}.npz")
    cfg = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        neural_comparator_batch_size=args.neural_comparator_batch_size,
    )
    neural = load_neural_comparator(args.checkpoint, device)
    generator = torch.Generator(device=device).manual_seed(int(args.seed))

    baseline_result = run_segment_typewell_particle_filter(
        case["md"],
        case["z"],
        case["gr"],
        case["typewell_tvt"],
        case["typewell_gr"],
        case["input_tvt"],
        case["visible"],
        cfg=cfg,
        device=device,
        generator=torch.Generator(device=device).manual_seed(int(args.seed)),
    )
    segment_metrics, metrics, path_table = evaluate_aggregation(
        case,
        cfg,
        device,
        generator,
        neural,
        list(args.temperatures),
        list(args.topk),
        bool(args.inject_anchor_candidate),
        bool(args.inject_reference_candidates),
    )
    true = np.asarray(case["true_tvt"], dtype=np.float32)
    visible = np.asarray(case["visible"], dtype=bool)
    future = ~visible
    anchor = np.full_like(true, float(np.asarray(case["input_tvt"])[np.flatnonzero(visible)[-1]]))
    structural = structural_baseline(case)
    path_table["anchor_hold"] = anchor
    path_table["structural_visible"] = structural
    path_table["pf_baseline_map"] = baseline_result.tvt_map.cpu().numpy()
    path_table["pf_baseline_mean"] = baseline_result.tvt_mean.cpu().numpy()
    extra = pd.DataFrame(
        [
            {"method": "anchor_hold", "rmse": rmse(anchor, true, future), "mae": float(np.mean(np.abs(anchor[future] - true[future])))},
            {"method": "structural_visible", "rmse": rmse(structural, true, future), "mae": float(np.mean(np.abs(structural[future] - true[future])))},
            {"method": "pf_baseline_map", "rmse": rmse(baseline_result.tvt_map.cpu().numpy(), true, future), "mae": float(np.mean(np.abs(baseline_result.tvt_map.cpu().numpy()[future] - true[future])))},
            {"method": "pf_baseline_mean", "rmse": rmse(baseline_result.tvt_mean.cpu().numpy(), true, future), "mae": float(np.mean(np.abs(baseline_result.tvt_mean.cpu().numpy()[future] - true[future])))},
        ]
    )
    metrics = pd.concat([extra, metrics], ignore_index=True).sort_values("rmse")
    segment_metrics.to_csv(args.out_dir / f"{args.well_id}_segments.csv", index=False)
    metrics.to_csv(args.out_dir / f"{args.well_id}_metrics.csv", index=False)
    path_table.to_csv(args.out_dir / f"{args.well_id}_paths.csv", index=False)
    plot_paths(path_table, metrics, args.out_dir / f"{args.well_id}_tvt_paths.png", args.well_id)
    summary = {
        "well_id": args.well_id,
        "particles": int(args.particles),
        "segment_ft": float(args.segment_ft),
        "best": metrics.head(8).to_dict(orient="records"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
