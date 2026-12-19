#!/usr/bin/env python3
"""Detailed candidate-generation and readout audit on strictly easy wells."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_history_guided_tvt_pf_stable_pool import stable_descriptor  # noqa: E402
from experiments.run_segment_typewell_particle_filter_real import (  # noqa: E402
    load_case,
    project_for_plot,
    rmse,
)
from models.tvt_completion_particle_filter import (  # noqa: E402
    TVTCompletionPFConfig,
    run_tvt_completion_particle_filter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_completion_pf_easy_detailed_v1"))
    parser.add_argument("--maximum-anchor-rmse-ft", type=float, default=5.0)
    parser.add_argument("--maximum-tvt-span-ft", type=float, default=10.0)
    parser.add_argument("--maximum-prediction-points", type=int, default=1200)
    parser.add_argument("--well-ids", nargs="*", default=())
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--candidate-bank", type=int, default=32)
    parser.add_argument("--maximum-completion-steps", type=int, default=128)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def ncc(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < 3:
        return float("nan")
    x = left[valid] - np.mean(left[valid])
    y = right[valid] - np.mean(right[valid])
    denominator = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / denominator) if denominator > 1.0e-8 else 0.0


def rank_correlation(score: np.ndarray, error: np.ndarray) -> float:
    valid = np.isfinite(score) & np.isfinite(error)
    if int(valid.sum()) < 3:
        return float("nan")
    return float(pd.Series(score[valid]).rank().corr(pd.Series(error[valid]).rank()))


def lag_one_correlation(signal: np.ndarray) -> float:
    finite = np.isfinite(signal[:-1]) & np.isfinite(signal[1:])
    if int(finite.sum()) < 3:
        return float("nan")
    return ncc(signal[:-1], signal[1:], finite)


def high_frequency_ratio(md: np.ndarray, signal: np.ndarray) -> float:
    step = float(np.median(np.diff(md)))
    width = max(3, int(round(4.0 / max(step, 1.0e-6))))
    if width % 2 == 0:
        width += 1
    kernel = np.ones(width, dtype=float) / width
    smooth = np.convolve(signal, kernel, mode="same")
    margin = width // 2
    valid = np.isfinite(signal) & np.isfinite(smooth)
    if margin:
        valid[:margin] = False
        valid[-margin:] = False
    centered = signal[valid] - np.mean(signal[valid])
    residual = signal[valid] - smooth[valid]
    return float(np.sqrt(np.mean(residual**2)) / max(np.sqrt(np.mean(centered**2)), 1.0e-6))


def select_easy_cases(args: argparse.Namespace) -> list[dict[str, float | str]]:
    if args.well_ids:
        return [stable_descriptor(args.npz_root / f"{well_id}.npz") for well_id in args.well_ids]
    rows = [stable_descriptor(path) for path in sorted(args.npz_root.glob("*.npz"))]
    return [
        row
        for row in rows
        if row is not None
        and float(row["anchor_rmse"]) <= args.maximum_anchor_rmse_ft
        and float(row["tvt_span_q95_q05"]) <= args.maximum_tvt_span_ft
        and int(row["n_prediction"]) <= args.maximum_prediction_points
    ]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_easy_cases(args)
    pd.DataFrame(selected).to_csv(args.out_dir / "selected_easy_pool.csv", index=False)
    cfg = TVTCompletionPFConfig(
        beam_width=args.beam_width,
        completion_lengths_md_ft=(16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0),
        maximum_completion_steps=args.maximum_completion_steps,
        diagnostic_candidates=args.candidate_bank,
    )
    rows: list[dict[str, float | int | str]] = []
    candidate_rows: list[dict[str, float | int | str]] = []
    started_all = time.perf_counter()
    for position, descriptor in enumerate(selected, start=1):
        well_id = str(descriptor["well_id"])
        case = load_case(args.npz_root / f"{well_id}.npz")
        md = np.asarray(case["md"], dtype=float)
        gr = np.asarray(case["gr"], dtype=float)
        true = np.asarray(case["true_tvt"], dtype=float)
        visible = np.asarray(case["visible"], dtype=bool)
        future = ~visible
        anchor_index = int(np.flatnonzero(visible)[-1])
        anchor = np.full_like(true, float(np.asarray(case["input_tvt"])[anchor_index]))
        anchor[visible] = np.asarray(case["input_tvt"])[visible]
        started = time.perf_counter()
        result = run_tvt_completion_particle_filter(
            case["md"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
            case["input_tvt"], case["visible"], cfg=cfg, device=args.device,
        )
        elapsed = time.perf_counter() - started
        candidates = result.candidate_tvt.numpy().astype(float)
        scores = result.candidate_score.numpy().astype(float)
        candidate_rmse = np.asarray([rmse(path, true, future) for path in candidates])
        oracle_index = int(np.nanargmin(candidate_rmse))
        selected_path = candidates[0]
        oracle_path = candidates[oracle_index]
        top5 = candidates[: min(5, len(candidates)), future]
        envelope_low = np.min(candidates[:, future], axis=0)
        envelope_high = np.max(candidates[:, future], axis=0)
        true_future = true[future]
        selected_projection = project_for_plot(case, selected_path)
        oracle_projection = project_for_plot(case, oracle_path)
        true_projection = project_for_plot(case, true)
        completion_lengths = (
            md[result.completion_end_index.numpy()] - md[result.completion_start_index.numpy()]
            if result.completion_start_index.numel() else np.asarray([], dtype=float)
        )
        directions = result.completion_direction.numpy()
        row = {
            **descriptor,
            "selected_rmse_ft": float(candidate_rmse[0]),
            "oracle_bank_rmse_ft": float(candidate_rmse[oracle_index]),
            "oracle_rank": oracle_index + 1,
            "score_error_spearman": rank_correlation(scores, candidate_rmse),
            "score_margin_top1_top2": float(scores[0] - scores[1]) if len(scores) > 1 else float("nan"),
            "candidate_count": len(candidates),
            "selected_gr_ncc": ncc(gr, selected_projection, future),
            "oracle_gr_ncc": ncc(gr, oracle_projection, future),
            "true_projection_gr_ncc": ncc(gr, true_projection, future),
            "gr_lag1": lag_one_correlation(gr[future]),
            "gr_high_frequency_ratio": high_frequency_ratio(md[future], gr[future]),
            "top5_mean_point_std_ft": float(np.mean(np.std(top5, axis=0))),
            "top5_q95_point_range_ft": float(np.quantile(np.ptp(top5, axis=0), 0.95)),
            "bank_true_envelope_coverage": float(
                np.mean((true_future >= envelope_low) & (true_future <= envelope_high))
            ),
            "bank_point_recall_1ft": float(
                np.mean(np.min(np.abs(candidates[:, future] - true_future[None, :]), axis=0) <= 1.0)
            ),
            "bank_point_recall_2ft": float(
                np.mean(np.min(np.abs(candidates[:, future] - true_future[None, :]), axis=0) <= 2.0)
            ),
            "bank_point_recall_5ft": float(
                np.mean(np.min(np.abs(candidates[:, future] - true_future[None, :]), axis=0) <= 5.0)
            ),
            "completion_count": len(completion_lengths),
            "median_completion_md_ft": float(np.median(completion_lengths)) if len(completion_lengths) else float("nan"),
            "direction_change_rate": float(np.mean(directions[1:] != directions[:-1])) if len(directions) > 1 else 0.0,
            "mean_retained_modes": float(result.retained_mode_count.float().mean()) if result.retained_mode_count.numel() else 0.0,
            "maximum_retained_modes": int(result.retained_mode_count.max()) if result.retained_mode_count.numel() else 0,
            "evaluated_candidates": result.evaluated_candidates,
            "elapsed_sec": elapsed,
        }
        rows.append(row)
        for rank, (score, error, history, local) in enumerate(
            zip(scores, candidate_rmse, result.candidate_history_ncc.numpy(), result.candidate_local_ncc.numpy()),
            start=1,
        ):
            candidate_rows.append({
                "well_id": well_id, "rank": rank, "score": score, "rmse_ft": error,
                "history_ncc": float(history), "local_ncc": float(local),
            })

        figure, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
        axes[0, 0].plot(md, true, color="black", lw=1.2, label="vrai")
        axes[0, 0].plot(md, anchor, color="0.65", lw=0.8, label="ancre")
        axes[0, 0].plot(md, selected_path, color="#d1495b", lw=1.0, label="score top-1")
        axes[0, 0].plot(md, oracle_path, color="#2a9d8f", lw=0.9, label="oracle banque")
        axes[0, 0].set_title(
            f"TVT | ancre {row['anchor_rmse']:.2f}, top-1 {row['selected_rmse_ft']:.2f}, "
            f"oracle {row['oracle_bank_rmse_ft']:.2f} ft"
        )
        axes[0, 0].legend(fontsize=8, ncol=4)
        axes[0, 1].scatter(candidate_rmse, scores, c=np.arange(len(scores)), cmap="viridis_r", s=34)
        axes[0, 1].scatter(candidate_rmse[0], scores[0], marker="*", s=150, color="#d1495b", label="top-1")
        axes[0, 1].scatter(candidate_rmse[oracle_index], scores[oracle_index], marker="X", s=90, color="#2a9d8f", label="oracle")
        axes[0, 1].set_xlabel("RMSE TVT candidat (ft)")
        axes[0, 1].set_ylabel("score NCC combine")
        axes[0, 1].set_title(f"Readout | Spearman={row['score_error_spearman']:.3f}, oracle rank={row['oracle_rank']}")
        axes[0, 1].legend(fontsize=8)
        axes[1, 0].plot(md, gr, color="black", lw=0.8, label="GR_h")
        axes[1, 0].plot(md, selected_projection, color="#d1495b", lw=0.8, label="Typewell(top-1)")
        axes[1, 0].plot(md, oracle_projection, color="#2a9d8f", lw=0.8, label="Typewell(oracle)")
        axes[1, 0].set_title(
            f"GR | NCC top-1={row['selected_gr_ncc']:.3f}, oracle={row['oracle_gr_ncc']:.3f}, "
            f"projection vraie={row['true_projection_gr_ncc']:.3f}"
        )
        axes[1, 0].legend(fontsize=8, ncol=3)
        prediction_md = md[future]
        axes[1, 1].fill_between(prediction_md, np.min(top5, axis=0), np.max(top5, axis=0), color="#457b9d", alpha=0.25, label="enveloppe top-5")
        axes[1, 1].plot(prediction_md, true_future, color="black", lw=1.0, label="vrai")
        axes[1, 1].plot(prediction_md, selected_path[future], color="#d1495b", lw=0.8, label="top-1")
        axes[1, 1].set_title(
            f"Homogeneite | std={row['top5_mean_point_std_ft']:.2f} ft, "
            f"recall banque@2ft={row['bank_point_recall_2ft']:.1%}"
        )
        axes[1, 1].legend(fontsize=8)
        for axis in axes.flat:
            axis.grid(alpha=0.2)
            if axis is not axes[0, 1]:
                axis.set_xlabel("MD (ft)")
        figure.suptitle(well_id, fontsize=14)
        figure.savefig(args.out_dir / f"{well_id}_diagnostic.png", dpi=160)
        plt.close(figure)
        pd.DataFrame(rows).to_csv(args.out_dir / "metrics_partial.csv", index=False)
        print(
            f"[{position}/{len(selected)}] {well_id} anchor={row['anchor_rmse']:.2f} "
            f"top1={row['selected_rmse_ft']:.2f} oracle={row['oracle_bank_rmse_ft']:.2f} "
            f"rank={row['oracle_rank']} rho={row['score_error_spearman']:.2f} time={elapsed:.1f}s",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    candidates = pd.DataFrame(candidate_rows)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    candidates.to_csv(args.out_dir / "candidate_metrics.csv", index=False)
    weights = metrics.n_prediction.to_numpy(float)
    pooled = lambda column: float(np.sqrt(np.sum(weights * metrics[column].to_numpy() ** 2) / weights.sum()))
    summary = {
        "wells": len(metrics),
        "anchor_pooled_rmse_ft": pooled("anchor_rmse"),
        "selected_pooled_rmse_ft": pooled("selected_rmse_ft"),
        "oracle_bank_pooled_rmse_ft": pooled("oracle_bank_rmse_ft"),
        "selected_improved_wells": int((metrics.selected_rmse_ft < metrics.anchor_rmse).sum()),
        "median_oracle_rank": float(metrics.oracle_rank.median()),
        "median_score_error_spearman": float(metrics.score_error_spearman.median()),
        "mean_bank_point_recall_2ft": float(metrics.bank_point_recall_2ft.mean()),
        "mean_top5_point_std_ft": float(metrics.top5_mean_point_std_ft.mean()),
        "elapsed_sec": time.perf_counter() - started_all,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    x = np.arange(len(metrics))
    axes[0].plot(x, metrics.anchor_rmse, "o-", label="ancre")
    axes[0].plot(x, metrics.selected_rmse_ft, "o-", label="top-1")
    axes[0].plot(x, metrics.oracle_bank_rmse_ft, "o-", label="oracle banque")
    axes[0].set_xticks(x, metrics.well_id, rotation=45, ha="right")
    axes[0].set_ylabel("RMSE TVT (ft)")
    axes[0].legend(fontsize=8)
    axes[1].scatter(metrics.selected_gr_ncc, metrics.selected_rmse_ft - metrics.anchor_rmse, c=metrics.gr_high_frequency_ratio, cmap="plasma", s=65)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("NCC GR top-1")
    axes[1].set_ylabel("delta RMSE vs ancre (ft)")
    axes[1].set_title("NCC et gain TVT")
    axes[2].scatter(metrics.true_projection_gr_ncc, metrics.score_error_spearman, c=metrics.gr_lag1, cmap="viridis", s=65)
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set_xlabel("NCC de Typewell(TVT vrai)")
    axes[2].set_ylabel("Spearman(score, erreur)")
    axes[2].set_title("Identifiabilite du matching")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.savefig(args.out_dir / "pool_summary.png", dpi=170)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
