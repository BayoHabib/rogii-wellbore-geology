#!/usr/bin/env python3
"""Audit inference-safe GR energies on spatial-kriging trajectory candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.segment_typewell_particle_filter import interpolate_typewell_path
from models.typewell_matching_loss_search import (
    fit_fixed_visible_normalization,
    score_fixed_visible_huber_paths,
    score_fixed_visible_huber_paths_by_segment,
    score_multiscale_transition_paths,
    smooth_signal_physical,
)


CANDIDATES = ("anchor", "raw", "regularized", "truth_audit")


def prediction_directory(root: Path) -> Path:
    candidates = [root / "loo_selected", *sorted(root.glob("fold*"))]
    found = [path for path in candidates if path.is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one prediction split under {root}, found {found}")
    return found[0]


def fill_signal(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        raise ValueError("GR signal has fewer than two finite samples")
    indices = np.arange(len(values))
    return np.interp(indices, indices[valid], values[valid])


def rank_percentile(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks / max(len(values) - 1, 1)


def rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(left) - np.asarray(right)) ** 2)))


def robust_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = max(float(1.4826 * np.median(np.abs(values - center))), 1.0e-6)
    return center, scale


def evaluate_well(path: Path, prediction_csv: Path, visible_history_ft: float) -> tuple[dict, dict]:
    prediction = pd.read_csv(prediction_csv)
    with np.load(path, allow_pickle=False) as data:
        md_all = np.asarray(data["h_MD"], dtype=np.float64)
        gr_all = fill_signal(np.asarray(data["h_GR"], dtype=np.float64))
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        tw_tvt = np.asarray(data["t_TVT"], dtype=np.float64)
        tw_gr = np.asarray(data["t_GR"], dtype=np.float64)
    anchor = int(np.flatnonzero(visible)[-1])
    eval_md = prediction.MD.to_numpy(dtype=np.float64)
    eval_gr = np.interp(eval_md, md_all, gr_all)
    paths = np.stack([
        prediction.TVT_anchor.to_numpy(dtype=np.float64),
        prediction.TVT_spatial_raw.to_numpy(dtype=np.float64),
        prediction.TVT_spatial_kriging.to_numpy(dtype=np.float64),
        prediction.TVT_true_audit.to_numpy(dtype=np.float64),
    ])

    visible_indices = np.flatnonzero(visible & (md_all >= md_all[anchor] - visible_history_ft))
    target_step = max(float(np.median(np.diff(eval_md))), 1.0e-6)
    source_step = max(float(np.median(np.diff(md_all[visible_indices]))), 1.0e-6)
    visible_indices = visible_indices[:: max(1, int(round(target_step / source_step)))]
    visible_md = md_all[visible_indices]
    visible_observed = gr_all[visible_indices]
    tw_order = np.argsort(tw_tvt, kind="stable")
    tw_tvt_sorted, unique = np.unique(tw_tvt[tw_order], return_index=True)
    tw_gr_sorted = tw_gr[tw_order][unique]
    visible_projected = np.interp(tvt_input[visible_indices], tw_tvt_sorted, tw_gr_sorted)

    visible_md_t = torch.as_tensor(visible_md, dtype=torch.float32)
    normalization = fit_fixed_visible_normalization(
        torch.as_tensor(visible_observed, dtype=torch.float32),
        torch.as_tensor(visible_projected, dtype=torch.float32),
        visible_md_t,
        smoothing_ft=4.0,
    )
    paths_t = torch.as_tensor(paths, dtype=torch.float32)
    md_t = torch.as_tensor(eval_md.copy(), dtype=torch.float32)
    gr_t = torch.as_tensor(eval_gr, dtype=torch.float32)
    tw_tvt_t = torch.as_tensor(tw_tvt_sorted, dtype=torch.float32)
    tw_gr_t = torch.as_tensor(tw_gr_sorted, dtype=torch.float32)
    huber = score_fixed_visible_huber_paths(
        paths_t, md_t, gr_t, tw_tvt_t, tw_gr_t, normalization
    ).numpy()
    segment_huber = torch.nanmean(
        score_fixed_visible_huber_paths_by_segment(
            paths_t, md_t, gr_t, tw_tvt_t, tw_gr_t, normalization, segment_ft=128.0
        ), dim=1,
    ).numpy()
    transition = score_multiscale_transition_paths(
        paths_t, md_t, gr_t, tw_tvt_t, tw_gr_t, normalization
    ).numpy()
    scores = {
        "huber": huber,
        "segment_huber": segment_huber,
        "transition": transition,
    }
    scores["rank_fusion"] = np.mean(
        np.stack([rank_percentile(huber), rank_percentile(segment_huber), rank_percentile(transition)]),
        axis=0,
    )
    errors = np.asarray([rmse(path_values, paths[-1]) for path_values in paths])
    row = {"well": prediction_csv.name.replace("_predictions.csv", ""), "n": len(eval_md)}
    for index, name in enumerate(CANDIDATES):
        row[f"rmse_{name}"] = float(errors[index])
        for score_name, values in scores.items():
            row[f"{score_name}_{name}"] = float(values[index])
    for score_name, values in scores.items():
        selected = int(np.argmax(values[:3]))
        row[f"selected_{score_name}"] = CANDIDATES[selected]
        row[f"selected_rmse_{score_name}"] = float(errors[selected])
        row[f"oracle_truth_top1_{score_name}"] = int(np.argmax(values) == 3)
        row[f"candidate_oracle_regret_{score_name}"] = float(errors[selected] - np.min(errors[:3]))

    projected, _ = interpolate_typewell_path(paths_t, tw_tvt_t, tw_gr_t)
    observed_smooth = smooth_signal_physical(gr_t, md_t, normalization.smoothing_ft).numpy()
    projected_smooth = smooth_signal_physical(projected, md_t, normalization.smoothing_ft).numpy()
    observed_normalized = (observed_smooth - normalization.observed_center) / normalization.observed_scale
    projected_normalized = (projected_smooth - normalization.projected_center) / normalization.projected_scale
    detail = {
        "md": eval_md, "paths": paths, "truth": paths[-1],
        "observed_gr": observed_normalized, "projected_gr": projected_normalized,
        "scores": scores, "errors": errors,
    }
    return row, detail


def pooled(frame: pd.DataFrame, column: str) -> float:
    return float(np.sqrt(np.average(frame[column] ** 2, weights=frame.n)))


def save_cases(frame: pd.DataFrame, details: dict[str, dict], out_dir: Path, count: int) -> None:
    regret = frame.candidate_oracle_regret_rank_fusion.to_numpy()
    order = np.argsort(regret)
    chosen = np.unique(np.r_[order[: max(1, count // 2)], order[-max(1, count // 2):]])
    for rank, index in enumerate(chosen):
        row = frame.iloc[int(index)]
        detail = details[row.well]
        selected = CANDIDATES.index(row.selected_rank_fusion)
        candidate_oracle = int(np.argmin(detail["errors"][:3]))
        figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True, constrained_layout=True)
        axes[0].plot(detail["md"], detail["truth"], color="black", lw=1.4, label="TVT true (audit)")
        for candidate, color in ((0, "#2563eb"), (1, "#64748b"), (2, "#059669")):
            axes[0].plot(
                detail["md"], detail["paths"][candidate], color=color, lw=1.0,
                label=f"{CANDIDATES[candidate]} | {detail['errors'][candidate]:.2f} ft",
            )
        axes[0].set_ylabel("TVT (ft)")
        axes[0].legend(ncol=4, fontsize=8)
        axes[0].set_title(
            f"{row.well} | selected={CANDIDATES[selected]}, candidate oracle={CANDIDATES[candidate_oracle]}, "
            f"regret={row.candidate_oracle_regret_rank_fusion:.2f} ft"
        )
        axes[1].plot(detail["md"], detail["observed_gr"], color="black", lw=0.9, label="GR_h normalized")
        for candidate, color in ((0, "#2563eb"), (1, "#64748b"), (2, "#059669"), (3, "#dc2626")):
            axes[1].plot(
                detail["md"], detail["projected_gr"][candidate], color=color, lw=0.8,
                alpha=0.85, label=f"Typewell({CANDIDATES[candidate]})",
            )
        axes[1].set_xlabel("MD (ft)")
        axes[1].set_ylabel("Fixed-visible normalized GR")
        axes[1].legend(ncol=3, fontsize=8)
        figure.savefig(out_dir / f"case_{rank:02d}_{row.well}.png", dpi=170)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--visible-history-ft", type=float, default=512.0)
    parser.add_argument("--plot-cases", type=int, default=8)
    args = parser.parse_args()
    prediction_dir = prediction_directory(args.prediction_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, details, failures = [], {}, {}
    for prediction_csv in sorted(prediction_dir.glob("*_predictions.csv")):
        well = prediction_csv.name.replace("_predictions.csv", "")
        try:
            row, detail = evaluate_well(
                args.data_dir / f"{well}.npz", prediction_csv, args.visible_history_ft
            )
            rows.append(row)
            details[well] = detail
        except Exception as error:
            failures[well] = repr(error)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No wells evaluated: {failures}")
    frame.to_csv(args.out_dir / "well_metrics.csv", index=False)
    summary = {
        "wells": len(frame), "failures": len(failures),
        "pooled_anchor": pooled(frame, "rmse_anchor"),
        "pooled_raw": pooled(frame, "rmse_raw"),
        "pooled_regularized": pooled(frame, "rmse_regularized"),
        "pooled_candidate_oracle": float(np.sqrt(np.average(
            frame[["rmse_anchor", "rmse_raw", "rmse_regularized"]].min(axis=1) ** 2,
            weights=frame.n,
        ))),
    }
    for score_name in ("huber", "segment_huber", "transition", "rank_fusion"):
        summary[f"pooled_selected_{score_name}"] = pooled(frame, f"selected_rmse_{score_name}")
        summary[f"candidate_oracle_exact_{score_name}"] = int(
            (frame[f"candidate_oracle_regret_{score_name}"] < 1.0e-8).sum()
        )
        summary[f"truth_oracle_top1_{score_name}"] = int(frame[f"oracle_truth_top1_{score_name}"].sum())
        summary[f"mean_regret_{score_name}"] = float(frame[f"candidate_oracle_regret_{score_name}"].mean())
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    save_cases(frame, details, args.out_dir, args.plot_cases)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
