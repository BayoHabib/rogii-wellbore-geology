#!/usr/bin/env python3
"""Measure whether per-neighbor consensus predicts kriging reliability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FEATURES = {
    "sigma_A": "Kriging sigma",
    "contribution_mad": "Contribution MAD",
    "contribution_cancellation_ratio": "Cancellation ratio",
    "contribution_dominance": "Dominance",
    "contribution_effective_neighbors": "Effective neighbors",
    "contribution_sign_disagreement": "Sign disagreement",
}


def rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    candidates = [args.root / "loo_selected", *sorted(args.root.glob("fold*"))]
    prediction_dirs = [path for path in candidates if path.is_dir()]
    if len(prediction_dirs) != 1:
        raise FileNotFoundError(f"Expected one prediction split under {args.root}, found {prediction_dirs}")
    prediction_dir = prediction_dirs[0]
    run_summary = json.loads((prediction_dir / "summary.json").read_text(encoding="utf-8"))
    sill = float(run_summary["variogram"]["sill"])
    frames, well_rows = {}, []
    for path in sorted(prediction_dir.glob("*_predictions.csv")):
        well = path.name.replace("_predictions.csv", "")
        frame = pd.read_csv(path)
        frame["well"] = well
        frame["raw_abs_error"] = (frame.TVT_spatial_raw - frame.TVT_true_audit).abs()
        frame["anchor_abs_error"] = (frame.TVT_anchor - frame.TVT_true_audit).abs()
        frame["raw_advantage"] = frame.anchor_abs_error - frame.raw_abs_error
        variance_reliability = np.clip(1.0 - frame.sigma_A.to_numpy() ** 2 / sill, 0.0, 1.0)
        variance_prediction = frame.TVT_anchor + variance_reliability * (
            frame.TVT_spatial_raw - frame.TVT_anchor
        )
        frame["contribution_sign_disagreement"] = 1.0 - frame.contribution_sign_agreement
        frames[well] = frame
        row = {
            "well": well,
            "n": len(frame),
            "rmse_joint": rmse(frame.TVT_spatial_raw, frame.TVT_true_audit),
            "rmse_regularized": rmse(frame.TVT_spatial_kriging, frame.TVT_true_audit),
            "rmse_variance_only": rmse(variance_prediction, frame.TVT_true_audit),
            "rmse_anchor": rmse(frame.TVT_anchor, frame.TVT_true_audit),
            **{f"mean_{feature}": float(frame[feature].mean()) for feature in FEATURES},
        }
        if "neighbor_median_tvt" in frame:
            row["rmse_median"] = rmse(frame.neighbor_median_tvt, frame.TVT_true_audit)
        well_rows.append(row)
    points = pd.concat(frames.values(), ignore_index=True)
    wells = pd.DataFrame(well_rows)
    correlations = []
    useful = points.raw_advantage > 0.0
    for feature, label in FEATURES.items():
        correlations.append({
            "feature": feature,
            "label": label,
            "spearman_abs_error": float(points[feature].corr(points.raw_abs_error, method="spearman")),
            "spearman_raw_advantage": float(points[feature].corr(points.raw_advantage, method="spearman")),
            "mean_when_raw_useful": float(points.loc[useful, feature].mean()),
            "mean_when_raw_harmful": float(points.loc[~useful, feature].mean()),
        })
    correlations = pd.DataFrame(correlations)

    def pooled(column: str) -> float:
        return float(np.sqrt(np.average(wells[column] ** 2, weights=wells.n)))

    summary = {
        "wells": len(wells),
        "pooled_joint": pooled("rmse_joint"),
        "pooled_regularized": pooled("rmse_regularized"),
        "pooled_variance_only": pooled("rmse_variance_only"),
        "pooled_anchor": pooled("rmse_anchor"),
        "pointwise_raw_better_than_anchor_fraction": float(useful.mean()),
    }
    if "rmse_median" in wells:
        summary["pooled_neighbor_median"] = pooled("rmse_median")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wells.to_csv(args.out_dir / "well_metrics.csv", index=False)
    correlations.to_csv(args.out_dir / "feature_correlations.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure = plt.figure(figsize=(17, 12), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)
    axis = figure.add_subplot(grid[0, 0])
    x = np.arange(len(correlations))
    axis.bar(x - 0.18, correlations.spearman_abs_error, 0.36, label="vs |raw error|")
    axis.bar(x + 0.18, correlations.spearman_raw_advantage, 0.36, label="vs raw advantage")
    axis.axhline(0.0, color="black", lw=0.8)
    axis.set_xticks(x, correlations.label, rotation=30, ha="right")
    axis.set_ylabel("Spearman correlation")
    axis.set_title("Does consensus diagnose correctness?")
    axis.legend()

    axis = figure.add_subplot(grid[0, 1])
    scatter = axis.scatter(
        points.contribution_dominance, points.raw_advantage,
        c=points.contribution_cancellation_ratio, cmap="viridis", s=8, alpha=0.35,
    )
    axis.axhline(0.0, color="black", lw=0.8)
    axis.set_xlabel("Dominant neighbor / total absolute contribution")
    axis.set_ylabel("Anchor |error| - raw |error| (ft)")
    axis.set_title("Positive means raw kriging is useful")
    figure.colorbar(scatter, ax=axis, label="Cancellation ratio (low = strong cancellation)")

    wells["regularized_delta_vs_anchor"] = wells.rmse_regularized - wells.rmse_anchor
    examples = [
        wells.sort_values("regularized_delta_vs_anchor").iloc[0].well,
        wells.sort_values("regularized_delta_vs_anchor", ascending=False).iloc[0].well,
    ]
    titles = ["largest gain over anchor", "largest harm versus anchor"]
    for column, (well, title) in enumerate(zip(examples, titles)):
        frame = frames[well]
        axis = figure.add_subplot(grid[1, column])
        axis.plot(frame.MD, frame.TVT_true_audit, color="black", lw=1.3, label="True")
        axis.plot(frame.MD, frame.TVT_spatial_raw, color="#64748b", lw=1.0, label="Joint kriging")
        axis.plot(frame.MD, frame.TVT_spatial_kriging, color="#059669", lw=1.1, label="Regularized")
        axis.plot(frame.MD, frame.TVT_anchor, "--", color="#2563eb", lw=0.9, label="Anchor")
        confidence_axis = axis.twinx()
        confidence_axis.plot(
            frame.MD, frame.contribution_dominance, color="#dc2626", lw=0.8,
            alpha=0.8, label="Dominance",
        )
        confidence_axis.plot(
            frame.MD, frame.contribution_cancellation_ratio, color="#7c3aed", lw=0.8,
            alpha=0.8, label="Cancellation ratio",
        )
        confidence_axis.set_ylim(-0.02, 1.02)
        confidence_axis.set_ylabel("Contribution diagnostic")
        metric = wells.loc[wells.well == well].iloc[0]
        axis.set_title(
            f"{well}: {title}\nraw={metric.rmse_joint:.2f}, reg={metric.rmse_regularized:.2f}, "
            f"anchor={metric.rmse_anchor:.2f} ft"
        )
        axis.set_xlabel("MD (ft)")
        axis.set_ylabel("TVT (ft)")
        lines, labels = axis.get_legend_handles_labels()
        lines2, labels2 = confidence_axis.get_legend_handles_labels()
        axis.legend(lines + lines2, labels + labels2, ncol=2, fontsize=8)
    figure.suptitle(
        f"Contribution confidence audit | raw={summary['pooled_joint']:.2f}, "
        f"regularized={summary['pooled_regularized']:.2f}, anchor={summary['pooled_anchor']:.2f} ft"
    )
    figure.savefig(args.out_dir / "step7_consensus_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)
    print(correlations.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
