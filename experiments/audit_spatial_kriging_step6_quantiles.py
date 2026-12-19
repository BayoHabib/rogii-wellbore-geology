#!/usr/bin/env python3
"""Audit confidence contraction across anchor-error quantiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    prediction_dir = args.root / "loo_selected"
    rows, frames = [], {}
    for path in sorted(prediction_dir.glob("*_predictions.csv")):
        frame = pd.read_csv(path)
        well = path.name.replace("_predictions.csv", "")
        frames[well] = frame
        rows.append({
            "well": well,
            "n": len(frame),
            "rmse_raw": rmse(frame.TVT_spatial_raw.to_numpy(), frame.TVT_true_audit.to_numpy()),
            "rmse_regularized": rmse(frame.TVT_spatial_kriging.to_numpy(), frame.TVT_true_audit.to_numpy()),
            "rmse_anchor": rmse(frame.TVT_anchor.to_numpy(), frame.TVT_true_audit.to_numpy()),
            "mean_reliability": float(frame.reliability.mean()),
        })
    audit = pd.DataFrame(rows)
    audit["regularization_delta"] = audit.rmse_regularized - audit.rmse_raw
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.out_dir / "well_metrics.csv", index=False)

    def pooled(column: str) -> float:
        return float(np.sqrt(np.average(audit[column] ** 2, weights=audit.n)))

    summary = {
        "wells": len(audit),
        "improved_wells": int((audit.regularization_delta < 0.0).sum()),
        "pooled_raw": pooled("rmse_raw"),
        "pooled_regularized": pooled("rmse_regularized"),
        "pooled_anchor": pooled("rmse_anchor"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ordered = audit.sort_values("rmse_anchor").reset_index(drop=True)
    representative = [
        audit.sort_values("regularization_delta").iloc[0].well,
        audit.iloc[(audit.regularization_delta.abs()).argmin()].well,
        audit.sort_values("regularization_delta", ascending=False).iloc[0].well,
    ]
    figure = plt.figure(figsize=(17, 12), constrained_layout=True)
    grid = figure.add_gridspec(3, 2)
    axis = figure.add_subplot(grid[:, 0])
    x = np.arange(len(ordered))
    axis.plot(x, ordered.rmse_raw, "o-", color="#64748b", label="Raw kriging")
    axis.plot(x, ordered.rmse_regularized, "o-", color="#dc2626", label="Confidence contraction")
    axis.plot(x, ordered.rmse_anchor, "o--", color="#2563eb", label="Anchor")
    axis.set_xticks(x, ordered.well, rotation=55, ha="right")
    axis.set_ylabel("RMSE (ft)")
    axis.set_title(
        f"9-well quantile audit | pooled raw={summary['pooled_raw']:.2f}, "
        f"regularized={summary['pooled_regularized']:.2f}, anchor={summary['pooled_anchor']:.2f}"
    )
    axis.legend()
    titles = ["largest gain", "near-neutral", "failure"]
    for row_index, (well, title) in enumerate(zip(representative, titles)):
        frame = frames[well]
        ax = figure.add_subplot(grid[row_index, 1])
        ax.plot(frame.MD, frame.TVT_true_audit, color="black", lw=1.2, label="True")
        ax.plot(frame.MD, frame.TVT_spatial_raw, color="#64748b", lw=1.0, label="Raw")
        ax.plot(frame.MD, frame.TVT_spatial_kriging, color="#dc2626", lw=1.1, label="Regularized")
        ax.plot(frame.MD, frame.TVT_anchor, "--", color="#2563eb", lw=0.9, label="Anchor")
        metric = audit.loc[audit.well == well].iloc[0]
        ax.set_title(
            f"{title}: {well} | raw {metric.rmse_raw:.2f} → reg {metric.rmse_regularized:.2f} ft"
        )
        ax.set_ylabel("TVT (ft)")
        if row_index == 0:
            ax.legend(ncol=4, fontsize=8)
        if row_index == 2:
            ax.set_xlabel("MD (ft)")
    figure.savefig(args.out_dir / "step6_quantile_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
