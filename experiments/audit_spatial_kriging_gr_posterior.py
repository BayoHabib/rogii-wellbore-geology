#!/usr/bin/env python3
"""Audit a spatial-prior plus GR-transition posterior over three trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NAMES = ("anchor", "raw", "regularized")


def prediction_directory(root: Path) -> Path:
    found = [path for path in [root / "loo_selected", *root.glob("fold*")] if path.is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one prediction split under {root}, found {found}")
    return found[0]


def pooled(frame: pd.DataFrame, column: str) -> float:
    return float(np.sqrt(np.average(frame[column] ** 2, weights=frame.n)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--energy-metrics", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--spatial-weight", type=float, default=0.3)
    parser.add_argument("--sigma-floor-ft", type=float, default=1.0)
    args = parser.parse_args()
    prediction_dir = prediction_directory(args.prediction_root)
    energy = pd.read_csv(args.energy_metrics).set_index("well")
    rows, frames = [], {}
    for well, item in energy.iterrows():
        frame = pd.read_csv(prediction_dir / f"{well}_predictions.csv")
        frames[well] = frame
        sigma = np.maximum(frame.sigma_A.to_numpy(dtype=float), args.sigma_floor_ft)
        regularized = frame.TVT_spatial_kriging.to_numpy(dtype=float)
        paths = (
            frame.TVT_anchor.to_numpy(dtype=float),
            frame.TVT_spatial_raw.to_numpy(dtype=float),
            regularized,
        )
        costs = np.asarray([np.mean(((path - regularized) / sigma) ** 2) for path in paths])
        gr_scores = np.asarray([
            item.transition_anchor, item.transition_raw, item.transition_regularized,
        ], dtype=float)
        posterior = gr_scores - args.spatial_weight * costs
        selected = int(np.argmax(posterior))
        errors = np.asarray([item.rmse_anchor, item.rmse_raw, item.rmse_regularized], dtype=float)
        rows.append({
            "well": well, "n": len(frame), "selected": NAMES[selected],
            "rmse_selected": errors[selected], "rmse_regularized": errors[2],
            "rmse_anchor": errors[0], "rmse_raw": errors[1],
            "delta_vs_regularized": errors[selected] - errors[2],
            "candidate_oracle_regret": errors[selected] - np.min(errors),
            **{f"gr_{name}": gr_scores[index] for index, name in enumerate(NAMES)},
            **{f"cost_{name}": costs[index] for index, name in enumerate(NAMES)},
            **{f"posterior_{name}": posterior[index] for index, name in enumerate(NAMES)},
        })
    result = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_dir / "well_metrics.csv", index=False)
    summary = {
        "wells": len(result), "spatial_weight": args.spatial_weight,
        "pooled_selected": pooled(result, "rmse_selected"),
        "pooled_regularized": pooled(result, "rmse_regularized"),
        "pooled_anchor": pooled(result, "rmse_anchor"),
        "changed_wells": int((result.selected != "regularized").sum()),
        "improved_wells": int((result.delta_vs_regularized < 0.0).sum()),
        "degraded_wells": int((result.delta_vs_regularized > 0.0).sum()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    worst = result.sort_values("delta_vs_regularized", ascending=False).head(3)
    figure = plt.figure(figsize=(17, 11), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)
    axis = figure.add_subplot(grid[0, 0])
    ordered = result.sort_values("delta_vs_regularized")
    axis.bar(np.arange(len(ordered)), ordered.delta_vs_regularized, color=np.where(
        ordered.delta_vs_regularized <= 0.0, "#059669", "#dc2626"
    ))
    axis.axhline(0.0, color="black", lw=0.8)
    axis.set_xlabel("Wells ordered by posterior effect")
    axis.set_ylabel("Selected RMSE - regularized RMSE (ft)")
    axis.set_title(
        f"Global posterior selection | {summary['improved_wells']} improved, "
        f"{summary['degraded_wells']} degraded"
    )
    for panel, row in enumerate(worst.itertuples(), start=1):
        axis = figure.add_subplot(grid[panel // 2, panel % 2])
        frame = frames[row.well]
        axis.plot(frame.MD, frame.TVT_true_audit, color="black", lw=1.3, label="True")
        axis.plot(frame.MD, frame.TVT_spatial_kriging, color="#059669", lw=1.1, label="Regularized")
        selected_curve = {
            "anchor": frame.TVT_anchor,
            "raw": frame.TVT_spatial_raw,
            "regularized": frame.TVT_spatial_kriging,
        }[row.selected]
        axis.plot(frame.MD, selected_curve, color="#dc2626", lw=1.0, label=f"Selected: {row.selected}")
        axis.set_title(
            f"{row.well}: +{row.delta_vs_regularized:.2f} ft RMSE\n"
            f"GR scores A/R/G={row.gr_anchor:.3f}/{row.gr_raw:.3f}/{row.gr_regularized:.3f}"
        )
        axis.set_xlabel("MD (ft)")
        axis.set_ylabel("TVT (ft)")
        axis.legend(fontsize=8)
    figure.suptitle(
        f"GR transition posterior failure | selected={summary['pooled_selected']:.2f}, "
        f"regularized={summary['pooled_regularized']:.2f} ft"
    )
    figure.savefig(args.out_dir / "gr_posterior_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
