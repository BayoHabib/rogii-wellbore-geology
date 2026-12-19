#!/usr/bin/env python3
"""Visual audit of trajectory-distance ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--well", default="283269ac")
    parser.add_argument("--minimum", type=Path, required=True)
    parser.add_argument("--chamfer", type=Path, required=True)
    parser.add_argument("--composite", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {"minimum": args.minimum, "chamfer": args.chamfer, "composite": args.composite}
    frames, audits, metrics = {}, {}, {}
    for label, root in roots.items():
        frames[label] = pd.read_csv(root / "loo_selected" / f"{args.well}_predictions.csv")
        audits[label] = pd.read_csv(root / "loo_selected" / f"{args.well}_neighbor_audit.csv")
        error = frames[label].TVT_spatial_kriging - frames[label].TVT_true_audit
        tail = max(8, len(error) // 10)
        metrics[label] = {
            "rmse": float(np.sqrt(np.mean(error**2))),
            "tail_rmse": float(np.sqrt(np.mean(error.iloc[-tail:] ** 2))),
            "tail_bias": float(np.mean(error.iloc[-tail:])),
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    colors = {"minimum": "#ca8a04", "chamfer": "#9333ea", "composite": "#2563eb"}
    reference = frames["minimum"]
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0, 0].plot(reference.MD, reference.TVT_true_audit, color="black", lw=1.4, label="TVT true (audit)")
    for label, frame in frames.items():
        axes[0, 0].plot(frame.MD, frame.TVT_spatial_kriging, color=colors[label], lw=1.1, label=f"{label} | {metrics[label]['rmse']:.2f} ft")
        axes[0, 1].plot(frame.MD, frame.TVT_spatial_kriging - frame.TVT_true_audit, color=colors[label], lw=1.0, label=label)
    axes[0, 0].set_ylabel("TVT (ft)")
    axes[0, 0].legend()
    axes[0, 1].axhline(0.0, color="black", lw=0.8)
    axes[0, 1].set_ylabel("TVT error (ft)")
    axes[0, 1].legend()
    for label, frame in audits.items():
        axes[1, 0].scatter(frame.trajectory_coverage_q95_ft, frame.mean_abs_kriging_weight, color=colors[label], s=30, alpha=0.7, label=label)
    axes[1, 0].set_xlabel("Trajectory coverage q95 distance (ft)")
    axes[1, 0].set_ylabel("Mean absolute kriging influence")
    axes[1, 0].legend()
    labels = list(metrics)
    x = np.arange(len(labels))
    axes[1, 1].bar(x - 0.18, [metrics[label]["rmse"] for label in labels], 0.36, label="global RMSE")
    axes[1, 1].bar(x + 0.18, [metrics[label]["tail_rmse"] for label in labels], 0.36, label="tail RMSE")
    axes[1, 1].set_xticks(x, labels)
    axes[1, 1].set_ylabel("RMSE (ft)")
    axes[1, 1].legend()
    figure.suptitle(f"{args.well} | Step 3 trajectory-distance ablation")
    figure.tight_layout()
    figure.savefig(args.out_dir / "step3_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
