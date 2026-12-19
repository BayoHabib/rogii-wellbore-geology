#!/usr/bin/env python3
"""Visual audit of absolute-anchor selection and regional covariance ablations."""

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
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--covariance", type=Path, required=True)
    parser.add_argument("--both", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {
        "relative only": args.baseline,
        "absolute selection": args.selection,
        "regional covariance": args.covariance,
        "selection + covariance": args.both,
    }
    predictions, audits, metrics = {}, {}, {}
    for label, root in roots.items():
        predictions[label] = pd.read_csv(root / "loo_selected" / f"{args.well}_predictions.csv")
        audits[label] = pd.read_csv(root / "loo_selected" / f"{args.well}_neighbor_audit.csv")
        frame = predictions[label]
        error = frame.TVT_spatial_kriging - frame.TVT_true_audit
        tail = max(8, len(frame) // 10)
        metrics[label] = {
            "rmse": float(np.sqrt(np.mean(error**2))),
            "tail_rmse": float(np.sqrt(np.mean(error.iloc[-tail:] ** 2))),
            "tail_bias": float(np.mean(error.iloc[-tail:])),
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    colors = ["#64748b", "#ca8a04", "#9333ea", "#2563eb"]
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    reference = next(iter(predictions.values()))
    axes[0, 0].plot(reference.MD, reference.TVT_true_audit, color="black", lw=1.4, label="TVT true (audit)")
    for color, (label, frame) in zip(colors, predictions.items()):
        axes[0, 0].plot(frame.MD, frame.TVT_spatial_kriging, color=color, lw=1.0, label=f"{label} | {metrics[label]['rmse']:.2f} ft")
        axes[0, 1].plot(frame.MD, frame.TVT_spatial_kriging - frame.TVT_true_audit, color=color, lw=1.0, label=label)
    axes[0, 0].set_ylabel("TVT (ft)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].axhline(0.0, color="black", lw=0.8)
    axes[0, 1].set_ylabel("TVT error (ft)")
    axes[0, 1].legend(fontsize=8)
    for color, (label, frame) in zip(colors, audits.items()):
        axes[1, 0].scatter(frame.anchor_distance_ft, frame.mean_abs_kriging_weight, s=28, alpha=0.7, color=color, label=label)
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("Absolute anchor distance (ft, log)")
    axes[1, 0].set_ylabel("Mean absolute kriging influence")
    axes[1, 0].legend(fontsize=8)
    labels = list(metrics)
    x = np.arange(len(labels))
    axes[1, 1].bar(x - 0.18, [metrics[label]["rmse"] for label in labels], width=0.36, label="global RMSE")
    axes[1, 1].bar(x + 0.18, [metrics[label]["tail_rmse"] for label in labels], width=0.36, label="tail RMSE")
    axes[1, 1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1, 1].set_ylabel("RMSE (ft)")
    axes[1, 1].legend()
    figure.suptitle(f"{args.well} | Step 2 regional support ablation")
    figure.tight_layout()
    figure.savefig(args.out_dir / "step2_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
