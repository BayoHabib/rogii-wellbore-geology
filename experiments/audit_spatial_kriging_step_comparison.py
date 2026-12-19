#!/usr/bin/env python3
"""Compare two spatial-kriging ablations on the same exported well."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def metrics(frame: pd.DataFrame, column: str) -> dict[str, float]:
    error = frame[column].to_numpy(float) - frame.TVT_true_audit.to_numpy(float)
    tail = max(8, len(error) // 10)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "tail_rmse": float(np.sqrt(np.mean(error[-tail:] ** 2))),
        "tail_bias": float(np.mean(error[-tail:])),
        "maximum_abs_error": float(np.max(np.abs(error))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old-label", default="universal")
    parser.add_argument("--new-label", default="relative zero mean")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    old = pd.read_csv(args.old)
    new = pd.read_csv(args.new)
    if not np.allclose(old.MD, new.MD):
        raise ValueError("Prediction grids differ")
    old_metric = metrics(old, "TVT_spatial_kriging")
    new_metric = metrics(new, "TVT_spatial_kriging")
    anchor_error = old.TVT_anchor.to_numpy(float) - old.TVT_true_audit.to_numpy(float)
    summary = {
        args.old_label: old_metric,
        args.new_label: new_metric,
        "anchor": {"rmse": float(np.sqrt(np.mean(anchor_error**2)))},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md, truth = old.MD.to_numpy(float), old.TVT_true_audit.to_numpy(float)
    old_prediction = old.TVT_spatial_kriging.to_numpy(float)
    new_prediction = new.TVT_spatial_kriging.to_numpy(float)
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    axes[0].plot(md, truth, color="black", lw=1.2, label="TVT true (audit)")
    axes[0].plot(md, old_prediction, color="#9333ea", lw=1.2, label=f"{args.old_label} | {old_metric['rmse']:.2f} ft")
    axes[0].plot(md, new_prediction, color="#2563eb", lw=1.2, label=f"{args.new_label} | {new_metric['rmse']:.2f} ft")
    axes[0].plot(md, old.TVT_anchor, "--", color="#64748b", label=summary["anchor"] and f"anchor | {summary['anchor']['rmse']:.2f} ft")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].plot(md, old_prediction - truth, color="#9333ea", lw=1.0, label=args.old_label)
    axes[1].plot(md, new_prediction - truth, color="#2563eb", lw=1.0, label=args.new_label)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("TVT error (ft)")
    axes[1].set_xlabel("MD (ft)")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(args.out_dir / "comparison.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
