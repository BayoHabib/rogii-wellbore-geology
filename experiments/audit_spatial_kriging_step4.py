#!/usr/bin/env python3
"""Compare full-trajectory and post-anchor source-control supports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    error = frame.TVT_spatial_kriging - frame.TVT_true_audit
    tail = max(8, len(error) // 10)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "tail_rmse": float(np.sqrt(np.mean(error.iloc[-tail:] ** 2))),
        "tail_bias": float(np.mean(error.iloc[-tail:])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--well", default="283269ac")
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--post-anchor", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {"full trajectory": args.full, "post-anchor": args.post_anchor}
    frames = {
        label: pd.read_csv(root / "loo_selected" / f"{args.well}_predictions.csv")
        for label, root in roots.items()
    }
    scores = {label: metrics(frame) for label, frame in frames.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")

    colors = {"full trajectory": "#64748b", "post-anchor": "#2563eb"}
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, constrained_layout=True)
    reference = frames["full trajectory"]
    axes[0].plot(reference.MD, reference.TVT_true_audit, color="black", lw=1.4, label="TVT true (audit)")
    axes[0].plot(reference.MD, reference.TVT_anchor, "--", color="#94a3b8", label="Anchor")
    for label, frame in frames.items():
        axes[0].plot(
            frame.MD, frame.TVT_spatial_kriging, color=colors[label], lw=1.2,
            label=f"{label}: {scores[label]['rmse']:.2f} ft",
        )
        axes[1].plot(
            frame.MD, frame.TVT_spatial_kriging - frame.TVT_true_audit,
            color=colors[label], lw=1.1, label=label,
        )
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(ncol=4)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("TVT error (ft)")
    axes[1].set_xlabel("MD (ft)")
    axes[1].legend()
    figure.suptitle(f"{args.well} | Step 4 source-control support ablation")
    figure.savefig(args.out_dir / "step4_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
