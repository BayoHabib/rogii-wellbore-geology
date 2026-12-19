#!/usr/bin/env python3
"""Audit confidence contraction of spatial-kriging corrections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def score(frame: pd.DataFrame) -> dict[str, float]:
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
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--regularized", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {"raw kriging": args.raw, "confidence contraction": args.regularized}
    frames = {
        label: pd.read_csv(root / "loo_selected" / f"{args.well}_predictions.csv")
        for label, root in roots.items()
    }
    scores = {label: score(frame) for label, frame in frames.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")

    colors = {"raw kriging": "#64748b", "confidence contraction": "#dc2626"}
    figure, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
    reference = frames["raw kriging"]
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
    regularized = frames["confidence contraction"]
    axes[2].plot(regularized.MD, regularized.reliability, color="#7c3aed", lw=1.2)
    axes[2].set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(ncol=4)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("TVT error (ft)")
    axes[1].legend()
    axes[2].set_ylabel("Reliability")
    axes[2].set_xlabel("MD (ft)")
    figure.suptitle(f"{args.well} | Step 6 confidence-dependent contraction")
    figure.savefig(args.out_dir / "step6_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
