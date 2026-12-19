#!/usr/bin/env python3
"""Compare delta-A kriging with kriging of its known-Z residual delta-TVT."""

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
    parser.add_argument("--delta-a", type=Path, required=True)
    parser.add_argument("--delta-tvt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {"krige delta A": args.delta_a, "krige delta TVT": args.delta_tvt}
    frames = {
        label: pd.read_csv(root / "loo_selected" / f"{args.well}_predictions.csv")
        for label, root in roots.items()
    }
    scores = {label: score(frame) for label, frame in frames.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")

    colors = {"krige delta A": "#64748b", "krige delta TVT": "#059669"}
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, constrained_layout=True)
    reference = frames["krige delta A"]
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
    figure.suptitle(f"{args.well} | Step 5 remove known delta-Z component")
    figure.savefig(args.out_dir / "step5_audit.png", dpi=180)
    plt.close(figure)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
