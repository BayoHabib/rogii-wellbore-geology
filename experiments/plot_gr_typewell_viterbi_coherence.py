#!/usr/bin/env python3
"""Plot Viterbi coherence results from CSV outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/viterbi_coherence_run01")
    parser.add_argument("--plot-wells", type=int, default=16)
    return parser.parse_args()


def plot_well(frame: pd.DataFrame, metrics: pd.Series, out_path: Path) -> None:
    frame = frame.sort_values("md")
    md = frame["md"]
    true = frame["true_tvt"]
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(md, true, color="black", lw=2, label="true")
    ax[0].plot(md, frame["anchor_tvt"], color="#1f77b4", ls="--", label="anchor")
    ax[0].plot(md, frame["local_argmax_tvt"], color="#ff7f0e", alpha=0.7, label="local argmax")
    ax[0].plot(md, frame["expected_tvt"], color="#2ca02c", alpha=0.7, label="local expected")
    ax[0].plot(md, frame["viterbi_tvt"], color="#d62728", lw=1.8, label="viterbi")
    ax[0].set_ylabel("TVT")
    ax[0].grid(alpha=0.25)
    ax[0].legend(ncol=5, fontsize=8)

    ax[1].plot(md, frame["local_argmax_tvt"] - true, color="#ff7f0e", label="local")
    ax[1].plot(md, frame["expected_tvt"] - true, color="#2ca02c", label="expected")
    ax[1].plot(md, frame["viterbi_tvt"] - true, color="#d62728", label="viterbi")
    ax[1].axhline(0, color="black", lw=1)
    ax[1].set_ylabel("error ft")
    ax[1].grid(alpha=0.25)
    ax[1].legend(ncol=3, fontsize=8)

    ax[2].plot(md, frame["target_index"], color="black", alpha=0.7, label="target")
    ax[2].plot(md, frame["local_index"], color="#ff7f0e", label="local")
    ax[2].plot(md, frame["viterbi_index"], color="#d62728", label="viterbi")
    ax[2].set_xlabel("MD")
    ax[2].set_ylabel("candidate index")
    ax[2].grid(alpha=0.25)
    ax[2].legend(ncol=3, fontsize=8)

    gain = float(metrics["local_rmse"] - metrics["viterbi_rmse"])
    fig.suptitle(
        f"{metrics['well_id']} w={metrics['transition_weight']:g} "
        f"local={metrics['local_rmse']:.2f} vit={metrics['viterbi_rmse']:.2f} gain={gain:.2f}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    best_weight = float(summary["best_by_viterbi_rmse"]["transition_weight"])
    pred = pd.read_csv(run_dir / "viterbi_predictions.csv")
    metrics = pd.read_csv(run_dir / "per_well_metrics.csv")
    pred = pred[pred["transition_weight"] == best_weight].copy()
    metrics = metrics[metrics["transition_weight"] == best_weight].copy()
    metrics["gain"] = metrics["local_rmse"] - metrics["viterbi_rmse"]
    selected = pd.concat(
        [
            metrics.sort_values("gain", ascending=False).head(args.plot_wells // 2),
            metrics.sort_values("viterbi_rmse", ascending=False).head(args.plot_wells - args.plot_wells // 2),
        ],
        ignore_index=True,
    ).drop_duplicates("well_id")
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for _, row in selected.iterrows():
        well_id = str(row["well_id"])
        frame = pred[pred["well_id"] == well_id]
        if frame.empty:
            continue
        path = fig_dir / f"{well_id}_viterbi_w{str(best_weight).replace('.', 'p')}.png"
        plot_well(frame, row, path)
        manifest.append({"well_id": well_id, "figure": path.as_posix(), **row.to_dict()})
    pd.DataFrame(manifest).to_csv(run_dir / "figure_manifest.csv", index=False)
    print({"figures": len(manifest), "best_weight": best_weight})


if __name__ == "__main__":
    main()
