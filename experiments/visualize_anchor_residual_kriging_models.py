#!/usr/bin/env python3
"""Visual comparison of anchor-residual kriging variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_SPECS = [
    ("H0 anchor", "rmse_hold", "#6c757d"),
    ("sigma=1", "rmse_shrink_s1", "#4c78a8"),
    ("sigma=2", "rmse_shrink_s2", "#59a14f"),
    ("GR selector", "selected_rmse", "#f28e2b"),
    ("oracle", "oracle_rmse", "#e15759"),
]

REGIME_ORDER = ["anchor_safe", "dynamic_mixed", "drift_up", "drift_down", "oscillating"]


def finite(v: pd.Series) -> np.ndarray:
    arr = v.to_numpy(float)
    return arr[np.isfinite(arr)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", default="outputs/anchor_residual_kriging_gr_selector_knn61/gr_selector_metrics.csv")
    p.add_argument("--out-dir", default="outputs/anchor_residual_kriging_model_visuals")
    args = p.parse_args()

    df = pd.read_csv(args.metrics)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    specs = [(label, col, color) for label, col, color in MODEL_SPECS if col in df.columns]
    labels = [s[0] for s in specs]
    cols = [s[1] for s in specs]
    colors = [s[2] for s in specs]

    # 1) Per-well RMSE distributions.
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [np.clip(finite(df[c]), 0, 80) for c in cols]
    bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_ylabel("RMSE par puits (ft), clips a 80")
    ax.set_title("Distribution des erreurs par modele")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "model_rmse_boxplot.png", dpi=160)
    plt.close(fig)

    # 2) Regime medians.
    regimes = [r for r in REGIME_ORDER if r in set(df["regime"])]
    med = np.array([[df.loc[df["regime"].eq(r), c].median() for c in cols] for r in regimes], dtype=float)
    x = np.arange(len(regimes))
    width = min(0.16, 0.8 / max(len(cols), 1))
    fig, ax = plt.subplots(figsize=(13, 5))
    for j, (label, _, color) in enumerate(specs):
        ax.bar(x + (j - (len(cols) - 1) / 2) * width, med[:, j], width=width, label=label, color=color, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=20, ha="right")
    ax.set_ylabel("RMSE median par puits (ft)")
    ax.set_title("Performance par regime")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=min(len(cols), 5), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "regime_median_rmse.png", dpi=160)
    plt.close(fig)

    # 3) Gain vs H0 difficulty.
    fig, ax = plt.subplots(figsize=(9, 6))
    gain = df["rmse_hold"].to_numpy(float) - df["selected_rmse"].to_numpy(float)
    for regime in regimes:
        m = df["regime"].eq(regime).to_numpy()
        ax.scatter(df.loc[m, "rmse_hold"], gain[m], s=20, alpha=0.65, label=regime)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xlabel("RMSE H0 anchor (ft)")
    ax.set_ylabel("Gain du selecteur GR vs H0 (ft)")
    ax.set_title("Ou la correction krigee aide ou degrade")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gr_selector_gain_vs_h0.png", dpi=160)
    plt.close(fig)

    # 4) Win rate by regime.
    win_rows = []
    h0 = df["rmse_hold"].to_numpy(float)
    for regime in regimes:
        sub = df["regime"].eq(regime).to_numpy()
        row = []
        for _, col, _ in specs[1:]:
            row.append(float(np.mean(df.loc[sub, col].to_numpy(float) < h0[sub])) if sub.sum() else np.nan)
        win_rows.append(row)
    win = np.array(win_rows, dtype=float)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(win, aspect="auto", vmin=0, vmax=1, cmap="RdYlGn")
    ax.set_yticks(np.arange(len(regimes)))
    ax.set_yticklabels(regimes)
    ax.set_xticks(np.arange(len(specs) - 1))
    ax.set_xticklabels([s[0] for s in specs[1:]], rotation=20, ha="right")
    for i in range(win.shape[0]):
        for j in range(win.shape[1]):
            ax.text(j, i, f"{100 * win[i, j]:.0f}%", ha="center", va="center", fontsize=8)
    ax.set_title("Taux de victoire contre H0 par regime")
    fig.colorbar(im, ax=ax, label="win rate")
    fig.tight_layout()
    fig.savefig(out / "winrate_by_regime.png", dpi=160)
    plt.close(fig)

    # 5) Selected shrinkage counts.
    if "selected_col" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        counts = df["selected_col"].value_counts().sort_index()
        counts.plot.bar(ax=ax, color="#4c78a8")
        ax.set_ylabel("nombre de puits")
        ax.set_title("Retrait choisi par le selecteur GR")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "selected_shrinkage_counts.png", dpi=160)
        plt.close(fig)

    lines = [
        "# Anchor residual kriging visuals",
        "",
        f"Source metrics: `{args.metrics}`",
        "",
        "| Model | Median RMSE | Mean RMSE | Win vs H0 |",
        "|---|---:|---:|---:|",
    ]
    for label, col, _ in specs:
        vals = finite(df[col])
        wins = int(np.sum(df[col].to_numpy(float) < df["rmse_hold"].to_numpy(float)))
        lines.append(f"| {label} | {np.nanmedian(vals):.3f} | {np.nanmean(vals):.3f} | {wins}/{len(df)} |")
    lines += [
        "",
        "Figures:",
        "- `model_rmse_boxplot.png`",
        "- `regime_median_rmse.png`",
        "- `gr_selector_gain_vs_h0.png`",
        "- `winrate_by_regime.png`",
        "- `selected_shrinkage_counts.png`",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[visuals] wrote {out}")


if __name__ == "__main__":
    main()
