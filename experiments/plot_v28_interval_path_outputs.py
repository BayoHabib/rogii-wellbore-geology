#!/usr/bin/env python3
"""Plot diagnostics for v28 anchored interval path outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def finite_rmse(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    if not np.any(m):
        return float("nan")
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))


def plot_well(df: pd.DataFrame, out_dir: Path) -> None:
    well = str(df["well"].iloc[0])
    md = df["MD"].to_numpy(dtype=float)
    true = df["TVT_true"].to_numpy(dtype=float)
    expected = df["TVT_pred_expected"].to_numpy(dtype=float)
    top = df["TVT_pred_top"].to_numpy(dtype=float)
    path = df["TVT_pred_path"].to_numpy(dtype=float)
    oracle = df["TVT_interval_mid_oracle"].to_numpy(dtype=float)
    true_i = df["true_interval"].to_numpy(dtype=float)
    top_i = df["pred_top_interval"].to_numpy(dtype=float)
    path_i = df["pred_path_interval"].to_numpy(dtype=float)
    covered = df["covered"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)

    axes[0].plot(md, true, color="black", lw=1.3, label="true")
    axes[0].plot(md, oracle, color="tab:green", lw=0.9, alpha=0.8, label="interval midpoint oracle")
    axes[0].plot(md, expected, color="tab:blue", lw=0.9, alpha=0.85, label="expected")
    axes[0].plot(md, top, color="tab:orange", lw=0.8, alpha=0.75, label="top")
    axes[0].plot(md, path, color="tab:red", lw=0.9, alpha=0.8, label="viterbi path")
    axes[0].set_ylabel("TVT")
    axes[0].set_title(
        f"{well} TVT decode | "
        f"expected={finite_rmse(true[covered], expected[covered]):.2f} ft, "
        f"path={finite_rmse(true[covered], path[covered]):.2f} ft, "
        f"oracle={finite_rmse(true[covered], oracle[covered]):.3f} ft"
    )
    axes[0].legend(loc="best", ncol=3, fontsize=8)

    axes[1].plot(md, true_i, color="black", lw=1.1, label="true interval")
    axes[1].plot(md, top_i, color="tab:orange", lw=0.8, alpha=0.8, label="top interval")
    axes[1].plot(md, path_i, color="tab:red", lw=0.9, alpha=0.8, label="path interval")
    axes[1].set_ylabel("interval id")
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(md, expected - true, color="tab:blue", lw=0.8, label="expected error")
    axes[2].plot(md, top - true, color="tab:orange", lw=0.7, alpha=0.8, label="top error")
    axes[2].plot(md, path - true, color="tab:red", lw=0.8, alpha=0.8, label="path error")
    axes[2].axhline(0, color="black", lw=0.7)
    axes[2].set_ylabel("TVT error")
    axes[2].legend(loc="best", fontsize=8)

    axes[3].plot(md, top_i - true_i, color="tab:orange", lw=0.8, alpha=0.8, label="top interval error")
    axes[3].plot(md, path_i - true_i, color="tab:red", lw=0.9, alpha=0.8, label="path interval error")
    axes[3].axhline(0, color="black", lw=0.7)
    axes[3].set_xlabel("MD")
    axes[3].set_ylabel("interval error")
    axes[3].legend(loc="best", fontsize=8)

    for ax in axes:
        ax.grid(True, alpha=0.18)

    fig.tight_layout()
    fig.savefig(out_dir / f"{well}_v28_smoke_diagnostics.png", dpi=150)
    plt.close(fig)


def plot_summary(pred: pd.DataFrame, per_well: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    cols = [
        ("rmse_expected", "expected"),
        ("rmse_top", "top"),
        ("rmse_path", "path"),
        ("rmse_interval_mid_oracle", "oracle"),
    ]
    vals = [float(per_well[c].mean()) for c, _ in cols]
    labels = [label for _, label in cols]
    axes[0].bar(labels, vals, color=["tab:blue", "tab:orange", "tab:red", "tab:green"])
    axes[0].set_ylabel("mean per-well RMSE ft")
    axes[0].set_title("Smoke RMSE")

    axes[1].scatter(per_well["rmse_expected"], per_well["rmse_path"], color="tab:purple")
    maxv = float(np.nanmax([per_well["rmse_expected"].max(), per_well["rmse_path"].max()]))
    axes[1].plot([0, maxv], [0, maxv], color="black", lw=0.8)
    axes[1].set_xlabel("expected RMSE")
    axes[1].set_ylabel("path RMSE")
    axes[1].set_title("Viterbi vs expectation")

    covered = pred["covered"].to_numpy(dtype=bool)
    err_expected = pred.loc[covered, "TVT_pred_expected"].to_numpy(float) - pred.loc[covered, "TVT_true"].to_numpy(float)
    err_path = pred.loc[covered, "TVT_pred_path"].to_numpy(float) - pred.loc[covered, "TVT_true"].to_numpy(float)
    axes[2].hist(err_expected, bins=80, alpha=0.65, label="expected", color="tab:blue")
    axes[2].hist(err_path, bins=80, alpha=0.45, label="path", color="tab:red")
    axes[2].set_xlabel("TVT error")
    axes[2].set_ylabel("rows")
    axes[2].set_title("Error distribution")
    axes[2].legend()

    int_err = pred.loc[covered, "pred_path_interval"].to_numpy(float) - pred.loc[covered, "true_interval"].to_numpy(float)
    axes[3].hist(int_err, bins=80, color="tab:red", alpha=0.75)
    axes[3].set_xlabel("path interval error")
    axes[3].set_ylabel("rows")
    axes[3].set_title("Path interval error")

    for ax in axes:
        ax.grid(True, alpha=0.18)
    fig.tight_layout()
    fig.savefig(out_dir / "v28_smoke_summary.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/v28_anchored_interval_path_model_smoke2")
    parser.add_argument("--max-wells", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    pred_path = run_dir / "oof_predictions.csv"
    per_well_path = run_dir / "per_well_metrics.csv"
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    if not per_well_path.exists():
        raise FileNotFoundError(per_well_path)

    pred = pd.read_csv(pred_path)
    per_well = pd.read_csv(per_well_path)
    out_dir = run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_summary(pred, per_well, out_dir)
    wells = list(pred["well"].drop_duplicates())
    if args.max_wells > 0:
        wells = wells[: args.max_wells]
    for well in wells:
        plot_well(pred[pred["well"] == well].copy(), out_dir)
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
