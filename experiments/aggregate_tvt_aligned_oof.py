#!/usr/bin/env python3
"""Aggregate the five aligned dense-TCN OOF folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(error: np.ndarray) -> float:
    error = np.asarray(error, dtype=float)
    return float(np.sqrt(np.mean(error * error)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_hierarchical_well_attention_aligned_tcn_oof_v11"))
    args = parser.parse_args()

    summaries = []
    predictions = []
    for fold in range(5):
        fold_dir = args.outputs_root / f"tvt_hierarchical_well_attention_aligned_tcn_fold{fold}_v11"
        summary = pd.read_csv(fold_dir / "summary.csv")
        summary.insert(0, "fold", fold)
        summaries.append(summary)
        prediction = pd.read_csv(fold_dir / "predictions.csv")
        prediction.insert(0, "fold", fold)
        predictions.append(prediction)

    summary = pd.concat(summaries, ignore_index=True)
    prediction = pd.concat(predictions, ignore_index=True)
    if summary["well"].duplicated().any():
        duplicates = summary.loc[summary["well"].duplicated(), "well"].tolist()
        raise RuntimeError(f"Wells occur in multiple validation folds: {duplicates[:10]}")
    if prediction.groupby("well")["fold"].nunique().max() != 1:
        raise RuntimeError("At least one well has predictions in multiple folds")

    fold_metrics = summary.groupby("fold").agg(
        wells=("well", "size"),
        hold_mean=("rmse_hold", "mean"),
        pred_mean=("rmse_pred", "mean"),
        pred_median=("rmse_pred", "median"),
        sign_accuracy=("sign_accuracy", "mean"),
    )
    fold_metrics["win_rate"] = summary.assign(win=summary["gain"] > 0).groupby("fold")["win"].mean()
    fold_metrics = fold_metrics.reset_index()

    point_error = prediction["TVT_pred"].to_numpy(float) - prediction["TVT"].to_numpy(float)
    hold_error = prediction["TVT_hold"].to_numpy(float) - prediction["TVT"].to_numpy(float)
    gains = summary["gain"].to_numpy(float)
    rng = np.random.default_rng(0)
    bootstrap = gains[rng.integers(0, len(gains), size=(20000, len(gains)))].mean(axis=1)

    report = [
        "# Aligned dense-TCN five-fold OOF v11",
        "",
        f"wells={len(summary)} points={len(prediction)}",
        f"macro_hold_rmse={summary['rmse_hold'].mean():.3f}",
        f"macro_pred_rmse={summary['rmse_pred'].mean():.3f}",
        f"macro_pred_median={summary['rmse_pred'].median():.3f}",
        f"point_hold_rmse={rmse(hold_error):.3f}",
        f"point_pred_rmse={rmse(point_error):.3f}",
        f"win_rate={float((summary['gain'] > 0).mean()):.3f}",
        f"sign_accuracy={summary['sign_accuracy'].mean():.3f}",
        f"mean_gain={summary['gain'].mean():.3f}",
        f"mean_gain_bootstrap_95=[{np.percentile(bootstrap, 2.5):.3f}, {np.percentile(bootstrap, 97.5):.3f}]",
        "",
        fold_metrics.round(3).to_string(index=False),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "summary_all_folds.csv", index=False)
    fold_metrics.to_csv(args.out_dir / "metrics_by_fold.csv", index=False)
    (args.out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"[aggregate] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
