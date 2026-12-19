#!/usr/bin/env python3
"""Visualize candidate matcher behavior across TVT regimes.

This script uses the post-hoc audit table produced by
``analyze_tvt_candidate_matcher_errors.py``.  It does not need the full NPZ
dataset; it focuses on trajectory-level behavior after candidate scoring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def sign_turns(values: np.ndarray, eps: float = 0.5) -> int:
    d = np.diff(values)
    s = np.sign(d)
    s[np.abs(d) <= eps] = 0
    s = s[s != 0]
    if len(s) < 2:
        return 0
    return int(np.sum(s[1:] != s[:-1]))


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.nanstd(x) < 1e-6 or np.nanstd(y) < 1e-6:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def characterize_wells(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for well_id, g in df.groupby("well_id"):
        g = g.sort_values("md")
        if len(g) < 8:
            continue
        md = g["md"].to_numpy(np.float64)
        delta = (g["true_tvt"] - g["anchor_tvt"]).to_numpy(np.float64)
        anchor_err = np.abs(delta)
        rows.append(
            {
                "well_id": well_id,
                "n": int(len(g)),
                "md_min": float(md.min()),
                "md_max": float(md.max()),
                "future_md_span": float(md.max() - md.min()),
                "delta_start": float(delta[0]),
                "delta_end": float(delta[-1]),
                "delta_net": float(delta[-1] - delta[0]),
                "delta_range": float(delta.max() - delta.min()),
                "delta_std": float(delta.std()),
                "trend_corr": safe_corr(md, delta),
                "turns": sign_turns(delta),
                "anchor_rmse": float(np.sqrt(np.mean(anchor_err * anchor_err))),
                "argmax_rmse": float(np.sqrt(np.mean(np.square(g["pred_error_ft"])))),
                "expected_t2_rmse": float(np.sqrt(np.mean(np.square(g["expected_error_ft_t2"])))),
                "weighted_median_t2_rmse": float(
                    np.sqrt(np.mean(np.square(g["weighted_median_error_ft_t2"])))
                ),
                "mean_uncertainty_t2": float(g["expected_std_ft_t2"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["regime"] = "mixed"
    stable = (out["delta_range"] <= 12.0) & (out["anchor_rmse"] <= 8.0)
    drift_up = (out["delta_end"] >= 20.0) & (out["trend_corr"] >= 0.55) & (out["turns"] <= 2)
    drift_down = (out["delta_end"] <= -20.0) & (out["trend_corr"] <= -0.55) & (out["turns"] <= 2)
    oscillatory = (out["delta_range"] >= 25.0) & (out["turns"] >= 3)
    out.loc[stable, "regime"] = "stable"
    out.loc[drift_up, "regime"] = "drift_up"
    out.loc[drift_down, "regime"] = "drift_down"
    out.loc[oscillatory, "regime"] = "oscillatory"
    return out.sort_values(["regime", "delta_range", "n"], ascending=[True, False, False])


def select_examples(well_summary: pd.DataFrame, per_regime: int) -> pd.DataFrame:
    chosen = []
    for regime in ["stable", "drift_up", "drift_down", "oscillatory", "mixed"]:
        sub = well_summary[well_summary["regime"] == regime].copy()
        if sub.empty:
            continue
        if regime == "stable":
            sub = sub.sort_values(["n", "expected_t2_rmse"], ascending=[False, True])
        elif regime == "oscillatory":
            sub = sub.sort_values(["turns", "delta_range", "n"], ascending=[False, False, False])
        elif regime.startswith("drift"):
            sub = sub.sort_values(["delta_range", "n"], ascending=[False, False])
        else:
            sub = sub.sort_values(["delta_range", "n"], ascending=[False, False])
        chosen.append(sub.head(per_regime))
    if not chosen:
        return pd.DataFrame()
    return pd.concat(chosen, ignore_index=True)


def plot_well(df: pd.DataFrame, summary_row: pd.Series, out_path: Path) -> None:
    well_id = str(summary_row["well_id"])
    g = df[df["well_id"].astype(str) == well_id].sort_values("md").copy()
    md = g["md"].to_numpy()
    true = g["true_tvt"].to_numpy()
    anchor = g["anchor_tvt"].to_numpy()
    pred = g["pred_tvt"].to_numpy()
    expected = g["expected_tvt_t2"].to_numpy()
    median = g["weighted_median_tvt_t2"].to_numpy()

    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True)

    ax[0].plot(md, true, color="black", lw=2.0, label="true TVT")
    ax[0].plot(md, anchor, color="#1f77b4", lw=1.6, ls="--", label="anchor H0")
    ax[0].plot(md, pred, color="#d62728", lw=1.1, alpha=0.75, label="argmax")
    ax[0].plot(md, expected, color="#2ca02c", lw=1.8, label="expected t=2")
    ax[0].plot(md, median, color="#9467bd", lw=1.5, label="weighted median t=2")
    ax[0].set_ylabel("TVT")
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].grid(alpha=0.2)

    ax[1].plot(md, true - anchor, color="black", lw=1.8, label="true - anchor")
    ax[1].plot(md, expected - anchor, color="#2ca02c", lw=1.5, label="expected - anchor")
    ax[1].plot(md, median - anchor, color="#9467bd", lw=1.3, label="median - anchor")
    ax[1].axhline(0.0, color="#1f77b4", lw=1.0, ls="--")
    ax[1].set_ylabel("Delta TVT")
    ax[1].legend(ncol=3, fontsize=8)
    ax[1].grid(alpha=0.2)

    anchor_err = np.abs(anchor - true)
    ax[2].plot(md, g["pred_error_ft"], color="#d62728", lw=1.1, label="argmax error")
    ax[2].plot(md, g["expected_error_ft_t2"], color="#2ca02c", lw=1.6, label="expected error")
    ax[2].plot(md, g["weighted_median_error_ft_t2"], color="#9467bd", lw=1.3, label="median error")
    ax[2].plot(md, anchor_err, color="#1f77b4", lw=1.1, ls="--", label="anchor error")
    ax[2].set_ylabel("|error| ft")
    ax[2].legend(ncol=4, fontsize=8)
    ax[2].grid(alpha=0.2)

    ax[3].fill_between(md, 0, g["expected_std_ft_t2"], color="#2ca02c", alpha=0.25, label="expected std t=2")
    ax[3].plot(md, g["pred_prob"], color="#ff7f0e", lw=1.2, label="top probability")
    ax[3].plot(md, g["score_gap_pred_pos"], color="#7f7f7f", lw=1.0, label="score gap pred-pos")
    ax[3].set_ylabel("belief")
    ax[3].set_xlabel("MD")
    ax[3].legend(ncol=3, fontsize=8)
    ax[3].grid(alpha=0.2)

    title = (
        f"{well_id} | {summary_row['regime']} | n={int(summary_row['n'])} | "
        f"range={summary_row['delta_range']:.1f} ft | turns={int(summary_row['turns'])} | "
        f"argmax RMSE={summary_row['argmax_rmse']:.1f} | expected RMSE={summary_row['expected_t2_rmse']:.1f}"
    )
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_index(selected: pd.DataFrame, out_dir: Path) -> None:
    lines = ["# Candidate Matcher Regime Visualizations", ""]
    for _, row in selected.iterrows():
        name = f"{row['regime']}_{row['well_id']}.png"
        lines.append(
            f"- `{row['regime']}` `{row['well_id']}`: delta_range={row['delta_range']:.2f}, "
            f"turns={int(row['turns'])}, argmax_rmse={row['argmax_rmse']:.2f}, "
            f"expected_t2_rmse={row['expected_t2_rmse']:.2f} -> `{name}`"
        )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("outputs/tvt_candidate_matcher_v2_no_raw_hard_error_audit"),
    )
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_candidate_matcher_v2_regime_visuals"))
    p.add_argument("--per-regime", type=int, default=3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.audit_dir / "query_error_table.csv")
    summary = characterize_wells(df)
    summary.to_csv(args.out_dir / "well_regime_summary.csv", index=False)
    selected = select_examples(summary, args.per_regime)
    selected.to_csv(args.out_dir / "selected_wells.csv", index=False)

    for _, row in selected.iterrows():
        safe_well = str(row["well_id"]).replace("/", "_").replace("\\", "_")
        out_path = args.out_dir / f"{row['regime']}_{safe_well}.png"
        plot_well(df, row, out_path)
    write_index(selected, args.out_dir)
    print(json.dumps({"out_dir": str(args.out_dir), "selected": int(len(selected))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
