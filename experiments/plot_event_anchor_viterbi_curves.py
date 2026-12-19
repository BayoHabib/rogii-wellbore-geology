#!/usr/bin/env python3
"""Plot diagnostic TVT curves for the event-anchor Viterbi decoder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.table_store import read_table  # noqa: E402


def slug(text: str) -> str:
    keep = []
    for ch in str(text):
        keep.append(ch if ch.isalnum() or ch in "-_." else "_")
    return "".join(keep).strip("_")


def build_metric_table(metrics: pd.DataFrame, baseline: str, method: str) -> pd.DataFrame:
    wide = metrics.pivot(index="well_id", columns="method", values="rmse")
    if baseline not in wide.columns:
        raise ValueError(f"baseline method not found: {baseline}")
    if method not in wide.columns:
        raise ValueError(f"Viterbi method not found: {method}")
    out = wide[[baseline, method]].dropna().copy()
    out = out.rename(columns={baseline: "baseline_rmse", method: "method_rmse"})
    out["gain_rmse"] = out["baseline_rmse"] - out["method_rmse"]
    return out.reset_index()


def select_wells(metric_table: pd.DataFrame, top_n: int) -> pd.DataFrame:
    frames = []
    specs = [
        ("best_gain", metric_table.sort_values("gain_rmse", ascending=False).head(top_n)),
        ("worst_loss", metric_table.sort_values("gain_rmse", ascending=True).head(top_n)),
        (
            "hard_best_gain",
            metric_table[metric_table["baseline_rmse"] > 20.0]
            .sort_values("gain_rmse", ascending=False)
            .head(top_n),
        ),
        (
            "hard_worst_loss",
            metric_table[metric_table["baseline_rmse"] > 20.0]
            .sort_values("gain_rmse", ascending=True)
            .head(top_n),
        ),
    ]
    for category, df in specs:
        d = df.copy()
        d["category"] = category
        frames.append(d)
    selected = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    selected = selected.drop_duplicates(["category", "well_id"]).reset_index(drop=True)
    return selected


def first_eval_md(g: pd.DataFrame) -> float | None:
    if "eval_mask" not in g.columns:
        return None
    m = g["eval_mask"].astype(bool).to_numpy()
    if not m.any():
        return None
    return float(g.loc[m, "MD"].iloc[0])


def plot_category(
    line: pd.DataFrame,
    anchors: pd.DataFrame,
    selected: pd.DataFrame,
    category: str,
    baseline: str,
    method: str,
    out_dir: Path,
) -> Path | None:
    rows = selected[selected["category"] == category].copy()
    if len(rows) == 0:
        return None
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(16, max(3.2 * n, 5.5)), squeeze=False, sharex=False)
    for r, rec in enumerate(rows.itertuples(index=False)):
        well = str(rec.well_id)
        g = line[line["well_id"].astype(str) == well].sort_values("MD")
        if len(g) == 0:
            continue
        md = g["MD"].to_numpy(float)
        y = pd.to_numeric(g.get("TVT_true"), errors="coerce").to_numpy(float)
        base = pd.to_numeric(g[baseline], errors="coerce").to_numpy(float)
        pred = pd.to_numeric(g[method], errors="coerce").to_numpy(float)
        tvt_input = pd.to_numeric(g.get("TVT_input"), errors="coerce").to_numpy(float) if "TVT_input" in g.columns else np.full(len(g), np.nan)
        eval_mask = g["eval_mask"].astype(bool).to_numpy() if "eval_mask" in g.columns else np.isfinite(y)

        ax = axes[r, 0]
        ax.plot(md, y, color="black", linewidth=1.4, label="TVT true")
        ax.plot(md, base, color="#777777", linewidth=1.0, linestyle="--", label="anchor hold")
        ax.plot(md, pred, color="#1f77b4", linewidth=1.2, label="Viterbi")
        if np.isfinite(tvt_input).any():
            ax.scatter(md[np.isfinite(tvt_input)], tvt_input[np.isfinite(tvt_input)], s=4, color="#2ca02c", alpha=0.8, label="TVT input")
        ev_md = first_eval_md(g)
        if ev_md is not None:
            ax.axvline(ev_md, color="#aa0000", linewidth=0.8, alpha=0.7)
        if len(anchors):
            a = anchors[(anchors["well_id"].astype(str) == well) & (pd.to_numeric(anchors["candidate_rank"], errors="coerce") == 1)].copy()
            if len(a):
                ax.scatter(
                    pd.to_numeric(a["anchor_md"], errors="coerce"),
                    pd.to_numeric(a["anchor_tvt"], errors="coerce"),
                    s=24,
                    marker="x",
                    color="#ff7f0e",
                    linewidths=1.0,
                    label="event anchor top1",
                )
        ax.set_title(
            f"{well} | base {rec.baseline_rmse:.2f} | vit {rec.method_rmse:.2f} | gain {rec.gain_rmse:+.2f}",
            fontsize=10,
        )
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.25)
        if r == 0:
            ax.legend(loc="best", fontsize=8)

        ax2 = axes[r, 1]
        err_base = base - y
        err_pred = pred - y
        ax2.axhline(0.0, color="black", linewidth=0.8)
        ax2.plot(md[eval_mask], err_base[eval_mask], color="#777777", linewidth=1.0, linestyle="--", label="anchor error")
        ax2.plot(md[eval_mask], err_pred[eval_mask], color="#1f77b4", linewidth=1.1, label="Viterbi error")
        if ev_md is not None:
            ax2.axvline(ev_md, color="#aa0000", linewidth=0.8, alpha=0.7)
        ax2.set_title("eval-zone error", fontsize=10)
        ax2.set_ylabel("pred - true")
        ax2.grid(alpha=0.25)
        if r == 0:
            ax2.legend(loc="best", fontsize=8)
    axes[-1, 0].set_xlabel("MD")
    axes[-1, 1].set_xlabel("MD")
    fig.suptitle(category, fontsize=14, y=0.995)
    fig.tight_layout()
    out_path = out_dir / f"curves_{slug(category)}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_scatter(metric_table: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    x = metric_table["baseline_rmse"].to_numpy(float)
    y = metric_table["method_rmse"].to_numpy(float)
    ax.scatter(x, y, s=14, alpha=0.55)
    lim = float(np.nanmax([x.max(), y.max(), 5.0]))
    ax.plot([0, lim], [0, lim], color="black", linewidth=1.0)
    ax.set_xlabel("anchor_hold RMSE")
    ax.set_ylabel("Viterbi RMSE")
    ax.set_title("Per-well RMSE: Viterbi vs anchor_hold")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = out_dir / "rmse_scatter_viterbi_vs_anchor.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_gain_hist(metric_table: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    gain = metric_table["gain_rmse"].to_numpy(float)
    ax.hist(gain[np.isfinite(gain)], bins=60, color="#1f77b4", alpha=0.8)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("RMSE gain = anchor_hold - Viterbi")
    ax.set_ylabel("wells")
    ax.set_title("Distribution of per-well Viterbi gain")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = out_dir / "gain_histogram.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line-predictions", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--anchors", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--method", default="pred_event_viterbi_ew10p0_bw0p0_ts2p0_clip10")
    ap.add_argument("--baseline", default="pred_anchor_hold")
    ap.add_argument("--top-n", type=int, default=6)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[plot] reading line predictions: {args.line_predictions}", flush=True)
    line = read_table(args.line_predictions)
    metrics = pd.read_csv(args.metrics)
    anchors = read_table(args.anchors) if args.anchors is not None and args.anchors.exists() else pd.DataFrame()

    table = build_metric_table(metrics, args.baseline, args.method)
    selected = select_wells(table, int(args.top_n))
    selected.to_csv(args.out_dir / "selected_curve_wells.csv", index=False)
    table.to_csv(args.out_dir / "per_well_gain_table.csv", index=False)

    paths = [
        plot_scatter(table, args.out_dir),
        plot_gain_hist(table, args.out_dir),
    ]
    for category in selected["category"].drop_duplicates().tolist():
        p = plot_category(line, anchors, selected, category, args.baseline, args.method, args.out_dir)
        if p is not None:
            paths.append(p)
    payload = {
        "method": args.method,
        "baseline": args.baseline,
        "n_wells": int(len(table)),
        "mean_gain": float(table["gain_rmse"].mean()),
        "median_gain": float(table["gain_rmse"].median()),
        "improved_frac": float((table["gain_rmse"] > 0).mean()),
        "figures": [str(p) for p in paths],
    }
    with open(args.out_dir / "plot_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
