"""Generate a code-and-metrics audit report for GR segment matching.

This script does not train a model. It reads the outputs produced by
``audit_gr_segment_neighborhood_matching.py`` and creates:

* diagnostic figures,
* a Markdown audit report,
* a source snapshot of the audited script,
* a source index with line numbers for important functions.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = "outputs/audit_gr_segment_neighborhood_matching_5w"
DEFAULT_OUT_DIR = "outputs/audit_gr_segment_matching_code_audit"
DEFAULT_SOURCE = "experiments/audit_gr_segment_neighborhood_matching.py"


def finite(x: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return arr[np.isfinite(arr)]


def q(series: pd.Series, p: float) -> float:
    vals = finite(series)
    if len(vals) == 0:
        return float("nan")
    return float(np.percentile(vals, p))


def fmt(x: float, n: int = 3) -> str:
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{n}f}"


def read_inputs(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    point_path = input_dir / "point_level_segment_matching.csv.gz"
    top_path = input_dir / "top_segment_matches.csv.gz"
    summary_path = input_dir / "summary_segment_matching.csv"
    if not point_path.exists():
        raise FileNotFoundError(point_path)
    point = pd.read_csv(point_path)
    top = pd.read_csv(top_path) if top_path.exists() else pd.DataFrame()
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    return point, top, summary


def source_index(source_path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    text = source_path.read_text(encoding="utf-8").splitlines()
    pattern = re.compile(r"^(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
    for i, line in enumerate(text, start=1):
        m = pattern.match(line)
        if m:
            rows.append({"kind": m.group(1), "name": m.group(2), "line": i})
    return pd.DataFrame(rows)


def plot_filter_distributions(point: pd.DataFrame, fig_dir: Path) -> None:
    d = point[point["valid"].astype(bool)].copy()
    d["h_gr_width"] = d["h_gr_max"] - d["h_gr_min"]
    hit = d[d["compatible_true_hit"] == 1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    axes[0].hist(finite(d["h_gr_width"]), bins=50, color="tab:blue", alpha=0.85)
    axes[0].set_title("Horizontal GR envelope width")
    axes[0].set_xlabel("GR_h max - min")
    axes[0].set_ylabel("points")

    axes[1].hist(finite(d["compatible_count"]), bins=50, color="tab:orange", alpha=0.85)
    axes[1].set_title("Compatible typewell segment count")
    axes[1].set_xlabel("segments")

    axes[2].hist(finite(hit["compatible_true_component_width"]), bins=50, color="tab:green", alpha=0.85)
    axes[2].set_title("Width of compatible component containing true TVT")
    axes[2].set_xlabel("ft TVT")

    rank = finite(d["best_containing_rank"]).clip(max=250)
    axes[3].hist(rank, bins=50, color="tab:red", alpha=0.85)
    axes[3].set_title("Rank of best segment containing true TVT")
    axes[3].set_xlabel("rank, clipped at 250")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_filter_distribution.png", dpi=160)
    plt.close(fig)


def plot_confusion_scatter(point: pd.DataFrame, fig_dir: Path) -> None:
    d = point[point["valid"].astype(bool)].copy()
    d["h_gr_width"] = d["h_gr_max"] - d["h_gr_min"]
    d["subset"] = np.where(d["eval_mask"].astype(int) == 1, "eval", "known")
    sample = d.sample(min(len(d), 4000), random_state=42)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = np.where(sample["subset"].eq("eval"), "tab:blue", "tab:gray")
    axes[0].scatter(sample["h_gr_width"], sample["compatible_count"], s=8, c=colors, alpha=0.35)
    axes[0].set_xlabel("GR_h envelope width")
    axes[0].set_ylabel("compatible segments")
    axes[0].set_title("Wider GR_h envelope admits more candidates")

    hit = sample[sample["compatible_true_hit"] == 1]
    axes[1].scatter(
        hit["h_gr_width"],
        hit["compatible_true_component_width"],
        s=8,
        c=np.where(hit["subset"].eq("eval"), "tab:blue", "tab:gray"),
        alpha=0.35,
    )
    axes[1].set_xlabel("GR_h envelope width")
    axes[1].set_ylabel("true compatible component width")
    axes[1].set_title("True component inflation")

    axes[2].scatter(
        sample["best_containing_rank"].clip(upper=250),
        sample["compatible_true_component_width"].clip(upper=700),
        s=8,
        c=colors,
        alpha=0.35,
    )
    axes[2].set_xlabel("best true-containing rank, clipped")
    axes[2].set_ylabel("true component width, clipped")
    axes[2].set_title("Ranking and component width are separate failures")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_confusion_scatter.png", dpi=160)
    plt.close(fig)


def plot_topk_recall(point: pd.DataFrame, fig_dir: Path) -> None:
    d = point[point["valid"].astype(bool)].copy()
    top_cols = sorted(
        [c for c in d.columns if re.fullmatch(r"top\d+_hit", c)],
        key=lambda c: int(re.findall(r"\d+", c)[0]),
    )
    if not top_cols:
        return
    rows: list[dict[str, Any]] = []
    for subset, g in {
        "all": d,
        "known": d[d["eval_mask"].astype(int) == 0],
        "eval": d[d["eval_mask"].astype(int) == 1],
    }.items():
        if g.empty:
            continue
        for col in top_cols:
            k = int(re.findall(r"\d+", col)[0])
            rows.append({"subset": subset, "k": k, "recall": float(g[col].mean())})
    curve = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for subset, g in curve.groupby("subset"):
        ax.plot(g["k"], g["recall"], marker="o", lw=1.5, label=subset)
    ax.set_xscale("log")
    ax.set_xticks(sorted(curve["k"].unique()))
    ax.set_xticklabels([str(int(x)) for x in sorted(curve["k"].unique())])
    ax.set_ylim(0, 1)
    ax.set_xlabel("top-K scored typewell segments")
    ax.set_ylabel("recall of a segment containing true TVT")
    ax.set_title("Scored top-K recall")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "03_topk_recall.png", dpi=160)
    plt.close(fig)


def plot_score_components(top: pd.DataFrame, fig_dir: Path) -> None:
    if top.empty:
        return
    cols = ["mean_abs", "std_abs", "shape_dist", "deriv_dist", "score"]
    cols = [c for c in cols if c in top.columns]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 4.5))
    if len(cols) == 1:
        axes = [axes]
    labels = ["false", "true"]
    for ax, col in zip(axes, cols):
        data = [
            finite(top.loc[top["contains_true"].astype(int) == val, col])
            for val in [0, 1]
        ]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(col)
        ax.grid(alpha=0.25)
    fig.suptitle("Top-match score components by whether segment contains true TVT", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "04_top_score_components.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    if {"shape_dist", "mean_abs", "t_width", "contains_true"}.issubset(top.columns):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        colors = np.where(top["contains_true"].astype(int) == 1, "tab:green", "tab:red")
        sizes = 12 + 2 * top["t_width"].to_numpy(dtype=float)
        ax.scatter(top["shape_dist"], top["mean_abs"], s=sizes, c=colors, alpha=0.55)
        ax.set_xlabel("shape distance")
        ax.set_ylabel("absolute mean-GR difference")
        ax.set_title("False top matches can look close in GR-shape space")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "05_shape_vs_mean_top_matches.png", dpi=160)
        plt.close(fig)


def plot_example_traces(point: pd.DataFrame, fig_dir: Path) -> None:
    d = point[point["valid"].astype(bool)].copy()
    if d.empty:
        return
    wells = (
        d.groupby("well")["compatible_true_component_width"]
        .median()
        .sort_values(ascending=False)
        .head(3)
        .index.tolist()
    )
    for well in wells:
        g = d[d["well"] == well].sort_values("MD")
        fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True)
        axes[0].plot(g["MD"], g["TVT"], color="black", lw=0.8)
        axes[0].set_ylabel("TVT")
        axes[0].set_title(f"{well}: segment-match audit trace")
        axes[1].plot(g["MD"], g["GR"], color="0.35", lw=0.8)
        axes[1].set_ylabel("GR_h")
        axes[2].plot(g["MD"], g["h_gr_max"] - g["h_gr_min"], color="tab:blue", lw=0.8)
        axes[2].set_ylabel("GR width")
        axes[3].plot(g["MD"], g["compatible_true_component_width"], color="tab:orange", lw=0.8)
        axes[3].set_ylabel("true comp ft")
        axes[4].plot(g["MD"], g["best_containing_rank"], color="tab:red", lw=0.8)
        axes[4].set_yscale("log")
        axes[4].set_ylabel("rank")
        axes[4].set_xlabel("MD")
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / f"06_{well}_trace.png", dpi=150)
        plt.close(fig)


def write_report(
    out_dir: Path,
    input_dir: Path,
    source_path: Path,
    index: pd.DataFrame,
    point: pd.DataFrame,
    top: pd.DataFrame,
) -> None:
    d = point[point["valid"].astype(bool)].copy()
    d["h_gr_width"] = d["h_gr_max"] - d["h_gr_min"]
    eval_d = d[d["eval_mask"].astype(int) == 1]
    hit = eval_d[eval_d["compatible_true_hit"] == 1]
    top_eval = top.copy()

    def line_for(name: str) -> str:
        row = index[index["name"].eq(name)]
        if row.empty:
            return "?"
        return str(int(row.iloc[0]["line"]))

    top_contains_rate = float(top_eval["contains_true"].mean()) if not top_eval.empty and "contains_true" in top_eval else float("nan")
    report = f"""# GR Segment Matching Code Audit

Input run: `{input_dir.as_posix()}`

Audited source: `{source_path.as_posix()}`

Source snapshot: `{(out_dir / 'source_snapshot_audit_gr_segment_neighborhood_matching.py').as_posix()}`

## Pipeline Audited

1. `build_typewell_segments` line {line_for('build_typewell_segments')}
   builds overlapping typewell TVT segments at multiple widths and stores GR stats plus normalized shapes.
2. `score_one_horizontal_segment` line {line_for('score_one_horizontal_segment')}
   compares one horizontal GR neighborhood with every typewell segment.
3. `evaluate_point` line {line_for('evaluate_point')}
   thresholds compatible segments, merges intervals, computes top-K recall and true-segment rank.
4. `aggregate_points` line {line_for('aggregate_points')}
   summarizes all/known/eval metrics.
5. `self_test` line {line_for('self_test')}
   verifies interpolation, interval merge, envelope distance, and correlation-distance basics.

## Core Metrics On Eval

| metric | value |
|---|---:|
| points | {len(eval_d)} |
| compatible recall | {fmt(float(eval_d['compatible_true_hit'].mean()))} |
| compatible count median | {fmt(float(eval_d['compatible_count'].median()), 1)} |
| compatible total width median | {fmt(float(eval_d['compatible_total_width'].median()), 1)} ft |
| compatible component count median | {fmt(float(eval_d['compatible_component_count'].median()), 1)} |
| true compatible component width median | {fmt(float(hit['compatible_true_component_width'].median()), 1)} ft |
| true compatible component width p90 | {fmt(q(hit['compatible_true_component_width'], 90), 1)} ft |
| best true-containing rank median | {fmt(float(eval_d['best_containing_rank'].median()), 1)} |
| best true-containing rank p90 | {fmt(q(eval_d['best_containing_rank'], 90), 1)} |
| top-match contains-true rate in diagnostic top file | {fmt(top_contains_rate)} |

## Why The Filter Confuses Strongly

1. The horizontal GR envelope is too broad. On eval, median `GR_h max-min` is
   {fmt(float(eval_d['h_gr_width'].median()), 1)} API, with p90
   {fmt(q(eval_d['h_gr_width'], 90), 1)} API. A broad envelope overlaps many
   typewell intervals, so `envelope_dist = 0` stops being selective.

2. The typewell segment bank is highly redundant. Widths `2/4/8/16/32 ft` with
   a small center step create many overlapping segments. Neighboring compatible
   segments merge into large components even when individual segments are short.

3. Shape matching is normalized. It preserves local motif shape but loses
   absolute GR level. Absolute mean/std differences are present in the score,
   but the binary compatibility filter currently does not enforce a strict mean
   threshold.

4. GR is geologically repetitive. Many false typewell intervals have plausible
   envelopes and shapes. The correct segment often exists, but its rank is not
   reliably top-1 without context.

5. The current score is hand-weighted. The fixed weights are useful for auditing
   but not calibrated enough to be the final segment scorer.

## Figures

- `figures/01_filter_distribution.png`
- `figures/02_confusion_scatter.png`
- `figures/03_topk_recall.png`
- `figures/04_top_score_components.png`
- `figures/05_shape_vs_mean_top_matches.png`
- `figures/06_*_trace.png`

## Verdict

The code is aligned with the feasibility question:

`GR_h neighborhood -> search matching GR_t segments in typewell`.

It is not yet a precision candidate generator. The current binary compatible
filter is high-recall but low-precision. The next rigorous step is to replace
the hand score with a learned segment scorer trained on true-containing segments
versus hard negatives, and to evaluate top-K segment recall rather than all
threshold-compatible segments.
"""
    (out_dir / "code_audit_report.md").write_text(report, encoding="utf-8")


def run(input_dir: Path, out_dir: Path, source_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    point, top, _summary = read_inputs(input_dir)
    index = source_index(source_path)
    index.to_csv(out_dir / "source_index.csv", index=False)
    shutil.copy2(source_path, out_dir / "source_snapshot_audit_gr_segment_neighborhood_matching.py")

    plot_filter_distributions(point, fig_dir)
    plot_confusion_scatter(point, fig_dir)
    plot_topk_recall(point, fig_dir)
    plot_score_components(top, fig_dir)
    plot_example_traces(point, fig_dir)
    write_report(out_dir, input_dir, source_path, index, point, top)

    d = point[point["valid"].astype(bool)].copy()
    eval_d = d[d["eval_mask"].astype(int) == 1]
    hit = eval_d[eval_d["compatible_true_hit"] == 1]
    print(f"[audit] wrote {out_dir}")
    print(f"[audit] source snapshot: {out_dir / 'source_snapshot_audit_gr_segment_neighborhood_matching.py'}")
    print(f"[audit] report: {out_dir / 'code_audit_report.md'}")
    print(
        "[audit] eval "
        f"recall={eval_d['compatible_true_hit'].mean():.3f} "
        f"candidate_count_med={eval_d['compatible_count'].median():.1f} "
        f"true_component_width_med={hit['compatible_true_component_width'].median():.1f}ft "
        f"rank_med={eval_d['best_containing_rank'].median():.1f}"
    )


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=Path(DEFAULT_INPUT_DIR))
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    ap.add_argument("--source", type=Path, default=Path(DEFAULT_SOURCE))
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(args.input_dir, args.out_dir, args.source)


if __name__ == "__main__":
    main()
