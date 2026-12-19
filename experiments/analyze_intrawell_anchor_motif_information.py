#!/usr/bin/env python3
"""Quantify intra-well GR information for anchor-near vs anchor-far regimes.

For each well, the geological context is kept local:

1. Build an anchor motif dictionary from rows where TVT_input is finite.
2. Scan the eval interval with local GR windows.
3. Measure how similar each eval motif is to the anchor dictionary.
4. Compare near-anchor points against far-anchor points inside the same well.

This avoids treating "near anchor" as a global GR pattern.  A point is
near/far by TVT_true - TVT_anchor, but its explanatory signal is measured
relative to motifs from the same well.
"""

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
sys.path.insert(0, str(ROOT / "runpod_stage_hiformer"))
from train_hiformer_gr_typewell_oof import list_wells, load_well  # noqa: E402


def interp_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    idx = np.arange(len(x))
    m = np.isfinite(x)
    if int(m.sum()) == 0:
        return np.zeros_like(x)
    if int(m.sum()) == 1:
        return np.full_like(x, float(x[m][0]))
    return np.interp(idx, idx[m], x[m])


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    scale = scale if np.isfinite(scale) and scale > 1e-9 else 1.0
    return (x - med) / scale


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y[m] - yhat[m]) ** 2)))


def rolling_mean_abs(x: np.ndarray, radius: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = pd.Series(x)
    return s.rolling(2 * radius + 1, center=True, min_periods=max(3, radius // 2)).mean().to_numpy()


def rolling_std(x: np.ndarray, radius: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = pd.Series(x)
    return s.rolling(2 * radius + 1, center=True, min_periods=max(3, radius // 2)).std().to_numpy()


def rolling_range(x: np.ndarray, radius: int) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=np.float64))
    win = 2 * radius + 1
    return (
        s.rolling(win, center=True, min_periods=max(3, radius // 2)).max()
        - s.rolling(win, center=True, min_periods=max(3, radius // 2)).min()
    ).to_numpy()


def window_vector(x: np.ndarray, center: int, radius: int) -> np.ndarray | None:
    lo = center - radius
    hi = center + radius + 1
    if lo < 0 or hi > len(x):
        return None
    v = np.asarray(x[lo:hi], dtype=np.float64)
    if not np.isfinite(v).all():
        return None
    v = v - float(v.mean())
    sd = float(v.std())
    if sd < 1e-8:
        return None
    return v / sd


def build_anchor_dictionary(
    gr_z: np.ndarray,
    known_mask: np.ndarray,
    radius: int,
    stride: int,
    max_refs: int,
) -> np.ndarray:
    centers = np.flatnonzero(known_mask)
    refs = []
    for c in centers[:: max(1, stride)]:
        v = window_vector(gr_z, int(c), radius)
        if v is not None:
            refs.append(v)
    if len(refs) == 0:
        return np.zeros((0, 2 * radius + 1), dtype=np.float32)
    refs_arr = np.stack(refs).astype(np.float32)
    if len(refs_arr) > max_refs:
        idx = np.linspace(0, len(refs_arr) - 1, max_refs).astype(int)
        refs_arr = refs_arr[idx]
    return refs_arr


def max_anchor_corr(gr_z: np.ndarray, eval_centers: np.ndarray, refs: np.ndarray, radius: int) -> np.ndarray:
    out = np.full(len(eval_centers), np.nan, dtype=np.float32)
    if len(refs) == 0:
        return out
    denom = float(2 * radius + 1)
    for i, c in enumerate(eval_centers):
        v = window_vector(gr_z, int(c), radius)
        if v is None:
            continue
        out[i] = float(np.max(refs @ v.astype(np.float32) / denom))
    return out


def rank_auc(score: np.ndarray, y: np.ndarray) -> float:
    """AUC for y=1 using only numpy, returns nan if one class missing."""
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    m = np.isfinite(score)
    score = score[m]
    y = y[m]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # Average ties.
    s_sorted = score[order]
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and s_sorted[end] == s_sorted[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    rank_sum_pos = float(ranks[y == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def summarize_well(
    w: dict,
    radius: int,
    stride: int,
    max_refs: int,
    near_ft: float,
    far_ft: float,
    eval_stride: int,
) -> tuple[dict, pd.DataFrame]:
    gr = interp_nan(w["horizontal_x"][0].astype(np.float64))
    gr_z = robust_z(gr)
    tvt = w["true_tvt"].astype(np.float64)
    anchor = w["anchor_tvt"].astype(np.float64)
    delta = tvt - anchor
    known = np.isfinite(w.get("tvt_input", np.full(len(tvt), np.nan))) & np.isfinite(gr) & np.isfinite(tvt)
    # load_well does not expose tvt_input, but horizontal_x channel 3 is the finite TVT_input flag.
    if "tvt_input" not in w:
        known = (w["horizontal_x"][3] > 0.5) & np.isfinite(gr) & np.isfinite(tvt)
    eval_mask = w["eval_mask"].astype(bool) & np.isfinite(gr) & np.isfinite(tvt) & np.isfinite(anchor)
    centers = np.flatnonzero(eval_mask)
    centers = centers[:: max(1, eval_stride)]
    refs = build_anchor_dictionary(gr_z, known, radius=radius, stride=stride, max_refs=max_refs)
    corr = max_anchor_corr(gr_z, centers, refs, radius=radius)

    dmd = np.gradient(w["md"].astype(np.float64))
    dmd = np.where(np.abs(dmd) < 1e-6, 1.0, dmd)
    grad = np.gradient(gr_z) / dmd
    curv = np.gradient(grad) / dmd
    local_std = rolling_std(gr_z, radius)
    local_range = rolling_range(gr_z, radius)
    local_grad = rolling_mean_abs(np.abs(grad), radius)
    local_curv = rolling_mean_abs(np.abs(curv), radius)

    rows = pd.DataFrame(
        {
            "well": w["well"],
            "idx": centers,
            "MD": w["md"][centers],
            "GR": gr[centers],
            "delta": delta[centers],
            "abs_delta": np.abs(delta[centers]),
            "near_anchor": np.abs(delta[centers]) <= near_ft,
            "far_anchor": np.abs(delta[centers]) >= far_ft,
            "anchor_motif_corr": corr,
            "local_gr_std": local_std[centers],
            "local_gr_range": local_range[centers],
            "local_grad_energy": local_grad[centers],
            "local_curv_energy": local_curv[centers],
        }
    )
    near = rows["near_anchor"].to_numpy(bool)
    far = rows["far_anchor"].to_numpy(bool)
    cmp_mask = near | far
    y_near = near[cmp_mask].astype(np.int64)
    summary = {
        "well": w["well"],
        "n_eval": int(len(rows)),
        "n_known_anchor": int(known.sum()),
        "n_refs": int(len(refs)),
        "anchor_rmse": rmse(tvt[eval_mask], anchor[eval_mask]),
        "near_frac": float(near.mean()) if len(rows) else float("nan"),
        "far_frac": float(far.mean()) if len(rows) else float("nan"),
        "delta_abs_p95": float(np.nanquantile(np.abs(delta[eval_mask]), 0.95)) if int(eval_mask.sum()) else float("nan"),
        "delta_sign_changes": int(np.sum(np.diff(np.sign(np.where(np.abs(delta[eval_mask]) <= near_ft, 0, delta[eval_mask]))) != 0))
        if int(eval_mask.sum()) > 1
        else 0,
        "corr_near_mean": float(rows.loc[near, "anchor_motif_corr"].mean()) if int(near.sum()) else float("nan"),
        "corr_far_mean": float(rows.loc[far, "anchor_motif_corr"].mean()) if int(far.sum()) else float("nan"),
        "corr_near_minus_far": float(rows.loc[near, "anchor_motif_corr"].mean() - rows.loc[far, "anchor_motif_corr"].mean())
        if int(near.sum()) and int(far.sum())
        else float("nan"),
        "auc_corr_near_vs_far": rank_auc(rows.loc[cmp_mask, "anchor_motif_corr"].to_numpy(), y_near),
        "auc_local_std_near_vs_far": rank_auc(-rows.loc[cmp_mask, "local_gr_std"].to_numpy(), y_near),
        "auc_grad_energy_near_vs_far": rank_auc(-rows.loc[cmp_mask, "local_grad_energy"].to_numpy(), y_near),
    }
    return summary, rows


def plot_well(rows: pd.DataFrame, summary: pd.Series, out_path: Path) -> None:
    if len(rows) == 0:
        return
    md = rows["MD"].to_numpy()
    delta = rows["delta"].to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True, constrained_layout=True)
    sc = axes[0].scatter(md, rows["GR"], c=delta, s=5, cmap="coolwarm", vmin=-30, vmax=30)
    fig.colorbar(sc, ax=axes[0], label="TVT-anchor")
    axes[0].set_ylabel("GR_h")
    axes[0].set_title(
        f"{summary.well} | RMSE={summary.anchor_rmse:.2f} near={summary.near_frac:.2f} "
        f"corr gap={summary.corr_near_minus_far:.3f} AUC={summary.auc_corr_near_vs_far:.2f}"
    )
    axes[1].axhline(0, color="0.3", lw=0.8)
    axes[1].fill_between(md, -2, 2, color="#72b7b2", alpha=0.18, label="near +/-2ft")
    axes[1].plot(md, delta, color="black", lw=1.0)
    axes[1].set_ylabel("TVT-anchor")
    axes[1].legend(loc="best")
    axes[2].plot(md, rows["anchor_motif_corr"], color="#4c78a8", lw=0.9, label="max corr to anchor motifs")
    axes[2].set_ylabel("motif corr")
    axes[2].legend(loc="best")
    axes[3].plot(md, rows["local_grad_energy"], color="#e45756", lw=0.8, label="local |dGR/dMD|")
    axes[3].plot(md, rows["local_gr_std"], color="#54a24b", lw=0.8, alpha=0.8, label="local GR std")
    axes[3].set_ylabel("local features")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/rogii-wellbore-geology-prediction"))
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/intrawell_anchor_motif_information"))
    ap.add_argument("--radius", type=int, default=32)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--eval-stride", type=int, default=4)
    ap.add_argument("--max-refs", type=int, default=256)
    ap.add_argument("--near-ft", type=float, default=2.0)
    ap.add_argument("--far-ft", type=float, default=8.0)
    ap.add_argument("--n-examples", type=int, default=8)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir and str(args.cache_dir) else None

    summaries = []
    row_samples = []
    wells = list_wells(args.data_dir, "train")
    for i, well in enumerate(wells, 1):
        w = load_well(args.data_dir, well, "train", cache_dir)
        summary, rows = summarize_well(
            w,
            args.radius,
            args.stride,
            args.max_refs,
            args.near_ft,
            args.far_ft,
            args.eval_stride,
        )
        summaries.append(summary)
        if i % 100 == 0:
            print(f"processed {i}/{len(wells)}", flush=True)
    stats = pd.DataFrame(summaries)
    stats.to_csv(args.out_dir / "per_well_intrawell_motif_metrics.csv", index=False)

    valid_auc = stats["auc_corr_near_vs_far"].replace([np.inf, -np.inf], np.nan).dropna()
    report = {
        "n_wells": int(len(stats)),
        "n_wells_with_near_far_auc": int(len(valid_auc)),
        "median_auc_corr_near_vs_far": float(valid_auc.median()) if len(valid_auc) else float("nan"),
        "mean_auc_corr_near_vs_far": float(valid_auc.mean()) if len(valid_auc) else float("nan"),
        "median_corr_gap_near_minus_far": float(stats["corr_near_minus_far"].median(skipna=True)),
        "radius": args.radius,
        "near_ft": args.near_ft,
        "far_ft": args.far_ft,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    axes[0].hist(valid_auc, bins=30, color="0.35")
    axes[0].axvline(0.5, color="red", lw=1)
    axes[0].set_title("Within-well AUC: anchor motif corr predicts near")
    axes[0].set_xlabel("AUC")
    axes[1].scatter(stats["anchor_rmse"], stats["corr_near_minus_far"], c=stats["near_frac"], cmap="viridis", s=18)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_xlabel("anchor RMSE")
    axes[1].set_ylabel("corr near - corr far")
    axes[1].set_title("Contextual motif separation")
    axes[2].scatter(stats["anchor_rmse"], stats["auc_corr_near_vs_far"], c=stats["delta_sign_changes"], cmap="magma", s=18)
    axes[2].axhline(0.5, color="black", lw=1)
    axes[2].set_xlabel("anchor RMSE")
    axes[2].set_ylabel("AUC")
    axes[2].set_title("Separation vs difficulty")
    fig.savefig(args.out_dir / "intrawell_motif_auc_summary.png", dpi=170)
    plt.close(fig)

    picks = pd.concat(
        [
            stats.sort_values("anchor_rmse").head(args.n_examples),
            stats.sort_values("auc_corr_near_vs_far", ascending=False).head(args.n_examples),
            stats.sort_values("auc_corr_near_vs_far", ascending=True).head(args.n_examples),
            stats.sort_values("anchor_rmse", ascending=False).head(args.n_examples),
        ],
        ignore_index=True,
    ).drop_duplicates("well")
    for _, r in picks.iterrows():
        w = load_well(args.data_dir, str(r["well"]), "train", cache_dir)
        _, rows = summarize_well(
            w,
            args.radius,
            args.stride,
            args.max_refs,
            args.near_ft,
            args.far_ft,
            args.eval_stride,
        )
        plot_well(rows, r, fig_dir / f"{r['well']}_intrawell_motif.png")

    lines = [
        "# Intra-well Anchor Motif Information",
        "",
        "## Setup",
        "",
        f"- motif radius: {args.radius} samples",
        f"- eval stride: {args.eval_stride} samples",
        f"- near anchor: |TVT-anchor| <= {args.near_ft:g} ft",
        f"- far anchor: |TVT-anchor| >= {args.far_ft:g} ft",
        "- anchor motif dictionary: GR windows from finite TVT_input rows in the same well",
        "",
        "## Summary",
        "",
    ]
    for k, v in report.items():
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "## Interpretation",
        "",
        "A high AUC means that eval windows close to anchor look more like the well-specific anchor motif dictionary than far windows. This is the first quantitative test of the intra-well context hypothesis.",
        "",
        "## Best separated wells",
        "",
        "```text",
        stats.sort_values("auc_corr_near_vs_far", ascending=False)[
            ["well", "anchor_rmse", "near_frac", "far_frac", "corr_near_minus_far", "auc_corr_near_vs_far"]
        ].head(20).to_string(index=False),
        "```",
        "",
        "## Worst / inverted wells",
        "",
        "```text",
        stats.sort_values("auc_corr_near_vs_far")[
            ["well", "anchor_rmse", "near_frac", "far_frac", "corr_near_minus_far", "auc_corr_near_vs_far"]
        ].head(20).to_string(index=False),
        "```",
    ]
    (args.out_dir / "intrawell_anchor_motif_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
