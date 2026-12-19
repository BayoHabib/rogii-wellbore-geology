#!/usr/bin/env python3
"""Characterize durable contextual ruptures from the anchor trajectory.

The working hypothesis is:

    Every well has local departures from anchor, but the meaningful event is a
    durable rupture: TVT_true-anchor leaves the anchor tube, persists for a
    non-trivial MD interval, and may accentuate before stabilizing or returning.

This script detects those durable episodes and measures:

    - direction: upward / downward TVT departure relative to anchor
    - duration in MD
    - maximum and final excursion
    - accentuation slope after onset
    - local GR texture at onset and inside the episode
    - whether the episode returns to the anchor tube

It is an analysis script, not a predictor.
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


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=np.float64)).rolling(win, center=True, min_periods=max(3, win // 4)).mean().to_numpy()


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return []
    edges = np.diff(mask.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    ends = np.flatnonzero(edges == -1) + 1
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, len(mask)]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    xx = x[m] - float(np.nanmean(x[m]))
    yy = y[m] - float(np.nanmean(y[m]))
    denom = float(np.dot(xx, xx))
    if denom < 1e-9:
        return float("nan")
    return float(np.dot(xx, yy) / denom)


def window_stats(md: np.ndarray, values: np.ndarray, center_md: float, left: float, right: float) -> dict[str, float]:
    m = (md >= center_md + left) & (md <= center_md + right) & np.isfinite(values)
    if int(m.sum()) == 0:
        return {"mean": float("nan"), "p95": float("nan"), "max": float("nan")}
    v = values[m]
    return {"mean": float(np.nanmean(v)), "p95": float(np.nanquantile(v, 0.95)), "max": float(np.nanmax(v))}


def episode_rows(w: dict, args: argparse.Namespace) -> tuple[list[dict], pd.DataFrame]:
    well = w["well"]
    md = w["md"].astype(np.float64)
    tvt = w["true_tvt"].astype(np.float64)
    anchor = w["anchor_tvt"].astype(np.float64)
    gr = interp_nan(w["horizontal_x"][0].astype(np.float64))
    eval_mask = w["eval_mask"].astype(bool) & np.isfinite(md) & np.isfinite(tvt) & np.isfinite(anchor) & np.isfinite(gr)
    idx = np.flatnonzero(eval_mask)
    if len(idx) < 10:
        return [], pd.DataFrame()

    md_e = md[idx]
    delta = tvt[idx] - anchor[idx]
    gr_e = gr[idx]
    gr_z = robust_z(gr_e)
    dmd = np.gradient(md_e)
    dmd = np.where(np.abs(dmd) < 1e-6, 1.0, dmd)
    dgr = np.gradient(gr_z) / dmd
    ddgr = np.gradient(dgr) / dmd
    abs_dgr = np.abs(dgr)
    abs_ddgr = np.abs(ddgr)
    local_gr_range = (
        pd.Series(gr_z).rolling(args.texture_window, center=True, min_periods=max(3, args.texture_window // 4)).max()
        - pd.Series(gr_z).rolling(args.texture_window, center=True, min_periods=max(3, args.texture_window // 4)).min()
    ).to_numpy()
    smooth_delta = rolling_mean(delta, args.delta_smooth)

    state = np.zeros(len(delta), dtype=np.int8)
    state[smooth_delta >= args.far_ft] = 1
    state[smooth_delta <= -args.far_ft] = -1

    rows: list[dict] = []
    for sign, name in [(1, "up"), (-1, "down")]:
        for s, e in contiguous_runs(state == sign):
            md_len = float(md_e[e - 1] - md_e[s])
            if md_len < args.min_duration_ft:
                continue
            pre = max(0, s - args.pre_points)
            post = min(len(delta), e + args.post_points)
            seg_md = md_e[s:e]
            seg_delta = delta[s:e]
            seg_smooth = smooth_delta[s:e]
            if len(seg_md) < 3:
                continue
            abs_seg = np.abs(seg_delta)
            abs_smooth = np.abs(seg_smooth)
            max_i = int(np.nanargmax(abs_smooth))
            onset_md = float(md_e[s])
            end_md = float(md_e[e - 1])
            max_md = float(seg_md[max_i])
            pre_near = bool(np.any(np.abs(smooth_delta[pre:s]) <= args.near_ft)) if s > pre else False
            returns_to_anchor = bool(np.any(np.abs(smooth_delta[e:post]) <= args.near_ft)) if post > e else False
            onset_stats = window_stats(md_e, abs_dgr, onset_md, -args.context_ft, args.context_ft)
            inside_stats = window_stats(md_e, abs_dgr, 0.5 * (onset_md + end_md), -0.5 * md_len, 0.5 * md_len)
            rows.append(
                {
                    "well": well,
                    "direction": name,
                    "sign": sign,
                    "start_idx_eval": int(s),
                    "end_idx_eval": int(e - 1),
                    "onset_md": onset_md,
                    "end_md": end_md,
                    "max_md": max_md,
                    "duration_md": md_len,
                    "delta_onset": float(delta[s]),
                    "delta_end": float(delta[e - 1]),
                    "delta_max_abs": float(np.nanmax(abs_seg)),
                    "delta_max_signed": float(seg_delta[int(np.nanargmax(abs_seg))]),
                    "accentuation_slope_abs_delta_per_md": linear_slope(seg_md[: max_i + 1], abs_smooth[: max_i + 1]),
                    "whole_episode_slope_signed_delta_per_md": linear_slope(seg_md, seg_smooth),
                    "pre_anchor_compatible": pre_near,
                    "returns_to_anchor": returns_to_anchor,
                    "gr_onset": float(gr_e[s]),
                    "gr_mean_episode": float(np.nanmean(gr_e[s:e])),
                    "gr_range_episode": float(np.nanmax(gr_e[s:e]) - np.nanmin(gr_e[s:e])),
                    "gr_texture_range_episode_mean": float(np.nanmean(local_gr_range[s:e])),
                    "abs_dgr_onset_mean": onset_stats["mean"],
                    "abs_dgr_onset_p95": onset_stats["p95"],
                    "abs_dgr_episode_mean": inside_stats["mean"],
                    "abs_d2gr_episode_mean": float(np.nanmean(abs_ddgr[s:e])),
                    "anchor_rmse_well": rmse(tvt[idx], anchor[idx]),
                    "near_frac_well": float(np.mean(np.abs(delta) <= args.near_ft)),
                    "far_frac_well": float(np.mean(np.abs(delta) >= args.far_ft)),
                }
            )

    point_df = pd.DataFrame(
        {
            "well": well,
            "MD": md_e,
            "GR": gr_e,
            "delta": delta,
            "smooth_delta": smooth_delta,
            "state": state,
            "abs_dgr": abs_dgr,
            "abs_d2gr": abs_ddgr,
            "local_gr_range": local_gr_range,
        }
    )
    return rows, point_df


def plot_well(points: pd.DataFrame, episodes: pd.DataFrame, out_path: Path, args: argparse.Namespace) -> None:
    if len(points) == 0:
        return
    md = points["MD"].to_numpy()
    delta = points["delta"].to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True, constrained_layout=True)
    sc = axes[0].scatter(md, points["GR"], c=delta, s=5, cmap="coolwarm", vmin=-30, vmax=30)
    fig.colorbar(sc, ax=axes[0], label="TVT-anchor")
    axes[0].set_ylabel("GR_h")
    axes[0].set_title(f"{points.well.iloc[0]} durable anchor ruptures")
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].fill_between(md, -args.near_ft, args.near_ft, color="#72b7b2", alpha=0.18, label="anchor tube")
    axes[1].axhline(args.far_ft, color="#e45756", ls="--", lw=0.8)
    axes[1].axhline(-args.far_ft, color="#e45756", ls="--", lw=0.8)
    axes[1].plot(md, points["delta"], color="0.55", lw=0.8, label="delta")
    axes[1].plot(md, points["smooth_delta"], color="black", lw=1.2, label="smoothed delta")
    axes[1].set_ylabel("TVT-anchor")
    axes[1].legend(loc="best")
    axes[2].plot(md, points["local_gr_range"], color="#f58518", lw=0.9, label="local GR range")
    axes[2].plot(md, points["abs_dgr"], color="#e45756", lw=0.7, alpha=0.8, label="|dGR/dMD|")
    axes[2].set_ylabel("GR texture")
    axes[2].legend(loc="best")
    axes[3].plot(md, points["state"], color="black", lw=0.9)
    axes[3].set_yticks([-1, 0, 1], ["down", "neutral", "up"])
    axes[3].set_ylabel("durable state")
    axes[3].set_xlabel("MD")
    for _, ep in episodes.iterrows():
        color = "#e45756" if ep.direction == "up" else "#4c78a8"
        for ax in axes:
            ax.axvspan(ep.onset_md, ep.end_md, color=color, alpha=0.12)
            ax.axvline(ep.onset_md, color=color, lw=1.0, ls=":")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_summary(ep: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    if len(ep) == 0:
        fig.savefig(out_dir / "durable_rupture_summary.png", dpi=170)
        plt.close(fig)
        return
    for ax, col, title in [
        (axes[0, 0], "duration_md", "duration MD"),
        (axes[0, 1], "delta_max_abs", "max |TVT-anchor|"),
        (axes[0, 2], "accentuation_slope_abs_delta_per_md", "accentuation slope"),
        (axes[1, 0], "gr_range_episode", "GR range in episode"),
        (axes[1, 1], "abs_dgr_onset_p95", "onset |dGR/dMD| p95"),
        (axes[1, 2], "gr_texture_range_episode_mean", "mean local GR range"),
    ]:
        data = [
            ep.loc[ep["direction"] == "up", col].dropna().to_numpy(),
            ep.loc[ep["direction"] == "down", col].dropna().to_numpy(),
        ]
        ax.boxplot(data, labels=["up", "down"], showfliers=False)
        ax.set_title(title)
        ax.axhline(0, color="0.3", lw=0.8)
    fig.savefig(out_dir / "durable_rupture_summary.png", dpi=170)
    plt.close(fig)


def write_report(ep: pd.DataFrame, well_df: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> None:
    summary = {
        "n_wells": int(len(well_df)),
        "n_wells_with_durable_rupture": int(well_df["n_durable_ruptures"].gt(0).sum()),
        "n_episodes": int(len(ep)),
        "median_episodes_per_well": float(well_df["n_durable_ruptures"].median()) if len(well_df) else float("nan"),
        "median_duration_md": float(ep["duration_md"].median()) if len(ep) else float("nan"),
        "median_delta_max_abs": float(ep["delta_max_abs"].median()) if len(ep) else float("nan"),
        "near_ft": float(args.near_ft),
        "far_ft": float(args.far_ft),
        "min_duration_ft": float(args.min_duration_ft),
    }
    by_dir = (
        ep.groupby("direction")[
            [
                "duration_md",
                "delta_max_abs",
                "accentuation_slope_abs_delta_per_md",
                "gr_range_episode",
                "abs_dgr_onset_p95",
                "returns_to_anchor",
            ]
        ]
        .agg(["count", "mean", "median"])
        if len(ep)
        else pd.DataFrame()
    )
    lines = [
        "# Durable Anchor Rupture Analysis",
        "",
        "## Definition",
        "",
        f"- anchor tube: |TVT_true-anchor| <= {args.near_ft} ft",
        f"- rupture state: smoothed |TVT_true-anchor| >= {args.far_ft} ft",
        f"- durable episode: contiguous rupture state lasting at least {args.min_duration_ft} ft MD",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## By Direction",
        "",
        "```text",
        by_dir.to_string(),
        "```",
        "",
        "## Largest Accentuation Episodes",
        "",
        "```text",
        ep.sort_values("accentuation_slope_abs_delta_per_md", ascending=False).head(25)[
            [
                "well",
                "direction",
                "duration_md",
                "delta_max_abs",
                "accentuation_slope_abs_delta_per_md",
                "pre_anchor_compatible",
                "returns_to_anchor",
                "gr_range_episode",
                "abs_dgr_onset_p95",
            ]
        ].to_string(index=False)
        if len(ep)
        else "",
        "```",
        "",
        "## Most Anchor-safe Wells",
        "",
        "```text",
        well_df.sort_values("anchor_rmse").head(20).to_string(index=False),
        "```",
        "",
        "## Files",
        "",
        "- `durable_rupture_episodes.csv`",
        "- `durable_rupture_well_summary.csv`",
        "- `durable_rupture_summary.png`",
        "- `figures/*.png`",
    ]
    (out_dir / "durable_rupture_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default="outputs/durable_anchor_ruptures")
    p.add_argument("--near-ft", type=float, default=2.0)
    p.add_argument("--far-ft", type=float, default=8.0)
    p.add_argument("--min-duration-ft", type=float, default=120.0)
    p.add_argument("--delta-smooth", type=int, default=21)
    p.add_argument("--texture-window", type=int, default=33)
    p.add_argument("--context-ft", type=float, default=80.0)
    p.add_argument("--pre-points", type=int, default=80)
    p.add_argument("--post-points", type=int, default=80)
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument("--n-examples", type=int, default=12)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    wells = list_wells(data_dir, split="train")
    if args.max_wells > 0:
        wells = wells[: args.max_wells]

    all_eps: list[pd.DataFrame] = []
    well_rows: list[dict] = []
    point_cache: dict[str, pd.DataFrame] = {}
    for i, well in enumerate(wells, 1):
        if i % 50 == 0:
            print(f"[durable] {i}/{len(wells)}", flush=True)
        w = load_well(data_dir, well, split="train", cache_dir=Path(args.cache_dir) if args.cache_dir else None)
        eps, points = episode_rows(w, args)
        ep_df = pd.DataFrame(eps)
        if len(ep_df):
            all_eps.append(ep_df)
        point_cache[well] = points
        eval_mask = w["eval_mask"].astype(bool) & np.isfinite(w["true_tvt"]) & np.isfinite(w["anchor_tvt"])
        delta = w["true_tvt"][eval_mask] - w["anchor_tvt"][eval_mask]
        well_rows.append(
            {
                "well": well,
                "anchor_rmse": rmse(w["true_tvt"][eval_mask], w["anchor_tvt"][eval_mask]),
                "near_frac": float(np.mean(np.abs(delta) <= args.near_ft)) if len(delta) else float("nan"),
                "far_frac": float(np.mean(np.abs(delta) >= args.far_ft)) if len(delta) else float("nan"),
                "n_durable_ruptures": int(len(ep_df)),
                "n_up_ruptures": int((ep_df["direction"] == "up").sum()) if len(ep_df) else 0,
                "n_down_ruptures": int((ep_df["direction"] == "down").sum()) if len(ep_df) else 0,
            }
        )

    ep = pd.concat(all_eps, ignore_index=True) if all_eps else pd.DataFrame()
    well_df = pd.DataFrame(well_rows)
    ep.to_csv(out_dir / "durable_rupture_episodes.csv", index=False)
    well_df.to_csv(out_dir / "durable_rupture_well_summary.csv", index=False)
    plot_summary(ep, out_dir)

    example_wells: list[str] = []
    if len(ep):
        example_wells.extend(ep.sort_values("accentuation_slope_abs_delta_per_md", ascending=False).head(args.n_examples // 3)["well"].tolist())
        example_wells.extend(ep.sort_values("delta_max_abs", ascending=False).head(args.n_examples // 3)["well"].tolist())
    example_wells.extend(well_df.sort_values("anchor_rmse").head(args.n_examples // 3)["well"].tolist())
    seen = set()
    for well in example_wells:
        if well in seen:
            continue
        seen.add(well)
        points = point_cache.get(well, pd.DataFrame())
        eps = ep[ep["well"] == well] if len(ep) else pd.DataFrame()
        plot_well(points, eps, fig_dir / f"{well}_durable_ruptures.png", args)

    write_report(ep, well_df, out_dir, args)
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
