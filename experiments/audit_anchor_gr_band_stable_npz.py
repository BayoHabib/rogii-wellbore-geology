#!/usr/bin/env python3
"""Audit GR_h anchor bands on anchor-safe wells.

The purpose is to understand the GR behavior around the last known TVT anchor
when the anchor-constant TVT baseline is already good.  The central object is a
local GR band around the anchor:

    [q_low(GR around anchor), q_high(GR around anchor)]

We measure its center, amplitude, volatility, slope, and how future GR_h behaves
relative to that band.  This is a descriptive audit, not a predictor.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tvt_hypothesis_bundle_real import Config as BundleConfig
from run_tvt_hypothesis_bundle_real import load_case


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/anchor_gr_band_stable_npz_audit"
    jobs: int = 8
    max_wells: int = 0
    md_stride: int = 1
    typewell_step_ft: float = 4.0
    anchor_safe_rmse_ft: float = 8.0
    anchor_half_window_md_ft: float = 160.0
    prefix_window_md_ft: float = 320.0
    local_window_md_ft: float = 160.0
    smooth_md_ft: float = 32.0
    q_low: float = 0.10
    q_high: float = 0.90
    band_margin_frac: float = 0.15
    plot_examples: int = 24
    seed: int = 0


def discover_npz(data_dir: Path, max_wells: int) -> list[Path]:
    files = sorted(data_dir.glob("*.npz"))
    if int(max_wells) > 0:
        files = files[: int(max_wells)]
    return files


def fill_by_axis(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(axis) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros(len(axis), dtype=np.float32)
    if ok.sum() == 1:
        return np.full(len(axis), float(y[ok][0]), dtype=np.float32)
    order = np.argsort(axis[ok])
    xp = axis[ok][order]
    fp = y[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-9]
    xp = xp[keep]
    fp = fp[keep]
    return np.interp(axis, xp, fp, left=fp[0], right=fp[-1]).astype(np.float32)


def median_step(axis: np.ndarray) -> float:
    x = np.asarray(axis, dtype=float)
    d = np.diff(x[np.isfinite(x)])
    d = d[np.isfinite(d) & (d > 0)]
    return max(float(np.nanmedian(d)), 1e-6) if len(d) else 1.0


def rolling_rows(md: np.ndarray, width_md_ft: float) -> int:
    rows = max(3, int(round(float(width_md_ft) / median_step(md))))
    if rows % 2 == 0:
        rows += 1
    return rows


def rolling_mean(x: np.ndarray, rows: int) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return pd.Series(x).rolling(rows, center=True, min_periods=max(2, rows // 5)).mean().bfill().ffill().to_numpy(float)


def rolling_quantile(x: np.ndarray, rows: int, q: float) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return pd.Series(x).rolling(rows, center=True, min_periods=max(2, rows // 5)).quantile(q).bfill().ffill().to_numpy(float)


def gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = fill_by_axis(x, y)
    if len(y) < 3:
        return np.zeros(len(y), dtype=np.float32)
    return np.gradient(y, x).astype(np.float32)


def rmse(err: np.ndarray) -> float:
    err = np.asarray(err, dtype=float)
    m = np.isfinite(err)
    if m.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean(err[m] ** 2)))


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 8:
        return float("nan")
    xs = x[m]
    ys = y[m]
    if np.nanstd(xs) < 1e-10 or np.nanstd(ys) < 1e-10:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def band_stats(values: np.ndarray, cfg: Config) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {
            "low": np.nan,
            "high": np.nan,
            "center": np.nan,
            "amp": np.nan,
            "std": np.nan,
            "iqr": np.nan,
            "skew": np.nan,
        }
    low = float(np.nanquantile(v, float(cfg.q_low)))
    high = float(np.nanquantile(v, float(cfg.q_high)))
    center = 0.5 * (low + high)
    std = float(np.nanstd(v))
    med = float(np.nanmedian(v))
    mad = float(np.nanmedian(np.abs(v - med)))
    skew = float((np.nanmean(v) - med) / max(std, 1e-6))
    return {
        "low": low,
        "high": high,
        "center": center,
        "amp": high - low,
        "std": std,
        "iqr": float(np.nanquantile(v, 0.75) - np.nanquantile(v, 0.25)),
        "mad": mad,
        "skew": skew,
    }


def excursion_metrics(values: np.ndarray, md: np.ndarray, mask: np.ndarray, low: float, high: float, margin: float) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    md = np.asarray(md, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(v) & np.isfinite(md)
    if mask.sum() == 0 or not np.isfinite(low) or not np.isfinite(high):
        return {
            "inside_frac": np.nan,
            "above_frac": np.nan,
            "below_frac": np.nan,
            "max_above": np.nan,
            "max_below": np.nan,
            "mean_abs_outside": np.nan,
            "first_exit_md_delta": np.nan,
        }
    lo = low - margin
    hi = high + margin
    x = v[mask]
    mds = md[mask]
    above = np.maximum(x - hi, 0.0)
    below = np.maximum(lo - x, 0.0)
    outside = np.maximum(above, below)
    out = outside > 0
    first = float(mds[np.flatnonzero(out)[0]] - mds[0]) if out.any() else float("inf")
    return {
        "inside_frac": float(np.mean(~out)),
        "above_frac": float(np.mean(above > 0)),
        "below_frac": float(np.mean(below > 0)),
        "max_above": float(np.nanmax(above)),
        "max_below": float(np.nanmax(below)),
        "mean_abs_outside": float(np.nanmean(outside)),
        "first_exit_md_delta": first,
    }


def process_file(path: str, cfg_dict: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        bundle_cfg = BundleConfig(data_dir=cfg.data_dir, md_stride=cfg.md_stride, typewell_step_ft=cfg.typewell_step_ft)
        well, _ = load_case(Path(path), bundle_cfg)
        md = np.asarray(well.md, dtype=float)
        gr = fill_by_axis(md, well.gr)
        tvt = fill_by_axis(md, well.tvt_true)
        anchor = int(well.anchor_index)
        anchor_tvt = float(well.tvt_input[anchor])
        hidden = (~well.observed_mask) & (np.arange(len(md)) > anchor)
        if hidden.sum() < 20:
            return None, None, "not enough hidden rows"
        h0_rmse = rmse(tvt[hidden] - anchor_tvt)
        if h0_rmse > float(cfg.anchor_safe_rmse_ft):
            return None, None, None

        smooth = rolling_mean(gr, rolling_rows(md, cfg.smooth_md_ft))
        dgr = gradient(smooth, md)
        local_rows = rolling_rows(md, cfg.local_window_md_ft)
        local_low = rolling_quantile(smooth, local_rows, cfg.q_low)
        local_high = rolling_quantile(smooth, local_rows, cfg.q_high)
        local_amp = local_high - local_low
        local_center = 0.5 * (local_low + local_high)

        around = np.abs(md - md[anchor]) <= float(cfg.anchor_half_window_md_ft)
        prefix = (md <= md[anchor]) & (md >= md[anchor] - float(cfg.prefix_window_md_ft))
        future = hidden
        around_stats = band_stats(smooth[around], cfg)
        prefix_stats = band_stats(smooth[prefix], cfg)
        band_margin = float(cfg.band_margin_frac) * max(around_stats["amp"], 1e-6)
        prefix_margin = float(cfg.band_margin_frac) * max(prefix_stats["amp"], 1e-6)

        future_around = excursion_metrics(
            smooth, md, future, around_stats["low"], around_stats["high"], band_margin
        )
        future_prefix = excursion_metrics(
            smooth, md, future, prefix_stats["low"], prefix_stats["high"], prefix_margin
        )
        delta = tvt - anchor_tvt
        future_md_span = float(md[future][-1] - md[future][0]) if future.sum() else 0.0

        row: dict[str, Any] = {
            "well": well.name,
            "n_samples": int(len(md)),
            "n_hidden": int(future.sum()),
            "anchor_md": float(md[anchor]),
            "future_md_span": future_md_span,
            "h0_rmse": h0_rmse,
            "delta_abs_p95": float(np.nanpercentile(np.abs(delta[future]), 95)),
            "delta_range": float(np.nanmax(delta[future]) - np.nanmin(delta[future])),
            "anchor_gr": float(smooth[anchor]),
            "anchor_slope": float(dgr[anchor]),
            "anchor_local_amp": float(local_amp[anchor]),
            "anchor_local_center": float(local_center[anchor]),
            "anchor_local_position_in_band": float(
                (smooth[anchor] - local_low[anchor]) / max(local_amp[anchor], 1e-6)
            ),
            "around_band_low": around_stats["low"],
            "around_band_high": around_stats["high"],
            "around_band_center": around_stats["center"],
            "around_band_amp": around_stats["amp"],
            "around_band_std": around_stats["std"],
            "around_band_iqr": around_stats["iqr"],
            "around_band_mad": around_stats["mad"],
            "around_band_skew": around_stats["skew"],
            "prefix_band_low": prefix_stats["low"],
            "prefix_band_high": prefix_stats["high"],
            "prefix_band_center": prefix_stats["center"],
            "prefix_band_amp": prefix_stats["amp"],
            "prefix_band_std": prefix_stats["std"],
            "prefix_band_iqr": prefix_stats["iqr"],
            "prefix_band_mad": prefix_stats["mad"],
            "prefix_band_skew": prefix_stats["skew"],
            "future_gr_p05": float(np.nanpercentile(smooth[future], 5)),
            "future_gr_p50": float(np.nanmedian(smooth[future])),
            "future_gr_p95": float(np.nanpercentile(smooth[future], 95)),
            "future_local_amp_median": float(np.nanmedian(local_amp[future])),
            "future_local_amp_p95": float(np.nanpercentile(local_amp[future], 95)),
            "future_slope_abs_p95": float(np.nanpercentile(np.abs(dgr[future]), 95)),
            "corr_local_amp_abs_delta": corr(local_amp[future], np.abs(delta[future])),
            "corr_center_delta": corr((local_center - local_center[anchor])[future], delta[future]),
        }
        for k, v in future_around.items():
            row[f"future_vs_around_band_{k}"] = v
        for k, v in future_prefix.items():
            row[f"future_vs_prefix_band_{k}"] = v

        case = {
            "well": well.name,
            "md": md.astype(np.float32),
            "gr": gr.astype(np.float32),
            "smooth": smooth.astype(np.float32),
            "dgr": dgr.astype(np.float32),
            "local_low": local_low.astype(np.float32),
            "local_high": local_high.astype(np.float32),
            "local_amp": local_amp.astype(np.float32),
            "delta": delta.astype(np.float32),
            "hidden": future,
            "anchor": anchor,
            **row,
        }
        return row, case, None
    except Exception:
        return None, None, traceback.format_exc()


def plot_case(case: dict[str, Any], out_path: Path, cfg: Config) -> None:
    md = case["md"]
    hidden = case["hidden"]
    anchor = int(case["anchor"])
    low = float(case["around_band_low"])
    high = float(case["around_band_high"])
    margin = float(cfg.band_margin_frac) * max(float(case["around_band_amp"]), 1e-6)
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["gr"], color="0.70", lw=0.45, label="GR raw")
    axes[0].plot(md, case["smooth"], color="black", lw=1.0, label="GR smooth")
    axes[0].fill_between(md, low - margin, high + margin, color="tab:green", alpha=0.13, label="anchor band + margin")
    axes[0].plot(md, case["local_low"], color="tab:blue", lw=0.8, ls="--", label="local low")
    axes[0].plot(md, case["local_high"], color="tab:red", lw=0.8, ls="--", label="local high")
    axes[0].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[0].fill_between(md, np.nanmin(case["gr"]), np.nanmax(case["gr"]), where=hidden, color="tab:orange", alpha=0.05)
    axes[0].set_ylabel("GR_h")
    axes[0].legend(loc="best", fontsize=8, ncol=4)

    axes[1].plot(md, case["local_amp"], color="tab:purple", lw=1.0, label="local GR amplitude")
    axes[1].axhline(case["around_band_amp"], color="0.2", lw=0.8, ls="--", label="anchor band amp")
    axes[1].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[1].set_ylabel("Amplitude")
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(md, case["dgr"], color="tab:red", lw=0.75, label="dGR/dMD")
    axes[2].axhline(0, color="0.3", lw=0.8)
    axes[2].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[2].set_ylabel("Slope")
    axes[2].legend(loc="best", fontsize=8)

    axes[3].plot(md, case["delta"], color="black", lw=1.0, label="TVT - anchor")
    axes[3].axhline(0, color="0.3", lw=0.8)
    axes[3].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[3].set_ylabel("Delta TVT")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle(
        f"{case['well']} | stable H0={case['h0_rmse']:.2f} | band amp={case['around_band_amp']:.1f} | "
        f"inside={case['future_vs_around_band_inside_frac']:.2f}"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_global(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    axes[0, 0].scatter(df["around_band_amp"], df["h0_rmse"], s=14, alpha=0.5)
    axes[0, 0].set_xlabel("anchor GR band amplitude")
    axes[0, 0].set_ylabel("H0 RMSE")
    axes[0, 1].scatter(df["future_vs_around_band_inside_frac"], df["h0_rmse"], s=14, alpha=0.5)
    axes[0, 1].set_xlabel("future fraction inside anchor band")
    axes[0, 1].set_ylabel("H0 RMSE")
    axes[0, 2].scatter(df["future_local_amp_median"] / df["around_band_amp"].replace(0, np.nan), df["h0_rmse"], s=14, alpha=0.5)
    axes[0, 2].set_xlabel("future local amp / anchor band amp")
    axes[0, 2].set_ylabel("H0 RMSE")
    axes[1, 0].scatter(df["anchor_local_position_in_band"], df["h0_rmse"], s=14, alpha=0.5)
    axes[1, 0].set_xlabel("anchor GR position within local band")
    axes[1, 0].set_ylabel("H0 RMSE")
    axes[1, 1].scatter(df["future_vs_around_band_mean_abs_outside"], df["h0_rmse"], s=14, alpha=0.5)
    axes[1, 1].set_xlabel("future mean GR outside band")
    axes[1, 1].set_ylabel("H0 RMSE")
    axes[1, 2].scatter(df["corr_local_amp_abs_delta"], df["h0_rmse"], s=14, alpha=0.5)
    axes[1, 2].set_xlabel("corr(local amp, |TVT-anchor|)")
    axes[1, 2].set_ylabel("H0 RMSE")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    path = out_dir / "stable_anchor_band_global_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    vals = [
        ("around_band_amp", df["around_band_amp"]),
        ("prefix_band_amp", df["prefix_band_amp"]),
        ("future_local_amp_median", df["future_local_amp_median"]),
        ("future_local_amp_p95", df["future_local_amp_p95"]),
    ]
    ax.boxplot(
        [pd.to_numeric(v, errors="coerce").dropna().to_numpy(float) for _, v in vals],
        tick_labels=[k for k, _ in vals],
    )
    ax.set_ylabel("GR amplitude")
    ax.grid(axis="y", alpha=0.2)
    path = out_dir / "stable_anchor_band_amplitude_boxplot.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def summarize(df: pd.DataFrame, out_dir: Path, cfg: Config, errors: dict[str, str], figures: list[Path]) -> None:
    df.to_csv(out_dir / "stable_anchor_gr_band_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    summary = {
        "n_stable_wells": int(len(df)),
        "median_h0_rmse": float(df["h0_rmse"].median()),
        "median_around_band_amp": float(df["around_band_amp"].median()),
        "median_prefix_band_amp": float(df["prefix_band_amp"].median()),
        "median_future_local_amp": float(df["future_local_amp_median"].median()),
        "median_future_inside_around_band_frac": float(df["future_vs_around_band_inside_frac"].median()),
        "median_future_inside_prefix_band_frac": float(df["future_vs_prefix_band_inside_frac"].median()),
        "median_future_mean_abs_outside_around_band": float(df["future_vs_around_band_mean_abs_outside"].median()),
    }
    corr_rows = []
    for col in [
        "around_band_amp",
        "prefix_band_amp",
        "future_vs_around_band_inside_frac",
        "future_vs_around_band_mean_abs_outside",
        "future_local_amp_median",
        "future_slope_abs_p95",
        "anchor_local_position_in_band",
        "corr_local_amp_abs_delta",
    ]:
        corr_rows.append({"feature": col, "corr_h0_rmse": corr(df[col], df["h0_rmse"])})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "stable_anchor_gr_band_feature_correlations.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), **summary}, indent=2), encoding="utf-8")
    lines = [
        "# Stable Anchor GR Band Audit",
        "",
        "This audit considers only wells where the anchor-constant TVT baseline is stable.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Feature Correlations With H0 RMSE Within Stable Wells",
        "",
        "```csv",
        corr_df.to_csv(index=False),
        "```",
        "",
        "## Widest Anchor Bands",
        "",
        "```csv",
        df.sort_values("around_band_amp", ascending=False)
        .head(12)[
            [
                "well",
                "h0_rmse",
                "around_band_amp",
                "prefix_band_amp",
                "future_local_amp_median",
                "future_vs_around_band_inside_frac",
                "future_vs_around_band_mean_abs_outside",
            ]
        ]
        .to_csv(index=False),
        "```",
        "",
        "## Lowest Future Band Containment",
        "",
        "```csv",
        df.sort_values("future_vs_around_band_inside_frac")
        .head(12)[
            [
                "well",
                "h0_rmse",
                "around_band_amp",
                "future_vs_around_band_inside_frac",
                "future_vs_around_band_above_frac",
                "future_vs_around_band_below_frac",
                "future_vs_around_band_mean_abs_outside",
            ]
        ]
        .to_csv(index=False),
        "```",
        "",
        "## Figures",
        "",
    ]
    for p in figures:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = discover_npz(Path(cfg.data_dir), cfg.max_wells)
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, str(path), cfg_dict): path for path in files}
        for n, fut in enumerate(as_completed(futs), 1):
            row, case, err = fut.result()
            if row is not None:
                rows.append(row)
            if case is not None:
                cases.append(case)
            if err is not None:
                errors[futs[fut].stem] = err
            if n % 50 == 0:
                print(f"[anchor-band] {n}/{len(files)} stable={len(rows)} errors={len(errors)}", flush=True)
    df = pd.DataFrame(rows).sort_values("well").reset_index(drop=True)
    figures = plot_global(df, out_dir)
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(exist_ok=True)
    pick_names: list[str] = []
    for subset in [
        df.sort_values("around_band_amp", ascending=False),
        df.sort_values("future_vs_around_band_inside_frac"),
        df.sort_values("h0_rmse", ascending=False),
    ]:
        for well in subset["well"].head(max(1, int(cfg.plot_examples) // 3)):
            if well not in pick_names:
                pick_names.append(str(well))
    case_by_well = {str(c["well"]): c for c in cases}
    for well in pick_names[: int(cfg.plot_examples)]:
        case = case_by_well.get(well)
        if case is None:
            continue
        path = plot_dir / f"{well}_stable_anchor_gr_band.png"
        plot_case(case, path, cfg)
        figures.append(path)
    summarize(df, out_dir, cfg, errors, figures)
    print((out_dir / "report.md").read_text(encoding="utf-8").split("## Widest Anchor Bands")[0], flush=True)
    print(f"[anchor-band] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        arg = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(arg, action="store_true" if not v else "store_false")
        else:
            p.add_argument(arg, type=type(v), default=v)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
