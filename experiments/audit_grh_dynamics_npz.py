#!/usr/bin/env python3
"""Audit horizontal GR dynamics on the real NPZ bundle.

This script does not train a TVT predictor.  It measures whether the horizontal
GR signal contains enough dynamic structure to justify leaving the anchor
constant prior.

The target TVT is used only for audit labels/diagnostics:

* H0 difficulty: how much TVT really moves after the last input anchor;
* GR dynamics: local energy, multi-scale trend, correlation length, repetition;
* separability: whether GR dynamic descriptors differ between anchor-safe and
  dynamic wells.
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
    out_dir: str = "outputs/grh_dynamics_npz_audit"
    jobs: int = 8
    max_wells: int = 0
    md_stride: int = 1
    typewell_step_ft: float = 4.0
    smooth_md_ft: float = 32.0
    local_md_ft: float = 96.0
    long_md_ft: float = 384.0
    repeat_window_md_ft: float = 120.0
    repeat_sample_count: int = 96
    repeat_corr_threshold: float = 0.85
    anchor_safe_rmse_ft: float = 8.0
    dynamic_rmse_ft: float = 18.0
    plot_examples: int = 18
    seed: int = 0


def discover_npz(data_dir: Path, max_wells: int) -> list[Path]:
    files = sorted(data_dir.glob("*.npz"))
    if int(max_wells) > 0:
        files = files[: int(max_wells)]
    return files


def fill_by_axis(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.asarray(y, dtype=float).copy()
    ok = np.isfinite(axis) & np.isfinite(out)
    if ok.sum() == 0:
        return np.zeros(len(axis), dtype=np.float32)
    if ok.sum() == 1:
        return np.full(len(axis), float(out[ok][0]), dtype=np.float32)
    order = np.argsort(axis[ok])
    xp = axis[ok][order]
    fp = out[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-9]
    xp = xp[keep]
    fp = fp[keep]
    return np.interp(axis, xp, fp, left=fp[0], right=fp[-1]).astype(np.float32)


def median_step(axis: np.ndarray) -> float:
    axis = np.asarray(axis, dtype=float)
    d = np.diff(axis[np.isfinite(axis)])
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        return 1.0
    return max(float(np.nanmedian(d)), 1e-6)


def window_rows(md: np.ndarray, width_ft: float) -> int:
    rows = max(3, int(round(float(width_ft) / median_step(md))))
    if rows % 2 == 0:
        rows += 1
    return rows


def rolling_mean(x: np.ndarray, rows: int) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return pd.Series(x).rolling(rows, center=True, min_periods=max(2, rows // 5)).mean().bfill().ffill().to_numpy(float)


def rolling_std(x: np.ndarray, rows: int) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return pd.Series(x).rolling(rows, center=True, min_periods=max(2, rows // 5)).std().bfill().ffill().to_numpy(float)


def safe_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = fill_by_axis(x, y)
    x = np.asarray(x, dtype=float)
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


def sign_changes(x: np.ndarray, eps: float = 1e-6) -> int:
    x = np.asarray(x, dtype=float)
    s = np.where(x > eps, 1, np.where(x < -eps, -1, 0))
    s = s[s != 0]
    if len(s) < 2:
        return 0
    return int(np.sum(s[1:] != s[:-1]))


def autocorr_length(md: np.ndarray, signal: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> float:
    idx = np.flatnonzero(mask & np.isfinite(signal) & np.isfinite(md))
    if len(idx) < 32:
        return float("nan")
    y = np.asarray(signal[idx], dtype=float)
    y = y - np.nanmean(y)
    if np.nanstd(y) < 1e-9:
        return float("inf")
    max_lag = min(len(y) // 2, 256)
    denom = float(np.dot(y, y))
    for lag in range(1, max_lag + 1):
        ac = float(np.dot(y[:-lag], y[lag:]) / max(denom, 1e-12))
        if ac < threshold:
            return float(abs(md[idx[min(lag, len(idx) - 1)]] - md[idx[0]]))
    return float(abs(md[idx[max_lag]] - md[idx[0]]))


def window_repetition_score(md: np.ndarray, gr: np.ndarray, mask: np.ndarray, cfg: Config) -> dict[str, float]:
    idx_all = np.flatnonzero(mask & np.isfinite(md) & np.isfinite(gr))
    if len(idx_all) < 24:
        return {"repeat_median_matches": np.nan, "repeat_p90_matches": np.nan, "repeat_best_nonlocal_corr": np.nan}
    rng = np.random.default_rng(abs(hash(str(len(md)) + str(float(md[0])))) % (2**32))
    if len(idx_all) > int(cfg.repeat_sample_count):
        idx = np.sort(rng.choice(idx_all, size=int(cfg.repeat_sample_count), replace=False))
    else:
        idx = idx_all
    half = float(cfg.repeat_window_md_ft) / 2.0
    u = np.linspace(-half, half, 31, dtype=float)
    windows = []
    centers = []
    for i in idx:
        vals = np.interp(md[i] + u, md, gr, left=np.nan, right=np.nan)
        ok = np.isfinite(vals)
        if ok.sum() < 16:
            continue
        vals = np.where(ok, vals, np.nanmean(vals[ok]))
        vals = vals - float(np.mean(vals))
        sd = float(np.std(vals))
        if sd < 1e-9:
            continue
        windows.append(vals / sd)
        centers.append(float(md[i]))
    if len(windows) < 8:
        return {"repeat_median_matches": np.nan, "repeat_p90_matches": np.nan, "repeat_best_nonlocal_corr": np.nan}
    W = np.vstack(windows)
    centers = np.asarray(centers, dtype=float)
    C = (W @ W.T) / W.shape[1]
    nonlocal_mask = np.abs(centers[:, None] - centers[None, :]) > max(float(cfg.repeat_window_md_ft), 1.0)
    np.fill_diagonal(nonlocal_mask, False)
    matches = np.sum((C > float(cfg.repeat_corr_threshold)) & nonlocal_mask, axis=1)
    best = np.where(nonlocal_mask, C, np.nan)
    return {
        "repeat_median_matches": float(np.nanmedian(matches)),
        "repeat_p90_matches": float(np.nanpercentile(matches, 90)),
        "repeat_best_nonlocal_corr": float(np.nanmedian(np.nanmax(best, axis=1))),
    }


def classify_regime(h0_rmse: float, delta_p05: float, delta_p95: float, cfg: Config) -> str:
    if h0_rmse <= float(cfg.anchor_safe_rmse_ft):
        return "anchor_safe"
    if h0_rmse >= float(cfg.dynamic_rmse_ft):
        if delta_p05 < -8.0 and delta_p95 > 8.0:
            return "oscillating"
        if abs(delta_p95) >= abs(delta_p05):
            return "drift_up"
        return "drift_down"
    return "intermediate"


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

        smooth_rows = window_rows(md, cfg.smooth_md_ft)
        local_rows = window_rows(md, cfg.local_md_ft)
        long_rows = window_rows(md, cfg.long_md_ft)
        gr_smooth = rolling_mean(gr, smooth_rows)
        gr_local = rolling_mean(gr, local_rows)
        gr_long = rolling_mean(gr, long_rows)
        gr_vol = rolling_std(gr, local_rows)
        dgr = safe_gradient(gr_smooth, md)
        dgr_long = safe_gradient(gr_long, md)
        delta = tvt - anchor_tvt
        v_tvt = safe_gradient(delta, md)

        h0_rmse = rmse(delta[hidden])
        delta_hidden = delta[hidden]
        delta_p05 = float(np.nanpercentile(delta_hidden, 5))
        delta_p95 = float(np.nanpercentile(delta_hidden, 95))
        regime = classify_regime(h0_rmse, delta_p05, delta_p95, cfg)
        gr_eval = gr[hidden]
        dgr_eval = dgr[hidden]
        v_eval = v_tvt[hidden]
        gr_state = gr_smooth - float(gr_smooth[anchor])
        local_state = gr_local - float(gr_local[anchor])
        long_state = gr_long - float(gr_long[anchor])
        vol_state = gr_vol - float(gr_vol[anchor])
        rep = window_repetition_score(md, gr_smooth, hidden, cfg)
        md_hidden = md[hidden]
        future_md_span = float(md_hidden[-1] - md_hidden[0]) if len(md_hidden) else 0.0

        row: dict[str, Any] = {
            "well": well.name,
            "n_samples": int(len(md)),
            "n_hidden": int(hidden.sum()),
            "anchor_md": float(md[anchor]),
            "future_md_span": future_md_span,
            "h0_rmse": h0_rmse,
            "delta_p05": delta_p05,
            "delta_p50": float(np.nanmedian(delta_hidden)),
            "delta_p95": delta_p95,
            "delta_range": float(np.nanmax(delta_hidden) - np.nanmin(delta_hidden)),
            "delta_abs_p95": float(np.nanpercentile(np.abs(delta_hidden), 95)),
            "tvt_velocity_rms": rmse(v_eval),
            "tvt_turns_per_1000ft": 1000.0 * sign_changes(v_eval, eps=0.002) / max(future_md_span, 1.0),
            "regime": regime,
            "gr_eval_p05": float(np.nanpercentile(gr_eval, 5)),
            "gr_eval_p50": float(np.nanmedian(gr_eval)),
            "gr_eval_p95": float(np.nanpercentile(gr_eval, 95)),
            "gr_eval_iqr": float(np.nanpercentile(gr_eval, 75) - np.nanpercentile(gr_eval, 25)),
            "gr_smooth_state_abs_p95": float(np.nanpercentile(np.abs(gr_state[hidden]), 95)),
            "gr_local_state_abs_p95": float(np.nanpercentile(np.abs(local_state[hidden]), 95)),
            "gr_long_state_abs_p95": float(np.nanpercentile(np.abs(long_state[hidden]), 95)),
            "gr_vol_state_abs_p95": float(np.nanpercentile(np.abs(vol_state[hidden]), 95)),
            "gr_slope_abs_p50": float(np.nanpercentile(np.abs(dgr_eval), 50)),
            "gr_slope_abs_p95": float(np.nanpercentile(np.abs(dgr_eval), 95)),
            "gr_long_slope_abs_p95": float(np.nanpercentile(np.abs(dgr_long[hidden]), 95)),
            "gr_slope_energy": float(np.nanmean(dgr_eval**2)),
            "gr_plateau_frac": float(np.nanmean(np.abs(dgr_eval) < 0.01)),
            "gr_slope_turns_per_1000ft": 1000.0 * sign_changes(dgr_eval, eps=0.01) / max(future_md_span, 1.0),
            "gr_autocorr_len_50_md": autocorr_length(md, gr_smooth, hidden, threshold=0.5),
            "corr_gr_smooth_delta": corr(gr_smooth[hidden], delta_hidden),
            "corr_gr_state_delta": corr(gr_state[hidden], delta_hidden),
            "corr_gr_local_state_delta": corr(local_state[hidden], delta_hidden),
            "corr_gr_vol_abs_delta": corr(gr_vol[hidden], np.abs(delta_hidden)),
            "corr_dgr_tvt_velocity": corr(dgr_eval, v_eval),
            "corr_gr_long_state_delta": corr(long_state[hidden], delta_hidden),
            **rep,
        }
        case = {
            "well": well.name,
            "md": md.astype(np.float32),
            "hidden": hidden,
            "anchor": anchor,
            "gr": gr.astype(np.float32),
            "gr_smooth": gr_smooth.astype(np.float32),
            "gr_local": gr_local.astype(np.float32),
            "gr_vol": gr_vol.astype(np.float32),
            "dgr": dgr.astype(np.float32),
            "tvt": tvt.astype(np.float32),
            "h0": np.full(len(md), anchor_tvt, dtype=np.float32),
            "delta": delta.astype(np.float32),
            **row,
        }
        return row, case, None
    except Exception:
        return None, None, traceback.format_exc()


def plot_case(case: dict[str, Any], out_path: Path) -> None:
    md = case["md"]
    hidden = case["hidden"]
    anchor = int(case["anchor"])
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["gr"], color="0.65", lw=0.55, label="GR raw")
    axes[0].plot(md, case["gr_smooth"], color="black", lw=1.0, label="GR smooth")
    axes[0].plot(md, case["gr_local"], color="tab:blue", lw=0.9, label="GR local mean")
    axes[0].axvline(md[anchor], color="tab:green", lw=1.0, label="anchor")
    axes[0].fill_between(md, np.nanmin(case["gr"]), np.nanmax(case["gr"]), where=hidden, color="tab:orange", alpha=0.06)
    axes[0].set_ylabel("GR_h")
    axes[0].legend(loc="best", fontsize=8, ncol=4)

    axes[1].plot(md, case["delta"], color="black", lw=1.0, label="TVT - anchor")
    axes[1].axhline(0, color="0.3", lw=0.8)
    axes[1].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[1].set_ylabel("Delta TVT")
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(md, case["dgr"], color="tab:red", lw=0.75, label="d GR_smooth / dMD")
    axes[2].axhline(0, color="0.3", lw=0.8)
    axes[2].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[2].set_ylabel("GR slope")
    axes[2].legend(loc="best", fontsize=8)

    axes[3].plot(md, case["gr_vol"], color="tab:purple", lw=0.9, label="local GR volatility")
    axes[3].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[3].set_ylabel("GR vol")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle(
        f"{case['well']} | {case['regime']} | H0 RMSE={case['h0_rmse']:.2f} | "
        f"repeat={case['repeat_best_nonlocal_corr']:.2f} | corr(dGR,vTVT)={case['corr_dgr_tvt_velocity']:.2f}"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_global(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    colors = {
        "anchor_safe": "tab:green",
        "intermediate": "0.45",
        "drift_up": "tab:red",
        "drift_down": "tab:blue",
        "oscillating": "tab:purple",
    }
    for regime, g in df.groupby("regime"):
        c = colors.get(str(regime), "0.5")
        axes[0, 0].scatter(g["gr_smooth_state_abs_p95"], g["h0_rmse"], s=13, alpha=0.5, color=c, label=regime)
        axes[0, 1].scatter(g["gr_slope_abs_p95"], g["h0_rmse"], s=13, alpha=0.5, color=c)
        axes[0, 2].scatter(g["repeat_best_nonlocal_corr"], g["h0_rmse"], s=13, alpha=0.5, color=c)
        axes[1, 0].scatter(g["gr_autocorr_len_50_md"], g["h0_rmse"], s=13, alpha=0.5, color=c)
        axes[1, 1].scatter(g["corr_dgr_tvt_velocity"].abs(), g["h0_rmse"], s=13, alpha=0.5, color=c)
        axes[1, 2].scatter(g["gr_slope_turns_per_1000ft"], g["tvt_turns_per_1000ft"], s=13, alpha=0.5, color=c)
    labels = [
        ("p95 |GR smooth - GR anchor|", "H0 RMSE"),
        ("p95 |dGR/dMD|", "H0 RMSE"),
        ("best nonlocal GR-window corr", "H0 RMSE"),
        ("GR autocorr length 0.5 (MD ft)", "H0 RMSE"),
        ("|corr(dGR, dTVT/dMD)|", "H0 RMSE"),
        ("GR slope turns / 1000 ft", "TVT turns / 1000 ft"),
    ]
    for ax, (xlab, ylab) in zip(axes.ravel(), labels):
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    path = out_dir / "grh_dynamics_global_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    feature_cols = [
        "gr_smooth_state_abs_p95",
        "gr_local_state_abs_p95",
        "gr_long_state_abs_p95",
        "gr_vol_state_abs_p95",
        "gr_slope_abs_p95",
        "gr_long_slope_abs_p95",
        "gr_slope_turns_per_1000ft",
        "gr_autocorr_len_50_md",
        "repeat_best_nonlocal_corr",
        "repeat_median_matches",
    ]
    rows = []
    y = df["h0_rmse"].to_numpy(float)
    for col in feature_cols:
        rows.append((col, abs(corr(df[col].to_numpy(float), y))))
    rows = sorted(rows, key=lambda x: -x[1])
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.barh([r[0] for r in rows[::-1]], [r[1] for r in rows[::-1]], color="0.35")
    ax.set_xlabel("|corr(feature, H0 RMSE)|")
    ax.grid(axis="x", alpha=0.2)
    path = out_dir / "grh_feature_h0_rmse_correlation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def summarize(df: pd.DataFrame, out_dir: Path, cfg: Config, errors: dict[str, str], figures: list[Path]) -> None:
    df.to_csv(out_dir / "grh_dynamics_per_well.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    grouped = (
        df.groupby("regime")
        .agg(
            n=("well", "size"),
            h0_rmse_median=("h0_rmse", "median"),
            gr_slope_p95_median=("gr_slope_abs_p95", "median"),
            gr_state_p95_median=("gr_smooth_state_abs_p95", "median"),
            repeat_corr_median=("repeat_best_nonlocal_corr", "median"),
            autocorr_len_median=("gr_autocorr_len_50_md", "median"),
            corr_dgr_vtvt_abs_median=("corr_dgr_tvt_velocity", lambda s: float(np.nanmedian(np.abs(s)))),
        )
        .reset_index()
    )
    grouped.to_csv(out_dir / "grh_dynamics_by_regime.csv", index=False)
    summary = {
        "n_wells": int(len(df)),
        "errors": int(len(errors)),
        "median_h0_rmse": float(df["h0_rmse"].median()),
        "median_gr_slope_abs_p95": float(df["gr_slope_abs_p95"].median()),
        "median_gr_state_abs_p95": float(df["gr_smooth_state_abs_p95"].median()),
        "median_repeat_best_nonlocal_corr": float(df["repeat_best_nonlocal_corr"].median()),
        "median_abs_corr_dgr_tvt_velocity": float(np.nanmedian(np.abs(df["corr_dgr_tvt_velocity"]))),
    }
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), **summary}, indent=2), encoding="utf-8")
    lines = [
        "# GR_h Dynamics NPZ Audit",
        "",
        "This audit characterizes horizontal GR dynamics before using it as a TVT matching signal.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## By Regime",
        "",
        "```csv",
        grouped.to_csv(index=False),
        "```",
        "",
        "## Immediate Read",
        "",
        "- If `repeat_best_nonlocal_corr` is high, GR windows are non-unique and local matching is unsafe.",
        "- If `gr_state_abs_p95` is low but H0 RMSE is high, GR_h is not exposing the TVT movement directly.",
        "- If `corr_dgr_tvt_velocity` is weak, the sign of TVT movement cannot be read from raw GR slope.",
        "- The useful object is likely a regime/context descriptor of GR_h, not a pointwise GR matcher.",
        "",
        "## Top H0 Failures",
        "",
        "```csv",
        df.sort_values("h0_rmse", ascending=False)
        .head(12)[
            [
                "well",
                "regime",
                "h0_rmse",
                "delta_p05",
                "delta_p95",
                "gr_smooth_state_abs_p95",
                "gr_slope_abs_p95",
                "repeat_best_nonlocal_corr",
                "corr_dgr_tvt_velocity",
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
    if not files:
        raise FileNotFoundError(f"No NPZ files found in {cfg.data_dir}")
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
                print(f"[grh-dyn] {n}/{len(files)} rows={len(rows)} errors={len(errors)}", flush=True)
    df = pd.DataFrame(rows).sort_values("well").reset_index(drop=True)
    figures = plot_global(df, out_dir)
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(exist_ok=True)
    pick_names: list[str] = []
    for subset in [
        df.sort_values("h0_rmse", ascending=False),
        df.sort_values("repeat_best_nonlocal_corr", ascending=False),
        df.sort_values("corr_dgr_tvt_velocity", key=lambda s: np.abs(s), ascending=False),
    ]:
        for well in subset["well"].head(max(1, int(cfg.plot_examples) // 3)):
            if well not in pick_names:
                pick_names.append(str(well))
    case_by_well = {str(c["well"]): c for c in cases}
    for well in pick_names[: int(cfg.plot_examples)]:
        case = case_by_well.get(well)
        if case is None:
            continue
        path = plot_dir / f"{well}_grh_dynamics.png"
        plot_case(case, path)
        figures.append(path)
    summarize(df, out_dir, cfg, errors, figures)
    print((out_dir / "report.md").read_text(encoding="utf-8").split("## Top H0 Failures")[0], flush=True)
    print(f"[grh-dyn] wrote {out_dir}", flush=True)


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
