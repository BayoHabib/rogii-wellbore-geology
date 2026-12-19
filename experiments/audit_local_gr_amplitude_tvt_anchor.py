#!/usr/bin/env python3
"""Audit local GR amplitude as a proxy for TVT deviation from the anchor.

The hypothesis is that the local GR amplitude band is informative about
variations of TVT relative to the last known anchor:

    A_h(MD) = q_high(GR_h local window) - q_low(GR_h local window)
    target = |TVT_true - TVT_anchor|

This script measures:

* per-well correlations between local amplitude descriptors and |delta TVT|;
* lead/lag relationships between amplitude changes and TVT changes;
* OOF point-level predictability of |delta TVT| using amplitude-only features;
* OOF well-level detectability of H0 failures using amplitude summaries.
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, balanced_accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tvt_hypothesis_bundle_real import Config as BundleConfig
from run_tvt_hypothesis_bundle_real import load_case


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/local_gr_amplitude_tvt_anchor_audit"
    jobs: int = 8
    max_wells: int = 0
    md_stride: int = 1
    typewell_step_ft: float = 4.0
    smooth_md_ft: float = 32.0
    amp_windows_md_ft: str = "80,160,320,640"
    q_low: float = 0.10
    q_high: float = 0.90
    point_stride: int = 12
    dynamic_abs_delta_ft: float = 8.0
    h0_failure_rmse_ft: float = 12.0
    n_splits: int = 5
    n_estimators: int = 500
    max_depth: int = 8
    min_samples_leaf: int = 8
    plot_examples: int = 18
    seed: int = 42


def parse_windows(text: str) -> list[float]:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("amp_windows_md_ft is empty")
    return vals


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
    axis = np.asarray(axis, dtype=float)
    d = np.diff(axis[np.isfinite(axis)])
    d = d[np.isfinite(d) & (d > 0)]
    return max(float(np.nanmedian(d)), 1e-6) if len(d) else 1.0


def rows_for_md(md: np.ndarray, width_ft: float) -> int:
    rows = max(3, int(round(float(width_ft) / median_step(md))))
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


def best_lag_corr(md: np.ndarray, amp: np.ndarray, target: np.ndarray, mask: np.ndarray, max_lag_md: float = 600.0) -> tuple[float, float]:
    idx = np.flatnonzero(mask & np.isfinite(md) & np.isfinite(amp) & np.isfinite(target))
    if len(idx) < 32:
        return float("nan"), float("nan")
    step = median_step(md[idx])
    max_lag_rows = max(1, int(round(max_lag_md / step)))
    best_c = float("nan")
    best_lag = float("nan")
    for lag in range(-max_lag_rows, max_lag_rows + 1):
        if lag < 0:
            x = amp[idx[-lag:]]
            y = target[idx[: lag]]
            lag_md = lag * step
        elif lag > 0:
            x = amp[idx[:-lag]]
            y = target[idx[lag:]]
            lag_md = lag * step
        else:
            x = amp[idx]
            y = target[idx]
            lag_md = 0.0
        c = corr(x, y)
        if np.isfinite(c) and (not np.isfinite(best_c) or abs(c) > abs(best_c)):
            best_c = c
            best_lag = float(lag_md)
    return float(best_c), float(best_lag)


def process_file(path: str, cfg_dict: dict[str, Any]) -> tuple[dict[str, Any] | None, pd.DataFrame | None, dict[str, Any] | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        bcfg = BundleConfig(data_dir=cfg.data_dir, md_stride=cfg.md_stride, typewell_step_ft=cfg.typewell_step_ft)
        well, _ = load_case(Path(path), bcfg)
        md = np.asarray(well.md, dtype=float)
        gr = fill_by_axis(md, well.gr)
        tvt = fill_by_axis(md, well.tvt_true)
        anchor = int(well.anchor_index)
        anchor_tvt = float(well.tvt_input[anchor])
        hidden = (~well.observed_mask) & (np.arange(len(md)) > anchor)
        if hidden.sum() < 20:
            return None, None, None, "not enough hidden rows"

        smooth = rolling_mean(gr, rows_for_md(md, cfg.smooth_md_ft))
        delta = tvt - anchor_tvt
        abs_delta = np.abs(delta)
        d_abs_delta = gradient(abs_delta, md)
        windows = parse_windows(cfg.amp_windows_md_ft)
        features: dict[str, np.ndarray] = {}
        for w in windows:
            key = str(int(w))
            rows = rows_for_md(md, w)
            low = rolling_quantile(smooth, rows, cfg.q_low)
            high = rolling_quantile(smooth, rows, cfg.q_high)
            amp = high - low
            center = 0.5 * (low + high)
            anchor_amp = max(float(amp[anchor]), 1e-6)
            features[f"amp_{key}"] = amp
            features[f"amp_ratio_{key}"] = amp / anchor_amp
            features[f"amp_delta_{key}"] = amp - anchor_amp
            features[f"amp_slope_{key}"] = gradient(amp, md)
            features[f"center_shift_{key}"] = center - float(center[anchor])
        features["gr_smooth"] = smooth
        features["gr_slope"] = gradient(smooth, md)
        features["md_since_anchor"] = md - float(md[anchor])
        suffix_span = max(float(md[hidden][-1] - md[anchor]), 1e-6)
        features["s_since_anchor"] = np.clip(features["md_since_anchor"] / suffix_span, 0.0, 1.0)

        h0_rmse = rmse(delta[hidden])
        row: dict[str, Any] = {
            "well": well.name,
            "n_samples": int(len(md)),
            "n_hidden": int(hidden.sum()),
            "anchor_md": float(md[anchor]),
            "future_md_span": float(md[hidden][-1] - md[hidden][0]),
            "h0_rmse": h0_rmse,
            "h0_failure": int(h0_rmse > float(cfg.h0_failure_rmse_ft)),
            "delta_abs_p50": float(np.nanmedian(abs_delta[hidden])),
            "delta_abs_p95": float(np.nanpercentile(abs_delta[hidden], 95)),
            "delta_range": float(np.nanmax(delta[hidden]) - np.nanmin(delta[hidden])),
        }
        for w in windows:
            key = str(int(w))
            amp = features[f"amp_{key}"]
            ratio = features[f"amp_ratio_{key}"]
            amp_delta = features[f"amp_delta_{key}"]
            row[f"amp_{key}_anchor"] = float(amp[anchor])
            row[f"amp_{key}_future_median"] = float(np.nanmedian(amp[hidden]))
            row[f"amp_ratio_{key}_future_median"] = float(np.nanmedian(ratio[hidden]))
            row[f"amp_ratio_{key}_future_p95"] = float(np.nanpercentile(ratio[hidden], 95))
            row[f"amp_delta_{key}_future_p95"] = float(np.nanpercentile(amp_delta[hidden], 95))
            row[f"corr_amp_{key}_abs_delta"] = corr(amp[hidden], abs_delta[hidden])
            row[f"corr_amp_ratio_{key}_abs_delta"] = corr(ratio[hidden], abs_delta[hidden])
            row[f"corr_amp_delta_{key}_abs_delta"] = corr(amp_delta[hidden], abs_delta[hidden])
            row[f"corr_amp_slope_{key}_d_abs_delta"] = corr(features[f"amp_slope_{key}"][hidden], d_abs_delta[hidden])
            best_c, best_lag = best_lag_corr(md, amp_delta, abs_delta, hidden)
            row[f"best_lag_corr_amp_delta_{key}_abs_delta"] = best_c
            row[f"best_lag_md_amp_delta_{key}_abs_delta"] = best_lag

        point_idx = np.flatnonzero(hidden)
        stride = max(1, int(cfg.point_stride))
        point_idx = point_idx[::stride]
        point_rows = {
            "well": np.repeat(well.name, len(point_idx)),
            "row": point_idx,
            "md": md[point_idx],
            "target_abs_delta": abs_delta[point_idx],
            "target_dynamic": (abs_delta[point_idx] > float(cfg.dynamic_abs_delta_ft)).astype(int),
            "target_delta": delta[point_idx],
        }
        for name, values in features.items():
            point_rows[name] = np.asarray(values, dtype=float)[point_idx]
        point_df = pd.DataFrame(point_rows)
        case = {
            "well": well.name,
            "md": md.astype(np.float32),
            "hidden": hidden,
            "anchor": anchor,
            "delta": delta.astype(np.float32),
            "abs_delta": abs_delta.astype(np.float32),
            "gr": gr.astype(np.float32),
            **{k: np.asarray(v, dtype=np.float32) for k, v in features.items()},
            **row,
        }
        return row, point_df, case, None
    except Exception:
        return None, None, None, traceback.format_exc()


def feature_columns(points: pd.DataFrame) -> list[str]:
    skip = {"well", "row", "md", "target_abs_delta", "target_dynamic", "target_delta"}
    return [c for c in points.columns if c not in skip]


def fit_oof_points(points: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    points = points.replace([np.inf, -np.inf], np.nan).dropna(subset=["target_abs_delta", "target_dynamic"]).reset_index(drop=True)
    cols = feature_columns(points)
    X = np.array(points[cols].to_numpy(float), copy=True)
    med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    y_reg = points["target_abs_delta"].to_numpy(float)
    y_cls = points["target_dynamic"].to_numpy(int)
    groups = points["well"].to_numpy(str)
    unique_groups = np.unique(groups)
    n_splits = min(int(cfg.n_splits), len(unique_groups))
    if n_splits < 2:
        raise ValueError("not enough wells for GroupKFold")
    pred_abs = np.full(len(points), np.nan, dtype=float)
    pred_dyn = np.full(len(points), np.nan, dtype=float)
    gkf = GroupKFold(n_splits=n_splits)
    for fold, (tr, va) in enumerate(gkf.split(X, y_cls, groups), 1):
        reg = RandomForestRegressor(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            min_samples_leaf=int(cfg.min_samples_leaf),
            random_state=int(cfg.seed) + fold,
            n_jobs=-1,
        )
        clf = RandomForestClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            min_samples_leaf=int(cfg.min_samples_leaf),
            class_weight="balanced",
            random_state=int(cfg.seed) + 100 + fold,
            n_jobs=-1,
        )
        reg.fit(X[tr], y_reg[tr])
        clf.fit(X[tr], y_cls[tr])
        pred_abs[va] = reg.predict(X[va])
        pred_dyn[va] = clf.predict_proba(X[va])[:, 1]
    out = points[["well", "row", "md", "target_abs_delta", "target_dynamic", "target_delta"]].copy()
    out["pred_abs_delta"] = pred_abs
    out["pred_dynamic_prob"] = pred_dyn
    metrics = {
        "n_points": int(len(out)),
        "n_wells": int(len(unique_groups)),
        "abs_delta_mae": float(mean_absolute_error(y_reg, pred_abs)),
        "abs_delta_rmse": rmse(pred_abs - y_reg),
        "abs_delta_corr": corr(pred_abs, y_reg),
        "dynamic_rate": float(np.mean(y_cls)),
        "dynamic_balanced_accuracy_at_0p5": float(balanced_accuracy_score(y_cls, pred_dyn >= 0.5)),
    }
    if len(np.unique(y_cls)) > 1:
        metrics["dynamic_auc"] = float(roc_auc_score(y_cls, pred_dyn))
        metrics["dynamic_average_precision"] = float(average_precision_score(y_cls, pred_dyn))
    else:
        metrics["dynamic_auc"] = float("nan")
        metrics["dynamic_average_precision"] = float("nan")
    return out, pd.DataFrame([metrics])


def fit_oof_wells(wells: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_cols = [c for c in wells.columns if c.startswith("amp_") or c.startswith("corr_amp") or c.startswith("best_lag")]
    feature_cols += ["future_md_span", "delta_range"]
    # delta_range is audit-only and not available at inference; keep a no-leak variant separately.
    noleak_cols = [c for c in feature_cols if c != "delta_range"]
    X = np.array(wells[noleak_cols].replace([np.inf, -np.inf], np.nan).to_numpy(float), copy=True)
    med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    y = wells["h0_failure"].to_numpy(int)
    groups = wells["well"].to_numpy(str)
    n_splits = min(int(cfg.n_splits), len(wells))
    pred = np.full(len(wells), np.nan, dtype=float)
    gkf = GroupKFold(n_splits=n_splits)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups), 1):
        clf = RandomForestClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            min_samples_leaf=max(2, int(cfg.min_samples_leaf) // 2),
            class_weight="balanced",
            random_state=int(cfg.seed) + 200 + fold,
            n_jobs=-1,
        )
        clf.fit(X[tr], y[tr])
        pred[va] = clf.predict_proba(X[va])[:, 1]
    out = wells[["well", "h0_rmse", "h0_failure"]].copy()
    out["pred_h0_failure_prob"] = pred
    metrics = {
        "n_wells": int(len(wells)),
        "h0_failure_rate": float(np.mean(y)),
        "h0_failure_balanced_accuracy_at_0p5": float(balanced_accuracy_score(y, pred >= 0.5)),
    }
    if len(np.unique(y)) > 1:
        metrics["h0_failure_auc"] = float(roc_auc_score(y, pred))
        metrics["h0_failure_average_precision"] = float(average_precision_score(y, pred))
    else:
        metrics["h0_failure_auc"] = float("nan")
        metrics["h0_failure_average_precision"] = float("nan")
    return out, pd.DataFrame([metrics])


def plot_global(wells: pd.DataFrame, point_oof: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    axes[0, 0].scatter(wells["amp_ratio_160_future_median"], wells["delta_abs_p95"], s=14, alpha=0.45)
    axes[0, 0].set_xlabel("median future amp_ratio_160")
    axes[0, 0].set_ylabel("p95 |TVT-anchor|")
    axes[0, 1].scatter(wells["amp_delta_160_future_p95"], wells["h0_rmse"], s=14, alpha=0.45)
    axes[0, 1].set_xlabel("p95 future amp_delta_160")
    axes[0, 1].set_ylabel("H0 RMSE")
    axes[0, 2].scatter(wells["corr_amp_delta_160_abs_delta"], wells["h0_rmse"], s=14, alpha=0.45)
    axes[0, 2].set_xlabel("per-well corr(amp_delta_160, |delta|)")
    axes[0, 2].set_ylabel("H0 RMSE")
    axes[1, 0].scatter(point_oof["target_abs_delta"], point_oof["pred_abs_delta"], s=3, alpha=0.1)
    axes[1, 0].set_xlabel("true |TVT-anchor|")
    axes[1, 0].set_ylabel("OOF predicted |TVT-anchor|")
    axes[1, 1].scatter(point_oof["pred_dynamic_prob"], point_oof["target_abs_delta"], s=3, alpha=0.1)
    axes[1, 1].set_xlabel("OOF dynamic probability")
    axes[1, 1].set_ylabel("true |TVT-anchor|")
    bins = pd.qcut(point_oof["pred_dynamic_prob"], 10, duplicates="drop")
    b = point_oof.groupby(bins, observed=True)["target_dynamic"].mean()
    axes[1, 2].plot(np.arange(len(b)), b.to_numpy(), marker="o")
    axes[1, 2].set_xlabel("pred_dynamic_prob decile")
    axes[1, 2].set_ylabel("empirical P(|delta|>threshold)")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    path = out_dir / "local_gr_amplitude_global.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def plot_case(case: dict[str, Any], out_path: Path) -> None:
    md = case["md"]
    hidden = case["hidden"]
    anchor = int(case["anchor"])
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["gr_smooth"], color="black", lw=1.0, label="GR smooth")
    axes[0].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[0].fill_between(md, np.nanmin(case["gr_smooth"]), np.nanmax(case["gr_smooth"]), where=hidden, color="tab:orange", alpha=0.06)
    axes[0].set_ylabel("GR")
    axes[0].legend(fontsize=8)
    axes[1].plot(md, case["abs_delta"], color="black", lw=1.0, label="|TVT-anchor|")
    axes[1].plot(md, case["amp_delta_160"], color="tab:purple", lw=0.9, label="amp_delta_160")
    axes[1].axhline(0, color="0.3", lw=0.8)
    axes[1].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[1].set_ylabel("Magnitude")
    axes[1].legend(fontsize=8)
    axes[2].plot(md, case["amp_ratio_160"], color="tab:purple", lw=0.9, label="amp_ratio_160")
    axes[2].plot(md, case["amp_ratio_320"], color="tab:blue", lw=0.9, label="amp_ratio_320")
    axes[2].axhline(1.0, color="0.3", lw=0.8)
    axes[2].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[2].set_ylabel("Amp ratio")
    axes[2].legend(fontsize=8)
    axes[3].plot(md, case["amp_slope_160"], color="tab:red", lw=0.8, label="d amp_160 / dMD")
    axes[3].plot(md, case["center_shift_160"], color="tab:orange", lw=0.8, label="center_shift_160")
    axes[3].axhline(0, color="0.3", lw=0.8)
    axes[3].axvline(md[anchor], color="tab:green", lw=1.0)
    axes[3].set_ylabel("Derivative / center")
    axes[3].set_xlabel("MD")
    axes[3].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle(
        f"{case['well']} | H0={case['h0_rmse']:.2f} | "
        f"corr amp160 abs_delta={case.get('corr_amp_delta_160_abs_delta', np.nan):.2f}"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize(
    wells: pd.DataFrame,
    points: pd.DataFrame,
    point_oof: pd.DataFrame,
    point_metrics: pd.DataFrame,
    well_oof: pd.DataFrame,
    well_metrics: pd.DataFrame,
    figures: list[Path],
    out_dir: Path,
    cfg: Config,
    errors: dict[str, str],
) -> None:
    wells.to_csv(out_dir / "well_amplitude_metrics.csv", index=False)
    points.to_csv(out_dir / "point_amplitude_rows.csv", index=False)
    point_oof.to_csv(out_dir / "point_oof_amplitude_predictions.csv", index=False)
    point_metrics.to_csv(out_dir / "point_oof_metrics.csv", index=False)
    well_oof.to_csv(out_dir / "well_oof_h0_failure_predictions.csv", index=False)
    well_metrics.to_csv(out_dir / "well_oof_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    corr_rows = []
    for c in wells.columns:
        if c.startswith("corr_amp") or c.startswith("best_lag"):
            corr_rows.append({"feature": c, "median": float(np.nanmedian(wells[c])), "mean": float(np.nanmean(wells[c]))})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "amplitude_relation_summary.csv", index=False)
    summary = {
        "n_wells": int(len(wells)),
        "n_points": int(len(points)),
        "errors": int(len(errors)),
        "median_h0_rmse": float(wells["h0_rmse"].median()),
        "median_corr_amp_delta_160_abs_delta": float(np.nanmedian(wells["corr_amp_delta_160_abs_delta"])),
        "median_abs_corr_amp_delta_160_abs_delta": float(np.nanmedian(np.abs(wells["corr_amp_delta_160_abs_delta"]))),
        "point_abs_delta_mae": float(point_metrics["abs_delta_mae"].iloc[0]),
        "point_abs_delta_corr": float(point_metrics["abs_delta_corr"].iloc[0]),
        "point_dynamic_auc": float(point_metrics["dynamic_auc"].iloc[0]),
        "well_h0_failure_auc": float(well_metrics["h0_failure_auc"].iloc[0]),
    }
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), **summary}, indent=2), encoding="utf-8")
    lines = [
        "# Local GR Amplitude vs TVT-Anchor Audit",
        "",
        "This audit tests whether local GR amplitude explains variations of TVT relative to the anchor.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Point OOF Metrics",
        "",
        "```csv",
        point_metrics.to_csv(index=False),
        "```",
        "",
        "## Well OOF Metrics",
        "",
        "```csv",
        well_metrics.to_csv(index=False),
        "```",
        "",
        "## Amplitude Relation Summary",
        "",
        "```csv",
        corr_df.sort_values("median", ascending=False).head(20).to_csv(index=False),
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
    point_frames: list[pd.DataFrame] = []
    cases: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, str(path), cfg_dict): path for path in files}
        for n, fut in enumerate(as_completed(futs), 1):
            row, point_df, case, err = fut.result()
            if row is not None:
                rows.append(row)
            if point_df is not None:
                point_frames.append(point_df)
            if case is not None:
                cases.append(case)
            if err is not None:
                errors[futs[fut].stem] = err
            if n % 50 == 0:
                print(f"[amp-audit] {n}/{len(files)} wells={len(rows)} errors={len(errors)}", flush=True)
    wells = pd.DataFrame(rows).sort_values("well").reset_index(drop=True)
    points = pd.concat(point_frames, ignore_index=True)
    point_oof, point_metrics = fit_oof_points(points, cfg)
    well_oof, well_metrics = fit_oof_wells(wells, cfg)
    figures = plot_global(wells, point_oof, out_dir)
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(exist_ok=True)
    picks: list[str] = []
    for subset in [
        wells.sort_values("corr_amp_delta_160_abs_delta", ascending=False),
        wells.sort_values("h0_rmse", ascending=False),
        wells.sort_values("amp_ratio_160_future_p95", ascending=False),
    ]:
        for well in subset["well"].head(max(1, int(cfg.plot_examples) // 3)):
            well = str(well)
            if well not in picks:
                picks.append(well)
    case_by_well = {str(c["well"]): c for c in cases}
    for well in picks[: int(cfg.plot_examples)]:
        case = case_by_well.get(well)
        if case is None:
            continue
        path = plot_dir / f"{well}_local_gr_amplitude_tvt_anchor.png"
        plot_case(case, path)
        figures.append(path)
    summarize(wells, points, point_oof, point_metrics, well_oof, well_metrics, figures, out_dir, cfg, errors)
    print((out_dir / "report.md").read_text(encoding="utf-8").split("## Amplitude Relation Summary")[0], flush=True)
    print(f"[amp-audit] wrote {out_dir}", flush=True)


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
