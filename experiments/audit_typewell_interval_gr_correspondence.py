"""Audit GR correspondence after TVT interval correspondence.

This script assumes the primary mapping has already been defined geometrically:

    horizontal segment [TVT_h[i], TVT_h[i + 1]]
        -> native typewell interval range [TVT_t[j], TVT_t[k + 1]]

Only after this interval localization do we ask what the GR signals say.
The audit intentionally reports raw GR metrics first.  Optional normalized
metrics can be derived later, but should not be hidden inside the core audit.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_typewell_interval_gr_correspondence"
    max_wells: int = 0
    diagnostic_wells: int = 16
    export_segment_level: bool = False
    flat_delta_eps: float = 1.0


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def sorted_unique_tvt_gr(t_tvt: np.ndarray, t_gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"TVT": np.asarray(t_tvt, dtype=float), "GR": np.asarray(t_gr, dtype=float)})
    df = df[np.isfinite(df["TVT"].to_numpy()) & np.isfinite(df["GR"].to_numpy())].copy()
    if df.empty:
        return np.array([], dtype=float), np.array([], dtype=float)
    df = df.groupby("TVT", as_index=False, sort=True)["GR"].mean()
    return df["TVT"].to_numpy(dtype=float), df["GR"].to_numpy(dtype=float)


def locate_interval_idx(values: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    n_intervals = max(len(axis) - 1, 0)
    idx = np.full(len(x), -1, dtype=np.int64)
    alpha = np.full(len(x), np.nan, dtype=np.float32)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool), alpha

    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    left = right - 1
    idx_inside = left.astype(np.int64)
    width = np.maximum(axis[idx_inside + 1] - axis[idx_inside], 1e-9)
    alpha_inside = (x[inside] - axis[idx_inside]) / width
    idx[inside] = idx_inside
    alpha[inside] = np.clip(alpha_inside, 0.0, 1.0).astype(np.float32)
    return idx, inside, alpha


def build_sparse(values: np.ndarray, op: str) -> list[np.ndarray]:
    arr = np.asarray(values, dtype=float)
    tables = [arr]
    k = 1
    while (1 << k) <= len(arr):
        prev = tables[-1]
        half = 1 << (k - 1)
        if op == "min":
            tables.append(np.minimum(prev[:-half], prev[half:]))
        elif op == "max":
            tables.append(np.maximum(prev[:-half], prev[half:]))
        else:
            raise ValueError(op)
        k += 1
    return tables


def range_query_sparse(tables: list[np.ndarray], left: np.ndarray, right: np.ndarray, op: str) -> np.ndarray:
    out = np.full(len(left), np.nan, dtype=np.float32)
    valid = (left >= 0) & (right >= left)
    if not np.any(valid):
        return out
    l = left[valid].astype(np.int64)
    r = right[valid].astype(np.int64)
    length = r - l + 1
    k = np.floor(np.log2(length)).astype(np.int64)
    offset = length - (1 << k)
    vals = np.empty(len(l), dtype=float)
    for kk in np.unique(k):
        m = k == kk
        table = tables[int(kk)]
        a = table[l[m]]
        b = table[l[m] + offset[m]]
        vals[m] = np.minimum(a, b) if op == "min" else np.maximum(a, b)
    out[valid] = vals.astype(np.float32)
    return out


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "max": float(np.max(y)),
    }


def corr_safe(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return float("nan")
    if np.nanstd(a[m]) < 1e-9 or np.nanstd(b[m]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def nanmedian_or_nan(x: np.ndarray) -> float:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return float("nan")
    return float(np.median(y))


def analyze_well(path: Path, flat_delta_eps: float) -> tuple[dict[str, Any], pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)

    axis, type_gr = sorted_unique_tvt_gr(t_tvt, t_gr)
    if len(axis) < 2 or len(h_tvt) < 2:
        return {"well": well, "valid": False, "reason": "insufficient_axis_or_horizontal"}, pd.DataFrame()

    point_idx, point_inside, _ = locate_interval_idx(h_tvt, axis)
    left_tvt = h_tvt[:-1]
    right_tvt = h_tvt[1:]
    left_gr = h_gr[:-1]
    right_gr = h_gr[1:]
    left_md = h_md[:-1]
    right_md = h_md[1:]

    seg_valid = (
        np.isfinite(left_tvt)
        & np.isfinite(right_tvt)
        & np.isfinite(left_gr)
        & np.isfinite(right_gr)
        & np.isfinite(left_md)
        & np.isfinite(right_md)
    )
    seg_inside = seg_valid & point_inside[:-1] & point_inside[1:]
    visible = np.isfinite(h_tvt_input)
    seg_visible = visible[:-1] & visible[1:] & seg_valid
    seg_eval = h_eval_mask[:-1] & h_eval_mask[1:] & seg_valid
    seg_bridge = ((visible[:-1] & h_eval_mask[1:]) | (h_eval_mask[:-1] & visible[1:])) & seg_valid

    start_idx = point_idx[:-1]
    end_idx = point_idx[1:]
    lo_idx = np.where(seg_inside, np.minimum(start_idx, end_idx), -1).astype(np.int64)
    hi_idx = np.where(seg_inside, np.maximum(start_idx, end_idx), -1).astype(np.int64)
    n_type_intervals = np.where(seg_inside, hi_idx - lo_idx + 1, np.nan).astype(np.float32)

    h_gr_mean = 0.5 * (left_gr + right_gr)
    h_gr_min = np.minimum(left_gr, right_gr)
    h_gr_max = np.maximum(left_gr, right_gr)
    h_gr_range = h_gr_max - h_gr_min
    h_gr_delta = right_gr - left_gr

    type_gr_at_left = np.interp(left_tvt, axis, type_gr, left=np.nan, right=np.nan)
    type_gr_at_right = np.interp(right_tvt, axis, type_gr, left=np.nan, right=np.nan)
    type_gr_projected_mean = 0.5 * (type_gr_at_left + type_gr_at_right)
    type_gr_projected_delta = type_gr_at_right - type_gr_at_left

    sample_left = np.where(seg_inside, lo_idx, -1)
    sample_right = np.where(seg_inside, hi_idx + 1, -1)
    min_table = build_sparse(type_gr, "min")
    max_table = build_sparse(type_gr, "max")
    type_gr_min = range_query_sparse(min_table, sample_left, sample_right, "min")
    type_gr_max = range_query_sparse(max_table, sample_left, sample_right, "max")
    type_gr_range = type_gr_max - type_gr_min
    type_gr_interval_mean = 0.5 * (type_gr_min + type_gr_max)

    gr_overlap = np.maximum(0.0, np.minimum(h_gr_max, type_gr_max) - np.maximum(h_gr_min, type_gr_min))
    gr_union = np.maximum(h_gr_max, type_gr_max) - np.minimum(h_gr_min, type_gr_min)
    gr_overlap_frac = np.where(gr_union > 1e-9, gr_overlap / gr_union, np.where(gr_overlap == 0, 1.0, np.nan))
    h_mean_in_type_range = (h_gr_mean >= type_gr_min) & (h_gr_mean <= type_gr_max) & seg_inside
    h_range_inside_type_range = (h_gr_min >= type_gr_min) & (h_gr_max <= type_gr_max) & seg_inside
    type_range_inside_h_range = (type_gr_min >= h_gr_min) & (type_gr_max <= h_gr_max) & seg_inside

    raw_mean_residual = h_gr_mean - type_gr_projected_mean
    raw_interval_center_residual = h_gr_mean - type_gr_interval_mean
    raw_endpoint_abs_residual_mean = 0.5 * (np.abs(left_gr - type_gr_at_left) + np.abs(right_gr - type_gr_at_right))
    raw_endpoint_abs_residual_max = np.maximum(np.abs(left_gr - type_gr_at_left), np.abs(right_gr - type_gr_at_right))

    h_sign = np.sign(h_gr_delta)
    t_sign = np.sign(type_gr_projected_delta)
    nonflat = (np.abs(h_gr_delta) >= flat_delta_eps) & (np.abs(type_gr_projected_delta) >= flat_delta_eps) & seg_inside
    sign_match = (h_sign == t_sign) & nonflat

    segments = pd.DataFrame(
        {
            "well": well,
            "row_id_left": h_row[:-1],
            "row_id_right": h_row[1:],
            "MD_mid": 0.5 * (left_md + right_md),
            "TVT_left": left_tvt,
            "TVT_right": right_tvt,
            "GR_left": left_gr,
            "GR_right": right_gr,
            "segment_valid": seg_valid.astype(int),
            "segment_inside": seg_inside.astype(int),
            "segment_eval": seg_eval.astype(int),
            "segment_visible": seg_visible.astype(int),
            "segment_bridge": seg_bridge.astype(int),
            "lo_interval_idx": lo_idx,
            "hi_interval_idx": hi_idx,
            "n_type_intervals_overlapped": n_type_intervals,
            "h_gr_mean": h_gr_mean,
            "h_gr_min": h_gr_min,
            "h_gr_max": h_gr_max,
            "h_gr_range": h_gr_range,
            "h_gr_delta": h_gr_delta,
            "type_gr_at_left_tvt": type_gr_at_left,
            "type_gr_at_right_tvt": type_gr_at_right,
            "type_gr_projected_mean": type_gr_projected_mean,
            "type_gr_projected_delta": type_gr_projected_delta,
            "type_gr_min": type_gr_min,
            "type_gr_max": type_gr_max,
            "type_gr_range": type_gr_range,
            "type_gr_interval_mean": type_gr_interval_mean,
            "raw_mean_residual": raw_mean_residual,
            "raw_interval_center_residual": raw_interval_center_residual,
            "raw_endpoint_abs_residual_mean": raw_endpoint_abs_residual_mean,
            "raw_endpoint_abs_residual_max": raw_endpoint_abs_residual_max,
            "gr_overlap": gr_overlap,
            "gr_union": gr_union,
            "gr_overlap_frac": gr_overlap_frac,
            "h_mean_in_type_range": h_mean_in_type_range.astype(int),
            "h_range_inside_type_range": h_range_inside_type_range.astype(int),
            "type_range_inside_h_range": type_range_inside_h_range.astype(int),
            "nonflat_delta_pair": nonflat.astype(int),
            "delta_sign_match": sign_match.astype(int),
        }
    )

    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_typewell_points": int(len(axis)),
        "n_horizontal_points": int(len(h_tvt)),
    }

    def add_group(prefix: str, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        g = segments[m & seg_inside].copy()
        summary[f"{prefix}_n"] = int(m.sum())
        summary[f"{prefix}_inside_n"] = int((m & seg_inside).sum())
        summary[f"{prefix}_inside_frac"] = float((m & seg_inside).sum() / max(int(m.sum()), 1))
        for col in [
            "h_gr_mean",
            "type_gr_projected_mean",
            "type_gr_interval_mean",
            "raw_mean_residual",
            "raw_interval_center_residual",
            "raw_endpoint_abs_residual_mean",
            "raw_endpoint_abs_residual_max",
            "h_gr_range",
            "type_gr_range",
            "gr_overlap_frac",
            "n_type_intervals_overlapped",
        ]:
            vals = g[col].to_numpy(dtype=float) if len(g) else np.array([])
            if col.endswith("residual"):
                vals_for_abs = np.abs(vals)
                for k, v in safe_stats(vals_for_abs).items():
                    summary[f"{prefix}_abs_{col}_{k}"] = v
            for k, v in safe_stats(vals).items():
                summary[f"{prefix}_{col}_{k}"] = v
        if len(g):
            summary[f"{prefix}_h_mean_in_type_range_frac"] = float(g["h_mean_in_type_range"].mean())
            summary[f"{prefix}_h_range_inside_type_range_frac"] = float(g["h_range_inside_type_range"].mean())
            summary[f"{prefix}_type_range_inside_h_range_frac"] = float(g["type_range_inside_h_range"].mean())
            nonflat_n = int(g["nonflat_delta_pair"].sum())
            summary[f"{prefix}_nonflat_delta_pair_frac"] = float(nonflat_n / max(len(g), 1))
            summary[f"{prefix}_delta_sign_match_frac_nonflat"] = float(
                g.loc[g["nonflat_delta_pair"].astype(bool), "delta_sign_match"].mean()
            ) if nonflat_n else float("nan")
            summary[f"{prefix}_corr_h_mean_vs_type_projected_mean"] = corr_safe(
                g["h_gr_mean"].to_numpy(dtype=float), g["type_gr_projected_mean"].to_numpy(dtype=float)
            )
            summary[f"{prefix}_corr_h_delta_vs_type_projected_delta"] = corr_safe(
                g["h_gr_delta"].to_numpy(dtype=float), g["type_gr_projected_delta"].to_numpy(dtype=float)
            )
        else:
            for key in [
                "h_mean_in_type_range_frac",
                "h_range_inside_type_range_frac",
                "type_range_inside_h_range_frac",
                "nonflat_delta_pair_frac",
                "delta_sign_match_frac_nonflat",
                "corr_h_mean_vs_type_projected_mean",
                "corr_h_delta_vs_type_projected_delta",
            ]:
                summary[f"{prefix}_{key}"] = float("nan")

    add_group("all", seg_valid)
    add_group("eval", seg_eval)
    add_group("visible", seg_visible)
    add_group("bridge", seg_bridge)
    return summary, segments


def weighted_mean(df: pd.DataFrame, value_col: str, weight_col: str) -> float:
    v = df[value_col].to_numpy(dtype=float)
    w = df[weight_col].to_numpy(dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(v[m], weights=w[m]))


def summarize(per_well: pd.DataFrame) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    out: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
    }
    for prefix in ["all", "eval", "visible", "bridge"]:
        n = int(valid[f"{prefix}_n"].sum())
        inside = int(valid[f"{prefix}_inside_n"].sum())
        out[f"total_{prefix}_segments"] = n
        out[f"total_{prefix}_inside_segments"] = inside
        out[f"{prefix}_inside_frac_global"] = float(inside / max(n, 1))
        for col in [
            "raw_mean_residual",
            "abs_raw_mean_residual",
            "raw_interval_center_residual",
            "abs_raw_interval_center_residual",
            "raw_endpoint_abs_residual_mean",
            "raw_endpoint_abs_residual_max",
            "h_gr_range",
            "type_gr_range",
            "gr_overlap_frac",
            "n_type_intervals_overlapped",
        ]:
            for stat in ["mean", "median", "p90", "p95"]:
                c = f"{prefix}_{col}_{stat}"
                if c in valid.columns:
                    out[f"{c}_weighted_mean"] = weighted_mean(valid, c, f"{prefix}_inside_n")
                    out[f"{c}_median_well"] = nanmedian_or_nan(valid[c].to_numpy(dtype=float))
        for c in [
            f"{prefix}_h_mean_in_type_range_frac",
            f"{prefix}_h_range_inside_type_range_frac",
            f"{prefix}_type_range_inside_h_range_frac",
            f"{prefix}_nonflat_delta_pair_frac",
            f"{prefix}_delta_sign_match_frac_nonflat",
            f"{prefix}_corr_h_mean_vs_type_projected_mean",
            f"{prefix}_corr_h_delta_vs_type_projected_delta",
        ]:
            if c in valid.columns:
                out[f"{c}_weighted_mean"] = weighted_mean(valid, c, f"{prefix}_inside_n")
                out[f"{c}_median_well"] = nanmedian_or_nan(valid[c].to_numpy(dtype=float))
    return out


def plot_global_figures(per_well: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    valid = per_well[per_well["valid"].astype(bool)].copy()
    if valid.empty:
        return

    def finite(col: str) -> np.ndarray:
        if col not in valid.columns:
            return np.array([], dtype=float)
        v = valid[col].to_numpy(dtype=float)
        return v[np.isfinite(v)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].hist(finite("eval_abs_raw_mean_residual_median"), bins=60, alpha=0.75, label="median")
    axes[0, 0].hist(finite("eval_abs_raw_mean_residual_p95"), bins=60, alpha=0.55, label="p95")
    axes[0, 0].set_title("Eval GR mean residual after interval localization")
    axes[0, 0].set_xlabel("|horizontal mean GR - typewell projected mean GR|")
    axes[0, 0].set_ylabel("wells")
    axes[0, 0].legend()

    axes[0, 1].hist(finite("eval_gr_overlap_frac_mean"), bins=np.linspace(0, 1, 51), alpha=0.85)
    axes[0, 1].set_title("Eval GR interval overlap")
    axes[0, 1].set_xlabel("mean overlap fraction of GR ranges")

    axes[1, 0].hist(finite("eval_corr_h_mean_vs_type_projected_mean"), bins=np.linspace(-1, 1, 61), alpha=0.85)
    axes[1, 0].axvline(0.0, color="black", lw=0.8)
    axes[1, 0].set_title("Per-well correlation: h GR mean vs projected typewell GR")
    axes[1, 0].set_xlabel("correlation")

    axes[1, 1].hist(finite("eval_h_mean_in_type_range_frac"), bins=np.linspace(0, 1, 51), alpha=0.85)
    axes[1, 1].set_title("Horizontal mean GR contained in native typewell GR range")
    axes[1, 1].set_xlabel("fraction per well")
    fig.savefig(fig_dir / "global_interval_gr_correspondence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    x = valid["eval_abs_raw_mean_residual_median"].to_numpy(dtype=float)
    y = valid["eval_gr_overlap_frac_mean"].to_numpy(dtype=float)
    ax.scatter(x, y, s=18, alpha=0.55, color="tab:blue", edgecolor="none")
    ax.set_title("Per-well GR residual vs interval overlap")
    ax.set_xlabel("median abs raw GR residual")
    ax.set_ylabel("mean GR range overlap fraction")
    fig.savefig(fig_dir / "per_well_eval_gr_residual_overlap_scatter.png", dpi=150)
    plt.close(fig)


def plot_diagnostic_well(segments: pd.DataFrame, out_dir: Path) -> None:
    if segments.empty:
        return
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    well = str(segments["well"].iloc[0])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    inside = segments["segment_inside"].to_numpy(dtype=bool)
    eval_seg = segments["segment_eval"].to_numpy(dtype=bool)
    md = segments["MD_mid"].to_numpy(dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
    if np.any(eval_seg & inside):
        idx = np.flatnonzero(eval_seg & inside)
        axes[0].axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
    axes[0].plot(md[inside], segments.loc[inside, "h_gr_mean"], color="black", lw=0.8, label="horizontal mean GR")
    axes[0].plot(md[inside], segments.loc[inside, "type_gr_projected_mean"], color="tab:orange", lw=0.8, label="typewell projected GR")
    axes[0].set_title(f"{well} GR after interval correspondence")
    axes[0].set_ylabel("GR")
    axes[0].legend(loc="best")

    axes[1].plot(md[inside], segments.loc[inside, "raw_mean_residual"], color="tab:red", lw=0.8)
    axes[1].axhline(0.0, color="0.4", lw=0.8)
    axes[1].set_ylabel("raw residual")

    axes[2].plot(md[inside], segments.loc[inside, "h_gr_range"], color="tab:blue", lw=0.8, label="horizontal GR range")
    axes[2].plot(md[inside], segments.loc[inside, "type_gr_range"], color="tab:purple", lw=0.8, label="typewell GR range")
    axes[2].set_ylabel("GR range")
    axes[2].legend(loc="best")

    axes[3].plot(md[inside], segments.loc[inside, "gr_overlap_frac"], color="tab:green", lw=0.8)
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_ylabel("range overlap")
    axes[3].set_xlabel("MD")
    fig.savefig(diag_dir / f"{safe}_interval_gr_correspondence.png", dpi=150)
    plt.close(fig)

    g = segments[eval_seg & inside]
    if len(g):
        fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
        ax.scatter(g["type_gr_projected_mean"], g["h_gr_mean"], s=4, alpha=0.25, edgecolor="none")
        lo = float(np.nanpercentile(np.r_[g["type_gr_projected_mean"], g["h_gr_mean"]], 1))
        hi = float(np.nanpercentile(np.r_[g["type_gr_projected_mean"], g["h_gr_mean"]], 99))
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=1.0)
        ax.set_title(f"{well} eval GR scatter")
        ax.set_xlabel("typewell projected mean GR")
        ax.set_ylabel("horizontal mean GR")
        fig.savefig(diag_dir / f"{safe}_eval_gr_scatter.png", dpi=150)
        plt.close(fig)


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]

    summaries: list[dict[str, Any]] = []
    segment_parts: list[pd.DataFrame] = []
    diagnostic_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        summary, segments = analyze_well(path, cfg.flat_delta_eps)
        summaries.append(summary)
        if cfg.export_segment_level and not segments.empty:
            segment_parts.append(segments)
        if i <= int(cfg.diagnostic_wells) and not segments.empty:
            diagnostic_parts.append(segments)
        if i % 100 == 0 or i == len(paths):
            print(f"[interval-gr] {i}/{len(paths)}", flush=True)

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_interval_gr_correspondence.csv", index=False)
    if cfg.export_segment_level and segment_parts:
        pd.concat(segment_parts, ignore_index=True).to_csv(
            out_dir / "segment_level_interval_gr_correspondence.csv.gz",
            index=False,
            compression="gzip",
        )
    summary = summarize(per_well)
    plot_global_figures(per_well, out_dir)
    for segments in diagnostic_parts:
        plot_diagnostic_well(segments, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        arg = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
