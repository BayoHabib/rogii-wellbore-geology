"""Audit trajectory correspondence after TVT interval localization.

The typewell has no X/Y/Z/MD trajectory.  Therefore this audit does not compare
typewell trajectory against horizontal trajectory.  Instead, after locating each
horizontal segment inside native typewell TVT intervals, it asks:

    What horizontal trajectory geometry is attached to each native TVT interval?

This is useful because a later model may start from a typewell interval and
decode a punctual TVT_h.  The finer and more homogeneous the horizontal
trajectory attached to each native interval is, the easier that secondary
decoding step should be.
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
    out_dir: str = "outputs/audit_typewell_interval_trajectory_correspondence"
    max_wells: int = 0
    diagnostic_wells: int = 16
    export_segment_level: bool = False
    export_interval_level: bool = True


SEGMENT_STAT_COLS = [
    "dMD",
    "abs_dX",
    "abs_dY",
    "abs_dZ",
    "step_xy",
    "step_xyz",
    "abs_slope_z_md",
    "abs_slope_tvt_md",
    "abs_slope_pos_md",
    "abs_dtvt",
    "abs_dpos",
    "n_type_intervals_overlapped",
]

INTERVAL_STAT_COLS = [
    "n_segments",
    "md_span",
    "x_range",
    "y_range",
    "z_range",
    "tvt_range",
    "pos_range",
    "xy_bbox_diag",
    "xyz_bbox_diag",
    "path_md_sum",
    "path_xy_sum",
    "path_xyz_sum",
    "abs_slope_z_md_mean",
    "slope_z_md_std",
    "abs_slope_pos_md_mean",
    "slope_pos_md_std",
]


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def unique_sorted_tvt(t_tvt: np.ndarray) -> np.ndarray:
    tvt = np.asarray(t_tvt, dtype=float)
    tvt = tvt[np.isfinite(tvt)]
    tvt = np.sort(tvt)
    if len(tvt) == 0:
        return tvt
    keep = np.concatenate([[True], np.diff(tvt) > 1e-9])
    return tvt[keep]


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


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(np.asarray(num, dtype=float), np.nan, dtype=float)
    den = np.asarray(den, dtype=float)
    m = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-9)
    out[m] = np.asarray(num, dtype=float)[m] / den[m]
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


def nanmedian_or_nan(x: np.ndarray) -> float:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return float("nan")
    return float(np.median(y))


def expand_native_interval_rows(segments: pd.DataFrame, region: str, mask: np.ndarray) -> pd.DataFrame:
    base = segments[mask & segments["segment_inside"].astype(bool)].copy()
    if base.empty:
        return pd.DataFrame()
    lo = base["lo_interval_idx"].to_numpy(dtype=np.int64)
    hi = base["hi_interval_idx"].to_numpy(dtype=np.int64)
    counts = hi - lo + 1
    keep = counts > 0
    if not np.any(keep):
        return pd.DataFrame()
    base = base.iloc[np.flatnonzero(keep)].reset_index(drop=True)
    lo = lo[keep]
    counts = counts[keep]
    total = int(counts.sum())
    source = np.repeat(np.arange(len(base), dtype=np.int64), counts)
    native = np.empty(total, dtype=np.int64)
    cursor = 0
    for lft, cnt in zip(lo, counts):
        native[cursor : cursor + int(cnt)] = np.arange(int(lft), int(lft) + int(cnt), dtype=np.int64)
        cursor += int(cnt)

    cols = [
        "well",
        "MD_left",
        "MD_right",
        "X_left",
        "X_right",
        "Y_left",
        "Y_right",
        "Z_left",
        "Z_right",
        "TVT_left",
        "TVT_right",
        "pos_left",
        "pos_right",
        "dMD",
        "step_xy",
        "step_xyz",
        "abs_slope_z_md",
        "slope_z_md",
        "abs_slope_pos_md",
        "slope_pos_md",
    ]
    out = base.iloc[source][cols].reset_index(drop=True)
    out.insert(1, "region", region)
    out.insert(2, "native_interval_idx", native)
    return out


def summarize_interval_groups(expanded: pd.DataFrame) -> pd.DataFrame:
    if expanded.empty:
        return pd.DataFrame()
    df = expanded.copy()
    for name in ["MD", "X", "Y", "Z", "TVT", "pos"]:
        df[f"{name}_min_seg"] = np.minimum(df[f"{name}_left"], df[f"{name}_right"])
        df[f"{name}_max_seg"] = np.maximum(df[f"{name}_left"], df[f"{name}_right"])

    gb = df.groupby(["well", "region", "native_interval_idx"], sort=False)
    out = gb.agg(
        n_segments=("native_interval_idx", "size"),
        md_min=("MD_min_seg", "min"),
        md_max=("MD_max_seg", "max"),
        x_min=("X_min_seg", "min"),
        x_max=("X_max_seg", "max"),
        y_min=("Y_min_seg", "min"),
        y_max=("Y_max_seg", "max"),
        z_min=("Z_min_seg", "min"),
        z_max=("Z_max_seg", "max"),
        tvt_min=("TVT_min_seg", "min"),
        tvt_max=("TVT_max_seg", "max"),
        pos_min=("pos_min_seg", "min"),
        pos_max=("pos_max_seg", "max"),
        path_md_sum=("dMD", "sum"),
        path_xy_sum=("step_xy", "sum"),
        path_xyz_sum=("step_xyz", "sum"),
        abs_slope_z_md_mean=("abs_slope_z_md", "mean"),
        slope_z_md_std=("slope_z_md", "std"),
        abs_slope_pos_md_mean=("abs_slope_pos_md", "mean"),
        slope_pos_md_std=("slope_pos_md", "std"),
    ).reset_index()
    out["md_span"] = out["md_max"] - out["md_min"]
    out["x_range"] = out["x_max"] - out["x_min"]
    out["y_range"] = out["y_max"] - out["y_min"]
    out["z_range"] = out["z_max"] - out["z_min"]
    out["tvt_range"] = out["tvt_max"] - out["tvt_min"]
    out["pos_range"] = out["pos_max"] - out["pos_min"]
    out["xy_bbox_diag"] = np.sqrt(out["x_range"] ** 2 + out["y_range"] ** 2)
    out["xyz_bbox_diag"] = np.sqrt(out["x_range"] ** 2 + out["y_range"] ** 2 + out["z_range"] ** 2)
    out["slope_z_md_std"] = out["slope_z_md_std"].fillna(0.0)
    out["slope_pos_md_std"] = out["slope_pos_md_std"].fillna(0.0)
    return out


def analyze_well(path: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_x = z["h_X"].astype(float)
        h_y = z["h_Y"].astype(float)
        h_z = z["h_Z"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)

    axis = unique_sorted_tvt(t_tvt)
    if len(axis) < 2 or len(h_tvt) < 2:
        return {"well": well, "valid": False, "reason": "insufficient_axis_or_horizontal"}, pd.DataFrame(), pd.DataFrame()

    point_idx, point_inside, _ = locate_interval_idx(h_tvt, axis)
    visible = np.isfinite(h_tvt_input)

    left = slice(None, -1)
    right = slice(1, None)
    left_tvt = h_tvt[left]
    right_tvt = h_tvt[right]
    left_md = h_md[left]
    right_md = h_md[right]
    left_x = h_x[left]
    right_x = h_x[right]
    left_y = h_y[left]
    right_y = h_y[right]
    left_z = h_z[left]
    right_z = h_z[right]
    left_pos = left_tvt + left_z
    right_pos = right_tvt + right_z

    finite_segment_inputs = (
        np.isfinite(left_tvt)
        & np.isfinite(right_tvt)
        & np.isfinite(left_md)
        & np.isfinite(right_md)
        & np.isfinite(left_x)
        & np.isfinite(right_x)
        & np.isfinite(left_y)
        & np.isfinite(right_y)
        & np.isfinite(left_z)
        & np.isfinite(right_z)
    )
    seg_inside = finite_segment_inputs & point_inside[left] & point_inside[right]
    seg_visible = visible[left] & visible[right] & finite_segment_inputs
    seg_eval = h_eval_mask[left] & h_eval_mask[right] & finite_segment_inputs
    seg_bridge = ((visible[left] & h_eval_mask[right]) | (h_eval_mask[left] & visible[right])) & finite_segment_inputs

    start_idx = point_idx[left]
    end_idx = point_idx[right]
    lo_idx = np.where(seg_inside, np.minimum(start_idx, end_idx), -1).astype(np.int64)
    hi_idx = np.where(seg_inside, np.maximum(start_idx, end_idx), -1).astype(np.int64)
    n_type_intervals = np.where(seg_inside, hi_idx - lo_idx + 1, np.nan).astype(np.float32)

    dmd = right_md - left_md
    dx = right_x - left_x
    dy = right_y - left_y
    dz = right_z - left_z
    dtvt = right_tvt - left_tvt
    dpos = right_pos - left_pos
    step_xy = np.sqrt(dx**2 + dy**2)
    step_xyz = np.sqrt(dx**2 + dy**2 + dz**2)
    slope_z_md = safe_div(dz, dmd)
    slope_tvt_md = safe_div(dtvt, dmd)
    slope_pos_md = safe_div(dpos, dmd)

    segments = pd.DataFrame(
        {
            "well": well,
            "row_id_left": h_row[left],
            "row_id_right": h_row[right],
            "MD_left": left_md,
            "MD_right": right_md,
            "MD_mid": 0.5 * (left_md + right_md),
            "X_left": left_x,
            "X_right": right_x,
            "Y_left": left_y,
            "Y_right": right_y,
            "Z_left": left_z,
            "Z_right": right_z,
            "TVT_left": left_tvt,
            "TVT_right": right_tvt,
            "pos_left": left_pos,
            "pos_right": right_pos,
            "segment_valid": finite_segment_inputs.astype(int),
            "segment_inside": seg_inside.astype(int),
            "segment_eval": seg_eval.astype(int),
            "segment_visible": seg_visible.astype(int),
            "segment_bridge": seg_bridge.astype(int),
            "lo_interval_idx": lo_idx,
            "hi_interval_idx": hi_idx,
            "n_type_intervals_overlapped": n_type_intervals,
            "dMD": dmd,
            "dX": dx,
            "dY": dy,
            "dZ": dz,
            "dTVT": dtvt,
            "dpos": dpos,
            "abs_dX": np.abs(dx),
            "abs_dY": np.abs(dy),
            "abs_dZ": np.abs(dz),
            "abs_dtvt": np.abs(dtvt),
            "abs_dpos": np.abs(dpos),
            "step_xy": step_xy,
            "step_xyz": step_xyz,
            "slope_z_md": slope_z_md,
            "slope_tvt_md": slope_tvt_md,
            "slope_pos_md": slope_pos_md,
            "abs_slope_z_md": np.abs(slope_z_md),
            "abs_slope_tvt_md": np.abs(slope_tvt_md),
            "abs_slope_pos_md": np.abs(slope_pos_md),
        }
    )

    interval_parts = []
    for region, mask in [
        ("all", finite_segment_inputs),
        ("eval", seg_eval),
        ("visible", seg_visible),
        ("bridge", seg_bridge),
    ]:
        interval_parts.append(summarize_interval_groups(expand_native_interval_rows(segments, region, mask)))
    interval_groups = pd.concat([p for p in interval_parts if not p.empty], ignore_index=True) if any(not p.empty for p in interval_parts) else pd.DataFrame()

    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_horizontal_points": int(len(h_tvt)),
        "n_typewell_intervals": int(len(axis) - 1),
    }

    def add_segment_group(prefix: str, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        g = segments[m & seg_inside]
        summary[f"{prefix}_segments_n"] = int(m.sum())
        summary[f"{prefix}_segments_inside_n"] = int((m & seg_inside).sum())
        summary[f"{prefix}_segments_inside_frac"] = float((m & seg_inside).sum() / max(int(m.sum()), 1))
        for col in SEGMENT_STAT_COLS:
            vals = g[col].to_numpy(dtype=float) if len(g) else np.array([])
            for k, v in safe_stats(vals).items():
                summary[f"{prefix}_segment_{col}_{k}"] = v

    def add_interval_group(prefix: str) -> None:
        if interval_groups.empty:
            g = pd.DataFrame()
        else:
            g = interval_groups[interval_groups["region"] == prefix]
        summary[f"{prefix}_interval_groups_n"] = int(len(g))
        for col in INTERVAL_STAT_COLS:
            vals = g[col].to_numpy(dtype=float) if len(g) else np.array([])
            for k, v in safe_stats(vals).items():
                summary[f"{prefix}_interval_{col}_{k}"] = v

    for prefix, mask in [
        ("all", finite_segment_inputs),
        ("eval", seg_eval),
        ("visible", seg_visible),
        ("bridge", seg_bridge),
    ]:
        add_segment_group(prefix, mask)
        add_interval_group(prefix)

    return summary, segments, interval_groups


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
        seg_n = int(valid[f"{prefix}_segments_n"].sum())
        seg_inside = int(valid[f"{prefix}_segments_inside_n"].sum())
        out[f"total_{prefix}_segments"] = seg_n
        out[f"total_{prefix}_inside_segments"] = seg_inside
        out[f"{prefix}_segments_inside_frac_global"] = float(seg_inside / max(seg_n, 1))
        out[f"total_{prefix}_interval_groups"] = int(valid[f"{prefix}_interval_groups_n"].sum())
        for col in SEGMENT_STAT_COLS:
            for stat in ["mean", "median", "p90", "p95"]:
                c = f"{prefix}_segment_{col}_{stat}"
                if c in valid.columns:
                    out[f"{c}_weighted_mean"] = weighted_mean(valid, c, f"{prefix}_segments_inside_n")
                    out[f"{c}_median_well"] = nanmedian_or_nan(valid[c].to_numpy(dtype=float))
        for col in INTERVAL_STAT_COLS:
            for stat in ["mean", "median", "p90", "p95"]:
                c = f"{prefix}_interval_{col}_{stat}"
                if c in valid.columns:
                    out[f"{c}_weighted_mean"] = weighted_mean(valid, c, f"{prefix}_interval_groups_n")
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
    axes[0, 0].hist(finite("eval_interval_n_segments_median"), bins=50, alpha=0.75, label="median")
    axes[0, 0].hist(finite("eval_interval_n_segments_p95"), bins=50, alpha=0.55, label="p95")
    axes[0, 0].set_title("Eval native intervals: horizontal segment occupancy")
    axes[0, 0].set_xlabel("segments per native interval")
    axes[0, 0].set_ylabel("wells")
    axes[0, 0].legend()

    axes[0, 1].hist(finite("eval_interval_md_span_median"), bins=50, alpha=0.75, label="median")
    axes[0, 1].hist(finite("eval_interval_md_span_p95"), bins=50, alpha=0.55, label="p95")
    axes[0, 1].set_title("Eval native intervals: MD span attached")
    axes[0, 1].set_xlabel("MD span per native interval")
    axes[0, 1].legend()

    axes[1, 0].hist(finite("eval_interval_z_range_median"), bins=50, alpha=0.75, label="median")
    axes[1, 0].hist(finite("eval_interval_z_range_p95"), bins=50, alpha=0.55, label="p95")
    axes[1, 0].set_title("Eval native intervals: Z range attached")
    axes[1, 0].set_xlabel("Z range per native interval")
    axes[1, 0].legend()

    axes[1, 1].hist(finite("eval_interval_abs_slope_z_md_mean_median"), bins=50, alpha=0.75, label="median")
    axes[1, 1].hist(finite("eval_interval_abs_slope_z_md_mean_p95"), bins=50, alpha=0.55, label="p95")
    axes[1, 1].set_title("Eval native intervals: local trajectory slope")
    axes[1, 1].set_xlabel("mean |dZ/dMD| per native interval")
    axes[1, 1].legend()
    fig.savefig(fig_dir / "global_interval_trajectory_homogeneity.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.scatter(
        valid["eval_interval_md_span_median"].to_numpy(dtype=float),
        valid["eval_interval_z_range_median"].to_numpy(dtype=float),
        s=18,
        alpha=0.55,
        color="tab:blue",
        edgecolor="none",
    )
    ax.set_title("Per-well interval trajectory homogeneity")
    ax.set_xlabel("median MD span per eval native interval")
    ax.set_ylabel("median Z range per eval native interval")
    fig.savefig(fig_dir / "per_well_eval_interval_md_z_scatter.png", dpi=150)
    plt.close(fig)


def plot_diagnostic_well(segments: pd.DataFrame, interval_groups: pd.DataFrame, out_dir: Path) -> None:
    if segments.empty:
        return
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    well = str(segments["well"].iloc[0])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    inside = segments["segment_inside"].to_numpy(dtype=bool)
    eval_seg = segments["segment_eval"].to_numpy(dtype=bool)
    md = segments["MD_mid"].to_numpy(dtype=float)

    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True, constrained_layout=True)
    if np.any(eval_seg & inside):
        idx = np.flatnonzero(eval_seg & inside)
        for ax in axes:
            ax.axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
    axes[0].plot(md[inside], segments.loc[inside, "lo_interval_idx"], lw=0.8, color="black")
    axes[0].set_title(f"{well} trajectory after native TVT interval localization")
    axes[0].set_ylabel("native interval")

    axes[1].plot(md[inside], segments.loc[inside, "X_left"], lw=0.8, label="X")
    axes[1].plot(md[inside], segments.loc[inside, "Y_left"], lw=0.8, label="Y")
    axes[1].set_ylabel("X/Y")
    axes[1].legend(loc="best")

    axes[2].plot(md[inside], segments.loc[inside, "Z_left"], lw=0.8, color="tab:green")
    axes[2].set_ylabel("Z")

    axes[3].plot(md[inside], segments.loc[inside, "slope_z_md"], lw=0.8, color="tab:red", label="dZ/dMD")
    axes[3].plot(md[inside], segments.loc[inside, "slope_pos_md"], lw=0.8, color="tab:purple", alpha=0.8, label="d(TVT+Z)/dMD")
    axes[3].axhline(0.0, color="0.4", lw=0.8)
    axes[3].set_ylabel("slope")
    axes[3].legend(loc="best")

    axes[4].plot(md[inside], segments.loc[inside, "step_xy"], lw=0.8, color="tab:blue", label="XY step")
    axes[4].plot(md[inside], segments.loc[inside, "step_xyz"], lw=0.8, color="tab:orange", alpha=0.8, label="XYZ step")
    axes[4].set_ylabel("step length")
    axes[4].set_xlabel("MD")
    axes[4].legend(loc="best")
    fig.savefig(diag_dir / f"{safe}_trajectory_segments.png", dpi=150)
    plt.close(fig)

    if not interval_groups.empty:
        g = interval_groups[(interval_groups["well"] == well) & (interval_groups["region"] == "eval")].copy()
        if not g.empty:
            fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
            axes[0].plot(g["native_interval_idx"], g["n_segments"], lw=0.8, color="tab:blue")
            axes[0].set_title(f"{well} eval geometry per native typewell interval")
            axes[0].set_ylabel("segments")
            axes[1].plot(g["native_interval_idx"], g["md_span"], lw=0.8, color="tab:orange", label="MD span")
            axes[1].plot(g["native_interval_idx"], g["z_range"], lw=0.8, color="tab:green", label="Z range")
            axes[1].set_ylabel("range")
            axes[1].legend(loc="best")
            axes[2].plot(g["native_interval_idx"], g["abs_slope_z_md_mean"], lw=0.8, color="tab:red")
            axes[2].set_ylabel("mean |dZ/dMD|")
            axes[2].set_xlabel("native interval idx")
            fig.savefig(diag_dir / f"{safe}_eval_native_interval_geometry.png", dpi=150)
            plt.close(fig)


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]

    summaries: list[dict[str, Any]] = []
    segment_parts: list[pd.DataFrame] = []
    interval_parts: list[pd.DataFrame] = []
    diagnostic_parts: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i, path in enumerate(paths, start=1):
        summary, segments, interval_groups = analyze_well(path)
        summaries.append(summary)
        if cfg.export_segment_level and not segments.empty:
            segment_parts.append(segments)
        if cfg.export_interval_level and not interval_groups.empty:
            interval_parts.append(interval_groups)
        if i <= int(cfg.diagnostic_wells) and not segments.empty:
            diagnostic_parts.append((segments, interval_groups))
        if i % 100 == 0 or i == len(paths):
            print(f"[interval-trajectory] {i}/{len(paths)}", flush=True)

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_interval_trajectory_correspondence.csv", index=False)
    if cfg.export_segment_level and segment_parts:
        pd.concat(segment_parts, ignore_index=True).to_csv(
            out_dir / "segment_level_interval_trajectory_correspondence.csv.gz",
            index=False,
            compression="gzip",
        )
    if cfg.export_interval_level and interval_parts:
        pd.concat(interval_parts, ignore_index=True).to_csv(out_dir / "native_interval_trajectory_correspondence.csv", index=False)
    summary = summarize(per_well)
    plot_global_figures(per_well, out_dir)
    for segments, interval_groups in diagnostic_parts:
        plot_diagnostic_well(segments, interval_groups, out_dir)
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
