"""Audit ambiguous interval regimes after TVT_t localization.

The easy regime is not "long lateral occupancy".  If a native typewell TVT
interval is fine and the horizontal TVT_h stays inside it for a long MD span,
then a midpoint decoder is already strongly bounded.

This audit looks for the harder cases:

1. Segment-level vertical ambiguity:
   a horizontal segment intersects several native TVT_t intervals, or the
   interval union is vertically wide.

2. Interval-level lateral ambiguity:
   the same native TVT_t interval is occupied by several disconnected MD
   components.  A large single connected component is stable; several separated
   returns to the same vertical interval are a different regime.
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
    out_dir: str = "outputs/audit_ambiguous_interval_regimes"
    max_wells: int = 0
    diagnostic_wells: int = 16
    component_gap_ft: float = 5.0
    top_segments_per_well: int = 32


SEGMENT_STAT_COLS = [
    "n_type_intervals",
    "interval_span_ft",
    "interval_half_span_ft",
    "midpoint_error_ft",
    "abs_dtvt",
    "abs_dpos",
    "abs_dz",
]


INTERVAL_STAT_COLS = [
    "n_segments",
    "n_components",
    "md_span",
    "max_component_md_span",
    "x_range",
    "y_range",
    "z_range",
    "tvt_range",
    "pos_range",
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


def locate_interval_idx(values: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    n_intervals = max(len(axis) - 1, 0)
    idx = np.full(len(x), -1, dtype=np.int64)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool)

    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    idx[inside] = (right - 1).astype(np.int64)
    return idx, inside


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(np.asarray(num, dtype=float), np.nan, dtype=float)
    den = np.asarray(den, dtype=float)
    m = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-9)
    out[m] = np.asarray(num, dtype=float)[m] / den[m]
    return out


def finite_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "p99": float(np.percentile(y, 99)),
        "max": float(np.max(y)),
    }


def summarize_prefixed(prefix: str, values: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in cols:
        if col not in values:
            continue
        stats = finite_stats(values[col].to_numpy(dtype=float))
        for k, v in stats.items():
            out[f"{prefix}_{col}_{k}"] = v
    return out


def expand_eval_segments_to_native_intervals(segments: pd.DataFrame) -> pd.DataFrame:
    base = segments[segments["segment_eval"].astype(bool) & segments["segment_inside"].astype(bool)].copy()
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

    source = np.repeat(np.arange(len(base), dtype=np.int64), counts)
    native = np.empty(int(counts.sum()), dtype=np.int64)
    cursor = 0
    for left_idx, cnt in zip(lo, counts):
        cnt_int = int(cnt)
        native[cursor : cursor + cnt_int] = np.arange(int(left_idx), int(left_idx) + cnt_int, dtype=np.int64)
        cursor += cnt_int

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
    ]
    out = base.iloc[source][cols].reset_index(drop=True)
    out.insert(1, "native_interval_idx", native)
    return out


def count_md_components(md_left: np.ndarray, md_right: np.ndarray, gap_ft: float) -> tuple[int, float]:
    if len(md_left) == 0:
        return 0, float("nan")
    left = np.minimum(md_left, md_right).astype(float)
    right = np.maximum(md_left, md_right).astype(float)
    order = np.argsort(left)
    left = left[order]
    right = right[order]

    n_components = 1
    cur_left = float(left[0])
    cur_right = float(right[0])
    max_span = cur_right - cur_left
    for lft, rgt in zip(left[1:], right[1:]):
        lft = float(lft)
        rgt = float(rgt)
        if lft <= cur_right + gap_ft:
            cur_right = max(cur_right, rgt)
        else:
            max_span = max(max_span, cur_right - cur_left)
            n_components += 1
            cur_left, cur_right = lft, rgt
    max_span = max(max_span, cur_right - cur_left)
    return n_components, float(max_span)


def summarize_interval_occupancy(expanded: pd.DataFrame, gap_ft: float) -> pd.DataFrame:
    if expanded.empty:
        return pd.DataFrame()
    df = expanded.copy()
    for name in ["MD", "X", "Y", "Z", "TVT", "pos"]:
        df[f"{name}_min_seg"] = np.minimum(df[f"{name}_left"], df[f"{name}_right"])
        df[f"{name}_max_seg"] = np.maximum(df[f"{name}_left"], df[f"{name}_right"])

    rows: list[dict[str, Any]] = []
    for (well, native_idx), g in df.groupby(["well", "native_interval_idx"], sort=False):
        n_components, max_component_md_span = count_md_components(
            g["MD_left"].to_numpy(dtype=float),
            g["MD_right"].to_numpy(dtype=float),
            gap_ft=gap_ft,
        )
        rows.append(
            {
                "well": well,
                "native_interval_idx": int(native_idx),
                "n_segments": int(len(g)),
                "n_components": int(n_components),
                "max_component_md_span": max_component_md_span,
                "md_min": float(g["MD_min_seg"].min()),
                "md_max": float(g["MD_max_seg"].max()),
                "x_min": float(g["X_min_seg"].min()),
                "x_max": float(g["X_max_seg"].max()),
                "y_min": float(g["Y_min_seg"].min()),
                "y_max": float(g["Y_max_seg"].max()),
                "z_min": float(g["Z_min_seg"].min()),
                "z_max": float(g["Z_max_seg"].max()),
                "tvt_min": float(g["TVT_min_seg"].min()),
                "tvt_max": float(g["TVT_max_seg"].max()),
                "pos_min": float(g["pos_min_seg"].min()),
                "pos_max": float(g["pos_max_seg"].max()),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["md_span"] = out["md_max"] - out["md_min"]
    out["x_range"] = out["x_max"] - out["x_min"]
    out["y_range"] = out["y_max"] - out["y_min"]
    out["z_range"] = out["z_max"] - out["z_min"]
    out["tvt_range"] = out["tvt_max"] - out["tvt_min"]
    out["pos_range"] = out["pos_max"] - out["pos_min"]
    return out


def analyze_well(path: Path, cfg: CFG) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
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

    point_idx, point_inside = locate_interval_idx(h_tvt, axis)

    left = slice(None, -1)
    right = slice(1, None)
    seg_finite = (
        np.isfinite(h_md[left])
        & np.isfinite(h_md[right])
        & np.isfinite(h_x[left])
        & np.isfinite(h_x[right])
        & np.isfinite(h_y[left])
        & np.isfinite(h_y[right])
        & np.isfinite(h_z[left])
        & np.isfinite(h_z[right])
        & np.isfinite(h_tvt[left])
        & np.isfinite(h_tvt[right])
    )
    seg_eval = h_eval_mask[left] & h_eval_mask[right] & seg_finite
    seg_inside = seg_finite & point_inside[left] & point_inside[right]

    start_idx = point_idx[left]
    end_idx = point_idx[right]
    lo_idx = np.where(seg_inside, np.minimum(start_idx, end_idx), -1).astype(np.int64)
    hi_idx = np.where(seg_inside, np.maximum(start_idx, end_idx), -1).astype(np.int64)
    n_type_intervals = np.where(seg_inside, hi_idx - lo_idx + 1, np.nan).astype(float)

    type_left = np.where(seg_inside, axis[np.clip(lo_idx, 0, len(axis) - 2)], np.nan)
    type_right = np.where(seg_inside, axis[np.clip(hi_idx + 1, 1, len(axis) - 1)], np.nan)
    interval_span = type_right - type_left
    interval_half_span = 0.5 * interval_span
    interval_mid = 0.5 * (type_left + type_right)
    tvt_mid = 0.5 * (h_tvt[left] + h_tvt[right])
    midpoint_error = np.abs(tvt_mid - interval_mid)

    pos_left = h_tvt[left] + h_z[left]
    pos_right = h_tvt[right] + h_z[right]
    dpos = pos_right - pos_left
    dtvt = h_tvt[right] - h_tvt[left]
    dz = h_z[right] - h_z[left]

    segments = pd.DataFrame(
        {
            "well": well,
            "row_id_left": h_row[left],
            "row_id_right": h_row[right],
            "MD_left": h_md[left],
            "MD_right": h_md[right],
            "MD_mid": 0.5 * (h_md[left] + h_md[right]),
            "X_left": h_x[left],
            "X_right": h_x[right],
            "Y_left": h_y[left],
            "Y_right": h_y[right],
            "Z_left": h_z[left],
            "Z_right": h_z[right],
            "TVT_left": h_tvt[left],
            "TVT_right": h_tvt[right],
            "pos_left": pos_left,
            "pos_right": pos_right,
            "segment_eval": seg_eval.astype(int),
            "segment_inside": seg_inside.astype(int),
            "lo_interval_idx": lo_idx,
            "hi_interval_idx": hi_idx,
            "n_type_intervals": n_type_intervals,
            "type_left_tvt": type_left,
            "type_right_tvt": type_right,
            "interval_span_ft": interval_span,
            "interval_half_span_ft": interval_half_span,
            "interval_mid_tvt": interval_mid,
            "segment_mid_tvt": tvt_mid,
            "midpoint_error_ft": midpoint_error,
            "abs_dtvt": np.abs(dtvt),
            "abs_dpos": np.abs(dpos),
            "abs_dz": np.abs(dz),
            "dTVT": dtvt,
            "dpos": dpos,
            "dZ": dz,
            "dMD": h_md[right] - h_md[left],
            "slope_tvt_md": safe_div(dtvt, h_md[right] - h_md[left]),
            "slope_pos_md": safe_div(dpos, h_md[right] - h_md[left]),
        }
    )

    eval_segments = segments[segments["segment_eval"].astype(bool) & segments["segment_inside"].astype(bool)].copy()
    expanded = expand_eval_segments_to_native_intervals(segments)
    interval_occ = summarize_interval_occupancy(expanded, cfg.component_gap_ft)

    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_eval_segments": int(len(eval_segments)),
        "n_eval_inside_segments": int(len(eval_segments)),
        "n_eval_interval_occupancy_rows": int(len(interval_occ)),
    }
    if len(eval_segments):
        summary.update(summarize_prefixed("eval_segment", eval_segments, SEGMENT_STAT_COLS))
        n = len(eval_segments)
        summary["eval_frac_single_native_interval"] = float(np.mean(eval_segments["n_type_intervals"].to_numpy(dtype=float) <= 1))
        summary["eval_frac_multi_native_interval"] = float(np.mean(eval_segments["n_type_intervals"].to_numpy(dtype=float) > 1))
        for threshold in [0.25, 0.5, 1.0, 2.0, 5.0]:
            summary[f"eval_frac_interval_half_span_le_{threshold:g}ft"] = float(
                np.mean(eval_segments["interval_half_span_ft"].to_numpy(dtype=float) <= threshold)
            )
            summary[f"eval_frac_interval_half_span_gt_{threshold:g}ft"] = float(
                np.mean(eval_segments["interval_half_span_ft"].to_numpy(dtype=float) > threshold)
            )
        for threshold in [1, 2, 3, 5, 10]:
            summary[f"eval_frac_n_type_intervals_gt_{threshold}"] = float(
                np.mean(eval_segments["n_type_intervals"].to_numpy(dtype=float) > threshold)
            )
        summary["eval_midpoint_error_le_half_span_frac"] = float(
            np.mean(
                eval_segments["midpoint_error_ft"].to_numpy(dtype=float)
                <= eval_segments["interval_half_span_ft"].to_numpy(dtype=float) + 1e-6
            )
        )
    if len(interval_occ):
        summary.update(summarize_prefixed("eval_interval", interval_occ, INTERVAL_STAT_COLS))
        n_comp = interval_occ["n_components"].to_numpy(dtype=float)
        summary["eval_interval_frac_multi_component"] = float(np.mean(n_comp > 1))
        summary["eval_interval_frac_ge_3_components"] = float(np.mean(n_comp >= 3))
        summary["eval_interval_max_components"] = int(np.nanmax(n_comp)) if np.any(np.isfinite(n_comp)) else 0

    ranked = eval_segments.copy()
    if len(ranked):
        ranked["ambiguity_score"] = (
            np.log1p(np.maximum(ranked["n_type_intervals"].to_numpy(dtype=float) - 1.0, 0.0))
            + ranked["interval_half_span_ft"].to_numpy(dtype=float)
            + 0.25 * ranked["abs_dtvt"].to_numpy(dtype=float)
            + 0.25 * ranked["abs_dpos"].to_numpy(dtype=float)
        )
        ranked = ranked.sort_values("ambiguity_score", ascending=False).head(cfg.top_segments_per_well)
    else:
        ranked = pd.DataFrame()

    return summary, ranked, interval_occ


def weighted_mean(per_well: pd.DataFrame, value_col: str, weight_col: str) -> float:
    if value_col not in per_well or weight_col not in per_well:
        return float("nan")
    v = per_well[value_col].to_numpy(dtype=float)
    w = per_well[weight_col].to_numpy(dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(v[m], weights=w[m]))


def build_global_summary(per_well: pd.DataFrame) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    out: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
        "total_eval_segments": int(valid["n_eval_segments"].sum()) if "n_eval_segments" in valid else 0,
        "total_eval_interval_occupancy_rows": int(valid["n_eval_interval_occupancy_rows"].sum())
        if "n_eval_interval_occupancy_rows" in valid
        else 0,
    }
    for col in [
        "eval_frac_single_native_interval",
        "eval_frac_multi_native_interval",
        "eval_frac_interval_half_span_le_0.25ft",
        "eval_frac_interval_half_span_gt_0.5ft",
        "eval_frac_interval_half_span_gt_1ft",
        "eval_frac_n_type_intervals_gt_1",
        "eval_frac_n_type_intervals_gt_2",
        "eval_frac_n_type_intervals_gt_3",
        "eval_midpoint_error_le_half_span_frac",
    ]:
        out[f"{col}_weighted"] = weighted_mean(valid, col, "n_eval_segments")
        out[f"{col}_median_well"] = float(np.nanmedian(valid[col].to_numpy(dtype=float))) if col in valid else float("nan")
    for col in [
        "eval_interval_frac_multi_component",
        "eval_interval_frac_ge_3_components",
    ]:
        out[f"{col}_weighted"] = weighted_mean(valid, col, "n_eval_interval_occupancy_rows")
        out[f"{col}_median_well"] = float(np.nanmedian(valid[col].to_numpy(dtype=float))) if col in valid else float("nan")
    for col in [
        "eval_segment_interval_half_span_ft_p95",
        "eval_segment_n_type_intervals_p95",
        "eval_segment_midpoint_error_ft_p95",
        "eval_interval_n_components_p95",
        "eval_interval_max_component_md_span_p95",
    ]:
        if col in valid:
            out[f"{col}_median_well"] = float(np.nanmedian(valid[col].to_numpy(dtype=float)))
            out[f"{col}_p90_well"] = float(np.nanpercentile(valid[col].to_numpy(dtype=float), 90))
    return out


def plot_global(per_well: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    valid = per_well[per_well["valid"].astype(bool)].copy()
    if valid.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    axes[0].hist(valid["eval_frac_single_native_interval"], bins=np.linspace(0, 1, 41), alpha=0.85)
    axes[0].set_title("Easy regime: segment contained in one native interval")
    axes[0].set_xlabel("fraction per well")
    axes[0].set_ylabel("wells")

    axes[1].hist(valid["eval_segment_interval_half_span_ft_p95"], bins=60, alpha=0.85)
    axes[1].set_title("P95 vertical uncertainty bound")
    axes[1].set_xlabel("segment interval half-span, ft")

    axes[2].hist(valid["eval_interval_frac_multi_component"], bins=np.linspace(0, 1, 41), alpha=0.85)
    axes[2].set_title("Same TVT_t interval revisited in separated MD components")
    axes[2].set_xlabel("fraction of native intervals")

    axes[3].scatter(
        valid["eval_frac_multi_native_interval"],
        valid["eval_interval_frac_multi_component"],
        s=14,
        alpha=0.6,
    )
    axes[3].set_xlabel("fraction of multi-interval segments")
    axes[3].set_ylabel("fraction of multi-component native intervals")
    axes[3].set_title("Two ambiguity modes")

    fig.tight_layout()
    fig.savefig(fig_dir / "global_ambiguous_interval_regimes.png", dpi=150)
    plt.close(fig)


def plot_diagnostics(
    paths: list[Path],
    out_dir: Path,
    cfg: CFG,
    top_segments: pd.DataFrame,
    interval_occ: pd.DataFrame,
) -> None:
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    chosen = [str(w) for w in top_segments["well"].drop_duplicates().head(cfg.diagnostic_wells)]
    if not chosen:
        chosen = [p.stem for p in paths[: cfg.diagnostic_wells]]
    path_by_well: dict[str, Path] = {}
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            well = str(z["well_id"].item()) if "well_id" in z.files else p.stem
        path_by_well[well] = p

    for well in chosen:
        p = path_by_well.get(well)
        if p is None:
            continue
        with np.load(p, allow_pickle=False) as z:
            h_md = z["h_MD"].astype(float)
            h_tvt = z["h_TVT"].astype(float)
            h_tvt_input = z["h_TVT_input"].astype(float)
            h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
            t_tvt = z["t_TVT"].astype(float)
        axis = unique_sorted_tvt(t_tvt)
        point_idx, point_inside = locate_interval_idx(h_tvt, axis)
        left_idx = point_idx[:-1]
        right_idx = point_idx[1:]
        seg_inside = point_inside[:-1] & point_inside[1:]
        n_intervals = np.where(seg_inside, np.abs(right_idx - left_idx) + 1, np.nan)
        half_span = np.full(len(n_intervals), np.nan, dtype=float)
        lo = np.minimum(left_idx, right_idx)
        hi = np.maximum(left_idx, right_idx)
        m = seg_inside & (lo >= 0) & (hi + 1 < len(axis))
        half_span[m] = 0.5 * (axis[hi[m] + 1] - axis[lo[m]])

        fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
        axes[0].plot(h_md, h_tvt, lw=0.8, color="black", label="TVT true")
        axes[0].scatter(h_md[h_eval_mask], h_tvt[h_eval_mask], s=2, alpha=0.25, color="tab:blue", label="eval")
        axes[0].set_ylabel("TVT")
        axes[0].legend(loc="best")

        axes[1].plot(0.5 * (h_md[:-1] + h_md[1:]), n_intervals, lw=0.8, color="tab:purple")
        axes[1].set_ylabel("native intervals crossed")
        axes[1].axhline(1, color="black", lw=0.8, alpha=0.5)

        axes[2].plot(0.5 * (h_md[:-1] + h_md[1:]), half_span, lw=0.8, color="tab:red")
        axes[2].set_ylabel("half-span ft")
        axes[2].set_xlabel("MD")
        axes[2].axhline(0.5, color="black", lw=0.8, alpha=0.5)

        fig.suptitle(f"{well}: segment-level ambiguity")
        fig.tight_layout()
        fig.savefig(diag_dir / f"{well}_segment_ambiguity.png", dpi=150)
        plt.close(fig)

        g = interval_occ[interval_occ["well"] == well]
        if not g.empty:
            fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
            axes[0].plot(g["native_interval_idx"], g["n_segments"], lw=0.8)
            axes[0].set_ylabel("segments")
            axes[1].plot(g["native_interval_idx"], g["n_components"], lw=0.8, color="tab:orange")
            axes[1].set_ylabel("MD components")
            axes[2].plot(g["native_interval_idx"], g["max_component_md_span"], lw=0.8, color="tab:green")
            axes[2].set_ylabel("max component span")
            axes[2].set_xlabel("native TVT_t interval idx")
            fig.suptitle(f"{well}: interval occupancy ambiguity")
            fig.tight_layout()
            fig.savefig(diag_dir / f"{well}_interval_occupancy_components.png", dpi=150)
            plt.close(fig)


def parse_args() -> CFG:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--diagnostic-wells", type=int, default=CFG.diagnostic_wells)
    parser.add_argument("--component-gap-ft", type=float, default=CFG.component_gap_ft)
    parser.add_argument("--top-segments-per-well", type=int, default=CFG.top_segments_per_well)
    return CFG(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]

    summaries: list[dict[str, Any]] = []
    top_parts: list[pd.DataFrame] = []
    interval_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, 1):
        summary, top, interval_occ = analyze_well(path, cfg)
        summaries.append(summary)
        if not top.empty:
            top_parts.append(top)
        if not interval_occ.empty:
            interval_parts.append(interval_occ)
        if i % 50 == 0 or i == len(paths):
            print(f"[ambiguous-audit] processed {i}/{len(paths)} wells")

    per_well = pd.DataFrame(summaries)
    top_segments = pd.concat(top_parts, ignore_index=True) if top_parts else pd.DataFrame()
    interval_occ_all = pd.concat(interval_parts, ignore_index=True) if interval_parts else pd.DataFrame()

    per_well.to_csv(out_dir / "per_well_ambiguous_interval_regimes.csv", index=False)
    top_segments.to_csv(out_dir / "top_ambiguous_segments.csv", index=False)
    interval_occ_all.to_csv(out_dir / "native_interval_occupancy_components.csv", index=False)
    summary = build_global_summary(per_well)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_global(per_well, out_dir)
    plot_diagnostics(paths, out_dir, cfg, top_segments, interval_occ_all)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
