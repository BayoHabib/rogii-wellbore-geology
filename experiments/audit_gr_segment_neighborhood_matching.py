"""Audit segment-to-segment GR matching between horizontal windows and typewell intervals.

This is a feasibility study, not a trainable model.

For each horizontal point MD_i:

1. Build a local horizontal GR segment around MD_i.
2. Build many candidate typewell TVT segments at several TVT widths.
3. Compare the horizontal segment against every typewell segment using:
   - GR envelope compatibility
   - absolute GR level statistics
   - normalized shape correlation
   - normalized derivative correlation
4. Measure whether the candidate segments that look compatible contain true TVT_h.

The target TVT is only used for evaluation/oracle diagnostics.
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
    out_dir: str = "outputs/audit_gr_segment_neighborhood_matching"
    max_wells: int = 20
    max_points_per_well: int = 512
    h_radius_md: float = 96.0
    n_samples: int = 64
    typewell_widths: str = "4,8,16,32,64"
    typewell_center_step: float = 2.0
    envelope_tolerance: float = 5.0
    max_shape_dist: float = 2.0
    max_mean_diff: float = 1e9
    score_w_envelope: float = 1.0
    score_w_mean: float = 0.05
    score_w_std: float = 0.03
    score_w_shape: float = 10.0
    score_w_derivative: float = 5.0
    topk: str = "1,3,5,10,25,50"
    diagnostic_wells: int = 4
    diagnostic_points_per_well: int = 4
    seed: int = 42
    run_self_test: bool = True


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw_path = Path(str(row["path"]).replace("\\", "/"))
        candidates = [raw_path, npz_root / raw_path, npz_root / split / raw_path.name]
        for p in candidates:
            if p.exists():
                paths.append(p)
                break
    return sorted(paths, key=lambda p: p.stem)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(y), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def unique_sorted_signal(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x)
    x = x[m]
    y = y[m]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    xs: list[float] = []
    ys: list[float] = []
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and abs(x[j] - x[i]) <= 1e-9:
            j += 1
        vals = y[i:j]
        xs.append(float(x[i]))
        ys.append(float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan"))
        i = j
    return np.asarray(xs, dtype=np.float64), fill_nan_1d(np.asarray(ys, dtype=float))


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - med) / scale).astype(np.float32)


def corr_distance(a: np.ndarray, b: np.ndarray) -> float:
    az = robust_z(a)
    bz = robust_z(b)
    an = float(np.linalg.norm(az))
    bn = float(np.linalg.norm(bz))
    if an < 1e-6 or bn < 1e-6:
        return 1.0
    corr = float(np.dot(az, bz) / (an * bn))
    return float(1.0 - np.clip(corr, -1.0, 1.0))


def vector_corr_distance(a: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    az = robust_z(a)
    bz = np.asarray([robust_z(row) for row in b_mat], dtype=np.float32)
    an = float(np.linalg.norm(az))
    bn = np.linalg.norm(bz, axis=1)
    if an < 1e-6:
        return np.ones(len(b_mat), dtype=np.float32)
    denom = np.maximum(an * bn, 1e-6)
    corr = bz @ az / denom
    return (1.0 - np.clip(corr, -1.0, 1.0)).astype(np.float32)


def vector_corr_distance_precomputed(a: np.ndarray, b_z: np.ndarray, b_norm: np.ndarray) -> np.ndarray:
    az = robust_z(a)
    an = float(np.linalg.norm(az))
    if an < 1e-6:
        return np.ones(len(b_z), dtype=np.float32)
    denom = np.maximum(an * b_norm, 1e-6)
    corr = b_z @ az / denom
    return (1.0 - np.clip(corr, -1.0, 1.0)).astype(np.float32)


def resample_segment(axis: np.ndarray, values: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    if hi <= lo:
        return np.full(n, np.nan, dtype=np.float32)
    grid = np.linspace(float(lo), float(hi), int(n), dtype=np.float64)
    return finite_interp(grid, axis, values)


def envelope_distance(h_min: float, h_max: float, t_min: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    return np.maximum.reduce(
        [
            t_min - float(h_max),
            float(h_min) - t_max,
            np.zeros_like(t_min, dtype=np.float32),
        ]
    ).astype(np.float32)


def merge_intervals(lo: np.ndarray, hi: np.ndarray, gap: float = 1e-6) -> list[tuple[float, float]]:
    if len(lo) == 0:
        return []
    order = np.argsort(lo)
    out: list[tuple[float, float]] = []
    cur_lo = float(lo[order[0]])
    cur_hi = float(hi[order[0]])
    for idx in order[1:]:
        l = float(lo[idx])
        h = float(hi[idx])
        if l <= cur_hi + gap:
            cur_hi = max(cur_hi, h)
        else:
            out.append((cur_lo, cur_hi))
            cur_lo, cur_hi = l, h
    out.append((cur_lo, cur_hi))
    return out


def component_containing(intervals: list[tuple[float, float]], target: float) -> tuple[float, float] | None:
    for lo, hi in intervals:
        if lo <= target <= hi:
            return lo, hi
    return None


def rmse_zero(x: np.ndarray) -> float:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(y * y)))


def build_typewell_segments(t_tvt: np.ndarray, t_gr: np.ndarray, cfg: CFG) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    widths = parse_float_list(cfg.typewell_widths)
    t_min = float(np.nanmin(t_tvt))
    t_max = float(np.nanmax(t_tvt))
    for width in widths:
        half = 0.5 * float(width)
        centers = np.arange(t_min + half, t_max - half + 1e-6, float(cfg.typewell_center_step))
        for center in centers:
            lo = float(center - half)
            hi = float(center + half)
            seg = resample_segment(t_tvt, t_gr, lo, hi, int(cfg.n_samples))
            if not np.any(np.isfinite(seg)):
                continue
            seg = fill_nan_1d(seg)
            seg_z = robust_z(seg)
            dseg = np.diff(seg_z).astype(np.float32)
            dseg_z = robust_z(dseg)
            rows.append(
                {
                    "t_lo": lo,
                    "t_hi": hi,
                    "t_center": float(center),
                    "t_width": float(width),
                    "t_gr_min": float(np.nanmin(seg)),
                    "t_gr_max": float(np.nanmax(seg)),
                    "t_gr_mean": float(np.nanmean(seg)),
                    "t_gr_std": float(np.nanstd(seg)),
                    "segment": seg,
                    "segment_z": seg_z,
                    "dsegment": dseg,
                    "dsegment_z": dseg_z,
                }
            )
    return pd.DataFrame(rows)


def build_segment_cache(segments: pd.DataFrame) -> dict[str, np.ndarray]:
    seg_z = np.stack(segments["segment_z"].to_numpy(), axis=0).astype(np.float32)
    dseg_z = np.stack(segments["dsegment_z"].to_numpy(), axis=0).astype(np.float32)
    return {
        "t_lo": segments["t_lo"].to_numpy(dtype=np.float32),
        "t_hi": segments["t_hi"].to_numpy(dtype=np.float32),
        "t_gr_min": segments["t_gr_min"].to_numpy(dtype=np.float32),
        "t_gr_max": segments["t_gr_max"].to_numpy(dtype=np.float32),
        "t_gr_mean": segments["t_gr_mean"].to_numpy(dtype=np.float32),
        "t_gr_std": segments["t_gr_std"].to_numpy(dtype=np.float32),
        "segment_z": seg_z,
        "segment_z_norm": np.linalg.norm(seg_z, axis=1).astype(np.float32),
        "dsegment_z": dseg_z,
        "dsegment_z_norm": np.linalg.norm(dseg_z, axis=1).astype(np.float32),
    }


def select_points(
    h_tvt: np.ndarray,
    h_gr: np.ndarray,
    h_md: np.ndarray,
    t_tvt: np.ndarray,
    cfg: CFG,
    rng: np.random.Generator,
) -> np.ndarray:
    valid = (
        np.isfinite(h_tvt)
        & np.isfinite(h_gr)
        & np.isfinite(h_md)
        & (h_tvt >= np.nanmin(t_tvt))
        & (h_tvt <= np.nanmax(t_tvt))
    )
    pos = np.flatnonzero(valid)
    if cfg.max_points_per_well and len(pos) > int(cfg.max_points_per_well):
        pos = np.sort(rng.choice(pos, size=int(cfg.max_points_per_well), replace=False))
    return pos.astype(np.int64)


def score_one_horizontal_segment(
    h_seg: np.ndarray,
    cache: dict[str, np.ndarray],
    cfg: CFG,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    t_min = cache["t_gr_min"]
    t_max = cache["t_gr_max"]
    t_mean = cache["t_gr_mean"]
    t_std = cache["t_gr_std"]
    h_min = float(np.nanmin(h_seg))
    h_max = float(np.nanmax(h_seg))
    h_mean = float(np.nanmean(h_seg))
    h_std = float(np.nanstd(h_seg))
    envelope = envelope_distance(h_min, h_max, t_min, t_max)
    mean_abs = np.abs(float(h_mean) - t_mean).astype(np.float32)
    std_abs = np.abs(float(h_std) - t_std).astype(np.float32)
    shape_dist = vector_corr_distance_precomputed(h_seg, cache["segment_z"], cache["segment_z_norm"])
    h_d = np.diff(robust_z(h_seg)).astype(np.float32)
    deriv_dist = vector_corr_distance_precomputed(h_d, cache["dsegment_z"], cache["dsegment_z_norm"])
    score = (
        float(cfg.score_w_envelope) * envelope
        + float(cfg.score_w_mean) * mean_abs
        + float(cfg.score_w_std) * std_abs
        + float(cfg.score_w_shape) * shape_dist
        + float(cfg.score_w_derivative) * deriv_dist
    ).astype(np.float32)
    parts = {
        "h_gr_min": h_min,
        "h_gr_max": h_max,
        "h_gr_mean": h_mean,
        "h_gr_std": h_std,
        "envelope_dist": envelope,
        "mean_abs": mean_abs,
        "std_abs": std_abs,
        "shape_dist": shape_dist,
        "deriv_dist": deriv_dist,
    }
    return score, parts


def evaluate_point(
    well: str,
    row_id: int,
    md: float,
    tvt: float,
    gr: float,
    eval_mask: bool,
    h_seg: np.ndarray,
    segments: pd.DataFrame,
    cache: dict[str, np.ndarray],
    cfg: CFG,
) -> tuple[dict[str, Any], pd.DataFrame]:
    score, parts = score_one_horizontal_segment(h_seg, cache, cfg)
    t_lo = cache["t_lo"]
    t_hi = cache["t_hi"]
    contains = (t_lo <= float(tvt)) & (float(tvt) <= t_hi)
    compatible = (
        (parts["envelope_dist"] <= float(cfg.envelope_tolerance))
        & (parts["shape_dist"] <= float(cfg.max_shape_dist))
        & (parts["mean_abs"] <= float(cfg.max_mean_diff))
    )
    comp_intervals = merge_intervals(t_lo[compatible], t_hi[compatible])
    comp_true = component_containing(comp_intervals, float(tvt))
    comp_hit = comp_true is not None
    comp_true_width = float(comp_true[1] - comp_true[0]) if comp_true is not None else float("nan")
    comp_mid_err = abs(0.5 * (comp_true[0] + comp_true[1]) - float(tvt)) if comp_true is not None else float("nan")

    order = np.argsort(score)
    topks = parse_int_list(cfg.topk)
    rec: dict[str, Any] = {
        "well": well,
        "row_id": int(row_id),
        "MD": float(md),
        "TVT": float(tvt),
        "GR": float(gr),
        "eval_mask": int(bool(eval_mask)),
        "h_gr_min": float(parts["h_gr_min"]),
        "h_gr_max": float(parts["h_gr_max"]),
        "h_gr_mean": float(parts["h_gr_mean"]),
        "h_gr_std": float(parts["h_gr_std"]),
        "n_segments": int(len(segments)),
        "compatible_count": int(np.sum(compatible)),
        "compatible_component_count": int(len(comp_intervals)),
        "compatible_total_width": float(sum(hi - lo for lo, hi in comp_intervals)),
        "compatible_true_hit": int(comp_hit),
        "compatible_true_component_width": comp_true_width,
        "compatible_true_component_mid_abs_error": float(comp_mid_err),
    }
    if np.any(contains):
        best_containing_score = float(np.min(score[contains]))
        rec["best_containing_rank"] = int(1 + np.sum(score < best_containing_score))
        containing_widths = segments.loc[contains, "t_width"].to_numpy(dtype=float)
        rec["min_containing_width"] = float(np.nanmin(containing_widths))
    else:
        rec["best_containing_rank"] = int(len(segments) + 1)
        rec["min_containing_width"] = float("nan")
    for k in topks:
        idx = order[: min(int(k), len(order))]
        top_intervals = merge_intervals(t_lo[idx], t_hi[idx])
        top_true = component_containing(top_intervals, float(tvt))
        rec[f"top{k}_hit"] = int(top_true is not None)
        rec[f"top{k}_total_width"] = float(sum(hi - lo for lo, hi in top_intervals))
        rec[f"top{k}_component_count"] = int(len(top_intervals))
        rec[f"top{k}_true_component_width"] = float(top_true[1] - top_true[0]) if top_true else float("nan")

    top_n = min(10, len(order))
    top = segments.iloc[order[:top_n]].copy()
    top.insert(0, "rank", np.arange(1, top_n + 1, dtype=np.int32))
    top.insert(0, "row_id", int(row_id))
    top.insert(0, "well", well)
    idx = order[:top_n]
    top["score"] = score[idx]
    top["contains_true"] = contains[idx].astype(int)
    top["envelope_dist"] = np.asarray(parts["envelope_dist"])[idx]
    top["mean_abs"] = np.asarray(parts["mean_abs"])[idx]
    top["std_abs"] = np.asarray(parts["std_abs"])[idx]
    top["shape_dist"] = np.asarray(parts["shape_dist"])[idx]
    top["deriv_dist"] = np.asarray(parts["deriv_dist"])[idx]
    drop_cols = [c for c in ["segment", "segment_z", "dsegment", "dsegment_z"] if c in top.columns]
    top = top.drop(columns=drop_cols)
    return rec, top


def analyze_well(path: Path, cfg: CFG, rng: np.random.Generator) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_gr = fill_nan_1d(z["h_GR"].astype(float))
        h_tvt = z["h_TVT"].astype(float)
        h_eval = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else np.zeros(len(h_tvt), dtype=bool)
        t_tvt_raw = z["t_TVT"].astype(float)
        t_gr_raw = z["t_GR"].astype(float)

    t_tvt, t_gr = unique_sorted_signal(t_tvt_raw, t_gr_raw)
    point_pos = select_points(h_tvt, h_gr, h_md, t_tvt, cfg, rng)
    if len(point_pos) == 0:
        return [
            {
                "well": well,
                "valid": False,
                "reason": "no_valid_points",
            }
        ], pd.DataFrame()
    segments = build_typewell_segments(t_tvt, t_gr, cfg)
    if segments.empty:
        return [
            {
                "well": well,
                "valid": False,
                "reason": "no_typewell_segments",
            }
        ], pd.DataFrame()
    cache = build_segment_cache(segments)

    rows: list[dict[str, Any]] = []
    top_rows: list[pd.DataFrame] = []
    for n, pos in enumerate(point_pos):
        lo = float(h_md[pos] - float(cfg.h_radius_md))
        hi = float(h_md[pos] + float(cfg.h_radius_md))
        h_seg = resample_segment(h_md, h_gr, lo, hi, int(cfg.n_samples))
        h_seg = fill_nan_1d(h_seg)
        rec, top = evaluate_point(
            well,
            int(h_row[pos]),
            float(h_md[pos]),
            float(h_tvt[pos]),
            float(h_gr[pos]),
            bool(h_eval[pos]),
            h_seg,
            segments,
            cache,
            cfg,
        )
        rec["valid"] = True
        rows.append(rec)
        if n < int(cfg.diagnostic_points_per_well):
            top_rows.append(top)
    top_df = pd.concat(top_rows, ignore_index=True) if top_rows else pd.DataFrame()
    return rows, top_df


def aggregate_points(point: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if point.empty:
        return pd.DataFrame()
    subsets = {
        "all": np.ones(len(point), dtype=bool),
        "known": point["eval_mask"].to_numpy(dtype=int) == 0,
        "eval": point["eval_mask"].to_numpy(dtype=int) == 1,
    }
    topks = parse_int_list(cfg.topk)
    for subset, mask in subsets.items():
        g = point.loc[mask].copy()
        if g.empty:
            continue
        rec: dict[str, Any] = {
            "subset": subset,
            "n_points": int(len(g)),
            "n_wells": int(g["well"].nunique()),
            "compatible_recall": float(g["compatible_true_hit"].mean()),
            "compatible_count_median": float(g["compatible_count"].median()),
            "compatible_count_p90": float(g["compatible_count"].quantile(0.90)),
            "compatible_total_width_median": float(g["compatible_total_width"].median()),
            "compatible_total_width_p90": float(g["compatible_total_width"].quantile(0.90)),
            "compatible_component_count_median": float(g["compatible_component_count"].median()),
            "compatible_component_count_p90": float(g["compatible_component_count"].quantile(0.90)),
            "compatible_true_component_width_median": float(g.loc[g["compatible_true_hit"] == 1, "compatible_true_component_width"].median()),
            "compatible_true_component_width_p90": float(g.loc[g["compatible_true_hit"] == 1, "compatible_true_component_width"].quantile(0.90)),
            "compatible_mid_rmse": rmse_zero(g.loc[g["compatible_true_hit"] == 1, "compatible_true_component_mid_abs_error"].to_numpy(dtype=float)),
            "best_containing_rank_median": float(g["best_containing_rank"].median()),
            "best_containing_rank_p90": float(g["best_containing_rank"].quantile(0.90)),
        }
        for width in [10, 20, 25, 50, 100]:
            rec[f"compatible_usable_recall_le_{width}ft"] = float(
                ((g["compatible_true_hit"] == 1) & (g["compatible_true_component_width"] <= width)).mean()
            )
        for k in topks:
            rec[f"top{k}_recall"] = float(g[f"top{k}_hit"].mean())
            rec[f"top{k}_total_width_median"] = float(g[f"top{k}_total_width"].median())
            rec[f"top{k}_true_component_width_median"] = float(g.loc[g[f"top{k}_hit"] == 1, f"top{k}_true_component_width"].median())
        rows.append(rec)
    return pd.DataFrame(rows)


def plot_diagnostics(out_dir: Path, point: pd.DataFrame, top: pd.DataFrame, cfg: CFG) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if point.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = point.sort_values("best_containing_rank")
    ax.hist(sub["best_containing_rank"].clip(upper=200), bins=50, color="tab:blue", alpha=0.8)
    ax.set_xlabel("rank of best typewell segment containing true TVT, clipped at 200")
    ax.set_ylabel("points")
    ax.set_title("Segment matching recoverability")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "best_containing_rank_hist.png", dpi=160)
    plt.close(fig)

    if top.empty:
        return
    for well in point.groupby("well")["compatible_true_hit"].mean().sort_values().head(int(cfg.diagnostic_wells)).index:
        d = point[point["well"] == well].sort_values("MD")
        fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
        axes[0].plot(d["MD"], d["TVT"], color="black", lw=0.8)
        axes[0].set_ylabel("TVT")
        axes[0].set_title(f"{well}: horizontal segment -> typewell segment matching")
        axes[1].plot(d["MD"], d["GR"], color="0.35", lw=0.8)
        axes[1].set_ylabel("GR_h")
        axes[2].plot(d["MD"], d["compatible_true_hit"], color="tab:green", lw=0.8)
        axes[2].set_ylabel("compat hit")
        axes[3].plot(d["MD"], d["best_containing_rank"], color="tab:red", lw=0.8)
        axes[3].set_ylabel("true seg rank")
        axes[3].set_xlabel("MD")
        axes[3].set_yscale("log")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{well}_segment_matching_trace.png", dpi=150)
        plt.close(fig)


def self_test() -> None:
    x = np.asarray([0.0, 1.0, 2.0, 3.0])
    y = np.asarray([0.0, 10.0, 20.0, 30.0])
    got = finite_interp(np.asarray([0.5, 1.5]), x, y)
    assert np.allclose(got, [5.0, 15.0]), got
    intervals = merge_intervals(np.asarray([0, 1, 5], dtype=float), np.asarray([2, 3, 6], dtype=float))
    assert intervals == [(0.0, 3.0), (5.0, 6.0)], intervals
    assert component_containing(intervals, 2.5) == (0.0, 3.0)
    dist = envelope_distance(4.0, 8.0, np.asarray([1.0, 9.0, 5.0]), np.asarray([3.0, 12.0, 6.0]))
    assert np.allclose(dist, [1.0, 1.0, 0.0]), dist
    a = np.sin(np.linspace(0, 1, 16))
    assert corr_distance(a, a) < 1e-5


def run(cfg: CFG) -> None:
    if cfg.run_self_test:
        self_test()
        print("[seg-match] self_test passed", flush=True)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    rng = np.random.default_rng(int(cfg.seed))
    point_rows: list[dict[str, Any]] = []
    top_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        rows, top = analyze_well(path, cfg, rng)
        point_rows.extend(rows)
        if not top.empty and len(top_parts) < int(cfg.diagnostic_wells):
            top_parts.append(top)
        valid = rows[0].get("valid")
        if i == 1 or i % 5 == 0 or i == len(paths):
            print(f"[seg-match] {i}/{len(paths)} well={rows[0].get('well')} valid={valid}", flush=True)

    point = pd.DataFrame(point_rows)
    top = pd.concat(top_parts, ignore_index=True) if top_parts else pd.DataFrame()
    summary = aggregate_points(point[point["valid"].astype(bool)].copy(), cfg) if not point.empty else pd.DataFrame()
    point.to_csv(out_dir / "point_level_segment_matching.csv.gz", index=False, compression="gzip")
    top.to_csv(out_dir / "top_segment_matches.csv.gz", index=False, compression="gzip")
    summary.to_csv(out_dir / "summary_segment_matching.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    plot_diagnostics(out_dir, point[point["valid"].astype(bool)].copy(), top, cfg)
    print(summary.to_string(index=False), flush=True)
    print(f"[seg-match] wrote {out_dir}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        name = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(name, action=argparse.BooleanOptionalAction, default=value)
        else:
            ap.add_argument(name, type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
