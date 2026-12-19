"""Audit 4 ft typewell-TV T bins projected onto horizontal TVT using GR.

This is diagnostic only.  It uses train TVT targets to answer:

1. Where does each horizontal point fall in a fixed 4 ft typewell-TV T bin?
2. Does the GR of that true 4 ft typewell bin resemble the horizontal GR?
3. If GR alone scores all 4 ft bins, what rank does the true bin receive?

No model is trained here.  The purpose is to measure the signal and ambiguity
before designing a branch/interval hypothesis generator.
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
    out_dir: str = "outputs/audit_4ft_typewell_gr_projection"
    bin_width_ft: float = 4.0
    samples_per_bin: int = 9
    max_wells: int = 0
    max_rank_points_per_well: int = 2000
    diagnostic_wells: int = 8
    seed: int = 42
    eps: float = 1e-9


def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    m = np.isfinite(y)
    out = np.zeros_like(y, dtype=np.float32)
    if not np.any(m):
        return out
    med = np.nanmedian(y[m])
    mad = np.nanmedian(np.abs(y[m] - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = np.nanstd(y[m])
    if not np.isfinite(scale) or scale < eps:
        scale = 1.0
    out[m] = ((y[m] - med) / scale).astype(np.float32)
    return out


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


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw_path = str(row["path"]).replace("\\", "/")
        p = Path(raw_path)
        candidates: list[Path]
        if p.is_absolute():
            candidates = [p]
        else:
            candidates = [p, npz_root / p]
            if len(p.parts) >= 2 and p.parts[-2] in {"train", "test"}:
                candidates.append(npz_root / p.parts[-2] / p.name)
            candidates.append(npz_root / split / p.name)
        for candidate in candidates:
            if candidate.exists():
                out.append(candidate)
                break
        else:
            out.append(candidates[-1])
    return sorted(out, key=lambda p: p.stem)


def finite_typewell_unique(tvt: np.ndarray, gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(tvt, dtype=float)
    y = np.asarray(gr, dtype=float)
    m = np.isfinite(x)
    x = x[m]
    y = y[m]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    rows: list[tuple[float, float]] = []
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and abs(x[j] - x[i]) <= 1e-9:
            j += 1
        vals = y[i:j]
        rows.append((float(x[i]), float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")))
        i = j
    axis = np.asarray([r[0] for r in rows], dtype=np.float64)
    sig = fill_nan_1d(np.asarray([r[1] for r in rows], dtype=np.float64))
    return axis, sig.astype(np.float32)


def make_4ft_bins(t_tvt: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = float(np.nanmin(t_tvt))
    hi = float(np.nanmax(t_tvt))
    n = int(np.ceil((hi - lo) / float(width)))
    edges = lo + np.arange(n + 1, dtype=float) * float(width)
    edges[-1] = hi
    bin_lo = edges[:-1]
    bin_hi = edges[1:]
    keep = (bin_hi - bin_lo) > 1e-6
    bin_lo = bin_lo[keep]
    bin_hi = bin_hi[keep]
    centers = 0.5 * (bin_lo + bin_hi)
    return bin_lo, bin_hi, centers


def sample_bin_signal(
    bin_lo: np.ndarray,
    bin_hi: np.ndarray,
    t_tvt: np.ndarray,
    t_gr: np.ndarray,
    samples_per_bin: int,
) -> np.ndarray:
    n_bins = len(bin_lo)
    n_s = max(int(samples_per_bin), 2)
    grid = np.empty((n_bins, n_s), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(bin_lo, bin_hi)):
        if hi <= lo:
            grid[i, :] = lo
        else:
            # Avoid exactly repeated edge samples between adjacent bins.
            frac = (np.arange(n_s, dtype=float) + 0.5) / n_s
            grid[i, :] = lo + frac * (hi - lo)
    return finite_interp(grid.reshape(-1), t_tvt, t_gr).reshape(n_bins, n_s)


def interval_distance_to_value(value: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    lower = np.minimum(lo, hi)
    upper = np.maximum(lo, hi)
    return np.maximum(np.maximum(lower - value, value - upper), 0.0)


def component_count(row_id: np.ndarray) -> int:
    row = np.asarray(row_id, dtype=int)
    if len(row) == 0:
        return 0
    row = np.sort(row)
    return int(1 + np.sum(np.diff(row) > 1))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(m):
        return float("nan")
    d = np.asarray(y[m], dtype=float) - np.asarray(yhat[m], dtype=float)
    return float(np.sqrt(np.mean(d * d)))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(v[m], weights=w[m]))


def rank_gr_points(
    h_gr: np.ndarray,
    true_bin: np.ndarray,
    bin_gr_mean: np.ndarray,
    bin_center: np.ndarray,
    h_tvt: np.ndarray,
    max_points: int,
    seed: int,
) -> pd.DataFrame:
    valid_bins = np.isfinite(bin_gr_mean)
    n = len(h_gr)
    idx = np.arange(n)
    if max_points > 0 and n > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=int(max_points), replace=False))
    hv = h_gr[idx].astype(float)
    tb = true_bin[idx].astype(int)
    dist = np.abs(hv[:, None] - bin_gr_mean[None, :])
    dist[:, ~valid_bins] = np.inf
    true_dist = dist[np.arange(len(idx)), tb]
    rank = 1 + np.sum(dist < true_dist[:, None], axis=1)
    pred_bin = np.argmin(dist, axis=1).astype(int)
    pred_tvt = bin_center[pred_bin]
    return pd.DataFrame(
        {
            "point_pos": idx.astype(int),
            "true_bin": tb,
            "pred_bin": pred_bin,
            "rank": rank.astype(int),
            "true_abs_gr_diff": true_dist,
            "best_abs_gr_diff": dist[np.arange(len(idx)), pred_bin],
            "pred_center_tvt": pred_tvt,
            "abs_pred_tvt_error": np.abs(pred_tvt - h_tvt[idx]),
            "candidate_count_within_0p25z_or_5raw": np.nan,
        }
    )


def rank_gr_points_with_ambiguity(
    h_gr: np.ndarray,
    true_bin: np.ndarray,
    bin_gr_mean: np.ndarray,
    bin_center: np.ndarray,
    h_tvt: np.ndarray,
    max_points: int,
    seed: int,
    ambiguity_tol: float,
) -> pd.DataFrame:
    out = rank_gr_points(h_gr, true_bin, bin_gr_mean, bin_center, h_tvt, max_points, seed)
    if out.empty:
        return out
    valid_bins = np.isfinite(bin_gr_mean)
    hv = h_gr[out["point_pos"].to_numpy(dtype=int)].astype(float)
    dist = np.abs(hv[:, None] - bin_gr_mean[None, :])
    dist[:, ~valid_bins] = np.inf
    best = np.nanmin(dist, axis=1)
    out["candidate_count_near_best"] = np.sum(dist <= (best[:, None] + float(ambiguity_tol)), axis=1).astype(int)
    return out


def analyze_well(path: Path, cfg: CFG) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt_raw = z["t_TVT"].astype(float)
        t_gr_raw = z["t_GR"].astype(float)

    t_tvt, t_gr = finite_typewell_unique(t_tvt_raw, t_gr_raw)
    if len(t_tvt) < 2:
        return {"well": well, "valid": False, "reason": "typewell_lt_2"}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    bin_lo, bin_hi, bin_center = make_4ft_bins(t_tvt, cfg.bin_width_ft)
    raw_samples = sample_bin_signal(bin_lo, bin_hi, t_tvt, t_gr, cfg.samples_per_bin)
    t_z = robust_z(t_gr)
    z_samples = sample_bin_signal(bin_lo, bin_hi, t_tvt, t_z, cfg.samples_per_bin)

    bin_raw_mean = np.nanmean(raw_samples, axis=1)
    bin_raw_std = np.nanstd(raw_samples, axis=1)
    bin_raw_min = np.nanmin(raw_samples, axis=1)
    bin_raw_max = np.nanmax(raw_samples, axis=1)
    bin_z_mean = np.nanmean(z_samples, axis=1)
    bin_z_std = np.nanstd(z_samples, axis=1)
    bin_z_min = np.nanmin(z_samples, axis=1)
    bin_z_max = np.nanmax(z_samples, axis=1)

    valid_h = np.isfinite(h_tvt) & np.isfinite(h_gr)
    inside = valid_h & (h_tvt >= bin_lo[0]) & (h_tvt <= bin_hi[-1])
    pos = np.flatnonzero(inside)
    if len(pos) == 0:
        return {"well": well, "valid": False, "reason": "no_h_inside_typewell"}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    true_bin = np.searchsorted(bin_hi, h_tvt[pos], side="left")
    true_bin = np.clip(true_bin, 0, len(bin_center) - 1).astype(int)
    h_z_all = robust_z(h_gr)
    hz = h_z_all[pos]
    gr = h_gr[pos]
    tvt = h_tvt[pos]
    row = h_row[pos]
    md = h_md[pos]
    eval_mask = h_eval_mask[pos].astype(bool)
    visible_mask = np.isfinite(h_tvt_input[pos])

    raw_abs_mean = np.abs(gr - bin_raw_mean[true_bin])
    raw_interval_dist = interval_distance_to_value(gr, bin_raw_min[true_bin], bin_raw_max[true_bin])
    z_abs_mean = np.abs(hz - bin_z_mean[true_bin])
    z_interval_dist = interval_distance_to_value(hz, bin_z_min[true_bin], bin_z_max[true_bin])
    bin_mid = bin_center[true_bin]

    raw_rank = rank_gr_points_with_ambiguity(
        gr, true_bin, bin_raw_mean, bin_center, tvt, cfg.max_rank_points_per_well, cfg.seed, ambiguity_tol=5.0
    )
    raw_rank.insert(0, "well", well)
    raw_rank["space"] = "raw"
    z_rank = rank_gr_points_with_ambiguity(
        hz, true_bin, bin_z_mean, bin_center, tvt, cfg.max_rank_points_per_well, cfg.seed, ambiguity_tol=0.25
    )
    z_rank.insert(0, "well", well)
    z_rank["space"] = "z"
    rank_df = pd.concat([raw_rank, z_rank], ignore_index=True)

    points = pd.DataFrame(
        {
            "well": well,
            "row_id": row,
            "MD": md,
            "eval_mask": eval_mask.astype(int),
            "visible_mask": visible_mask.astype(int),
            "TVT_h": tvt,
            "bin4_id": true_bin,
            "bin4_lo": bin_lo[true_bin],
            "bin4_hi": bin_hi[true_bin],
            "bin4_center": bin_mid,
            "bin4_mid_abs_error": np.abs(tvt - bin_mid),
            "GR_h_raw": gr,
            "GR_h_z": hz,
            "GR_t_bin_raw_mean": bin_raw_mean[true_bin],
            "GR_t_bin_raw_std": bin_raw_std[true_bin],
            "GR_t_bin_raw_min": bin_raw_min[true_bin],
            "GR_t_bin_raw_max": bin_raw_max[true_bin],
            "GR_t_bin_z_mean": bin_z_mean[true_bin],
            "GR_t_bin_z_std": bin_z_std[true_bin],
            "GR_t_bin_z_min": bin_z_min[true_bin],
            "GR_t_bin_z_max": bin_z_max[true_bin],
            "raw_abs_bin_mean_diff": raw_abs_mean,
            "raw_interval_dist": raw_interval_dist,
            "z_abs_bin_mean_diff": z_abs_mean,
            "z_interval_dist": z_interval_dist,
        }
    )

    bin_rows: list[dict[str, Any]] = []
    for bid in np.unique(true_bin):
        m = true_bin == bid
        bin_rows.append(
            {
                "well": well,
                "bin4_id": int(bid),
                "bin4_lo": float(bin_lo[bid]),
                "bin4_hi": float(bin_hi[bid]),
                "bin4_center": float(bin_center[bid]),
                "n_h": int(np.sum(m)),
                "n_eval": int(np.sum(eval_mask[m])),
                "n_visible": int(np.sum(visible_mask[m])),
                "md_min": float(np.nanmin(md[m])),
                "md_max": float(np.nanmax(md[m])),
                "md_span": float(np.nanmax(md[m]) - np.nanmin(md[m])) if int(np.sum(m)) > 1 else 0.0,
                "component_count": component_count(row[m]),
                "h_gr_raw_mean": float(np.nanmean(gr[m])),
                "h_gr_raw_std": float(np.nanstd(gr[m])),
                "t_gr_raw_mean": float(bin_raw_mean[bid]),
                "t_gr_raw_std": float(bin_raw_std[bid]),
                "raw_mean_diff": float(np.nanmean(gr[m]) - bin_raw_mean[bid]),
                "raw_abs_mean_diff": float(np.nanmean(np.abs(gr[m] - bin_raw_mean[bid]))),
                "raw_interval_hit_frac": float(np.mean(raw_interval_dist[m] <= 1e-9)),
                "h_gr_z_mean": float(np.nanmean(hz[m])),
                "t_gr_z_mean": float(bin_z_mean[bid]),
                "z_mean_diff": float(np.nanmean(hz[m]) - bin_z_mean[bid]),
                "z_abs_mean_diff": float(np.nanmean(np.abs(hz[m] - bin_z_mean[bid]))),
                "z_interval_hit_frac": float(np.mean(z_interval_dist[m] <= 1e-9)),
            }
        )
    bins = pd.DataFrame(bin_rows)

    def rank_metrics(prefix: str, df: pd.DataFrame) -> dict[str, float]:
        if df.empty:
            return {}
        rank = df["rank"].to_numpy(dtype=float)
        err = df["abs_pred_tvt_error"].to_numpy(dtype=float)
        cand = df["candidate_count_near_best"].to_numpy(dtype=float)
        return {
            f"{prefix}_rank_median": float(np.nanmedian(rank)),
            f"{prefix}_rank_p90": float(np.nanpercentile(rank, 90)),
            f"{prefix}_top1": float(np.nanmean(rank <= 1)),
            f"{prefix}_top3": float(np.nanmean(rank <= 3)),
            f"{prefix}_top5": float(np.nanmean(rank <= 5)),
            f"{prefix}_top10": float(np.nanmean(rank <= 10)),
            f"{prefix}_argmin_tvt_rmse": rmse(np.zeros_like(err), err),
            f"{prefix}_argmin_tvt_abs_median": float(np.nanmedian(err)),
            f"{prefix}_candidate_count_near_best_median": float(np.nanmedian(cand)),
            f"{prefix}_candidate_count_near_best_p90": float(np.nanpercentile(cand, 90)),
        }

    raw_m = rank_metrics("raw_gr_only", raw_rank)
    z_m = rank_metrics("z_gr_only", z_rank)
    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "reason": "",
        "n_h_valid_gr_tvt": int(np.sum(valid_h)),
        "n_inside_4ft_bins": int(len(pos)),
        "inside_frac": float(len(pos) / max(int(np.sum(valid_h)), 1)),
        "n_typewell_4ft_bins": int(len(bin_center)),
        "n_occupied_4ft_bins": int(len(np.unique(true_bin))),
        "occupied_bin_frac": float(len(np.unique(true_bin)) / max(len(bin_center), 1)),
        "n_eval_inside": int(np.sum(eval_mask)),
        "n_visible_inside": int(np.sum(visible_mask)),
        "bin4_midpoint_oracle_rmse": rmse(tvt, bin_mid),
        "raw_abs_bin_mean_diff_mean": float(np.nanmean(raw_abs_mean)),
        "raw_abs_bin_mean_diff_median": float(np.nanmedian(raw_abs_mean)),
        "raw_abs_bin_mean_diff_p90": float(np.nanpercentile(raw_abs_mean, 90)),
        "raw_interval_hit_frac": float(np.mean(raw_interval_dist <= 1e-9)),
        "raw_interval_dist_mean": float(np.nanmean(raw_interval_dist)),
        "z_abs_bin_mean_diff_mean": float(np.nanmean(z_abs_mean)),
        "z_abs_bin_mean_diff_median": float(np.nanmedian(z_abs_mean)),
        "z_abs_bin_mean_diff_p90": float(np.nanpercentile(z_abs_mean, 90)),
        "z_interval_hit_frac": float(np.mean(z_interval_dist <= 1e-9)),
        "z_interval_dist_mean": float(np.nanmean(z_interval_dist)),
        "component_count_per_occupied_bin_mean": float(np.nanmean(bins["component_count"].to_numpy(dtype=float))),
        "component_count_per_occupied_bin_p90": float(np.nanpercentile(bins["component_count"].to_numpy(dtype=float), 90)),
        "component_count_per_occupied_bin_max": int(np.nanmax(bins["component_count"].to_numpy(dtype=float))),
    }
    summary.update(raw_m)
    summary.update(z_m)
    return summary, points, bins, rank_df


def summarize(per_well: pd.DataFrame, points: pd.DataFrame, ranks: pd.DataFrame) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    out: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
        "total_inside_4ft_bins": int(valid["n_inside_4ft_bins"].sum()) if len(valid) else 0,
        "total_occupied_4ft_bins": int(valid["n_occupied_4ft_bins"].sum()) if len(valid) else 0,
    }
    if not valid.empty:
        weights = valid["n_inside_4ft_bins"].to_numpy(dtype=float)
        for col in valid.columns:
            if col in {"well", "valid", "reason"}:
                continue
            vals = valid[col].to_numpy(dtype=float)
            m = np.isfinite(vals)
            if not np.any(m):
                continue
            out[f"{col}_well_median"] = float(np.nanmedian(vals[m]))
            if np.any(m & (weights > 0)):
                out[f"{col}_weighted_mean"] = weighted_mean(vals, weights)
    if not points.empty:
        for col in ["bin4_mid_abs_error", "raw_abs_bin_mean_diff", "raw_interval_dist", "z_abs_bin_mean_diff", "z_interval_dist"]:
            vals = points[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                out[f"line_{col}_mean"] = float(np.mean(vals))
                out[f"line_{col}_median"] = float(np.median(vals))
                out[f"line_{col}_p90"] = float(np.percentile(vals, 90))
    if not ranks.empty:
        for space in ["raw", "z"]:
            sub = ranks[ranks["space"] == space]
            if sub.empty:
                continue
            rank = sub["rank"].to_numpy(dtype=float)
            err = sub["abs_pred_tvt_error"].to_numpy(dtype=float)
            out[f"{space}_gr_only_rank_median_line"] = float(np.nanmedian(rank))
            out[f"{space}_gr_only_rank_p90_line"] = float(np.nanpercentile(rank, 90))
            out[f"{space}_gr_only_top1_line"] = float(np.nanmean(rank <= 1))
            out[f"{space}_gr_only_top5_line"] = float(np.nanmean(rank <= 5))
            out[f"{space}_gr_only_top10_line"] = float(np.nanmean(rank <= 10))
            out[f"{space}_gr_only_argmin_tvt_rmse_line"] = rmse(np.zeros_like(err), err)
            out[f"{space}_gr_only_argmin_tvt_abs_median_line"] = float(np.nanmedian(err))
    return out


def plot_outputs(out_dir: Path, per_well: pd.DataFrame, points: pd.DataFrame, bins: pd.DataFrame, ranks: pd.DataFrame, cfg: CFG) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not points.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(points["raw_abs_bin_mean_diff"].to_numpy(dtype=float), bins=80, color="tab:blue", alpha=0.8)
        axes[0].set_title("GR_h vs true 4ft typewell bin mean")
        axes[0].set_xlabel("raw |GR_h - mean(GR_t bin)|")
        axes[0].set_ylabel("points")
        axes[1].hist(points["z_abs_bin_mean_diff"].to_numpy(dtype=float), bins=80, color="tab:green", alpha=0.8)
        axes[1].set_title("Robust-z GR_h vs true 4ft bin")
        axes[1].set_xlabel("z |GR_h - mean(GR_t bin)|")
        fig.tight_layout()
        fig.savefig(fig_dir / "true_bin_gr_resemblance_hist.png", dpi=160)
        plt.close(fig)

    if not ranks.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        for space, color in [("raw", "tab:blue"), ("z", "tab:green")]:
            sub = ranks[ranks["space"] == space]
            if sub.empty:
                continue
            r = np.sort(sub["rank"].to_numpy(dtype=float))
            y = np.arange(1, len(r) + 1) / max(len(r), 1)
            ax.plot(r, y, color=color, label=space)
        ax.set_xscale("log")
        ax.set_xlabel("rank of true 4ft bin using GR-only score")
        ax.set_ylabel("CDF")
        ax.set_title("Can GR alone retrieve the true typewell bin?")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "gr_only_true_bin_rank_cdf.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        for space, color in [("raw", "tab:blue"), ("z", "tab:green")]:
            sub = ranks[ranks["space"] == space]
            if sub.empty:
                continue
            vals = np.clip(sub["abs_pred_tvt_error"].to_numpy(dtype=float), 0, 400)
            ax.hist(vals, bins=80, histtype="step", color=color, label=space)
        ax.set_xlabel("|TVT center(argmin GR bin) - TVT_h| ft, clipped at 400")
        ax.set_ylabel("sampled points")
        ax.set_title("Error of direct GR-only bin argmin")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "gr_only_argmin_tvt_error_hist.png", dpi=160)
        plt.close(fig)

    if not bins.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].scatter(
            bins["n_h"].to_numpy(dtype=float),
            bins["raw_abs_mean_diff"].to_numpy(dtype=float),
            s=8,
            alpha=0.35,
            color="tab:blue",
        )
        axes[0].set_xscale("log")
        axes[0].set_xlabel("horizontal points in occupied 4ft bin")
        axes[0].set_ylabel("mean raw |GR_h - GR_t_bin_mean|")
        axes[0].set_title("GR mismatch vs bin occupancy")
        axes[1].scatter(
            bins["component_count"].to_numpy(dtype=float),
            bins["z_abs_mean_diff"].to_numpy(dtype=float),
            s=8,
            alpha=0.35,
            color="tab:purple",
        )
        axes[1].set_xlabel("MD components in the same 4ft bin")
        axes[1].set_ylabel("mean z |GR_h - GR_t_bin_mean|")
        axes[1].set_title("GR mismatch vs revisits")
        fig.tight_layout()
        fig.savefig(fig_dir / "occupied_bin_gr_mismatch_scatter.png", dpi=160)
        plt.close(fig)

    valid = per_well[per_well["valid"].astype(bool)].copy() if not per_well.empty else pd.DataFrame()
    if not valid.empty and not points.empty:
        sort_col = "z_gr_only_rank_median"
        wells = valid.sort_values(sort_col, ascending=False)["well"].head(int(cfg.diagnostic_wells)).tolist()
        for well in wells:
            p = points[points["well"] == well].sort_values("row_id")
            if p.empty:
                continue
            fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
            axes[0].plot(p["MD"], p["TVT_h"], color="black", lw=0.8, label="TVT_h")
            axes[0].plot(p["MD"], p["bin4_center"], color="tab:red", lw=0.8, label="4ft bin center")
            axes[0].set_ylabel("TVT")
            axes[0].legend(loc="best")
            axes[0].set_title(f"{well}: true projection into 4ft typewell bins")
            axes[1].plot(p["MD"], p["bin4_id"], color="tab:blue", lw=0.8)
            axes[1].set_ylabel("4ft bin id")
            axes[2].plot(p["MD"], p["GR_h_raw"], color="0.35", lw=0.8, label="GR_h")
            axes[2].plot(p["MD"], p["GR_t_bin_raw_mean"], color="tab:green", lw=0.8, label="mean GR_t true bin")
            axes[2].set_ylabel("GR")
            axes[2].set_xlabel("MD")
            axes[2].legend(loc="best")
            fig.tight_layout()
            fig.savefig(fig_dir / f"{well}_4ft_projection_diagnostic.png", dpi=150)
            plt.close(fig)


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    summaries: list[dict[str, Any]] = []
    point_parts: list[pd.DataFrame] = []
    bin_parts: list[pd.DataFrame] = []
    rank_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        summary, points, bins, ranks = analyze_well(path, cfg)
        summaries.append(summary)
        if not points.empty:
            point_parts.append(points)
        if not bins.empty:
            bin_parts.append(bins)
        if not ranks.empty:
            rank_parts.append(ranks)
        if i == 1 or i % 50 == 0 or i == len(paths):
            print(f"[4ft-gr-proj] {i}/{len(paths)} well={summary.get('well')} valid={summary.get('valid')}", flush=True)

    per_well = pd.DataFrame(summaries)
    points = pd.concat(point_parts, ignore_index=True) if point_parts else pd.DataFrame()
    bins = pd.concat(bin_parts, ignore_index=True) if bin_parts else pd.DataFrame()
    ranks = pd.concat(rank_parts, ignore_index=True) if rank_parts else pd.DataFrame()

    per_well.to_csv(out_dir / "per_well_4ft_gr_projection.csv", index=False)
    bins.to_csv(out_dir / "occupied_4ft_bin_projection_stats.csv", index=False)
    if not points.empty:
        points.to_csv(out_dir / "point_level_4ft_gr_projection.csv.gz", index=False, compression="gzip")
    if not ranks.empty:
        ranks.to_csv(out_dir / "sampled_gr_only_bin_ranks.csv.gz", index=False, compression="gzip")

    summary = summarize(per_well, points, ranks)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    plot_outputs(out_dir, per_well, points, bins, ranks, cfg)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[4ft-gr-proj] wrote {out_dir}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
