"""Audit a GR-envelope candidate generator for typewell TVT intervals.

This is a diagnostic experiment, not a trainable model.

For each well:

1. Bin the typewell TVT axis at several widths, e.g. 4/8/16/32 ft.
2. Summarize typewell GR in each bin as [min, max, mean, std].
3. Summarize horizontal GR in centered MD-row windows as [min, max, mean, std].
4. Mark a typewell bin compatible with a horizontal point when the two GR
   envelopes overlap, optionally allowing a raw-GR tolerance.

The target TVT is used only to measure recall and diagnostic quality:

* Is the true bin compatible?
* How many compatible bins/ranges are produced?
* If the true bin is compatible, how wide is the compatible component
  containing the true bin?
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
    out_dir: str = "outputs/audit_gr_envelope_candidate_generator"
    max_wells: int = 20
    bin_widths: str = "4,8,16,32"
    horizontal_windows: str = "1,5,15,31"
    tolerances: str = "0,2,5,10"
    score_mean_weight: float = 0.10
    score_std_weight: float = 0.05
    diagnostic_wells: int = 6
    diagnostic_bin_width: float = 4.0
    diagnostic_horizontal_window: int = 5
    diagnostic_tolerance: float = 5.0
    usable_component_widths: str = "10,20,25,50,100"
    usable_candidate_widths: str = "50,100,200,400"
    seed: int = 42


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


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


def make_tvt_bins(t_tvt: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return bin_lo, bin_hi, 0.5 * (bin_lo + bin_hi)


def typewell_bin_stats(t_tvt: np.ndarray, t_gr: np.ndarray, bin_lo: np.ndarray, bin_hi: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for bid, (lo, hi) in enumerate(zip(bin_lo, bin_hi)):
        if bid == len(bin_lo) - 1:
            m = (t_tvt >= lo) & (t_tvt <= hi)
        else:
            m = (t_tvt >= lo) & (t_tvt < hi)
        vals = t_gr[m]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            center = 0.5 * (lo + hi)
            val = float(finite_interp(np.asarray([center]), t_tvt, t_gr)[0])
            vals = np.asarray([val], dtype=float)
        rows.append(
            {
                "bin_id": int(bid),
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "bin_center": float(0.5 * (lo + hi)),
                "n_t": int(len(vals)),
                "gr_min": float(np.nanmin(vals)),
                "gr_max": float(np.nanmax(vals)),
                "gr_mean": float(np.nanmean(vals)),
                "gr_std": float(np.nanstd(vals)),
            }
        )
    return pd.DataFrame(rows)


def rolling_horizontal_stats(gr: np.ndarray, window: int) -> pd.DataFrame:
    w = max(int(window), 1)
    if w % 2 == 0:
        w += 1
    s = pd.Series(fill_nan_1d(gr))
    return pd.DataFrame(
        {
            "h_gr_min": s.rolling(w, center=True, min_periods=1).min().to_numpy(dtype=float),
            "h_gr_max": s.rolling(w, center=True, min_periods=1).max().to_numpy(dtype=float),
            "h_gr_mean": s.rolling(w, center=True, min_periods=1).mean().to_numpy(dtype=float),
            "h_gr_std": s.rolling(w, center=True, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=float),
        }
    )


def component_count(mask: np.ndarray) -> np.ndarray:
    x = np.asarray(mask, dtype=bool)
    if x.shape[1] == 0:
        return np.zeros(x.shape[0], dtype=np.int32)
    starts = x[:, 0].astype(np.int32)
    starts += np.sum((~x[:, :-1]) & x[:, 1:], axis=1).astype(np.int32)
    return starts


def true_component_width(mask: np.ndarray, true_bin: np.ndarray, bin_width: float) -> np.ndarray:
    out = np.full(mask.shape[0], np.nan, dtype=np.float32)
    for i, tb in enumerate(true_bin.astype(int)):
        if tb < 0 or tb >= mask.shape[1] or not mask[i, tb]:
            continue
        left = tb
        while left > 0 and mask[i, left - 1]:
            left -= 1
        right = tb
        while right + 1 < mask.shape[1] and mask[i, right + 1]:
            right += 1
        out[i] = float(right - left + 1) * float(bin_width)
    return out


def true_component_bounds(
    mask: np.ndarray,
    true_bin: np.ndarray,
    bin_lo: np.ndarray,
    bin_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    out_lo = np.full(mask.shape[0], np.nan, dtype=np.float32)
    out_hi = np.full(mask.shape[0], np.nan, dtype=np.float32)
    for i, tb in enumerate(true_bin.astype(int)):
        if tb < 0 or tb >= mask.shape[1] or not mask[i, tb]:
            continue
        left = tb
        while left > 0 and mask[i, left - 1]:
            left -= 1
        right = tb
        while right + 1 < mask.shape[1] and mask[i, right + 1]:
            right += 1
        out_lo[i] = float(bin_lo[left])
        out_hi[i] = float(bin_hi[right])
    return out_lo, out_hi


def rmse_zero(x: np.ndarray) -> float:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(y * y)))


def summarize_point_metrics(point: pd.DataFrame, bin_width: float, n_bins: int, cfg: CFG) -> dict[str, Any]:
    if point.empty:
        return {"n_points": 0}
    hit = point["true_bin_compatible"].to_numpy(dtype=bool)
    cand_count = point["candidate_count"].to_numpy(dtype=float)
    comp_count = point["component_count"].to_numpy(dtype=float)
    true_width = point["true_component_width"].to_numpy(dtype=float)
    rank = point["true_rank"].to_numpy(dtype=float)
    pred_err = point["argmin_tvt_error"].to_numpy(dtype=float)
    mid_err = point["true_component_mid_abs_error"].to_numpy(dtype=float)
    candidate_width = cand_count * float(bin_width)
    rec: dict[str, Any] = {
        "n_points": int(len(point)),
        "recall_true_bin": float(np.mean(hit)),
        "candidate_count_mean": float(np.mean(cand_count)),
        "candidate_count_median": float(np.median(cand_count)),
        "candidate_count_p90": float(np.percentile(cand_count, 90)),
        "candidate_fraction_mean": float(np.mean(cand_count / max(float(n_bins), 1.0))),
        "candidate_fraction_median": float(np.median(cand_count / max(float(n_bins), 1.0))),
        "candidate_width_mean": float(np.mean(candidate_width)),
        "candidate_width_median": float(np.median(candidate_width)),
        "candidate_width_p90": float(np.percentile(candidate_width, 90)),
        "component_count_mean": float(np.mean(comp_count)),
        "component_count_median": float(np.median(comp_count)),
        "component_count_p90": float(np.percentile(comp_count, 90)),
        "total_candidate_width_mean": float(np.mean(candidate_width)),
        "true_component_width_median": float(np.nanmedian(true_width[hit])) if np.any(hit) else float("nan"),
        "true_component_width_p90": float(np.nanpercentile(true_width[hit], 90)) if np.any(hit) else float("nan"),
        "true_component_mid_rmse": rmse_zero(mid_err[hit]) if np.any(hit) else float("nan"),
        "true_component_mid_abs_median": float(np.nanmedian(mid_err[hit])) if np.any(hit) else float("nan"),
        "true_rank_median": float(np.median(rank)),
        "true_rank_p90": float(np.percentile(rank, 90)),
        "top1": float(np.mean(rank <= 1)),
        "top5": float(np.mean(rank <= 5)),
        "top10": float(np.mean(rank <= 10)),
        "top25": float(np.mean(rank <= 25)),
        "argmin_tvt_rmse": rmse_zero(pred_err),
        "argmin_tvt_abs_median": float(np.median(pred_err)),
    }
    for width in parse_float_list(cfg.usable_component_widths):
        key = f"usable_recall_true_component_le_{width:g}ft"
        rec[key] = float(np.mean(hit & np.isfinite(true_width) & (true_width <= width)))
    for width in parse_float_list(cfg.usable_candidate_widths):
        key = f"usable_recall_candidate_width_le_{width:g}ft"
        rec[key] = float(np.mean(hit & (candidate_width <= width)))
    return rec


def evaluate_combo(
    h_tvt: np.ndarray,
    h_stats: pd.DataFrame,
    bin_stats: pd.DataFrame,
    bin_width: float,
    tolerance: float,
    cfg: CFG,
) -> tuple[dict[str, Any], pd.DataFrame]:
    h_min = h_stats["h_gr_min"].to_numpy(dtype=float)
    h_max = h_stats["h_gr_max"].to_numpy(dtype=float)
    h_mean = h_stats["h_gr_mean"].to_numpy(dtype=float)
    h_std = h_stats["h_gr_std"].to_numpy(dtype=float)
    t_min = bin_stats["gr_min"].to_numpy(dtype=float)
    t_max = bin_stats["gr_max"].to_numpy(dtype=float)
    t_mean = bin_stats["gr_mean"].to_numpy(dtype=float)
    t_std = bin_stats["gr_std"].to_numpy(dtype=float)
    centers = bin_stats["bin_center"].to_numpy(dtype=float)
    bin_hi = bin_stats["bin_hi"].to_numpy(dtype=float)
    bin_lo = bin_stats["bin_lo"].to_numpy(dtype=float)

    true_bin = np.searchsorted(bin_hi, h_tvt, side="left")
    true_bin = np.clip(true_bin, 0, len(centers) - 1).astype(np.int64)

    envelope_dist = np.maximum.reduce(
        [
            t_min[None, :] - h_max[:, None],
            h_min[:, None] - t_max[None, :],
            np.zeros((len(h_tvt), len(centers)), dtype=float),
        ]
    )
    compatible = envelope_dist <= float(tolerance)
    cand_count = compatible.sum(axis=1).astype(np.int32)
    comp_count = component_count(compatible)
    true_hit = compatible[np.arange(len(h_tvt)), true_bin]
    true_comp_lo, true_comp_hi = true_component_bounds(compatible, true_bin, bin_lo, bin_hi)
    true_width = true_comp_hi - true_comp_lo
    true_comp_mid = 0.5 * (true_comp_lo + true_comp_hi)
    true_comp_mid_err = np.abs(true_comp_mid - h_tvt)

    score = (
        envelope_dist
        + float(cfg.score_mean_weight) * np.abs(h_mean[:, None] - t_mean[None, :])
        + float(cfg.score_std_weight) * np.abs(h_std[:, None] - t_std[None, :])
    )
    true_score = score[np.arange(len(h_tvt)), true_bin]
    rank = 1 + np.sum(score < true_score[:, None], axis=1)
    pred_bin = np.argmin(score, axis=1)
    pred_err = np.abs(centers[pred_bin] - h_tvt)

    point = pd.DataFrame(
        {
            "true_bin": true_bin,
            "candidate_count": cand_count,
            "component_count": comp_count,
            "true_bin_compatible": true_hit.astype(int),
            "true_component_lo": true_comp_lo,
            "true_component_hi": true_comp_hi,
            "true_component_width": true_width,
            "true_component_mid_abs_error": true_comp_mid_err.astype(np.float32),
            "true_rank": rank.astype(np.int32),
            "argmin_bin": pred_bin.astype(np.int32),
            "argmin_tvt_error": pred_err.astype(np.float32),
        }
    )
    metrics = summarize_point_metrics(point, bin_width, len(centers), cfg)
    return metrics, point


def analyze_well(path: Path, cfg: CFG) -> tuple[list[dict[str, Any]], pd.DataFrame]:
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
    valid_h = np.isfinite(h_tvt) & np.isfinite(h_gr) & (h_tvt >= np.nanmin(t_tvt)) & (h_tvt <= np.nanmax(t_tvt))
    pos = np.flatnonzero(valid_h)
    if len(pos) == 0 or len(t_tvt) < 2:
        return [{"well": well, "valid": False, "reason": "no_valid_projection"}], pd.DataFrame()

    summaries: list[dict[str, Any]] = []
    diagnostic_rows: list[pd.DataFrame] = []
    widths = parse_float_list(cfg.bin_widths)
    windows = parse_int_list(cfg.horizontal_windows)
    tolerances = parse_float_list(cfg.tolerances)
    h_stat_cache = {w: rolling_horizontal_stats(h_gr, w).iloc[pos].reset_index(drop=True) for w in windows}
    h_tvt_valid = h_tvt[pos]
    eval_valid = h_eval_mask[pos].astype(bool)
    subset_masks = {
        "all": np.ones(len(pos), dtype=bool),
        "known": ~eval_valid,
        "eval": eval_valid,
    }
    for bw in widths:
        bin_lo, bin_hi, _ = make_tvt_bins(t_tvt, bw)
        bstats = typewell_bin_stats(t_tvt, t_gr, bin_lo, bin_hi)
        for hw in windows:
            hstats = h_stat_cache[hw]
            for tol in tolerances:
                metrics_all, point = evaluate_combo(h_tvt_valid, hstats, bstats, bw, tol, cfg)
                for subset, subset_mask in subset_masks.items():
                    if int(subset_mask.sum()) == 0:
                        continue
                    if subset == "all":
                        metrics = metrics_all
                    else:
                        metrics = summarize_point_metrics(
                            point.loc[subset_mask].reset_index(drop=True),
                            bw,
                            len(bstats),
                            cfg,
                        )
                    rec = {
                        "well": well,
                        "valid": True,
                        "subset": subset,
                        "bin_width": float(bw),
                        "horizontal_window": int(hw),
                        "tolerance": float(tol),
                        "n_typewell_bins": int(len(bstats)),
                        **metrics,
                    }
                    summaries.append(rec)
                if (
                    abs(float(bw) - float(cfg.diagnostic_bin_width)) < 1e-9
                    and int(hw) == int(cfg.diagnostic_horizontal_window)
                    and abs(float(tol) - float(cfg.diagnostic_tolerance)) < 1e-9
                ):
                    d = pd.DataFrame(
                        {
                            "well": well,
                            "row_id": h_row[pos],
                            "MD": h_md[pos],
                            "TVT": h_tvt[pos],
                            "GR": h_gr[pos],
                            "eval_mask": h_eval_mask[pos].astype(int),
                            "visible_mask": np.isfinite(h_tvt_input[pos]).astype(int),
                        }
                    )
                    diagnostic_rows.append(pd.concat([d.reset_index(drop=True), point], axis=1))
    diagnostic = pd.concat(diagnostic_rows, ignore_index=True) if diagnostic_rows else pd.DataFrame()
    return summaries, diagnostic


def aggregate(per_well: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["subset", "bin_width", "horizontal_window", "tolerance"]
    rows: list[dict[str, Any]] = []
    for keys, g in per_well[per_well["valid"].astype(bool)].groupby(group_cols):
        subset, bw, hw, tol = keys
        weights = g["n_points"].to_numpy(dtype=float)
        rec: dict[str, Any] = {
            "subset": str(subset),
            "bin_width": float(bw),
            "horizontal_window": int(hw),
            "tolerance": float(tol),
            "n_wells": int(len(g)),
            "n_points": int(g["n_points"].sum()),
        }
        skip_cols = set(group_cols + ["well", "valid", "n_points", "n_typewell_bins"])
        metric_cols = [
            col
            for col in g.columns
            if col not in skip_cols and pd.api.types.is_numeric_dtype(g[col])
        ]
        for col in metric_cols:
            vals = g[col].to_numpy(dtype=float)
            m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
            rec[f"{col}_weighted_mean"] = float(np.average(vals[m], weights=weights[m])) if np.any(m) else float("nan")
            rec[f"{col}_median_well"] = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else float("nan")
        rows.append(rec)
    return (
        pd.DataFrame(rows)
        .sort_values(["subset", "bin_width", "horizontal_window", "tolerance"])
        .reset_index(drop=True)
    )


def plot_outputs(out_dir: Path, summary: pd.DataFrame, diagnostic: pd.DataFrame, cfg: CFG) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not summary.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        plot_subset = "eval" if "eval" in set(summary["subset"].astype(str)) else str(summary["subset"].iloc[0])
        plot_summary = summary[summary["subset"].astype(str) == plot_subset]
        for bw in sorted(summary["bin_width"].unique()):
            sub = plot_summary[
                (plot_summary["bin_width"] == bw) & (plot_summary["tolerance"] == float(cfg.diagnostic_tolerance))
            ]
            if sub.empty:
                continue
            ax.plot(
                sub["candidate_count_median_weighted_mean"],
                sub["recall_true_bin_weighted_mean"],
                marker="o",
                lw=1.2,
                label=f"{bw:g} ft bins",
            )
            for _, row in sub.iterrows():
                ax.text(
                    row["candidate_count_median_weighted_mean"],
                    row["recall_true_bin_weighted_mean"],
                    str(int(row["horizontal_window"])),
                    fontsize=8,
                )
        ax.set_xlabel("median compatible bins per point")
        ax.set_ylabel("true-bin recall")
        ax.set_title(f"GR-envelope recall filter on {plot_subset}, tolerance={cfg.diagnostic_tolerance:g} API")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "recall_vs_candidate_count.png", dpi=160)
        plt.close(fig)

    if not diagnostic.empty:
        wells = (
            diagnostic.groupby("well")["true_bin_compatible"]
            .mean()
            .sort_values()
            .head(int(cfg.diagnostic_wells))
            .index.tolist()
        )
        for well in wells:
            d = diagnostic[diagnostic["well"] == well].sort_values("row_id")
            if d.empty:
                continue
            fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
            axes[0].plot(d["MD"], d["TVT"], color="black", lw=0.8)
            axes[0].set_ylabel("TVT true")
            axes[0].set_title(
                f"{well}: GR-envelope candidates "
                f"bin={cfg.diagnostic_bin_width:g}ft window={cfg.diagnostic_horizontal_window} tol={cfg.diagnostic_tolerance:g}"
            )
            axes[1].plot(d["MD"], d["GR"], color="0.35", lw=0.8)
            axes[1].set_ylabel("GR_h")
            axes[2].plot(d["MD"], d["candidate_count"], color="tab:blue", lw=0.8)
            axes[2].set_ylabel("candidate bins")
            axes[3].plot(d["MD"], d["true_bin_compatible"], color="tab:green", lw=0.8)
            axes[3].set_ylabel("true bin hit")
            axes[3].set_xlabel("MD")
            fig.tight_layout()
            fig.savefig(fig_dir / f"{well}_diagnostic_candidates.png", dpi=150)
            plt.close(fig)


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    all_rows: list[dict[str, Any]] = []
    diag_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        rows, diag = analyze_well(path, cfg)
        all_rows.extend(rows)
        if not diag.empty:
            diag_parts.append(diag)
        if i == 1 or i % 5 == 0 or i == len(paths):
            print(f"[gr-env] {i}/{len(paths)} well={rows[0].get('well')} valid={rows[0].get('valid')}", flush=True)

    per_well = pd.DataFrame(all_rows)
    summary = aggregate(per_well)
    diagnostic = pd.concat(diag_parts, ignore_index=True) if diag_parts else pd.DataFrame()
    per_well.to_csv(out_dir / "per_well_gr_envelope_candidate_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary_gr_envelope_candidate_metrics.csv", index=False)
    if not diagnostic.empty:
        diagnostic.to_csv(out_dir / "diagnostic_point_level_candidates.csv.gz", index=False, compression="gzip")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    plot_outputs(out_dir, summary, diagnostic, cfg)
    print(summary.head(40).to_string(index=False), flush=True)
    print(f"[gr-env] wrote {out_dir}", flush=True)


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
