"""GR motif Viterbi alignment around a TVT prior.

This is the corrected version of the pasted DTW idea:

- candidate TVT states are centered around a coherent prior, not around `Z`;
- TVT may go up or down because states are offsets around the prior, not a
  monotone typewell index;
- emission cost compares local GR motif/envelope features against typewell
  motif/envelope features;
- continuity is enforced as a transition penalty on the offset dynamics.

The script is primarily diagnostic.  It evaluates train wells where TVT is
known, exports predictions, and plots a few cases.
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

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/gr_motif_viterbi_alignment"
    wells: str = "543198e8,3932faa6,e03b45fd,0a57a29c,015fe0d2"
    prior_mode: str = "anchor"  # anchor | surface | linear
    radius_ft: float = 80.0
    step_ft: float = 1.0
    transition_max_step_ft: float = 8.0
    transition_sigma_ft: float = 2.0
    transition_weight: float = 0.20
    prior_sigma_ft: float = 60.0
    prior_weight: float = 0.01
    anchor_tolerance_ft: float = 0.75
    gr_smooth_window: int = 11
    h_windows_ft: str = "5,25"
    max_wells: int = 0
    plot_top: int = 12


FEATURE_WEIGHTS = {
    "gr_smooth": 1.00,
    "gr_slope": 0.15,
    "g05_5": 0.35,
    "g95_5": 0.35,
    "center_5": 0.45,
    "width_5": 0.20,
    "g05_25": 0.45,
    "g95_25": 0.45,
    "center_25": 0.65,
    "width_25": 0.30,
    "slope_center_25": 0.20,
    "slope_width_25": 0.15,
}


if njit is not None:

    @njit(cache=True)
    def viterbi_banded(emission: np.ndarray, offsets: np.ndarray, transition_max: float, transition_sigma: float, transition_weight: float) -> tuple[np.ndarray, float]:
        n, k = emission.shape
        inf = np.float32(1e30)
        dp = np.empty((n, k), dtype=np.float32)
        prev = np.empty((n, k), dtype=np.int32)
        for i in range(n):
            for j in range(k):
                dp[i, j] = inf
                prev[i, j] = -1
        for j in range(k):
            if np.isfinite(emission[0, j]):
                dp[0, j] = emission[0, j]
                prev[0, j] = -1
        for i in range(1, n):
            for j in range(k):
                if not np.isfinite(emission[i, j]):
                    continue
                best = inf
                best_l = -1
                oj = offsets[j]
                for l in range(k):
                    if dp[i - 1, l] >= inf * np.float32(0.5):
                        continue
                    jump = oj - offsets[l]
                    if abs(jump) > transition_max:
                        continue
                    trans = transition_weight * abs(jump) / transition_sigma
                    val = dp[i - 1, l] + np.float32(trans)
                    if val < best:
                        best = val
                        best_l = l
                if best_l >= 0:
                    dp[i, j] = best + emission[i, j]
                    prev[i, j] = best_l
        last = int(np.argmin(dp[n - 1]))
        best_cost = float(dp[n - 1, last])
        if best_cost >= 1e29:
            return np.full(n, -1, dtype=np.int32), np.inf
        path = np.empty(n, dtype=np.int32)
        cur = last
        for i in range(n - 1, -1, -1):
            path[i] = cur
            cur = prev[i, cur]
            if i > 0 and cur < 0:
                return np.full(n, -1, dtype=np.int32), np.inf
        return path, best_cost

else:

    def viterbi_banded(emission: np.ndarray, offsets: np.ndarray, transition_max: float, transition_sigma: float, transition_weight: float) -> tuple[np.ndarray, float]:
        n, k = emission.shape
        inf = np.float32(1e30)
        dp = np.full((n, k), inf, dtype=np.float32)
        prev = np.full((n, k), -1, dtype=np.int32)
        dp[0] = emission[0]
        for i in range(1, n):
            for j in range(k):
                if not np.isfinite(emission[i, j]):
                    continue
                jump = offsets[j] - offsets
                ok = np.abs(jump) <= transition_max
                vals = dp[i - 1] + transition_weight * np.abs(jump) / transition_sigma
                vals[~ok] = inf
                l = int(np.argmin(vals))
                if vals[l] < inf * 0.5:
                    dp[i, j] = vals[l] + emission[i, j]
                    prev[i, j] = l
        last = int(np.argmin(dp[-1]))
        if dp[-1, last] >= inf * 0.5:
            return np.full(n, -1, dtype=np.int32), np.inf
        path = np.empty(n, dtype=np.int32)
        cur = last
        for i in range(n - 1, -1, -1):
            path[i] = cur
            cur = prev[i, cur]
        return path, float(dp[-1, last])


def fill_nan(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(axis), np.nan, dtype=np.float32)
    m = np.isfinite(axis) & np.isfinite(values)
    if int(m.sum()) < 2:
        med = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        out[:] = med
        return out
    order = np.argsort(axis[m])
    xp = axis[m][order]
    fp = values[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    out[:] = np.interp(axis, xp, fp, left=fp[0], right=fp[-1])
    return out.astype(np.float32)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    return pd.Series(values).rolling(window, center=True, min_periods=1).mean().to_numpy(np.float32)


def rolling_quantile_by_axis(axis: np.ndarray, values: np.ndarray, half_width: float, q: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    step = float(np.nanmedian(np.diff(axis[np.isfinite(axis)]))) if len(axis) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * float(half_width)) / step)) + 1)
    if window % 2 == 0:
        window += 1
    min_periods = max(3, window // 8)
    arr = pd.Series(values).rolling(window, center=True, min_periods=min_periods).quantile(float(q)).to_numpy(float)
    return fill_nan(axis, arr)


def gradient_by_axis(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.zeros(len(axis), dtype=np.float32)
    m = np.isfinite(axis) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    order = np.argsort(axis[idx])
    idx = idx[order]
    x = axis[idx]
    y = values[idx]
    keep = np.concatenate([[True], np.diff(x) > 1e-9])
    idx = idx[keep]
    x = x[keep]
    y = y[keep]
    if len(idx) >= 3:
        out[idx] = np.gradient(y, x).astype(np.float32)
    return fill_nan(axis, out)


def robust_scale(a: np.ndarray, b: np.ndarray) -> float:
    x = np.r_[np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()]
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 1.0
    q25, q75 = np.nanpercentile(x, [25, 75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-3:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-3:
        scale = 1.0
    return scale


def make_features(axis: np.ndarray, gr: np.ndarray, windows: list[float], smooth_window: int) -> dict[str, np.ndarray]:
    gr_fill = fill_nan(axis, gr)
    gr_smooth = rolling_mean(gr_fill, smooth_window)
    feats: dict[str, np.ndarray] = {
        "gr_smooth": gr_smooth,
        "gr_slope": gradient_by_axis(axis, gr_smooth) * 25.0,
    }
    for hw in windows:
        g05 = rolling_quantile_by_axis(axis, gr_fill, hw, 0.05)
        g95 = rolling_quantile_by_axis(axis, gr_fill, hw, 0.95)
        center = 0.5 * (g05 + g95)
        width = g95 - g05
        key = f"{hw:g}"
        feats[f"g05_{key}"] = g05
        feats[f"g95_{key}"] = g95
        feats[f"center_{key}"] = center
        feats[f"width_{key}"] = width
        feats[f"slope_center_{key}"] = gradient_by_axis(axis, center) * 25.0
        feats[f"slope_width_{key}"] = gradient_by_axis(axis, width) * 25.0
    return feats


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> tuple[int | None, float | None]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return None, None
        idx = int(known[-1])
        return idx, float(tvt_input[idx])
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return None, None
    idx = int(known_before[-1])
    return idx, float(tvt_input[idx])


def surface_prior(df: pd.DataFrame, fallback_anchor: float) -> np.ndarray:
    if "ANCC" not in df.columns:
        return np.full(len(df), fallback_anchor, dtype=np.float32)
    tvt_input = df["TVT_input"].to_numpy(float)
    z = df["Z"].to_numpy(float)
    ancc = df["ANCC"].to_numpy(float)
    known = np.isfinite(tvt_input) & np.isfinite(z) & np.isfinite(ancc)
    if int(known.sum()) < 5:
        return np.full(len(df), fallback_anchor, dtype=np.float32)
    cwell = float(np.nanmedian(tvt_input[known] + z[known] - ancc[known]))
    return (ancc + cwell - z).astype(np.float32)


def linear_prior(md: np.ndarray, tvt_input: np.ndarray, anchor_idx: int, anchor_tvt: float) -> np.ndarray:
    known = np.flatnonzero(np.isfinite(tvt_input) & (np.arange(len(tvt_input)) <= anchor_idx))
    if len(known) < 5:
        return np.full(len(md), anchor_tvt, dtype=np.float32)
    tail = known[-min(64, len(known)) :]
    x = md[tail] - md[tail[-1]]
    y = tvt_input[tail] - tvt_input[tail[-1]]
    try:
        slope = float(np.polyfit(x, y, 1)[0])
    except Exception:
        slope = 0.0
    return (anchor_tvt + slope * (md - md[anchor_idx])).astype(np.float32)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    err = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    m = np.isfinite(err)
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean(err[m] ** 2)))


def emission_rank_diagnostics(emission: np.ndarray, candidate_tvt: np.ndarray, true_tvt: np.ndarray) -> dict[str, float]:
    """Measure whether the local GR emission ranks the true TVT highly.

    This is independent of the Viterbi transition. If these diagnostics are
    poor, sequence decoding cannot fix the formulation by itself.
    """
    emission = np.asarray(emission, dtype=float)
    candidate_tvt = np.asarray(candidate_tvt, dtype=float)
    true_tvt = np.asarray(true_tvt, dtype=float)
    ranks: list[int] = []
    top_err: list[float] = []
    covered = []
    for i in range(len(true_tvt)):
        row = emission[i]
        cand = candidate_tvt[i]
        finite = np.isfinite(row) & np.isfinite(cand) & np.isfinite(true_tvt[i])
        if not np.any(finite):
            covered.append(False)
            continue
        j = int(np.nanargmin(np.abs(cand - true_tvt[i])))
        ok = bool(finite[j])
        covered.append(ok)
        if not ok:
            continue
        finite_idx = np.flatnonzero(finite)
        order = finite_idx[np.argsort(row[finite])]
        rank_pos = np.flatnonzero(order == j)
        if len(rank_pos) == 0:
            continue
        ranks.append(int(rank_pos[0]) + 1)
        top = int(order[0])
        top_err.append(float(abs(cand[top] - true_tvt[i])))
    ranks_arr = np.asarray(ranks, dtype=float)
    top_err_arr = np.asarray(top_err, dtype=float)
    covered_arr = np.asarray(covered, dtype=bool)
    out = {
        "emission_true_covered_frac": float(covered_arr.mean()) if len(covered_arr) else np.nan,
        "emission_true_rank_median": float(np.nanmedian(ranks_arr)) if len(ranks_arr) else np.nan,
        "emission_true_rank_p90": float(np.nanpercentile(ranks_arr, 90)) if len(ranks_arr) else np.nan,
        "emission_top1_err_median": float(np.nanmedian(top_err_arr)) if len(top_err_arr) else np.nan,
        "emission_top1_err_p90": float(np.nanpercentile(top_err_arr, 90)) if len(top_err_arr) else np.nan,
    }
    for thr in (2.0, 4.0, 8.0, 16.0):
        out[f"emission_top1_recall_{thr:g}ft"] = float(np.nanmean(top_err_arr <= thr)) if len(top_err_arr) else np.nan
    return out


def compute_emission(
    h_feats: dict[str, np.ndarray],
    t_feats: dict[str, np.ndarray],
    h_idx: np.ndarray,
    t_tvt: np.ndarray,
    candidate_tvt: np.ndarray,
    offsets: np.ndarray,
    cfg: CFG,
) -> np.ndarray:
    n, k = candidate_tvt.shape
    emission = np.zeros((n, k), dtype=np.float32)
    valid = (candidate_tvt >= np.nanmin(t_tvt)) & (candidate_tvt <= np.nanmax(t_tvt))
    feature_names = [name for name in FEATURE_WEIGHTS if name in h_feats and name in t_feats]
    for name in feature_names:
        hf = h_feats[name][h_idx].astype(float)
        tf = t_feats[name].astype(float)
        tv = np.interp(candidate_tvt.ravel(), t_tvt, tf, left=np.nan, right=np.nan).reshape(n, k)
        scale = robust_scale(hf, tf)
        diff = np.abs((hf[:, None] - tv) / scale)
        # Robust absolute cost: linear after one sigma, less sensitive to spikes.
        cost = np.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        emission += np.float32(FEATURE_WEIGHTS[name]) * cost.astype(np.float32)
        valid &= np.isfinite(tv)
    if float(cfg.prior_weight) > 0:
        emission += np.float32(cfg.prior_weight) * ((offsets[None, :] / float(cfg.prior_sigma_ft)) ** 2).astype(np.float32)
    emission[~valid] = np.inf
    # Hard anchor row at offset zero.  The first row is synthetic anchor.
    emission[0, np.abs(offsets) > float(cfg.anchor_tolerance_ft)] = np.inf
    return emission


def run_one_well(well: str, cfg: CFG, out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    data_dir = Path(cfg.data_dir)
    h = pd.read_csv(data_dir / f"{well}__horizontal_well.csv")
    t = pd.read_csv(data_dir / f"{well}__typewell.csv")
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float) if "TVT" in h.columns else np.full(len(h), np.nan)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    anchor_idx, anchor_tvt = find_anchor(tvt_input, eval_mask)
    if anchor_idx is None or anchor_tvt is None:
        raise RuntimeError(f"{well}: no anchor")
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(h)) > anchor_idx))
    if len(eval_idx) == 0:
        raise RuntimeError(f"{well}: no eval rows")
    seq_idx = np.r_[anchor_idx, eval_idx]

    t_tvt = t["TVT"].to_numpy(float)
    t_gr = t["GR"].to_numpy(float)
    valid_t = np.isfinite(t_tvt) & np.isfinite(t_gr)
    order = np.argsort(t_tvt[valid_t])
    t_tvt = t_tvt[valid_t][order].astype(np.float32)
    t_gr = t_gr[valid_t][order].astype(np.float32)

    windows = [float(x) for x in str(cfg.h_windows_ft).split(",") if str(x).strip()]
    h_feats = make_features(md, gr, windows, int(cfg.gr_smooth_window))
    t_feats = make_features(t_tvt, t_gr, windows, int(cfg.gr_smooth_window))

    if cfg.prior_mode == "surface":
        prior_all = surface_prior(h, float(anchor_tvt))
    elif cfg.prior_mode == "linear":
        prior_all = linear_prior(md, tvt_input, int(anchor_idx), float(anchor_tvt))
    elif cfg.prior_mode == "anchor":
        prior_all = np.full(len(h), float(anchor_tvt), dtype=np.float32)
    else:
        raise ValueError(f"unknown prior_mode={cfg.prior_mode}")
    prior_all[anchor_idx] = float(anchor_tvt)
    prior_seq = prior_all[seq_idx].astype(np.float32)
    offsets = np.arange(-float(cfg.radius_ft), float(cfg.radius_ft) + 0.5 * float(cfg.step_ft), float(cfg.step_ft), dtype=np.float32)
    candidate_tvt = prior_seq[:, None] + offsets[None, :]
    emission = compute_emission(h_feats, t_feats, seq_idx, t_tvt, candidate_tvt, offsets, cfg)
    emission_diag = emission_rank_diagnostics(emission[1:], candidate_tvt[1:], tvt[eval_idx])
    path, cost = viterbi_banded(
        emission.astype(np.float32),
        offsets.astype(np.float32),
        float(cfg.transition_max_step_ft),
        float(cfg.transition_sigma_ft),
        float(cfg.transition_weight),
    )
    if not np.all(path >= 0):
        pred_seq = np.full(len(seq_idx), np.nan, dtype=np.float32)
    else:
        pred_seq = candidate_tvt[np.arange(len(seq_idx)), path].astype(np.float32)
    pred_eval = pred_seq[1:]
    pred_prior_eval = prior_seq[1:]
    true_eval = tvt[eval_idx]
    out = pd.DataFrame(
        {
            "well": well,
            "row": eval_idx,
            "MD": md[eval_idx],
            "GR": fill_nan(md, gr)[eval_idx],
            "TVT_true": true_eval,
            "TVT_prior": pred_prior_eval,
            "TVT_pred": pred_eval,
            "offset_pred": pred_eval - pred_prior_eval,
            "TVT_anchor": float(anchor_tvt),
            "anchor_pred": float(anchor_tvt),
            "cost": float(cost),
        }
    )
    metrics = {
        "well": well,
        "n_eval": int(len(eval_idx)),
        "prior_mode": cfg.prior_mode,
        "best_cost": float(cost),
        "anchor_rmse": rmse(true_eval, np.full_like(true_eval, float(anchor_tvt))),
        "prior_rmse": rmse(true_eval, pred_prior_eval),
        "viterbi_rmse": rmse(true_eval, pred_eval),
        "viterbi_gain_vs_prior": rmse(true_eval, pred_prior_eval) - rmse(true_eval, pred_eval),
        "viterbi_gain_vs_anchor": rmse(true_eval, np.full_like(true_eval, float(anchor_tvt))) - rmse(true_eval, pred_eval),
        "offset_abs_p95": float(np.nanpercentile(np.abs(pred_eval - pred_prior_eval), 95)) if np.isfinite(pred_eval).any() else np.nan,
    }
    metrics.update(emission_diag)
    return out, metrics


def plot_prediction(pred: pd.DataFrame, metrics: dict[str, Any], out_dir: Path) -> Path:
    well = str(metrics["well"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(pred["MD"], pred["TVT_true"], color="black", lw=1.2, label="true")
    axes[0].plot(pred["MD"], pred["TVT_prior"], color="tab:green", lw=1.0, label="prior")
    axes[0].plot(pred["MD"], pred["TVT_pred"], color="tab:red", lw=1.0, label="GR motif Viterbi")
    axes[0].plot(pred["MD"], pred["anchor_pred"], color="0.55", lw=0.9, label="anchor")
    axes[0].set_ylabel("TVT")
    axes[0].set_title(
        f"{well} | prior={metrics['prior_rmse']:.2f} | viterbi={metrics['viterbi_rmse']:.2f} | "
        f"gain={metrics['viterbi_gain_vs_prior']:.2f}"
    )
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.2)
    axes[1].plot(pred["MD"], pred["TVT_true"] - pred["TVT_prior"], color="black", lw=1.1, label="true-prior")
    axes[1].plot(pred["MD"], pred["offset_pred"], color="tab:red", lw=1.0, label="pred offset")
    axes[1].axhline(0, color="0.3", lw=0.8)
    axes[1].set_ylabel("offset")
    axes[1].set_xlabel("MD")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    p = out_dir / f"{well}_{metrics['prior_mode']}_viterbi.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def summarize_all(pred: pd.DataFrame, per: pd.DataFrame) -> dict[str, float]:
    err_prior = pred["TVT_prior"].to_numpy(float) - pred["TVT_true"].to_numpy(float)
    err_anchor = pred["anchor_pred"].to_numpy(float) - pred["TVT_true"].to_numpy(float)
    err_model = pred["TVT_pred"].to_numpy(float) - pred["TVT_true"].to_numpy(float)
    return {
        "n_wells": int(per["well"].nunique()),
        "n_rows": int(len(pred)),
        "line_rmse_anchor": float(np.sqrt(np.nanmean(err_anchor**2))),
        "line_rmse_prior": float(np.sqrt(np.nanmean(err_prior**2))),
        "line_rmse_viterbi": float(np.sqrt(np.nanmean(err_model**2))),
        "line_gain_vs_prior": float(np.sqrt(np.nanmean(err_prior**2)) - np.sqrt(np.nanmean(err_model**2))),
        "mean_well_rmse_prior": float(per["prior_rmse"].mean()),
        "mean_well_rmse_viterbi": float(per["viterbi_rmse"].mean()),
        "median_well_rmse_prior": float(per["prior_rmse"].median()),
        "median_well_rmse_viterbi": float(per["viterbi_rmse"].median()),
        "frac_wells_viterbi_beats_prior": float((per["viterbi_rmse"] < per["prior_rmse"]).mean()),
        "frac_wells_viterbi_beats_anchor": float((per["viterbi_rmse"] < per["anchor_rmse"]).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--prior-mode", choices=["anchor", "surface", "linear"], default=CFG.prior_mode)
    parser.add_argument("--radius-ft", type=float, default=CFG.radius_ft)
    parser.add_argument("--step-ft", type=float, default=CFG.step_ft)
    parser.add_argument("--transition-max-step-ft", type=float, default=CFG.transition_max_step_ft)
    parser.add_argument("--transition-sigma-ft", type=float, default=CFG.transition_sigma_ft)
    parser.add_argument("--transition-weight", type=float, default=CFG.transition_weight)
    parser.add_argument("--prior-sigma-ft", type=float, default=CFG.prior_sigma_ft)
    parser.add_argument("--prior-weight", type=float, default=CFG.prior_weight)
    parser.add_argument("--anchor-tolerance-ft", type=float, default=CFG.anchor_tolerance_ft)
    parser.add_argument("--gr-smooth-window", type=int, default=CFG.gr_smooth_window)
    parser.add_argument("--h-windows-ft", default=CFG.h_windows_ft)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--plot-top", type=int, default=CFG.plot_top)
    args = parser.parse_args()
    cfg = CFG(**vars(args))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = [x.strip() for x in str(cfg.wells).split(",") if x.strip()]
    if str(cfg.wells).lower() in {"all", "*"}:
        wells = sorted({p.name.split("__")[0] for p in Path(cfg.data_dir).glob("*__horizontal_well.csv")})
    if int(cfg.max_wells) > 0:
        wells = wells[: int(cfg.max_wells)]
    preds = []
    rows = []
    fig_paths = []
    for well in wells:
        pred, metrics = run_one_well(well, cfg, out_dir)
        preds.append(pred)
        rows.append(metrics)
        if len(fig_paths) < int(cfg.plot_top):
            fig_paths.append(plot_prediction(pred, metrics, out_dir))
        print(
            f"[gr-viterbi] {well} prior={metrics['prior_rmse']:.3f} "
            f"anchor={metrics['anchor_rmse']:.3f} viterbi={metrics['viterbi_rmse']:.3f} "
            f"gain_prior={metrics['viterbi_gain_vs_prior']:.3f}",
            flush=True,
        )
    pred_df = pd.concat(preds, ignore_index=True)
    per = pd.DataFrame(rows)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    per.to_csv(out_dir / "per_well_metrics.csv", index=False)
    summary = summarize_all(pred_df, per)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# GR Motif Viterbi Alignment", "", "## Summary", "", "```json", json.dumps(summary, indent=2), "```", "", "## Per Well", "", "```csv", per.to_csv(index=False), "```", "", "## Figures"]
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "gr_motif_viterbi_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("[gr-viterbi] summary")
    print(pd.Series(summary).to_string())
    print(f"[gr-viterbi] wrote {out_dir}")


if __name__ == "__main__":
    main()
