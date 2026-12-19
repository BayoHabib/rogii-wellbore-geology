#!/usr/bin/env python3
"""Audit an inference-safe stable-well detector from the visible GR only.

Features are computed from the visible GR and the visible Typewell projection
using ``h_TVT_input``. Future TVT is used only to evaluate the detector.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.metrics import roc_auc_score


def robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    q25, q75 = np.quantile(x, [0.25, 0.75])
    return float(max(q75 - q25, np.std(x), 1e-3))


def smooth_by_md(md: np.ndarray, y: np.ndarray, width_ft: float) -> np.ndarray:
    order = np.argsort(md)
    step = np.diff(md[order])
    step = step[np.isfinite(step) & (step > 0)]
    step_ft = float(np.median(step)) if step.size else 1.0
    sigma = max(0.5, float(width_ft) / step_ft)
    out = np.asarray(y, dtype=float).copy()
    finite = np.isfinite(out)
    fill = float(np.nanmedian(out[finite])) if finite.any() else 0.0
    out[~finite] = fill
    sm = gaussian_filter1d(out[order], sigma=sigma, mode="nearest")
    result = np.empty_like(sm)
    result[np.argsort(order)] = sm
    return result


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 8 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def block_consistency(x: np.ndarray, y: np.ndarray, blocks: int = 4) -> float:
    scores = []
    for part in np.array_split(np.arange(len(x)), blocks):
        if len(part) >= 8:
            scores.append(corr(x[part], y[part]))
    return float(np.mean(scores)) if scores else 0.0


def lagged_best_corr(
    observed: np.ndarray,
    reference: np.ndarray,
    step_ft: float,
    max_lag_ft: float,
    lag_step_ft: float,
) -> tuple[float, float]:
    """Return the best signed correlation and its physical lag.

    Positive lag means the reference is compared after shifting toward larger
    MD. The comparison is row-aligned and never uses future samples.
    """
    max_rows = max(0, int(round(max_lag_ft / max(step_ft, 1e-6))))
    stride = max(1, int(round(lag_step_ft / max(step_ft, 1e-6))))
    candidates: list[tuple[float, float]] = []
    for shift in range(-max_rows, max_rows + 1, stride):
        if shift < 0:
            x, y = observed[-shift:], reference[:shift]
        elif shift > 0:
            x, y = observed[:-shift], reference[shift:]
        else:
            x, y = observed, reference
        if len(x) >= 8:
            candidates.append((corr(x, y), float(shift * step_ft)))
    return max(candidates, key=lambda item: item[0]) if candidates else (0.0, 0.0)


def event_amplitude_score(
    md: np.ndarray,
    observed: np.ndarray,
    reference: np.ndarray,
    *,
    sign: int,
    tolerance_ft: float,
) -> tuple[float, float]:
    """Match events by MD and compare their signed amplitudes.

    Returns ``(F1, amplitude_similarity)``. Amplitudes are measured relative
    to each signal's robust center, so the score is insensitive to GR offset.
    """
    scale = robust_scale(np.r_[observed, reference])
    kwargs = {
        "distance": max(1, int(round(8.0 / max(np.median(np.diff(md)), 1e-6)))),
        "prominence": max(0.15 * scale, 1e-3),
    }
    a = observed if sign > 0 else -observed
    b = reference if sign > 0 else -reference
    ia = find_peaks(a, **kwargs)[0]
    ib = find_peaks(b, **kwargs)[0]
    used: set[int] = set()
    matched = 0
    amplitude_scores: list[float] = []
    center_a = float(np.median(observed))
    center_b = float(np.median(reference))
    for i in ia:
        candidates = [j for j in ib if j not in used and abs(md[i] - md[j]) <= tolerance_ft]
        if candidates:
            j = min(candidates, key=lambda k: abs(md[i] - md[k]))
            used.add(int(j))
            matched += 1
            amp_a = sign * (float(observed[i]) - center_a)
            amp_b = sign * (float(reference[j]) - center_b)
            amplitude_scores.append(float(np.exp(-abs(amp_a - amp_b) / scale)))
    denom = len(ia) + len(ib)
    f1 = float(2.0 * matched / denom) if denom else 1.0
    amp = float(np.mean(amplitude_scores)) if amplitude_scores else 0.0
    return f1, amp


def visible_features(
    path: Path,
    smooth_ft: float,
    max_lag_ft: float,
    lag_step_ft: float,
) -> dict[str, float | str]:
    z = np.load(path, allow_pickle=True)
    md = np.asarray(z["h_MD"], dtype=float)
    gr = np.asarray(z["h_GR"], dtype=float)
    tvt_input = np.asarray(z["h_TVT_input"], dtype=float)
    visible = np.asarray(z["h_visible_mask"], dtype=bool)
    type_tvt = np.asarray(z["t_TVT"], dtype=float)
    type_gr = np.asarray(z["t_GR"], dtype=float)
    ok = np.isfinite(type_tvt) & np.isfinite(type_gr)
    order = np.argsort(type_tvt[ok])
    xp, fp = type_tvt[ok][order], type_gr[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-8]
    xp, fp = xp[keep], fp[keep]
    valid = visible & np.isfinite(md) & np.isfinite(gr) & np.isfinite(tvt_input)
    if valid.sum() < 16:
        return {"well": path.stem, "n_visible": int(valid.sum())}
    projected = np.interp(tvt_input[valid], xp, fp)
    observed = smooth_by_md(md[valid], gr[valid], smooth_ft)
    reference = smooth_by_md(md[valid], projected, smooth_ft)
    scale = robust_scale(reference)
    residual = observed - reference
    mdv = md[valid]
    md_step = float(np.median(np.diff(mdv)[np.diff(mdv) > 0])) if np.any(np.diff(mdv) > 0) else 1.0
    slope_obs = np.polyfit(mdv - mdv.mean(), observed, 1)[0]
    slope_ref = np.polyfit(mdv - mdv.mean(), reference, 1)[0]
    signs = np.sign(residual)
    sign_changes = np.count_nonzero(signs[1:] * signs[:-1] < 0)
    # Score is deliberately interpretable; weights are not calibrated here.
    rho = corr(observed, reference)
    nrmse = float(np.sqrt(np.mean(residual**2)) / scale)
    slope_gap = float(abs(slope_obs - slope_ref) * (mdv[-1] - mdv[0]) / scale)
    persistent = float(abs(np.mean(residual)) / scale)
    consistency = block_consistency(observed, reference)
    best_lag_corr, best_lag_ft = lagged_best_corr(
        observed, reference, md_step, max_lag_ft, lag_step_ft
    )
    peak_f1, peak_amp = event_amplitude_score(mdv, observed, reference, sign=1, tolerance_ft=16.0)
    trough_f1, trough_amp = event_amplitude_score(mdv, observed, reference, sign=-1, tolerance_ft=16.0)
    event_score = 0.5 * (peak_f1 + trough_f1)
    event_amp_score = 0.5 * (peak_amp + trough_amp)
    score = (
        0.30 * rho
        + 0.15 * best_lag_corr
        + 0.15 * consistency
        + 0.15 * event_score
        + 0.10 * event_amp_score
        - 0.10 * nrmse
        - 0.05 * slope_gap
        - 0.05 * abs(best_lag_ft) / max(max_lag_ft, 1e-6)
    )
    return {
        "well": path.stem,
        "n_visible": int(valid.sum()),
        "corr_visible": rho,
        "best_lag_corr_visible": best_lag_corr,
        "best_lag_ft_visible": best_lag_ft,
        "lag_corr_gain_visible": best_lag_corr - rho,
        "peak_f1_visible": peak_f1,
        "trough_f1_visible": trough_f1,
        "event_f1_visible": event_score,
        "peak_amplitude_similarity_visible": peak_amp,
        "trough_amplitude_similarity_visible": trough_amp,
        "event_amplitude_similarity_visible": event_amp_score,
        "block_corr_visible": consistency,
        "normalized_rmse_visible": nrmse,
        "normalized_slope_gap_visible": slope_gap,
        "normalized_mean_residual_visible": persistent,
        "residual_sign_changes": int(sign_changes),
        "stable_score": score,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    ap.add_argument("--kriging-metrics", type=Path, default=Path("outputs/neighbor_dip_structural_kriging_full_blend300/well_metrics.csv"))
    ap.add_argument("--regimes", type=Path, default=Path("outputs/anchor_easy_regime_analysis/per_well_easy_regime_metrics.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/stable_detector_gr_anchor_proj"))
    ap.add_argument("--smooth-ft", type=float, default=4.0)
    ap.add_argument("--max-lag-ft", type=float, default=32.0)
    ap.add_argument("--lag-step-ft", type=float, default=4.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        visible_features(p, args.smooth_ft, args.max_lag_ft, args.lag_step_ft)
        for p in sorted(args.data_dir.glob("*.npz"))
    ]
    df = pd.DataFrame(rows)
    kr = pd.read_csv(args.kriging_metrics)[["well", "rmse_hold", "rmse_neighbor_dip_krig"]]
    df = df.merge(kr, on="well", how="inner")
    df["anchor_better_than_neighbor_dip"] = df.rmse_hold <= df.rmse_neighbor_dip_krig
    valid = df["stable_score"].notna() & df["anchor_better_than_neighbor_dip"].notna()
    if valid.sum() > 1 and df.loc[valid, "anchor_better_than_neighbor_dip"].nunique() > 1:
        auc = roc_auc_score(df.loc[valid, "anchor_better_than_neighbor_dip"], df.loc[valid, "stable_score"])
    else:
        auc = float("nan")
    df.to_csv(args.out_dir / "per_well.csv", index=False)
    summary = {
        "n_wells": int(len(df)),
        "n_feature_valid": int(df["stable_score"].notna().sum()),
        "n_anchor_better": int(df["anchor_better_than_neighbor_dip"].sum()),
        "stable_score_auc_anchor_better": auc,
        "corr_visible_median": float(df.corr_visible.median()),
        "best_lag_corr_visible_median": float(df.best_lag_corr_visible.median()),
        "best_lag_ft_abs_median": float(df.best_lag_ft_visible.abs().median()),
        "lag_corr_gain_median": float(df.lag_corr_gain_visible.median()),
        "lag_corr_gain_positive_fraction": float((df.lag_corr_gain_visible > 0.02).mean()),
        "corr_visible_pooled_note": "not used as detector target; future metrics are evaluation only",
    }
    (args.out_dir / "summary.json").write_text(pd.Series(summary).to_json(indent=2), encoding="utf-8")
    print(pd.Series(summary).to_string())
    print("\nBest stable-score quantiles:")
    print(df.groupby(pd.qcut(df.stable_score, 4, duplicates="drop"), observed=False).agg(
        wells=("well", "count"), anchor_rmse=("rmse_hold", "mean"), krig_rmse=("rmse_neighbor_dip_krig", "mean"),
        anchor_better=("anchor_better_than_neighbor_dip", "mean"), corr=("corr_visible", "mean"),
        best_lag_corr=("best_lag_corr_visible", "mean"), abs_lag_ft=("best_lag_ft_visible", lambda x: np.mean(np.abs(x)))
    ).to_string())


if __name__ == "__main__":
    main()
