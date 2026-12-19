#!/usr/bin/env python3
"""Compare GR behavior before, during, and after TVT deviation episodes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    x = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(x)
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def project(z: np.lib.npyio.NpzFile, tvt: np.ndarray) -> np.ndarray:
    tt, tg = np.asarray(z["t_TVT"], float), np.asarray(z["t_GR"], float)
    ok = np.isfinite(tt) & np.isfinite(tg)
    order = np.argsort(tt[ok])
    x, y = tt[ok][order], tg[ok][order]
    keep = np.r_[True, np.diff(x) > 1e-8]
    return np.interp(tvt, x[keep], y[keep], left=np.nan, right=np.nan)


def stats(md: np.ndarray, tvt: np.ndarray, gr: np.ndarray, proj_gr: np.ndarray, s: int, e: int) -> dict[str, float]:
    m = np.isfinite(md[s:e]) & np.isfinite(tvt[s:e]) & np.isfinite(gr[s:e]) & np.isfinite(proj_gr[s:e])
    if m.sum() < 8:
        return {}
    x, t, g, p = md[s:e][m], tvt[s:e][m], gr[s:e][m], proj_gr[s:e][m]
    step = np.diff(x); step = step[np.isfinite(step) & (step > 0)]
    sigma = max(0.5, 4.0 / (float(np.median(step)) if len(step) else 1.0))
    gs, ps = gaussian_filter1d(g, sigma), gaussian_filter1d(p, sigma)
    residual = gs - ps
    scale = max(float(np.std(ps)), 1e-3)
    peaks = find_peaks(gs, prominence=max(0.15 * scale, 1e-3), distance=max(1, int(round(8.0 / max(np.median(step) if len(step) else 1.0, 1e-6)))))[0]
    troughs = find_peaks(-gs, prominence=max(0.15 * scale, 1e-3), distance=max(1, int(round(8.0 / max(np.median(step) if len(step) else 1.0, 1e-6)))))[0]
    slope = float(np.polyfit(x - x.mean(), gs, 1)[0]) if len(x) >= 3 else 0.0
    return {
        "length_ft": float(x[-1] - x[0]),
        "delta_tvt_mean": float(np.mean(t - t[0])),
        "delta_tvt_std": float(np.std(t)),
        "delta_tvt_range": float(np.ptp(t)),
        "gr_std": float(np.std(gs)),
        "gr_range": float(np.ptp(gs)),
        "gr_slope_per_ft": slope,
        "gr_peaks": float(len(peaks)),
        "gr_troughs": float(len(troughs)),
        "gr_residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "gr_residual_std": float(np.std(residual)),
    }


def classify_tvt_phase(delta: np.ndarray) -> tuple[str, float, float, int]:
    """Classify the evolution of absolute TVT deviation within an episode."""
    a = np.abs(np.asarray(delta, dtype=float))
    n = len(a)
    if n < 9:
        return "short", 0.0, 0.0, 0
    q = np.array_split(a, 3)
    first, middle, last = [float(np.median(x)) for x in q]
    entry_change = middle - first
    exit_change = last - middle
    sign_changes = int(np.count_nonzero(np.sign(delta[1:]) * np.sign(delta[:-1]) < 0))
    if sign_changes >= 2 and np.ptp(a) > 2.0:
        label = "oscillatory"
    elif entry_change > 1.0 and exit_change < -1.0:
        label = "enter_then_return"
    elif entry_change > 1.0:
        label = "enter_or_deepen"
    elif exit_change < -1.0:
        label = "exit_or_return"
    elif abs(entry_change) <= 1.0 and abs(exit_change) <= 1.0:
        label = "plateau"
    else:
        label = "mixed"
    return label, entry_change, exit_change, sign_changes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    ap.add_argument("--regimes", type=Path, default=Path("outputs/anchor_easy_regime_analysis/per_well_easy_regime_metrics.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gr_before_after_tvt_episodes"))
    ap.add_argument("--threshold-ft", type=float, default=8.0)
    ap.add_argument("--min-length-ft", type=float, default=32.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    regime_df = pd.read_csv(args.regimes)[["well", "regime"]]
    rows = []
    for path in sorted(args.data_dir.glob("*.npz")):
        z = np.load(path, allow_pickle=True)
        md, tvt = np.asarray(z["h_MD"], float), np.asarray(z["h_TVT"], float)
        gr, visible = np.asarray(z["h_GR"], float), np.asarray(z["h_visible_mask"], bool)
        inp = np.asarray(z["h_TVT_input"], float)
        known = np.isfinite(inp)
        if not known.any():
            continue
        anchor = float(inp[np.flatnonzero(known)[-1]])
        delta = tvt - anchor
        valid = np.isfinite(delta) & (~visible) & (np.abs(delta) >= args.threshold_ft)
        proj_gr = project(z, tvt)
        step = np.diff(md); step = step[np.isfinite(step) & (step > 0)]
        md_step = float(np.median(step)) if len(step) else 1.0
        regime = regime_df.loc[regime_df.well.eq(path.stem), "regime"]
        regime = str(regime.iloc[0]) if len(regime) else "unknown"
        for episode_id, (s, e) in enumerate(runs(valid)):
            if e <= s or md[e - 1] - md[s] < args.min_length_ft:
                continue
            length = max(8, int(round((md[e - 1] - md[s]) / md_step)))
            windows = {"before": (max(0, s - length), s), "episode": (s, e), "after": (e, min(len(md), e + length))}
            result = {"well": path.stem, "regime": regime, "episode_id": episode_id,
                      "threshold_ft": args.threshold_ft, "anchor_tvt": anchor,
                      "episode_md_start": md[s], "episode_md_end": md[e - 1]}
            phase, entry_change, exit_change, phase_sign_changes = classify_tvt_phase(delta[s:e])
            result.update({"tvt_phase": phase, "tvt_entry_change_ft": entry_change,
                           "tvt_exit_change_ft": exit_change,
                           "tvt_phase_sign_changes": phase_sign_changes})
            for name, (a, b) in windows.items():
                result.update({f"{name}_{k}": v for k, v in stats(md, tvt, gr, proj_gr, a, b).items()})
            result["episode_direction"] = "up" if result.get("episode_delta_tvt_range", 0.0) and np.mean(delta[s:e]) > 0 else "down_or_mixed"
            rows.append(result)
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "episodes_before_during_after.csv", index=False)
    if out.empty:
        print("No qualifying episodes")
        return
    long_rows = []
    metric_cols = [c for c in out if any(c.endswith("_" + m) for m in ["delta_tvt_std", "gr_std", "gr_range", "gr_residual_rmse", "gr_peaks", "gr_troughs"])]
    for phase in ["before", "episode", "after"]:
        for c in metric_cols:
            prefix = phase + "_"
            if c.startswith(prefix):
                long_rows.append((phase, c[len(prefix):], c))
    summaries = []
    for (regime, phase), group in out.groupby(["regime", "episode_direction"], dropna=False):
        for phase_name in ["before", "episode", "after"]:
            row = {"regime": regime, "direction": phase, "phase": phase_name, "episodes": len(group)}
            for metric in ["delta_tvt_std", "gr_std", "gr_range", "gr_residual_rmse", "gr_peaks", "gr_troughs"]:
                col = f"{phase_name}_{metric}"
                row[metric + "_median"] = float(group[col].median()) if col in group else np.nan
            summaries.append(row)
    pd.DataFrame(summaries).to_csv(args.out_dir / "summary_by_regime_phase.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
