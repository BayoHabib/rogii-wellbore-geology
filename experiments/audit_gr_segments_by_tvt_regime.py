#!/usr/bin/env python3
"""Extract GR episodes associated with TVT deviations from the anchor.

This is an explanatory audit. True TVT is intentionally used to define the
episodes; it must not be used as an inference feature.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def interp_typewell(tvt: np.ndarray, gr: np.ndarray, query: np.ndarray) -> np.ndarray:
    ok = np.isfinite(tvt) & np.isfinite(gr)
    order = np.argsort(tvt[ok])
    x, y = tvt[ok][order], gr[ok][order]
    keep = np.r_[True, np.diff(x) > 1e-8]
    return np.interp(query, x[keep], y[keep], left=np.nan, right=np.nan)


def summarize_episode(md: np.ndarray, tvt: np.ndarray, gr: np.ndarray, proj: np.ndarray, s: int, e: int) -> dict:
    m = np.isfinite(md[s:e]) & np.isfinite(tvt[s:e]) & np.isfinite(gr[s:e]) & np.isfinite(proj[s:e])
    if m.sum() < 8:
        return {}
    x, d, h, p = md[s:e][m], tvt[s:e][m], gr[s:e][m], proj[s:e][m]
    delta = d - d[0]
    sign_changes = int(np.count_nonzero(np.sign(delta[1:]) * np.sign(delta[:-1]) < 0))
    step = np.diff(x); step = step[np.isfinite(step) & (step > 0)]
    sigma = max(0.5, 4.0 / (float(np.median(step)) if len(step) else 1.0))
    hs = gaussian_filter1d(h, sigma, mode="nearest")
    ps = gaussian_filter1d(p, sigma, mode="nearest")
    residual = hs - ps
    return {
        "md_start": float(x[0]),
        "md_end": float(x[-1]),
        "length_ft": float(x[-1] - x[0]),
        "delta_tvt_start": float(delta[0]),
        "delta_tvt_end": float(delta[-1]),
        "delta_tvt_min": float(np.min(delta)),
        "delta_tvt_max": float(np.max(delta)),
        "delta_tvt_range": float(np.ptp(delta)),
        "delta_sign_changes": sign_changes,
        "gr_h_std": float(np.std(hs)),
        "gr_proj_std": float(np.std(ps)),
        "gr_residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "gr_residual_mean": float(np.mean(residual)),
        "gr_residual_std": float(np.std(residual)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    ap.add_argument("--regimes", type=Path, default=Path("outputs/anchor_easy_regime_analysis/per_well_easy_regime_metrics.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gr_segments_by_tvt_regime"))
    ap.add_argument("--thresholds-ft", type=float, nargs="+", default=[2.0, 4.0, 8.0, 12.0])
    ap.add_argument("--min-length-ft", type=float, default=32.0)
    ap.add_argument("--write-segments", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    regimes = pd.read_csv(args.regimes)[["well", "regime"]]
    rows = []
    for path in sorted(args.data_dir.glob("*.npz")):
        z = np.load(path, allow_pickle=True)
        md = np.asarray(z["h_MD"], float)
        tvt = np.asarray(z["h_TVT"], float)
        inp = np.asarray(z["h_TVT_input"], float)
        gr = np.asarray(z["h_GR"], float)
        visible = np.asarray(z["h_visible_mask"], bool)
        proj = interp_typewell(np.asarray(z["t_TVT"], float), np.asarray(z["t_GR"], float), tvt)
        known = np.isfinite(inp)
        if not known.any():
            continue
        anchor = float(inp[np.flatnonzero(known)[-1]])
        delta = tvt - anchor
        regime = regimes.loc[regimes.well.eq(path.stem), "regime"]
        regime = str(regime.iloc[0]) if len(regime) else "unknown"
        for threshold in args.thresholds_ft:
            valid = np.isfinite(delta) & (~visible) & (np.abs(delta) >= threshold)
            step = np.diff(md); step = step[np.isfinite(step) & (step > 0)]
            md_step = float(np.median(step)) if len(step) else 1.0
            for episode_id, (s, e) in enumerate(contiguous_runs(valid)):
                if e <= s or (md[e - 1] - md[s]) < args.min_length_ft:
                    continue
                summary = summarize_episode(md, tvt, gr, proj, s, e)
                if not summary:
                    continue
                summary.update({"well": path.stem, "regime": regime, "threshold_ft": threshold,
                                "episode_id": episode_id, "anchor_tvt": anchor,
                                "n_points": int(e - s), "md_step_ft": md_step})
                rows.append(summary)
                if args.write_segments:
                    pd.DataFrame({"MD": md[s:e], "TVT_true": tvt[s:e], "TVT_anchor": anchor,
                                  "delta_TVT": delta[s:e], "GR_h": gr[s:e], "GR_typewell_proj": proj[s:e],
                                  "visible": visible[s:e]}).to_csv(
                        args.out_dir / f"{path.stem}_thr{threshold:g}_ep{episode_id}.csv", index=False
                    )
    episodes = pd.DataFrame(rows)
    episodes.to_csv(args.out_dir / "episodes.csv", index=False)
    if episodes.empty:
        print("No qualifying episodes")
        return
    summary = episodes.groupby(["threshold_ft", "regime"], dropna=False).agg(
        episodes=("well", "size"), wells=("well", "nunique"),
        median_length_ft=("length_ft", "median"), median_delta_range=("delta_tvt_range", "median"),
        median_gr_residual_rmse=("gr_residual_rmse", "median"),
        median_gr_h_std=("gr_h_std", "median"),
    ).reset_index()
    summary.to_csv(args.out_dir / "summary_by_regime.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
