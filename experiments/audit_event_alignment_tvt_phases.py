#!/usr/bin/env python3
"""Measure GR event positions, amplitudes and continuity around TVT episodes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if not len(x):
        return 1.0
    q25, q75 = np.quantile(x, [0.25, 0.75])
    return float(max(q75 - q25, np.std(x), 1e-3))


def event_stats(md: np.ndarray, gr: np.ndarray, s: int, e: int) -> dict[str, float]:
    x, y = md[s:e], gr[s:e]
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 8:
        return {}
    step = np.diff(x); step = step[np.isfinite(step) & (step > 0)]
    md_step = float(np.median(step)) if len(step) else 1.0
    smooth = gaussian_filter1d(y, max(0.5, 4.0 / md_step), mode="nearest")
    scale = robust_scale(smooth)
    distance = max(1, int(round(8.0 / max(md_step, 1e-6))))
    prominence = max(0.15 * scale, 1e-3)
    peaks = find_peaks(smooth, distance=distance, prominence=prominence)[0]
    troughs = find_peaks(-smooth, distance=distance, prominence=prominence)[0]
    center = float(np.median(smooth))
    all_pos = np.sort(np.r_[peaks, troughs])
    spacing = np.diff(x[all_pos]) if len(all_pos) > 1 else np.array([])
    return {
        "length_ft": float(x[-1] - x[0]),
        "peak_count": float(len(peaks)),
        "trough_count": float(len(troughs)),
        "events_per_100ft": float(len(all_pos) / max((x[-1] - x[0]) / 100.0, 1e-6)),
        "peak_amp_median": float(np.median(smooth[peaks] - center)) if len(peaks) else 0.0,
        "trough_amp_median": float(np.median(center - smooth[troughs])) if len(troughs) else 0.0,
        "peak_amp_p90": float(np.quantile(smooth[peaks] - center, 0.9)) if len(peaks) else 0.0,
        "trough_amp_p90": float(np.quantile(center - smooth[troughs], 0.9)) if len(troughs) else 0.0,
        "event_spacing_median": float(np.median(spacing)) if len(spacing) else np.nan,
        "event_spacing_iqr": float(np.quantile(spacing, 0.75) - np.quantile(spacing, 0.25)) if len(spacing) > 2 else np.nan,
        "first_event_from_start_ft": float(x[all_pos[0]] - x[0]) if len(all_pos) else np.nan,
        "last_event_to_end_ft": float(x[-1] - x[all_pos[-1]]) if len(all_pos) else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    ap.add_argument("--episodes", type=Path, default=Path("outputs/gr_before_after_tvt_episodes_v2/episodes_before_during_after.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gr_event_alignment_tvt_phases"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(args.episodes)
    rows = []
    cache: dict[str, dict[str, np.ndarray]] = {}
    for _, ep in episodes.iterrows():
        well = str(ep.well)
        if well not in cache:
            z = np.load(args.data_dir / f"{well}.npz", allow_pickle=True)
            cache[well] = {"md": np.asarray(z["h_MD"], float), "gr": np.asarray(z["h_GR"], float)}
        md, gr = cache[well]["md"], cache[well]["gr"]
        start = int(np.searchsorted(md, float(ep.episode_md_start)))
        end = int(np.searchsorted(md, float(ep.episode_md_end), side="right"))
        length = max(8, end - start)
        windows = {"before": (max(0, start - length), start), "episode": (start, end), "after": (end, min(len(md), end + length))}
        base = {"well": well, "regime": ep.regime, "tvt_phase": ep.tvt_phase, "episode_id": ep.episode_id}
        for phase, (s, e) in windows.items():
            for key, value in event_stats(md, gr, s, e).items():
                base[f"{phase}_{key}"] = value
        rows.append(base)
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "event_features_by_episode.csv", index=False)
    metric_names = ["events_per_100ft", "peak_amp_median", "trough_amp_median", "event_spacing_median", "event_spacing_iqr"]
    summaries = []
    for (regime, phase), g in out.groupby(["regime", "tvt_phase"], dropna=False):
        for metric in metric_names:
            row = {"regime": regime, "tvt_phase": phase, "metric": metric, "episodes": len(g)}
            for window in ["before", "episode", "after"]:
                row[window + "_median"] = float(g[f"{window}_{metric}"].median())
            row["episode_minus_before"] = row["episode_median"] - row["before_median"]
            row["after_minus_episode"] = row["after_median"] - row["episode_median"]
            summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.out_dir / "summary_by_regime_phase_metric.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
