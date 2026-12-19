#!/usr/bin/env python3
"""Audit GR/TVT/roof hypotheses on real wells.

The audit uses TVT only as an evaluation label and evaluates the hidden part of
each well.  All scales are expressed in physical MD feet.  The main purpose is
to separate three effects that can create a GR extremum:

1. a turning point of the TVT path;
2. an extremum already present in the Typewell motif;
3. measurement/local geological variation not explained by either.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import spearmanr


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/gr_roof_hypotheses_audit"
    jobs: int = 12
    max_wells: int = 0
    grid_step_ft: float = 2.0
    smooth_gr_ft: float = 16.0
    smooth_tvt_ft: float = 16.0
    window_ft: float = 256.0
    window_stride_ft: float = 64.0
    broad_window_ft: float = 512.0
    event_min_spacing_ft: float = 64.0
    event_tolerance_ft: float = 32.0
    seed: int = 20260727


def finite_interp(axis: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(axis) & np.isfinite(values)
    if ok.sum() < 2:
        return np.full(query.shape, np.nan, dtype=np.float64)
    order = np.argsort(axis[ok])
    xp, fp = axis[ok][order], values[ok][order]
    keep = np.r_[True, np.diff(xp) > 1.0e-8]
    return np.interp(query, xp[keep], fp[keep], left=np.nan, right=np.nan)


def robust_scale(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 16 or np.std(x[ok]) < 1.0e-10 or np.std(y[ok]) < 1.0e-10:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 16:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def nearest_distance(indices: np.ndarray, targets: np.ndarray, step: float) -> np.ndarray:
    if indices.size == 0 or targets.size == 0:
        return np.full(indices.shape, np.inf, dtype=np.float64)
    pos = np.searchsorted(targets, indices)
    left = targets[np.clip(pos - 1, 0, len(targets) - 1)]
    right = targets[np.clip(pos, 0, len(targets) - 1)]
    return np.minimum(np.abs(indices - left), np.abs(indices - right)) * step


def turning_points(derivative: np.ndarray, threshold: float) -> np.ndarray:
    sign = np.where(derivative > threshold, 1, np.where(derivative < -threshold, -1, 0))
    # Carry signs through short flat regions.
    for i in range(1, len(sign)):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    for i in range(len(sign) - 2, -1, -1):
        if sign[i] == 0:
            sign[i] = sign[i + 1]
    return np.flatnonzero(sign[1:] != sign[:-1]) + 1


def process_well(path_string: str, cfg_dict: dict) -> tuple[dict, list[dict], list[dict]]:
    cfg = Config(**cfg_dict)
    path = Path(path_string)
    with np.load(path) as z:
        well = str(z["well_id"])
        md0 = np.asarray(z["h_MD"], dtype=np.float64)
        tvt0 = np.asarray(z["h_TVT"], dtype=np.float64)
        gr0 = np.asarray(z["h_GR"], dtype=np.float64)
        z0 = np.asarray(z["h_Z"], dtype=np.float64)
        visible0 = np.asarray(z["h_visible_mask"], dtype=bool)
        tw_tvt = np.asarray(z["t_TVT"], dtype=np.float64)
        tw_gr = np.asarray(z["t_GR"], dtype=np.float64)

    ok = np.isfinite(md0) & np.isfinite(tvt0) & np.isfinite(gr0) & np.isfinite(z0)
    if ok.sum() < 64:
        raise ValueError("too few finite horizontal samples")
    md0, tvt0, gr0, z0, visible0 = md0[ok], tvt0[ok], gr0[ok], z0[ok], visible0[ok]
    order = np.argsort(md0)
    md0, tvt0, gr0, z0, visible0 = (x[order] for x in (md0, tvt0, gr0, z0, visible0))
    step = float(cfg.grid_step_ft)
    md = np.arange(np.ceil(md0[0] / step) * step, np.floor(md0[-1] / step) * step + 0.5 * step, step)
    tvt = finite_interp(md0, tvt0, md)
    gr = finite_interp(md0, gr0, md)
    zz = finite_interp(md0, z0, md)
    visible_float = finite_interp(md0, visible0.astype(float), md)
    visible = visible_float >= 0.5
    if not visible.any():
        raise ValueError("no visible anchor")
    hidden = (~visible) & (md > np.max(md[visible]))
    if hidden.sum() < max(64, int(cfg.window_ft / step)):
        raise ValueError("too little hidden support")

    sigma_gr = max(cfg.smooth_gr_ft / step / 2.355, 0.5)
    sigma_tvt = max(cfg.smooth_tvt_ft / step / 2.355, 0.5)
    gr_s = gaussian_filter1d(gr, sigma=sigma_gr, mode="nearest")
    tvt_s = gaussian_filter1d(tvt, sigma=sigma_tvt, mode="nearest")
    roof_s = gaussian_filter1d(tvt + zz, sigma=sigma_tvt, mode="nearest")
    dgr = np.gradient(gr_s, step)
    dtvt = np.gradient(tvt_s, step)
    d2gr = np.gradient(dgr, step)
    d2tvt = np.gradient(dtvt, step)

    tw_order = np.argsort(tw_tvt)
    tw_tvt, tw_gr = tw_tvt[tw_order], tw_gr[tw_order]
    tw_keep = np.r_[True, np.diff(tw_tvt) > 1.0e-8]
    tw_tvt, tw_gr = tw_tvt[tw_keep], tw_gr[tw_keep]
    tw_gr_s = gaussian_filter1d(tw_gr, sigma=max(1.0, sigma_gr), mode="nearest")
    tw_slope = np.gradient(tw_gr_s, tw_tvt)
    local_tw_slope = np.interp(tvt_s, tw_tvt, tw_slope, left=np.nan, right=np.nan)

    h = hidden & np.isfinite(local_tw_slope)
    slope_floor = np.nanquantile(np.abs(local_tw_slope[h]), 0.35)
    moving_floor = max(np.nanquantile(np.abs(dtvt[h]), 0.25), 1.0e-4)
    informative = h & (np.abs(local_tw_slope) > slope_floor) & (np.abs(dtvt) > moving_floor)
    inferred_dtvt = np.divide(dgr, local_tw_slope, out=np.full_like(dgr, np.nan), where=np.abs(local_tw_slope) > slope_floor)

    point_stride = max(1, int(round(16.0 / step)))
    p = np.flatnonzero(h)[::point_stride]
    p_info = np.flatnonzero(informative)[::point_stride]
    summary = {
        "well": well,
        "n_hidden": int(hidden.sum()),
        "corr_dgr_dtvt": safe_corr(dgr[p], dtvt[p]),
        "corr_chain_inferred_dtvt": safe_corr(inferred_dtvt[p_info], dtvt[p_info]),
        "sign_accuracy_chain": float(np.mean(np.sign(inferred_dtvt[p_info]) == np.sign(dtvt[p_info]))) if p_info.size else np.nan,
        "corr_curvature_raw": safe_corr(d2gr[p], d2tvt[p]),
    }

    # Events: test whether GR peaks/troughs are TVT turns or Typewell extrema.
    hidden_idx = np.flatnonzero(hidden)
    gr_hidden = gr_s[hidden_idx]
    prominence = max(0.35 * robust_scale(gr_hidden), 1.0e-6)
    distance = max(1, int(round(cfg.event_min_spacing_ft / step)))
    peaks, peak_props = find_peaks(gr_hidden, prominence=prominence, distance=distance)
    troughs, trough_props = find_peaks(-gr_hidden, prominence=prominence, distance=distance)
    events = np.r_[hidden_idx[peaks], hidden_idx[troughs]]
    prominences = np.r_[peak_props.get("prominences", np.zeros(len(peaks))), trough_props.get("prominences", np.zeros(len(troughs)))]
    tvt_turns = turning_points(dtvt, max(0.25 * robust_scale(dtvt[h]), 1.0e-4))
    tvt_turns = tvt_turns[hidden[tvt_turns]]
    event_turn_dist = nearest_distance(events, tvt_turns, step)
    rng = np.random.default_rng(int(cfg.seed) + int(well, 16))
    random_events = rng.choice(hidden_idx, size=len(events), replace=len(events) > len(hidden_idx)) if len(events) else np.array([], dtype=int)
    random_turn_dist = nearest_distance(random_events, tvt_turns, step)
    tol = float(cfg.event_tolerance_ft)
    summary.update({
        "n_gr_events": int(len(events)),
        "event_tvt_turn_rate": float(np.mean(event_turn_dist <= tol)) if len(events) else np.nan,
        "random_tvt_turn_rate": float(np.mean(random_turn_dist <= tol)) if len(events) else np.nan,
        "event_typewell_extremum_rate": float(np.mean(np.abs(local_tw_slope[events]) <= slope_floor)) if len(events) else np.nan,
        "event_unexplained_rate": float(np.mean((event_turn_dist > tol) & (np.abs(local_tw_slope[events]) > slope_floor))) if len(events) else np.nan,
        "event_prominence_tvt_range_rho": np.nan,
    })
    if len(events):
        radius = max(2, int(round(cfg.event_tolerance_ft / step)))
        local_ranges = np.asarray([
            np.ptp(tvt_s[max(0, i - radius): min(len(tvt_s), i + radius + 1)]) for i in events
        ])
        summary["event_prominence_tvt_range_rho"] = safe_spearman(prominences, local_ranges)

    # Physical windows quantify observability and broad undulations.
    window_rows = max(8, int(round(cfg.window_ft / step)))
    stride_rows = max(1, int(round(cfg.window_stride_ft / step)))
    broad_rows = max(window_rows, int(round(cfg.broad_window_ft / step)))
    windows: list[dict] = []
    broad: list[dict] = []
    first, last = hidden_idx[0], hidden_idx[-1]
    for start in range(first, last - window_rows + 2, stride_rows):
        stop = start + window_rows
        if not hidden[start:stop].all():
            continue
        gs, ts, rs = gr_s[start:stop], tvt_s[start:stop], roof_s[start:stop]
        windows.append({
            "well": well,
            "md_center": float(np.mean(md[start:stop])),
            "gr_range": float(np.quantile(gs, 0.90) - np.quantile(gs, 0.10)),
            "gr_slope_energy": float(np.sqrt(np.mean(dgr[start:stop] ** 2))),
            "tvt_range": float(np.ptp(ts)),
            "roof_range": float(np.ptp(rs)),
            "abs_tvt_change": float(abs(ts[-1] - ts[0])),
        })
    for start in range(first, last - broad_rows + 2, stride_rows):
        stop = start + broad_rows
        if not hidden[start:stop].all():
            continue
        gs, ts, rs = gr_s[start:stop], tvt_s[start:stop], roof_s[start:stop]
        broad.append({
            "well": well,
            "md_center": float(np.mean(md[start:stop])),
            "gr_range": float(np.quantile(gs, 0.90) - np.quantile(gs, 0.10)),
            "tvt_range": float(np.ptp(ts)),
            "roof_range": float(np.ptp(rs)),
        })
    return summary, windows, broad


def weighted_mean(frame: pd.DataFrame, column: str, weight: str) -> float:
    ok = frame[column].notna() & frame[weight].notna() & (frame[weight] > 0)
    return float(np.average(frame.loc[ok, column], weights=frame.loc[ok, weight])) if ok.any() else np.nan


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        name = "--" + field.name.replace("_", "-")
        parser.add_argument(name, type=type(field.default), default=field.default)
    args = parser.parse_args()
    cfg = Config(**vars(args))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(cfg.data_dir).glob("*.npz"))
    if cfg.max_wells > 0:
        files = files[: cfg.max_wells]

    summaries, windows, broad, failures = [], [], [], []
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        futures = {pool.submit(process_well, str(path), asdict(cfg)): path for path in files}
        for future in as_completed(futures):
            try:
                summary, local_windows, broad_windows = future.result()
                summaries.append(summary)
                windows.extend(local_windows)
                broad.extend(broad_windows)
            except Exception as exc:
                failures.append({"path": str(futures[future]), "error": repr(exc)})

    well_df = pd.DataFrame(summaries).sort_values("well")
    win_df = pd.DataFrame(windows)
    broad_df = pd.DataFrame(broad)
    well_df.to_csv(out_dir / "per_well.csv", index=False)
    win_df.to_csv(out_dir / "windows_256ft.csv", index=False)
    broad_df.to_csv(out_dir / "windows_512ft.csv", index=False)
    pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)

    q25 = float(win_df["gr_range"].quantile(0.25))
    q75 = float(win_df["gr_range"].quantile(0.75))
    stable = win_df[win_df["gr_range"] <= q25]
    expressive = win_df[win_df["gr_range"] >= q75]
    metrics = {
        "n_wells": int(len(well_df)),
        "n_windows_256ft": int(len(win_df)),
        "n_windows_512ft": int(len(broad_df)),
        "failed_wells": int(len(failures)),
        "median_corr_dgr_dtvt": float(well_df["corr_dgr_dtvt"].median()),
        "median_corr_d2gr_d2tvt": float(well_df["corr_curvature_raw"].median()),
        "median_corr_chain_inferred_dtvt": float(well_df["corr_chain_inferred_dtvt"].median()),
        "weighted_chain_sign_accuracy": weighted_mean(well_df, "sign_accuracy_chain", "n_hidden"),
        "weighted_gr_event_tvt_turn_rate": weighted_mean(well_df, "event_tvt_turn_rate", "n_gr_events"),
        "weighted_random_tvt_turn_rate": weighted_mean(well_df, "random_tvt_turn_rate", "n_gr_events"),
        "weighted_gr_event_typewell_extremum_rate": weighted_mean(well_df, "event_typewell_extremum_rate", "n_gr_events"),
        "weighted_gr_event_unexplained_rate": weighted_mean(well_df, "event_unexplained_rate", "n_gr_events"),
        "median_event_prominence_tvt_range_rho": float(well_df["event_prominence_tvt_range_rho"].median()),
        "rho_gr_range_tvt_range_256ft": safe_spearman(win_df["gr_range"].to_numpy(), win_df["tvt_range"].to_numpy()),
        "rho_gr_range_roof_range_256ft": safe_spearman(win_df["gr_range"].to_numpy(), win_df["roof_range"].to_numpy()),
        "rho_gr_range_tvt_range_512ft": safe_spearman(broad_df["gr_range"].to_numpy(), broad_df["tvt_range"].to_numpy()),
        "rho_gr_range_roof_range_512ft": safe_spearman(broad_df["gr_range"].to_numpy(), broad_df["roof_range"].to_numpy()),
        "stable_gr_range_q25": q25,
        "stable_median_tvt_range_256ft": float(stable["tvt_range"].median()),
        "expressive_median_tvt_range_256ft": float(expressive["tvt_range"].median()),
        "stable_fraction_tvt_range_gt_10ft": float(np.mean(stable["tvt_range"] > 10.0)),
        "expressive_fraction_tvt_range_gt_10ft": float(np.mean(expressive["tvt_range"] > 10.0)),
    }
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), "metrics": metrics}, indent=2), encoding="utf-8")

    lines = ["# Audit des hypotheses GR / TVT / toit", "", f"Puits analyses: {metrics['n_wells']} (echecs: {metrics['failed_wells']}).", ""]
    for key, value in metrics.items():
        if key not in {"n_wells", "failed_wells"}:
            lines.append(f"- `{key}`: {value:.6g}" if isinstance(value, float) else f"- `{key}`: {value}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
