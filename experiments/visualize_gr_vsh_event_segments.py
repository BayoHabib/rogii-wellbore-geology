"""Visual audit of GR/Vsh event segments versus TVT-anchor dynamics.

This script is intentionally non-predictive.  It extracts robust extrema from
the horizontal GR/Vsh sequence, builds event-to-event segments, and colors those
segments by the observed TVT movement.

The goal is visual inspection:

- where GR/Vsh has peaks and troughs;
- which event segments correspond to TVT increase/decrease/stability;
- whether hard wells show a coherent motif-level relation that pointwise
  Vsh_t -> Vsh_{t+1} tests miss.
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
from scipy.interpolate import CubicSpline, PchipInterpolator

from analyze_vsh_dense_relative_rate import dense_turning_points, smooth_by_md
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/gr_vsh_event_segments"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    vsh_col: str = "Vsh_linear"
    smooth_half_width_md: float = 8.0
    tvt_smooth_half_width_md: float = 25.0
    min_event_separation_md: float = 25.0
    stable_tvt_ft: float = 1.0
    typewell_candidate_radius_ft: float = 120.0
    typewell_transition_max_step_ft: float = 10.0
    typewell_transition_sigma_ft: float = 8.0
    typewell_transition_weight: float = 0.25
    typewell_anchor_sigma_ft: float = 2.0
    typewell_anchor_weight: float = 20.0
    plot_known: bool = False


DIR_COLORS = {
    "tvt_up": "tab:red",
    "tvt_down": "tab:blue",
    "tvt_stable": "0.55",
}


MATCH_FEATURES = [
    "Vsh_smooth",
    "Vsh_med_8",
    "Vsh_width_8",
    "Vsh_med_32",
    "Vsh_width_32",
    "Vsh_slope",
]


def choose_wells(cfg: CFG) -> list[str]:
    if cfg.wells.lower() == "auto":
        return choose_auto_wells(
            VshCFG(
                data_dir=cfg.data_dir,
                audit_metrics=cfg.audit_metrics,
                out_dir=cfg.out_dir,
                wells="auto",
                local_half_width_md=cfg.local_half_width_md,
                anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
                typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
            )
        )
    if cfg.wells.lower() == "all":
        return sorted(p.name.split("__")[0] for p in Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    return [w.strip() for w in cfg.wells.split(",") if w.strip()]


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return float("nan")
    if np.nanstd(a[m]) < 1e-12 or np.nanstd(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def safe_rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(a[m] - b[m]))))


def finite_interp(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(axis), np.nan, dtype=float)
    m = np.isfinite(axis) & np.isfinite(values)
    if int(m.sum()) < 2:
        out[:] = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        return out
    order = np.argsort(axis[m])
    xp = axis[m][order]
    fp = values[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    out[:] = np.interp(axis, xp, fp, left=fp[0], right=fp[-1])
    return out


def rolling_quantile_by_axis(axis: np.ndarray, values: np.ndarray, half_width: float, q: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    finite_axis = axis[np.isfinite(axis)]
    step = float(np.nanmedian(np.diff(np.sort(finite_axis)))) if len(finite_axis) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * float(half_width)) / step)) + 1)
    if window % 2 == 0:
        window += 1
    min_periods = max(3, window // 8)
    arr = pd.Series(values).rolling(window, center=True, min_periods=min_periods).quantile(float(q)).to_numpy(float)
    return finite_interp(axis, arr)


def gradient_by_axis(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.zeros(len(axis), dtype=float)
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
        out[idx] = np.gradient(y, x)
    return finite_interp(axis, out)


def add_match_features(df: pd.DataFrame, axis_col: str, signal_col: str) -> pd.DataFrame:
    out = df.copy()
    axis = out[axis_col].to_numpy(float)
    signal = out[signal_col].to_numpy(float)
    out["Vsh_med_8"] = rolling_quantile_by_axis(axis, signal, 8.0, 0.50)
    q05_8 = rolling_quantile_by_axis(axis, signal, 8.0, 0.05)
    q95_8 = rolling_quantile_by_axis(axis, signal, 8.0, 0.95)
    out["Vsh_width_8"] = q95_8 - q05_8
    out["Vsh_med_32"] = rolling_quantile_by_axis(axis, signal, 32.0, 0.50)
    q05_32 = rolling_quantile_by_axis(axis, signal, 32.0, 0.05)
    q95_32 = rolling_quantile_by_axis(axis, signal, 32.0, 0.95)
    out["Vsh_width_32"] = q95_32 - q05_32
    out["Vsh_slope"] = gradient_by_axis(axis, signal)
    return out


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = pd.Series(np.asarray(a, dtype=float))
    b = pd.Series(np.asarray(b, dtype=float))
    m = np.isfinite(a.to_numpy(float)) & np.isfinite(b.to_numpy(float))
    if int(m.sum()) < 3:
        return float("nan")
    ar = a[m].rank(method="average").to_numpy(float)
    br = b[m].rank(method="average").to_numpy(float)
    return safe_corr(ar, br)


def distance_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Distance correlation; zero only for independence in population."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    n = len(x)
    if n < 4 or np.nanstd(x) < 1e-12 or np.nanstd(y) < 1e-12:
        return float("nan")
    ax = np.abs(x[:, None] - x[None, :])
    ay = np.abs(y[:, None] - y[None, :])
    ax = ax - ax.mean(axis=0, keepdims=True) - ax.mean(axis=1, keepdims=True) + ax.mean()
    ay = ay - ay.mean(axis=0, keepdims=True) - ay.mean(axis=1, keepdims=True) + ay.mean()
    dcov2 = float(np.mean(ax * ay))
    dvarx = float(np.mean(ax * ax))
    dvary = float(np.mean(ay * ay))
    if dvarx <= 1e-18 or dvary <= 1e-18:
        return float("nan")
    return float(np.sqrt(max(dcov2, 0.0) / np.sqrt(dvarx * dvary)))


def normalized_mutual_info(a: np.ndarray, b: np.ndarray, bins: int = 12) -> float:
    """Histogram NMI in [0, 1] for rough nonlinear dependence auditing."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if len(x) < max(10, bins) or np.nanstd(x) < 1e-12 or np.nanstd(y) < 1e-12:
        return float("nan")
    hist, _, _ = np.histogram2d(x, y, bins=int(bins))
    pxy = hist / max(hist.sum(), 1.0)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / np.outer(px, py)[nz])))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    denom = np.sqrt(max(hx * hy, 1e-18))
    return float(mi / denom)


def build_sequence(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    anchor_row = points.loc[points["row"].eq(int(summary["anchor_idx"]))].copy()
    if cfg.plot_known:
        tail = points.loc[np.isfinite(points["TVT"])].copy()
    else:
        tail = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    seq = pd.concat([anchor_row, tail], ignore_index=True)
    seq = seq.sort_values("MD").drop_duplicates("MD", keep="last").reset_index(drop=True)
    seq["anchor_tvt"] = float(summary["anchor_tvt"])
    seq["delta_tvt_anchor"] = seq["TVT"].astype(float) - float(summary["anchor_tvt"])
    seq["Vsh_used"] = seq[cfg.vsh_col].astype(float)
    seq["Vsh_smooth"] = smooth_by_md(
        seq["MD"].to_numpy(float),
        seq["Vsh_used"].to_numpy(float),
        float(cfg.smooth_half_width_md),
    )
    seq["GR_smooth"] = smooth_by_md(
        seq["MD"].to_numpy(float),
        seq["GR"].to_numpy(float),
        float(cfg.smooth_half_width_md),
    )
    seq["delta_tvt_smooth"] = smooth_by_md(
        seq["MD"].to_numpy(float),
        seq["delta_tvt_anchor"].to_numpy(float),
        float(cfg.tvt_smooth_half_width_md),
    )
    seq = add_match_features(seq, "MD", "Vsh_smooth")
    return seq


def direction_label(dtvt: float, stable_tvt_ft: float) -> str:
    if not np.isfinite(dtvt) or abs(dtvt) <= float(stable_tvt_ft):
        return "tvt_stable"
    return "tvt_up" if dtvt > 0 else "tvt_down"


def build_events_and_segments(seq: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
    md = seq["MD"].to_numpy(float)
    signal = seq["Vsh_smooth"].to_numpy(float)
    turning = dense_turning_points(md, signal, float(cfg.min_event_separation_md))
    if not turning:
        return pd.DataFrame(), pd.DataFrame()

    event_rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        event_rows.append(
            {
                "well": str(summary["well"]),
                "event_id": event_id,
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": typ,
                "MD": float(row["MD"]),
                "GR": float(row["GR"]),
                "GR_smooth": float(row["GR_smooth"]),
                "Vsh": float(row["Vsh_used"]),
                "Vsh_smooth": float(row["Vsh_smooth"]),
                "Vsh_med_8": float(row["Vsh_med_8"]),
                "Vsh_width_8": float(row["Vsh_width_8"]),
                "Vsh_med_32": float(row["Vsh_med_32"]),
                "Vsh_width_32": float(row["Vsh_width_32"]),
                "Vsh_slope": float(row["Vsh_slope"]),
                "TVT": float(row["TVT"]),
                "delta_tvt_anchor": float(row["delta_tvt_anchor"]),
                "anchor_tvt": float(summary["anchor_tvt"]),
            }
        )
    events = pd.DataFrame(event_rows)

    seg_rows = []
    for i in range(1, len(events)):
        prev = events.iloc[i - 1]
        cur = events.iloc[i]
        lo_md = float(prev["MD"])
        hi_md = float(cur["MD"])
        mask = (seq["MD"].to_numpy(float) >= lo_md) & (seq["MD"].to_numpy(float) <= hi_md)
        s = seq.loc[mask]
        d_tvt = float(cur["TVT"] - prev["TVT"])
        d_delta = float(cur["delta_tvt_anchor"] - prev["delta_tvt_anchor"])
        d_vsh = float(cur["Vsh_smooth"] - prev["Vsh_smooth"])
        d_gr = float(cur["GR_smooth"] - prev["GR_smooth"])
        label = direction_label(d_tvt, float(cfg.stable_tvt_ft))
        seg_rows.append(
            {
                "well": str(summary["well"]),
                "segment_id": i - 1,
                "event_from": int(prev["event_id"]),
                "event_to": int(cur["event_id"]),
                "event_type_from": str(prev["event_type"]),
                "event_type_to": str(cur["event_type"]),
                "MD_start": lo_md,
                "MD_end": hi_md,
                "MD_mid": 0.5 * (lo_md + hi_md),
                "dMD": hi_md - lo_md,
                "TVT_start": float(prev["TVT"]),
                "TVT_end": float(cur["TVT"]),
                "dTVT": d_tvt,
                "delta_start": float(prev["delta_tvt_anchor"]),
                "delta_end": float(cur["delta_tvt_anchor"]),
                "d_delta_anchor": d_delta,
                "GR_start": float(prev["GR_smooth"]),
                "GR_end": float(cur["GR_smooth"]),
                "dGR": d_gr,
                "GR_min": float(np.nanmin(s["GR"])) if len(s) else float("nan"),
                "GR_max": float(np.nanmax(s["GR"])) if len(s) else float("nan"),
                "GR_amp": float(np.nanmax(s["GR"]) - np.nanmin(s["GR"])) if len(s) else float("nan"),
                "GR_median": float(np.nanmedian(s["GR"])) if len(s) else float("nan"),
                "Vsh_start": float(prev["Vsh_smooth"]),
                "Vsh_end": float(cur["Vsh_smooth"]),
                "dVsh": d_vsh,
                "minus_dVsh": -d_vsh,
                "Vsh_min": float(np.nanmin(s["Vsh_used"])) if len(s) else float("nan"),
                "Vsh_max": float(np.nanmax(s["Vsh_used"])) if len(s) else float("nan"),
                "Vsh_amp": float(np.nanmax(s["Vsh_used"]) - np.nanmin(s["Vsh_used"])) if len(s) else float("nan"),
                "direction": label,
                "n_points": int(len(s)),
            }
        )
    segments = pd.DataFrame(seg_rows)
    return events, segments


def build_tvt_events(seq: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    md = seq["MD"].to_numpy(float)
    signal = seq["delta_tvt_smooth"].to_numpy(float)
    turning = dense_turning_points(md, signal, float(cfg.min_event_separation_md))
    rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        rows.append(
            {
                "well": str(summary["well"]),
                "tvt_event_id": event_id,
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": typ,
                "MD": float(row["MD"]),
                "TVT": float(row["TVT"]),
                "delta_tvt_anchor": float(row["delta_tvt_anchor"]),
                "delta_tvt_smooth": float(row["delta_tvt_smooth"]),
                "GR": float(row["GR"]),
                "Vsh": float(row["Vsh_used"]),
            }
        )
    return pd.DataFrame(rows)


def nearest_event_distances(source_events: pd.DataFrame, target_events: pd.DataFrame, source_prefix: str) -> pd.DataFrame:
    if source_events.empty or target_events.empty:
        return pd.DataFrame()
    source_md = source_events["MD"].to_numpy(float)
    target_md = target_events["MD"].to_numpy(float)
    rows = []
    for i, md in enumerate(source_md):
        j = int(np.argmin(np.abs(target_md - md)))
        rows.append(
            {
                f"{source_prefix}_event_id": int(source_events.iloc[i].get("event_id", source_events.iloc[i].get("tvt_event_id", i))),
                f"{source_prefix}_MD": float(md),
                "nearest_tvt_event_id": int(target_events.iloc[j]["tvt_event_id"]),
                "nearest_tvt_MD": float(target_md[j]),
                "nearest_abs_md": float(abs(target_md[j] - md)),
                "nearest_signed_md_tvt_minus_source": float(target_md[j] - md),
            }
        )
    return pd.DataFrame(rows)


def interpolate_tvt_from_events(seq: pd.DataFrame, event_table: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = seq.copy()
    md = out["MD"].to_numpy(float)
    if event_table.empty or len(event_table) < 2:
        out[f"TVT_cubic_{prefix}"] = np.nan
        out[f"TVT_pchip_{prefix}"] = np.nan
        return out

    knots = event_table[["MD", "TVT"]].dropna().sort_values("MD").drop_duplicates("MD", keep="last")
    x = knots["MD"].to_numpy(float)
    y = knots["TVT"].to_numpy(float)
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if len(x) < 2:
        out[f"TVT_cubic_{prefix}"] = np.nan
        out[f"TVT_pchip_{prefix}"] = np.nan
        return out

    if len(x) >= 4:
        cubic = CubicSpline(x, y, bc_type="natural", extrapolate=True)
        out[f"TVT_cubic_{prefix}"] = cubic(md)
    else:
        out[f"TVT_cubic_{prefix}"] = np.interp(md, x, y, left=y[0], right=y[-1])

    # PCHIP is also cubic, but shape-preserving. It helps detect overshoot
    # artifacts from a natural cubic spline.
    pchip = PchipInterpolator(x, y, extrapolate=True)
    out[f"TVT_pchip_{prefix}"] = pchip(md)
    return out


def add_event_interpolations(seq: pd.DataFrame, events: pd.DataFrame, tvt_events: pd.DataFrame) -> pd.DataFrame:
    seq = interpolate_tvt_from_events(seq, events, prefix="vsh_events")
    seq = interpolate_tvt_from_events(seq, tvt_events.rename(columns={"tvt_event_id": "event_id"}), prefix="tvt_events")
    if "TVT_typewell_path" in events.columns:
        typewell_events = events.copy()
        typewell_events["TVT"] = typewell_events["TVT_typewell_path"].astype(float)
        seq = interpolate_tvt_from_events(seq, typewell_events, prefix="typewell_events")
    anchor = seq["anchor_tvt"].to_numpy(float)
    for col in [
        "TVT_cubic_vsh_events",
        "TVT_pchip_vsh_events",
        "TVT_cubic_tvt_events",
        "TVT_pchip_tvt_events",
        "TVT_cubic_typewell_events",
        "TVT_pchip_typewell_events",
    ]:
        if col in seq.columns:
            seq[col.replace("TVT_", "delta_")] = seq[col].to_numpy(float) - anchor
    return seq


def load_typewell_features(well: str, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    path = Path(cfg.data_dir) / f"{well}__typewell.csv"
    t = pd.read_csv(path)
    t = t.dropna(subset=["TVT", "GR"]).sort_values("TVT").drop_duplicates("TVT", keep="last").reset_index(drop=True)
    clean = float(summary["typewell_ref_gr_clean"])
    shale = float(summary["typewell_ref_gr_shale"])
    igr = (t["GR"].to_numpy(float) - clean) / max(shale - clean, 1e-6)
    t["Vsh_smooth"] = igr
    t["Vsh_smooth_clipped"] = np.clip(igr, 0.0, 1.0)
    t["GR_smooth"] = t["GR"].astype(float)
    t = add_match_features(t, "TVT", "Vsh_smooth")
    return t


def robust_feature_scale(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    scales = []
    for j in range(a.shape[1]):
        x = np.r_[a[:, j], b[:, j]]
        x = x[np.isfinite(x)]
        if len(x) < 5:
            scales.append(1.0)
            continue
        q25, q75 = np.nanpercentile(x, [25, 75])
        s = float((q75 - q25) / 1.349)
        if not np.isfinite(s) or s < 1e-6:
            s = float(np.nanstd(x))
        scales.append(s if np.isfinite(s) and s >= 1e-6 else 1.0)
    return np.asarray(scales, dtype=float)


def viterbi_typewell_path(
    emission: np.ndarray,
    candidate_tvt: np.ndarray,
    anchor_tvt: float,
    cfg: CFG,
) -> tuple[np.ndarray, float]:
    n, k = emission.shape
    inf = 1e30
    dp = np.full((n, k), inf, dtype=float)
    prev = np.full((n, k), -1, dtype=np.int32)
    anchor_penalty = float(cfg.typewell_anchor_weight) * np.square(
        (candidate_tvt - float(anchor_tvt)) / max(float(cfg.typewell_anchor_sigma_ft), 1e-6)
    )
    dp[0] = emission[0] + anchor_penalty
    sigma = max(float(cfg.typewell_transition_sigma_ft), 1e-6)
    max_step = float(cfg.typewell_transition_max_step_ft)
    for i in range(1, n):
        for j in range(k):
            jump = candidate_tvt[j] - candidate_tvt
            trans = float(cfg.typewell_transition_weight) * np.square(jump / sigma)
            if np.isfinite(max_step) and max_step > 0:
                trans = np.where(np.abs(jump) <= max_step, trans, inf)
            vals = dp[i - 1] + trans
            best = int(np.argmin(vals))
            dp[i, j] = vals[best] + emission[i, j]
            prev[i, j] = best
    last = int(np.argmin(dp[-1]))
    path_idx = np.empty(n, dtype=np.int32)
    cur = last
    for i in range(n - 1, -1, -1):
        path_idx[i] = cur
        cur = int(prev[i, cur]) if i > 0 else -1
    return path_idx, float(dp[-1, last])


def assign_typewell_tvt_to_events(well: str, events: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    if events.empty:
        return events
    typewell = load_typewell_features(well, summary, cfg)
    anchor = float(summary["anchor_tvt"])
    cand = typewell.loc[
        typewell["TVT"].between(anchor - float(cfg.typewell_candidate_radius_ft), anchor + float(cfg.typewell_candidate_radius_ft))
    ].copy()
    if len(cand) < 5:
        cand = typewell.copy()
    event_x = events[MATCH_FEATURES].to_numpy(float)
    cand_x = cand[MATCH_FEATURES].to_numpy(float)
    scales = robust_feature_scale(event_x, cand_x)
    event_z = np.nan_to_num(event_x / scales, nan=0.0, posinf=0.0, neginf=0.0)
    cand_z = np.nan_to_num(cand_x / scales, nan=0.0, posinf=0.0, neginf=0.0)
    diff = event_z[:, None, :] - cand_z[None, :, :]
    emission = np.mean(np.square(diff), axis=2)
    candidate_tvt = cand["TVT"].to_numpy(float)
    path_idx, path_cost = viterbi_typewell_path(emission, candidate_tvt, anchor, cfg)
    out = events.copy()
    out["TVT_typewell_path"] = candidate_tvt[path_idx]
    out["typewell_match_cost"] = emission[np.arange(len(out)), path_idx]
    out["typewell_path_cost_total"] = path_cost
    out["typewell_candidate_radius_ft"] = float(cfg.typewell_candidate_radius_ft)
    return out


def shade_segments(ax: plt.Axes, segments: pd.DataFrame, alpha: float = 0.07) -> None:
    for seg in segments.itertuples(index=False):
        ax.axvspan(
            float(seg.MD_start),
            float(seg.MD_end),
            color=DIR_COLORS.get(str(seg.direction), "0.55"),
            alpha=alpha,
            lw=0,
        )


def plot_well(
    seq: pd.DataFrame,
    events: pd.DataFrame,
    tvt_events: pd.DataFrame,
    segments: pd.DataFrame,
    summary: dict[str, Any],
    metrics: dict[str, Any],
    cfg: CFG,
    out_dir: Path,
) -> Path:
    well = str(summary["well"])
    fig, axes = plt.subplots(5, 1, figsize=(16, 14), sharex=False)

    for ax in axes[:4]:
        shade_segments(ax, segments, alpha=0.075)

    axes[0].plot(seq["MD"], seq["GR"], color="0.75", lw=0.65, label="GR raw/filled")
    axes[0].plot(seq["MD"], seq["GR_smooth"], color="black", lw=1.0, label="GR smooth")
    axes[0].scatter(events["MD"], events["GR_smooth"], s=20, c="white", edgecolors="black", linewidths=0.8, label="Vsh events")
    axes[0].set_ylabel("GR")
    axes[0].set_title(
        f"{well}: GR/Vsh event segments | dCor(GR_amp,|dTVT|)={metrics['dcor_gr_amp_abs_dtvt']:.3f} "
        f"median |Vsh event - TVT event|={metrics['vsh_to_tvt_event_md_abs_median']:.1f} ft"
    )
    axes[0].legend(loc="best", ncol=4)
    axes[0].grid(alpha=0.18)

    axes[1].plot(seq["MD"], seq["Vsh_used"], color="0.72", lw=0.65, label=cfg.vsh_col)
    axes[1].plot(seq["MD"], seq["Vsh_smooth"], color="black", lw=1.0, label="Vsh smooth")
    axes[1].axhline(float(summary["anchor_ref_vsh_p50"]), color="tab:green", lw=0.9, ls="--", label="anchor Vsh p50")
    axes[1].scatter(events["MD"], events["Vsh_smooth"], s=20, c="white", edgecolors="black", linewidths=0.8)
    axes[1].set_ylabel("Vsh")
    axes[1].legend(loc="best", ncol=4)
    axes[1].grid(alpha=0.18)

    axes[2].plot(seq["MD"], seq["TVT"], color="black", lw=1.0, label="TVT true")
    axes[2].plot(seq["MD"], seq["anchor_tvt"], color="tab:green", lw=0.9, label="anchor")
    axes[2].plot(seq["MD"], seq["anchor_tvt"] + seq["delta_tvt_smooth"], color="0.55", lw=0.9, label="TVT smooth")
    if "TVT_cubic_vsh_events" in seq.columns:
        axes[2].plot(seq["MD"], seq["TVT_cubic_vsh_events"], color="tab:purple", lw=0.9, label="cubic Vsh events")
    if "TVT_cubic_tvt_events" in seq.columns:
        axes[2].plot(seq["MD"], seq["TVT_cubic_tvt_events"], color="tab:orange", lw=0.9, ls="--", label="cubic TVT events")
    if "TVT_cubic_typewell_events" in seq.columns:
        axes[2].plot(seq["MD"], seq["TVT_cubic_typewell_events"], color="tab:red", lw=1.0, label="cubic typewell-match events")
    axes[2].scatter(events["MD"], events["TVT"], s=18, c="white", edgecolors="black", linewidths=0.8, label="Vsh events")
    axes[2].scatter(tvt_events["MD"], tvt_events["TVT"], marker="x", s=30, c="tab:orange", linewidths=1.1, label="TVT events")
    axes[2].set_ylabel("TVT")
    axes[2].legend(loc="best", ncol=4)
    axes[2].grid(alpha=0.18)

    axes[3].plot(seq["MD"], seq["delta_tvt_anchor"], color="black", lw=1.0, label="TVT-anchor")
    axes[3].plot(seq["MD"], seq["delta_tvt_smooth"], color="0.55", lw=0.9, label="smooth")
    if "delta_cubic_vsh_events" in seq.columns:
        axes[3].plot(seq["MD"], seq["delta_cubic_vsh_events"], color="tab:purple", lw=0.9, label="cubic Vsh events")
    if "delta_cubic_tvt_events" in seq.columns:
        axes[3].plot(seq["MD"], seq["delta_cubic_tvt_events"], color="tab:orange", lw=0.9, ls="--", label="cubic TVT events")
    if "delta_cubic_typewell_events" in seq.columns:
        axes[3].plot(seq["MD"], seq["delta_cubic_typewell_events"], color="tab:red", lw=1.0, label="cubic typewell-match events")
    axes[3].axhline(0, color="0.25", lw=0.8)
    axes[3].scatter(events["MD"], events["delta_tvt_anchor"], s=18, c="white", edgecolors="black", linewidths=0.8, label="Vsh events")
    axes[3].scatter(tvt_events["MD"], tvt_events["delta_tvt_anchor"], marker="x", s=30, c="tab:orange", linewidths=1.1, label="TVT events")
    axes[3].set_ylabel("delta TVT")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best")
    axes[3].grid(alpha=0.18)

    colors = [DIR_COLORS.get(x, "0.55") for x in segments["direction"]]
    axes[4].scatter(segments["minus_dVsh"], segments["dTVT"], c=colors, s=24, alpha=0.75)
    axes[4].axhline(0, color="0.25", lw=0.8)
    axes[4].axvline(0, color="0.25", lw=0.8)
    axes[4].set_xlabel("-dVsh segment = Vsh_start - Vsh_end")
    axes[4].set_ylabel("dTVT segment")
    axes[4].grid(alpha=0.18)

    for label, color in DIR_COLORS.items():
        axes[4].scatter([], [], color=color, label=label)
    axes[4].legend(loc="best", ncol=3)

    fig.tight_layout()
    path = out_dir / f"{well}_gr_vsh_event_segments.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def summarize_segments(
    well: str,
    segments: pd.DataFrame,
    seq: pd.DataFrame,
    events: pd.DataFrame,
    tvt_events: pd.DataFrame,
    event_alignment: pd.DataFrame,
) -> dict[str, Any]:
    if segments.empty:
        return {"well": well, "n_segments": 0}
    out = {
        "well": well,
        "n_segments": int(len(segments)),
        "n_vsh_events": int(len(events)),
        "n_tvt_events": int(len(tvt_events)),
        "n_points": int(len(seq)),
        "dmd_median": float(np.nanmedian(segments["dMD"])),
        "dmd_p90": float(np.nanpercentile(segments["dMD"], 90)),
        "dtvt_abs_median": float(np.nanmedian(np.abs(segments["dTVT"]))),
        "dtvt_abs_p90": float(np.nanpercentile(np.abs(segments["dTVT"]), 90)),
        "gr_amp_median": float(np.nanmedian(segments["GR_amp"])),
        "gr_amp_p90": float(np.nanpercentile(segments["GR_amp"], 90)),
        "vsh_amp_median": float(np.nanmedian(segments["Vsh_amp"])),
        "vsh_amp_p90": float(np.nanpercentile(segments["Vsh_amp"], 90)),
        "frac_tvt_up": float((segments["direction"] == "tvt_up").mean()),
        "frac_tvt_down": float((segments["direction"] == "tvt_down").mean()),
        "frac_tvt_stable": float((segments["direction"] == "tvt_stable").mean()),
        "corr_minus_dvsh_dtvt": safe_corr(segments["minus_dVsh"], segments["dTVT"]),
        "spearman_minus_dvsh_dtvt": safe_spearman(segments["minus_dVsh"], segments["dTVT"]),
        "dcor_minus_dvsh_dtvt": distance_correlation(segments["minus_dVsh"], segments["dTVT"]),
        "nmi_minus_dvsh_dtvt": normalized_mutual_info(segments["minus_dVsh"], segments["dTVT"]),
        "corr_dgr_dtvt": safe_corr(segments["dGR"], segments["dTVT"]),
        "spearman_dgr_dtvt": safe_spearman(segments["dGR"], segments["dTVT"]),
        "dcor_dgr_dtvt": distance_correlation(segments["dGR"], segments["dTVT"]),
        "nmi_dgr_dtvt": normalized_mutual_info(segments["dGR"], segments["dTVT"]),
        "corr_gr_amp_abs_dtvt": safe_corr(segments["GR_amp"], np.abs(segments["dTVT"])),
        "spearman_gr_amp_abs_dtvt": safe_spearman(segments["GR_amp"], np.abs(segments["dTVT"])),
        "dcor_gr_amp_abs_dtvt": distance_correlation(segments["GR_amp"], np.abs(segments["dTVT"])),
        "nmi_gr_amp_abs_dtvt": normalized_mutual_info(segments["GR_amp"], np.abs(segments["dTVT"])),
        "corr_vsh_amp_abs_dtvt": safe_corr(segments["Vsh_amp"], np.abs(segments["dTVT"])),
        "spearman_vsh_amp_abs_dtvt": safe_spearman(segments["Vsh_amp"], np.abs(segments["dTVT"])),
        "dcor_vsh_amp_abs_dtvt": distance_correlation(segments["Vsh_amp"], np.abs(segments["dTVT"])),
        "nmi_vsh_amp_abs_dtvt": normalized_mutual_info(segments["Vsh_amp"], np.abs(segments["dTVT"])),
        "corr_mdmid_delta_end": safe_corr(segments["MD_mid"], segments["delta_end"]),
        "rmse_anchor": safe_rmse(seq["anchor_tvt"], seq["TVT"]),
        "rmse_cubic_vsh_events": safe_rmse(seq["TVT_cubic_vsh_events"], seq["TVT"])
        if "TVT_cubic_vsh_events" in seq.columns
        else float("nan"),
        "rmse_pchip_vsh_events": safe_rmse(seq["TVT_pchip_vsh_events"], seq["TVT"])
        if "TVT_pchip_vsh_events" in seq.columns
        else float("nan"),
        "rmse_cubic_tvt_events": safe_rmse(seq["TVT_cubic_tvt_events"], seq["TVT"])
        if "TVT_cubic_tvt_events" in seq.columns
        else float("nan"),
        "rmse_pchip_tvt_events": safe_rmse(seq["TVT_pchip_tvt_events"], seq["TVT"])
        if "TVT_pchip_tvt_events" in seq.columns
        else float("nan"),
        "rmse_cubic_typewell_events": safe_rmse(seq["TVT_cubic_typewell_events"], seq["TVT"])
        if "TVT_cubic_typewell_events" in seq.columns
        else float("nan"),
        "rmse_pchip_typewell_events": safe_rmse(seq["TVT_pchip_typewell_events"], seq["TVT"])
        if "TVT_pchip_typewell_events" in seq.columns
        else float("nan"),
        "rmse_typewell_event_nodes": safe_rmse(events["TVT_typewell_path"], events["TVT"])
        if "TVT_typewell_path" in events.columns
        else float("nan"),
        "typewell_match_cost_median": float(np.nanmedian(events["typewell_match_cost"]))
        if "typewell_match_cost" in events.columns
        else float("nan"),
    }
    if event_alignment.empty:
        out.update(
            {
                "vsh_to_tvt_event_md_abs_median": float("nan"),
                "vsh_to_tvt_event_md_abs_p90": float("nan"),
                "vsh_to_tvt_event_within_25ft_frac": float("nan"),
                "vsh_to_tvt_event_within_50ft_frac": float("nan"),
            }
        )
    else:
        dist = event_alignment["nearest_abs_md"].to_numpy(float)
        out.update(
            {
                "vsh_to_tvt_event_md_abs_median": float(np.nanmedian(dist)),
                "vsh_to_tvt_event_md_abs_p90": float(np.nanpercentile(dist, 90)),
                "vsh_to_tvt_event_within_25ft_frac": float((dist <= 25.0).mean()),
                "vsh_to_tvt_event_within_50ft_frac": float((dist <= 50.0).mean()),
            }
        )
    return out


def run_well(well: str, cfg: CFG, out_dir: Path) -> dict[str, Any]:
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=well,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
    )
    points, summary = analyze_well(well, vsh_cfg)
    seq = build_sequence(points, summary, cfg)
    events, segments = build_events_and_segments(seq, summary, cfg)
    events = assign_typewell_tvt_to_events(well, events, summary, cfg)
    tvt_events = build_tvt_events(seq, summary, cfg)
    seq = add_event_interpolations(seq, events, tvt_events)
    event_alignment = nearest_event_distances(events, tvt_events, source_prefix="vsh")
    metrics = summarize_segments(well, segments, seq, events, tvt_events, event_alignment)
    metrics.update(
        {
            "anchor_tvt": float(summary["anchor_tvt"]),
            "anchor_md": float(summary["anchor_md"]),
            "anchor_ref_vsh_p50": float(summary["anchor_ref_vsh_p50"]),
            "vsh_col": cfg.vsh_col,
            "smooth_half_width_md": float(cfg.smooth_half_width_md),
            "min_event_separation_md": float(cfg.min_event_separation_md),
            "typewell_candidate_radius_ft": float(cfg.typewell_candidate_radius_ft),
            "typewell_transition_max_step_ft": float(cfg.typewell_transition_max_step_ft),
            "typewell_transition_sigma_ft": float(cfg.typewell_transition_sigma_ft),
            "typewell_transition_weight": float(cfg.typewell_transition_weight),
        }
    )
    seq.to_csv(out_dir / f"{well}_event_sequence.csv", index=False)
    events.to_csv(out_dir / f"{well}_events.csv", index=False)
    tvt_events.to_csv(out_dir / f"{well}_tvt_events.csv", index=False)
    event_alignment.to_csv(out_dir / f"{well}_vsh_to_tvt_event_alignment.csv", index=False)
    segments.to_csv(out_dir / f"{well}_segments.csv", index=False)
    fig = plot_well(seq, events, tvt_events, segments, summary, metrics, cfg, out_dir)
    metrics["figure"] = fig.as_posix()
    (out_dir / f"{well}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--vsh-col", default=CFG.vsh_col)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--tvt-smooth-half-width-md", type=float, default=CFG.tvt_smooth_half_width_md)
    parser.add_argument("--min-event-separation-md", type=float, default=CFG.min_event_separation_md)
    parser.add_argument("--stable-tvt-ft", type=float, default=CFG.stable_tvt_ft)
    parser.add_argument("--typewell-candidate-radius-ft", type=float, default=CFG.typewell_candidate_radius_ft)
    parser.add_argument("--typewell-transition-max-step-ft", type=float, default=CFG.typewell_transition_max_step_ft)
    parser.add_argument("--typewell-transition-sigma-ft", type=float, default=CFG.typewell_transition_sigma_ft)
    parser.add_argument("--typewell-transition-weight", type=float, default=CFG.typewell_transition_weight)
    parser.add_argument("--typewell-anchor-sigma-ft", type=float, default=CFG.typewell_anchor_sigma_ft)
    parser.add_argument("--typewell-anchor-weight", type=float, default=CFG.typewell_anchor_weight)
    parser.add_argument("--plot-known", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        vsh_col=args.vsh_col,
        smooth_half_width_md=args.smooth_half_width_md,
        tvt_smooth_half_width_md=args.tvt_smooth_half_width_md,
        min_event_separation_md=args.min_event_separation_md,
        stable_tvt_ft=args.stable_tvt_ft,
        typewell_candidate_radius_ft=args.typewell_candidate_radius_ft,
        typewell_transition_max_step_ft=args.typewell_transition_max_step_ft,
        typewell_transition_sigma_ft=args.typewell_transition_sigma_ft,
        typewell_transition_weight=args.typewell_transition_weight,
        typewell_anchor_sigma_ft=args.typewell_anchor_sigma_ft,
        typewell_anchor_weight=args.typewell_anchor_weight,
        plot_known=bool(args.plot_known),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_wells(cfg)
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")

    rows = []
    for well in wells:
        print(f"[segments] {well}")
        metrics = run_well(well, cfg, out_dir)
        rows.append(metrics)
        print(pd.Series(metrics).drop(labels=["figure"], errors="ignore").to_string())
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "event_segment_summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    report = [
        "# GR/Vsh Event Segment Visual Audit",
        "",
        "Segments are colored by observed TVT movement:",
        "",
        "- red: TVT increases",
        "- blue: TVT decreases",
        "- gray: stable within threshold",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
    ]
    (out_dir / "event_segment_report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
