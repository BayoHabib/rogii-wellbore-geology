"""Inspect peak/trough ratios in horizontal GR-derived Vsh events.

This is a visual diagnostic.  It starts from unclipped `Vsh_linear` / IGR and
detects alternating peak/trough events at one or more smoothing scales.  For
each adjacent peak-trough pair it measures:

    peak / trough
    log(|peak| / |trough|)
    (peak - trough) / (|peak| + |trough|)

The raw ratio is intentionally not the only quantity: with unclipped IGR,
troughs can be near zero or negative, so the normalized contrast is often a
more stable way to read the peak/trough relationship.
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

from analyze_anchor_topology_events import (
    ROLE_COLORS,
    CFG as TopologyCFG,
    build_topology_landmarks,
)
from analyze_vsh_dense_relative_rate import dense_turning_points, smooth_by_md
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_peak_trough_ratio"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    vsh_col: str = "Vsh_linear"
    scales_md: str = "0,1,2,4,8"
    primary_scale_md: float = 2.0
    gr_smooth_half_width_md: float = 2.0
    delta_smooth_half_width_md: float = 25.0
    min_event_separation_md: float = 5.0
    min_delta_event_separation_md: float = 50.0
    crossing_eps_ft: float = 1.0
    extremum_min_abs_delta_ft: float = 2.0
    ratio_eps: float = 0.03
    autocorr_max_lag: int = 30
    plot_known: bool = False


def parse_scales(text: str) -> list[float]:
    vals = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        raise ValueError("empty scales")
    return sorted(set(vals))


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


def safe_corr(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    if np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def robust_scale(x: np.ndarray | pd.Series, eps: float = 1e-6) -> float:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 5:
        return 1.0
    med = float(np.nanmedian(y))
    mad = float(np.nanmedian(np.abs(y - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = float(np.nanstd(y))
    if not np.isfinite(scale) or scale < eps:
        scale = 1.0
    return float(scale)


def signed_log1p(x: float, scale: float) -> float:
    return float(np.sign(x) * np.log1p(abs(float(x)) / max(float(scale), 1e-6)))


def sigmoid_scaled(x: float, scale: float) -> float:
    z = float(np.clip(float(x) / max(float(scale), 1e-6), -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(-z)))


def autocorr_1d(x: np.ndarray | pd.Series, max_lag: int) -> pd.DataFrame:
    y = np.asarray(x, dtype=float)
    rows = []
    for lag in range(1, int(max_lag) + 1):
        if len(y) <= lag + 2:
            rows.append({"lag": lag, "autocorr": np.nan, "n": 0})
            continue
        a = y[:-lag]
        b = y[lag:]
        m = np.isfinite(a) & np.isfinite(b)
        rows.append({"lag": lag, "autocorr": safe_corr(a[m], b[m]) if int(m.sum()) >= 3 else np.nan, "n": int(m.sum())})
    return pd.DataFrame(rows)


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
    md = seq["MD"].to_numpy(float)
    seq["GR_smooth"] = smooth_by_md(md, seq["GR"].to_numpy(float), float(cfg.gr_smooth_half_width_md))
    seq["delta_smooth"] = smooth_by_md(
        md,
        seq["delta_tvt_anchor"].to_numpy(float),
        float(cfg.delta_smooth_half_width_md),
    )
    return seq


def detect_events(seq: pd.DataFrame, scale_md: float, cfg: CFG) -> pd.DataFrame:
    md = seq["MD"].to_numpy(float)
    raw = seq["Vsh_used"].to_numpy(float)
    signal = raw if float(scale_md) <= 0 else smooth_by_md(md, raw, float(scale_md))
    turning = dense_turning_points(md, signal, float(cfg.min_event_separation_md))
    rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        rows.append(
            {
                "event_id": int(event_id),
                "scale_md": float(scale_md),
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": str(typ),
                "MD": float(row["MD"]),
                "GR": float(row["GR"]),
                "GR_smooth": float(row["GR_smooth"]),
                "Vsh": float(row["Vsh_used"]),
                "Vsh_signal": float(signal[int(seq_idx)]),
                "TVT": float(row["TVT"]),
                "delta": float(row["delta_tvt_anchor"]),
                "delta_smooth": float(row["delta_smooth"]),
            }
        )
    return pd.DataFrame(rows)


def build_peak_trough_pairs(
    events: pd.DataFrame,
    seq: pd.DataFrame,
    landmarks: pd.DataFrame,
    cfg: CFG,
) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    ex = events.loc[events["event_type"].isin(["peak", "trough"])].copy().reset_index(drop=True)
    rows = []
    landmark_md = landmarks["MD"].to_numpy(float) if len(landmarks) else np.asarray([], dtype=float)
    vscale = robust_scale(ex["Vsh_signal"].to_numpy(float))
    for i in range(1, len(ex)):
        prev = ex.iloc[i - 1]
        cur = ex.iloc[i]
        if str(prev["event_type"]) == str(cur["event_type"]):
            continue
        if str(prev["event_type"]) == "peak":
            peak = prev
            trough = cur
        else:
            peak = cur
            trough = prev
        start_md = float(prev["MD"])
        end_md = float(cur["MD"])
        lo_md = min(start_md, end_md)
        hi_md = max(start_md, end_md)
        peak_v = float(peak["Vsh_signal"])
        trough_v = float(trough["Vsh_signal"])
        eps = float(cfg.ratio_eps)
        raw_ratio = peak_v / trough_v if abs(trough_v) > eps else np.nan
        abs_ratio = (abs(peak_v) + eps) / (abs(trough_v) + eps)
        log_abs_ratio = float(np.log(abs_ratio))
        diff = peak_v - trough_v
        contrast = diff / (abs(peak_v) + abs(trough_v) + eps)
        peak_asinh = float(np.arcsinh(peak_v / vscale))
        trough_asinh = float(np.arcsinh(trough_v / vscale))
        asinh_diff = peak_asinh - trough_asinh
        peak_slog = signed_log1p(peak_v, vscale)
        trough_slog = signed_log1p(trough_v, vscale)
        signed_log_diff = peak_slog - trough_slog
        peak_sigmoid = sigmoid_scaled(peak_v, vscale)
        trough_sigmoid = sigmoid_scaled(trough_v, vscale)
        sigmoid_diff = peak_sigmoid - trough_sigmoid
        peak_tanh = float(np.tanh(peak_v / vscale))
        trough_tanh = float(np.tanh(trough_v / vscale))
        tanh_diff = peak_tanh - trough_tanh
        seg = seq.loc[(seq["MD"] >= lo_md) & (seq["MD"] <= hi_md)]
        contains_landmark = bool(np.any((landmark_md >= lo_md) & (landmark_md <= hi_md))) if len(landmark_md) else False
        nearest_landmark_dist = (
            float(np.nanmin(np.abs(landmark_md - 0.5 * (lo_md + hi_md)))) if len(landmark_md) else float("nan")
        )
        rows.append(
            {
                "scale_md": float(prev["scale_md"]),
                "pair_id": len(rows),
                "prev_event_id": int(prev["event_id"]),
                "event_id": int(cur["event_id"]),
                "pair_type": f"{prev['event_type']}_to_{cur['event_type']}",
                "MD_start": start_md,
                "MD_end": end_md,
                "MD_mid": 0.5 * (start_md + end_md),
                "dMD": end_md - start_md,
                "peak_MD": float(peak["MD"]),
                "trough_MD": float(trough["MD"]),
                "peak_vsh": peak_v,
                "trough_vsh": trough_v,
                "vsh_function_scale": vscale,
                "peak_minus_trough": diff,
                "peak_minus_trough_scaled": diff / max(vscale, 1e-6),
                "peak_over_trough": raw_ratio,
                "abs_peak_over_abs_trough": abs_ratio,
                "log_abs_peak_over_abs_trough": log_abs_ratio,
                "peak_trough_contrast": contrast,
                "peak_asinh": peak_asinh,
                "trough_asinh": trough_asinh,
                "asinh_diff": asinh_diff,
                "peak_signed_log": peak_slog,
                "trough_signed_log": trough_slog,
                "signed_log_diff": signed_log_diff,
                "peak_sigmoid": peak_sigmoid,
                "trough_sigmoid": trough_sigmoid,
                "sigmoid_diff": sigmoid_diff,
                "peak_tanh": peak_tanh,
                "trough_tanh": trough_tanh,
                "tanh_diff": tanh_diff,
                "delta_start": float(prev["delta_smooth"]),
                "delta_end": float(cur["delta_smooth"]),
                "d_delta": float(cur["delta_smooth"] - prev["delta_smooth"]),
                "abs_d_delta": abs(float(cur["delta_smooth"] - prev["delta_smooth"])),
                "delta_mid": float(np.nanmedian(seg["delta_smooth"])) if len(seg) else float("nan"),
                "delta_min": float(np.nanmin(seg["delta_smooth"])) if len(seg) else float("nan"),
                "delta_max": float(np.nanmax(seg["delta_smooth"])) if len(seg) else float("nan"),
                "contains_topology_landmark": contains_landmark,
                "nearest_landmark_dist_mid": nearest_landmark_dist,
            }
        )
    return pd.DataFrame(rows)


def summarize_pairs(well: str, pairs: pd.DataFrame, events: pd.DataFrame) -> dict[str, Any]:
    transforms = [
        "peak_minus_trough",
        "peak_minus_trough_scaled",
        "peak_trough_contrast",
        "log_abs_peak_over_abs_trough",
        "asinh_diff",
        "signed_log_diff",
        "sigmoid_diff",
        "tanh_diff",
    ]
    row: dict[str, Any] = {
        "well": well,
        "scale_md": float(pairs["scale_md"].iloc[0]) if len(pairs) else float("nan"),
        "n_events": int(len(events)),
        "n_pairs": int(len(pairs)),
        "pair_contains_landmark_frac": float(pairs["contains_topology_landmark"].mean()) if len(pairs) else float("nan"),
        "corr_contrast_d_delta": safe_corr(pairs.get("peak_trough_contrast", []), pairs.get("d_delta", [])) if len(pairs) else float("nan"),
        "corr_contrast_abs_d_delta": safe_corr(pairs.get("peak_trough_contrast", []), pairs.get("abs_d_delta", [])) if len(pairs) else float("nan"),
        "corr_log_ratio_d_delta": safe_corr(pairs.get("log_abs_peak_over_abs_trough", []), pairs.get("d_delta", [])) if len(pairs) else float("nan"),
        "corr_log_ratio_abs_d_delta": safe_corr(pairs.get("log_abs_peak_over_abs_trough", []), pairs.get("abs_d_delta", [])) if len(pairs) else float("nan"),
    }
    best_abs_name = ""
    best_abs_corr = -np.inf
    for name in transforms:
        c_dir = safe_corr(pairs.get(name, []), pairs.get("d_delta", [])) if len(pairs) else float("nan")
        c_abs = safe_corr(pairs.get(name, []), pairs.get("abs_d_delta", [])) if len(pairs) else float("nan")
        row[f"corr_{name}_d_delta"] = c_dir
        row[f"corr_{name}_abs_d_delta"] = c_abs
        if np.isfinite(c_abs) and abs(c_abs) > best_abs_corr:
            best_abs_corr = abs(c_abs)
            best_abs_name = name
    row["best_abs_transform"] = best_abs_name
    row["best_abs_transform_corr_abs"] = best_abs_corr if np.isfinite(best_abs_corr) else float("nan")
    if len(pairs):
        for typ in sorted(pairs["pair_type"].unique()):
            g = pairs.loc[pairs["pair_type"].eq(typ)]
            row[f"n_{typ}"] = int(len(g))
            row[f"contains_landmark_frac_{typ}"] = float(g["contains_topology_landmark"].mean())
    return row


def plot_primary(
    well: str,
    seq: pd.DataFrame,
    landmarks: pd.DataFrame,
    events: pd.DataFrame,
    pairs: pd.DataFrame,
    scale_md: float,
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(5, 1, figsize=(17, 15), sharex=False, gridspec_kw={"height_ratios": [1.0, 1.1, 1.0, 1.1, 1.1]})
    md = seq["MD"].to_numpy(float)
    md_xlim = (float(np.nanmin(md)), float(np.nanmax(md)))
    signal = seq["Vsh_used"].to_numpy(float) if scale_md <= 0 else smooth_by_md(md, seq["Vsh_used"].to_numpy(float), scale_md)

    ax = axes[0]
    ax.plot(md, seq["GR"].to_numpy(float), color="0.75", lw=0.55, label="GR raw")
    ax.plot(md, seq["GR_smooth"].to_numpy(float), color="black", lw=0.9, label="GR smooth")
    ax.set_ylabel("GR")
    ax.set_xlim(md_xlim)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, seq["Vsh_used"].to_numpy(float), color="0.75", lw=0.55, label="Vsh/IGR raw unclipped")
    ax.plot(md, signal, color="black", lw=0.95, label=f"event signal {scale_md:g}ft")
    peaks = events.loc[events["event_type"].eq("peak")]
    troughs = events.loc[events["event_type"].eq("trough")]
    if len(peaks):
        ax.scatter(peaks["MD"], peaks["Vsh_signal"], color="tab:red", s=18, label="peaks", zorder=3)
    if len(troughs):
        ax.scatter(troughs["MD"], troughs["Vsh_signal"], color="tab:blue", s=18, label="troughs", zorder=3)
    ax.axhline(0.0, color="0.45", lw=0.7, ls=":")
    ax.axhline(1.0, color="0.45", lw=0.7, ls=":")
    ax.set_ylabel("Vsh / IGR")
    ax.set_xlim(md_xlim)
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, seq["delta_tvt_anchor"].to_numpy(float), color="0.72", lw=0.65, label="TVT-anchor")
    ax.plot(md, seq["delta_smooth"].to_numpy(float), color="black", lw=1.0, label="delta smooth")
    ax.axhline(0.0, color="0.25", lw=0.8)
    for role, color in ROLE_COLORS.items():
        if role == "neutral":
            continue
        g = landmarks.loc[landmarks["landmark_type"].eq(role)] if len(landmarks) else pd.DataFrame()
        if len(g):
            ax.scatter(g["MD"], g["delta_smooth"], color=color, marker="D", s=38, edgecolors="black", linewidths=0.4, label=role, zorder=3)
    ax.set_ylabel("TVT-anchor")
    ax.set_xlim(md_xlim)
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[3]
    ax.plot(md, seq["delta_smooth"].to_numpy(float), color="0.35", lw=0.8, label="delta smooth")
    if len(pairs):
        cmap = plt.cm.coolwarm
        vals = pairs["peak_trough_contrast"].to_numpy(float)
        vmax = max(0.1, float(np.nanpercentile(np.abs(vals), 95)))
        for _, row in pairs.iterrows():
            color = cmap(0.5 + 0.5 * np.clip(float(row["peak_trough_contrast"]) / vmax, -1.0, 1.0))
            lw = 2.0 if bool(row["contains_topology_landmark"]) else 0.8
            alpha = 0.85 if bool(row["contains_topology_landmark"]) else 0.22
            ax.axvspan(float(row["MD_start"]), float(row["MD_end"]), color=color, alpha=alpha, lw=0)
            ax.plot([row["MD_start"], row["MD_end"]], [row["delta_start"], row["delta_end"]], color=color, lw=lw)
    ax.axhline(0.0, color="0.25", lw=0.8)
    ax.set_ylabel("pair contrast spans")
    ax.set_xlim(md_xlim)
    ax.grid(alpha=0.18)

    ax = axes[4]
    if len(pairs):
        m = pairs["contains_topology_landmark"].to_numpy(bool)
        ax.scatter(
            pairs.loc[~m, "peak_trough_contrast"],
            pairs.loc[~m, "d_delta"],
            color="0.6",
            s=16,
            alpha=0.45,
            label="neutral pair",
        )
        ax.scatter(
            pairs.loc[m, "peak_trough_contrast"],
            pairs.loc[m, "d_delta"],
            color="tab:purple",
            s=28,
            alpha=0.85,
            label="contains topology landmark",
        )
        corr = safe_corr(pairs["peak_trough_contrast"], pairs["d_delta"])
        ax.set_title(f"contrast vs d(delta), corr={corr:.3f}")
    ax.axhline(0.0, color="0.25", lw=0.8)
    ax.axvline(0.0, color="0.25", lw=0.8)
    ax.set_xlabel("peak/trough normalized contrast")
    ax.set_ylabel("d(TVT-anchor) between events")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.18)

    fig.suptitle(f"{well}: peak/trough ratio audit, Vsh scale={scale_md:g} ft", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    path = out_dir / f"{well}_peak_trough_ratio_scale{str(scale_md).replace('.', 'p')}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def build_autocorr_table(well: str, pairs: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    features = [
        "peak_minus_trough_scaled",
        "peak_trough_contrast",
        "asinh_diff",
        "signed_log_diff",
        "sigmoid_diff",
        "tanh_diff",
        "d_delta",
        "abs_d_delta",
    ]
    rows = []
    for scale, g in pairs.sort_values(["scale_md", "MD_mid"]).groupby("scale_md", sort=True):
        for feature in features:
            if feature not in g:
                continue
            ac = autocorr_1d(g[feature].to_numpy(float), int(cfg.autocorr_max_lag))
            ac["feature"] = feature
            ac["scale_md"] = float(scale)
            ac["well"] = well
            rows.append(ac)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_transform_diagnostics(well: str, pairs: pd.DataFrame, scale_md: float, out_dir: Path) -> Path | None:
    if pairs.empty:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("peak_minus_trough_scaled", "d_delta", "scaled peak-trough vs d(delta)"),
        ("asinh_diff", "d_delta", "asinh diff vs d(delta)"),
        ("asinh_diff", "abs_d_delta", "asinh diff vs |d(delta)|"),
        ("sigmoid_diff", "abs_d_delta", "sigmoid diff vs |d(delta)|"),
    ]
    m_landmark = pairs["contains_topology_landmark"].to_numpy(bool)
    for ax, (xcol, ycol, title) in zip(axes.ravel(), panels):
        ax.scatter(pairs.loc[~m_landmark, xcol], pairs.loc[~m_landmark, ycol], color="0.65", s=16, alpha=0.45, label="neutral pair")
        ax.scatter(pairs.loc[m_landmark, xcol], pairs.loc[m_landmark, ycol], color="tab:purple", s=28, alpha=0.85, label="contains landmark")
        corr = safe_corr(pairs[xcol], pairs[ycol])
        ax.axhline(0.0, color="0.25", lw=0.8)
        ax.axvline(0.0, color="0.25", lw=0.8)
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_title(f"{title}; corr={corr:.3f}")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"{well}: functional transforms, scale={scale_md:g} ft")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = out_dir / f"{well}_functional_transform_diagnostics_scale{str(scale_md).replace('.', 'p')}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_autocorr(well: str, ac: pd.DataFrame, primary_scale_md: float, out_dir: Path) -> Path | None:
    if ac.empty:
        return None
    g = ac.loc[np.isclose(ac["scale_md"].to_numpy(float), float(primary_scale_md))].copy()
    if g.empty:
        scale = float(ac["scale_md"].iloc[0])
        g = ac.loc[np.isclose(ac["scale_md"].to_numpy(float), scale)].copy()
    else:
        scale = float(primary_scale_md)
    features = [
        "peak_minus_trough_scaled",
        "peak_trough_contrast",
        "asinh_diff",
        "sigmoid_diff",
        "d_delta",
        "abs_d_delta",
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    for feature in features:
        f = g.loc[g["feature"].eq(feature)].copy()
        if f.empty:
            continue
        ax.plot(f["lag"], f["autocorr"], marker="o", ms=3, lw=1.2, label=feature)
    ax.axhline(0.0, color="0.25", lw=0.8)
    ax.set_xlabel("lag in adjacent peak/trough pairs")
    ax.set_ylabel("autocorrelation")
    ax.set_title(f"{well}: peak/trough sequence autocorrelation, scale={scale:g} ft")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = out_dir / f"{well}_peak_trough_autocorr_scale{str(scale).replace('.', 'p')}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_scale_summary(well: str, metrics: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    ax.plot(metrics["scale_md"], metrics["n_events"], marker="o", label="n_events")
    ax.plot(metrics["scale_md"], metrics["n_pairs"], marker="s", label="n_peak_trough_pairs")
    ax.set_ylabel("count")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.plot(metrics["scale_md"], metrics["pair_contains_landmark_frac"], marker="o", label="pair contains landmark frac")
    ax.plot(metrics["scale_md"], metrics["corr_contrast_d_delta"], marker="o", label="corr contrast vs d_delta")
    ax.plot(metrics["scale_md"], metrics["corr_contrast_abs_d_delta"], marker="o", label="corr contrast vs |d_delta|")
    if "best_abs_transform_corr_abs" in metrics:
        ax.plot(metrics["scale_md"], metrics["best_abs_transform_corr_abs"], marker="o", label="best |corr| vs |d_delta|")
    ax.axhline(0.0, color="0.25", lw=0.8)
    ax.set_xlabel("Vsh smoothing half-width MD (ft), 0=raw")
    ax.set_ylabel("fraction / correlation")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    fig.suptitle(f"{well}: peak/trough ratio scale summary")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = out_dir / f"{well}_peak_trough_ratio_scale_summary.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def analyze_one(well: str, cfg: CFG, out_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        plot_known=cfg.plot_known,
    )
    points, summary = analyze_well(well, vsh_cfg)
    seq = build_sequence(points, summary, cfg)
    top_cfg = TopologyCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        vsh_col=cfg.vsh_col,
        delta_smooth_half_width_md=cfg.delta_smooth_half_width_md,
        min_delta_event_separation_md=cfg.min_delta_event_separation_md,
        crossing_eps_ft=cfg.crossing_eps_ft,
        extremum_min_abs_delta_ft=cfg.extremum_min_abs_delta_ft,
        plot_known=cfg.plot_known,
    )
    landmarks = build_topology_landmarks(seq, top_cfg)
    seq.to_csv(out_dir / f"{well}_sequence.csv", index=False)
    landmarks.to_csv(out_dir / f"{well}_topology_landmarks.csv", index=False)

    rows = []
    pair_frames = []
    event_frames = []
    figures: list[Path] = []
    scales = parse_scales(cfg.scales_md)
    for scale in scales:
        events = detect_events(seq, scale, cfg)
        pairs = build_peak_trough_pairs(events, seq, landmarks, cfg)
        events["well"] = well
        pairs["well"] = well
        event_frames.append(events)
        pair_frames.append(pairs)
        row = summarize_pairs(well, pairs, events)
        rows.append(row)
        if abs(scale - float(cfg.primary_scale_md)) < 1e-9:
            figures.append(plot_primary(well, seq, landmarks, events, pairs, scale, out_dir))
    events_all = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    pairs_all = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    metrics = pd.DataFrame(rows)
    autocorr = build_autocorr_table(well, pairs_all, cfg) if len(pairs_all) else pd.DataFrame()
    events_all.to_csv(out_dir / f"{well}_events_by_scale.csv", index=False)
    pairs_all.to_csv(out_dir / f"{well}_peak_trough_pairs_by_scale.csv", index=False)
    metrics.to_csv(out_dir / f"{well}_peak_trough_ratio_metrics.csv", index=False)
    autocorr.to_csv(out_dir / f"{well}_peak_trough_autocorr.csv", index=False)
    primary_pairs = pairs_all.loc[np.isclose(pairs_all["scale_md"].to_numpy(float), float(cfg.primary_scale_md))].copy() if len(pairs_all) else pd.DataFrame()
    transform_fig = plot_transform_diagnostics(well, primary_pairs, float(cfg.primary_scale_md), out_dir)
    if transform_fig is not None:
        figures.append(transform_fig)
    ac_fig = plot_autocorr(well, autocorr, float(cfg.primary_scale_md), out_dir)
    if ac_fig is not None:
        figures.append(ac_fig)
    figures.append(plot_scale_summary(well, metrics, out_dir))
    return metrics, figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    parser.add_argument("--vsh-col", default=CFG.vsh_col)
    parser.add_argument("--scales-md", default=CFG.scales_md)
    parser.add_argument("--primary-scale-md", type=float, default=CFG.primary_scale_md)
    parser.add_argument("--gr-smooth-half-width-md", type=float, default=CFG.gr_smooth_half_width_md)
    parser.add_argument("--delta-smooth-half-width-md", type=float, default=CFG.delta_smooth_half_width_md)
    parser.add_argument("--min-event-separation-md", type=float, default=CFG.min_event_separation_md)
    parser.add_argument("--min-delta-event-separation-md", type=float, default=CFG.min_delta_event_separation_md)
    parser.add_argument("--crossing-eps-ft", type=float, default=CFG.crossing_eps_ft)
    parser.add_argument("--extremum-min-abs-delta-ft", type=float, default=CFG.extremum_min_abs_delta_ft)
    parser.add_argument("--ratio-eps", type=float, default=CFG.ratio_eps)
    parser.add_argument("--autocorr-max-lag", type=int, default=CFG.autocorr_max_lag)
    parser.add_argument("--plot-known", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
        vsh_col=args.vsh_col,
        scales_md=args.scales_md,
        primary_scale_md=args.primary_scale_md,
        gr_smooth_half_width_md=args.gr_smooth_half_width_md,
        delta_smooth_half_width_md=args.delta_smooth_half_width_md,
        min_event_separation_md=args.min_event_separation_md,
        min_delta_event_separation_md=args.min_delta_event_separation_md,
        crossing_eps_ft=args.crossing_eps_ft,
        extremum_min_abs_delta_ft=args.extremum_min_abs_delta_ft,
        ratio_eps=args.ratio_eps,
        autocorr_max_lag=args.autocorr_max_lag,
        plot_known=bool(args.plot_known),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_wells(cfg)
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")

    all_metrics = []
    figs: list[Path] = []
    for well in wells:
        metrics, well_figs = analyze_one(well, cfg, out_dir)
        all_metrics.append(metrics)
        figs.extend(well_figs)
        print(f"[peak-trough] {well}")
        print(metrics.to_string(index=False))
    summary = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    summary.to_csv(out_dir / "peak_trough_ratio_summary.csv", index=False)
    report = [
        "# Vsh Peak/Trough Ratio Audit",
        "",
        "This diagnostic inspects adjacent peak/trough pairs in unclipped Vsh/IGR events.",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figs]
    (out_dir / "peak_trough_ratio_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[peak-trough] wrote {out_dir}")


if __name__ == "__main__":
    main()
