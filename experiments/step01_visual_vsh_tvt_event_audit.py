"""Step 01: visual audit of Vsh events versus TVT-anchor dynamics.

No model, no prediction.

For one or a few wells, this script builds the sequence after the official
anchor/prediction-start analogue, detects Vsh peaks/troughs, detects topology
landmarks of delta = TVT - TVT_anchor, and summarizes every Vsh-event segment:

    event_k -> event_{k+1}

The goal is to answer a narrow question before modeling:

    Do Vsh event-to-event changes explain the direction/amplitude of
    TVT-anchor changes?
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
    CFG as TopologyCFG,
    ROLE_COLORS,
    assign_nearest_landmarks,
    build_sequence,
    build_topology_landmarks,
    build_vsh_events,
    landmark_coverage,
)
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/step01_visual_vsh_tvt_event_audit"
    wells: str = "543198e8"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    vsh_col: str = "Vsh_linear"
    vsh_smooth_half_width_md: float = 4.0
    gr_smooth_half_width_md: float = 4.0
    delta_smooth_half_width_md: float = 25.0
    min_vsh_event_separation_md: float = 5.0
    min_delta_event_separation_md: float = 50.0
    crossing_eps_ft: float = 1.0
    extremum_min_abs_delta_ft: float = 2.0
    match_window_md: float = 25.0
    near_anchor_eps_ft: float = 2.0
    amplitude_quantiles: tuple[float, ...] = (0.33, 0.66)
    plot_known: bool = False


def safe_corr(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    if float(np.nanstd(x[m])) < 1e-12 or float(np.nanstd(y[m])) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def sign_accuracy(signal: np.ndarray | pd.Series, target: np.ndarray | pd.Series, eps: float = 1e-9) -> float:
    x = np.asarray(signal, dtype=float)
    y = np.asarray(target, dtype=float)
    m = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > eps) & (np.abs(y) > eps)
    if int(m.sum()) == 0:
        return float("nan")
    return float((np.sign(x[m]) == np.sign(y[m])).mean())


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
    out = []
    for w in [w.strip() for w in cfg.wells.split(",") if w.strip()]:
        if w not in out:
            out.append(w)
    return out


def topology_cfg(cfg: CFG) -> TopologyCFG:
    return TopologyCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        vsh_col=cfg.vsh_col,
        vsh_smooth_half_width_md=cfg.vsh_smooth_half_width_md,
        gr_smooth_half_width_md=cfg.gr_smooth_half_width_md,
        delta_smooth_half_width_md=cfg.delta_smooth_half_width_md,
        min_vsh_event_separation_md=cfg.min_vsh_event_separation_md,
        min_delta_event_separation_md=cfg.min_delta_event_separation_md,
        crossing_eps_ft=cfg.crossing_eps_ft,
        extremum_min_abs_delta_ft=cfg.extremum_min_abs_delta_ft,
        plot_known=cfg.plot_known,
    )


def build_event_segments(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if len(events) < 2:
        return pd.DataFrame()
    ev = events.sort_values("MD").reset_index(drop=True)
    for i in range(1, len(ev)):
        a = ev.iloc[i - 1]
        b = ev.iloc[i]
        dmd = float(b["MD"] - a["MD"])
        dvsh = float(b["Vsh_smooth"] - a["Vsh_smooth"])
        dgr = float(b["GR_smooth"] - a["GR_smooth"])
        ddelta = float(b["delta_smooth"] - a["delta_smooth"])
        dtrue = float(b["delta"] - a["delta"])
        rows.append(
            {
                "segment_id": i - 1,
                "from_event_id": int(a["event_id"]),
                "to_event_id": int(b["event_id"]),
                "from_type": str(a["event_type"]),
                "to_type": str(b["event_type"]),
                "transition_type": f"{a['event_type']}->{b['event_type']}",
                "MD0": float(a["MD"]),
                "MD1": float(b["MD"]),
                "MD_mid": 0.5 * (float(a["MD"]) + float(b["MD"])),
                "dMD": dmd,
                "GR0": float(a["GR_smooth"]),
                "GR1": float(b["GR_smooth"]),
                "dGR": dgr,
                "Vsh0": float(a["Vsh_smooth"]),
                "Vsh1": float(b["Vsh_smooth"]),
                "dVsh": dvsh,
                "abs_dVsh": abs(dvsh),
                "Vsh_peak_trough_amp": abs(dvsh) if {"peak", "trough"} == {str(a["event_type"]), str(b["event_type"])} else np.nan,
                "delta0": float(a["delta_smooth"]),
                "delta1": float(b["delta_smooth"]),
                "d_delta_smooth": ddelta,
                "d_delta_true_at_events": dtrue,
                "delta_mid": 0.5 * (float(a["delta_smooth"]) + float(b["delta_smooth"])),
                "same_sign_dVsh_dDelta": bool(np.sign(dvsh) == np.sign(ddelta)) if abs(dvsh) > 1e-12 and abs(ddelta) > 1e-12 else np.nan,
                "opposite_sign_dVsh_dDelta": bool(np.sign(dvsh) == -np.sign(ddelta)) if abs(dvsh) > 1e-12 and abs(ddelta) > 1e-12 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def add_segment_state_and_amplitude(segments: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    if segments.empty:
        return segments.copy()
    out = segments.copy()
    eps = float(cfg.near_anchor_eps_ft)
    delta0 = out["delta0"].to_numpy(float)
    out["state0"] = np.where(delta0 > eps, "above", np.where(delta0 < -eps, "below", "near"))
    out["state1"] = np.where(
        out["delta1"].to_numpy(float) > eps,
        "above",
        np.where(out["delta1"].to_numpy(float) < -eps, "below", "near"),
    )
    out["d_delta_sign"] = np.where(
        out["d_delta_smooth"].to_numpy(float) > 0.0,
        "up",
        np.where(out["d_delta_smooth"].to_numpy(float) < 0.0, "down", "flat"),
    )
    amp = out["abs_dVsh"].to_numpy(float)
    finite = amp[np.isfinite(amp)]
    if len(finite) >= 3:
        q = np.nanquantile(finite, list(cfg.amplitude_quantiles))
        bins = [-np.inf, float(q[0]), float(q[1]), np.inf]
        labels = ["low", "mid", "high"]
        out["amp_bin"] = pd.cut(out["abs_dVsh"], bins=bins, labels=labels, include_lowest=True).astype(str)
    else:
        out["amp_bin"] = "all"
    out["oriented_amp"] = np.where(out["transition_type"].eq("peak->trough"), out["abs_dVsh"], -out["abs_dVsh"])
    out["signed_amp_by_state"] = out["oriented_amp"] * np.where(out["state0"].eq("above"), 1.0, np.where(out["state0"].eq("below"), -1.0, 0.0))
    out["prev_transition_type"] = out["transition_type"].shift(1).fillna("none")
    out["prev2_transition_type"] = out["transition_type"].shift(2).fillna("none")
    out["prev_amp_bin"] = out["amp_bin"].shift(1).fillna("none")
    out["prev_dVsh"] = out["dVsh"].shift(1)
    out["prev_abs_dVsh"] = out["abs_dVsh"].shift(1)
    out["prev_oriented_amp"] = out["oriented_amp"].shift(1)
    out["prev_state0"] = out["state0"].shift(1).fillna("none")
    out["prev_d_delta_sign"] = out["d_delta_sign"].shift(1).fillna("none")
    out["same_transition_as_prev"] = out["transition_type"].eq(out["prev_transition_type"])
    out["amp_ratio_vs_prev"] = out["abs_dVsh"] / (out["prev_abs_dVsh"].abs() + 1e-9)
    out["amp_diff_vs_prev"] = out["abs_dVsh"] - out["prev_abs_dVsh"]
    out["oriented_amp_diff_vs_prev"] = out["oriented_amp"] - out["prev_oriented_amp"]
    out["amp_trend_vs_prev"] = np.where(
        out["amp_diff_vs_prev"].to_numpy(float) > 0.0,
        "expanding",
        np.where(out["amp_diff_vs_prev"].to_numpy(float) < 0.0, "contracting", "flat"),
    )
    out["motif2"] = out["prev_transition_type"].astype(str) + "|" + out["transition_type"].astype(str)
    out["motif3"] = (
        out["prev2_transition_type"].astype(str)
        + "|"
        + out["prev_transition_type"].astype(str)
        + "|"
        + out["transition_type"].astype(str)
    )

    state_change = out["state0"].ne(out["state0"].shift(1))
    state_change.iloc[0] = True
    out["state_run_id"] = state_change.cumsum().astype(int) - 1
    out["event_age_in_state"] = out.groupby("state_run_id").cumcount().astype(int)
    first_md_by_run = out.groupby("state_run_id")["MD0"].transform("first")
    out["md_since_state_change"] = out["MD0"] - first_md_by_run
    out["state_age_bin"] = pd.cut(
        out["event_age_in_state"],
        bins=[-1, 0, 2, 5, np.inf],
        labels=["new", "young", "mature", "old"],
    ).astype(str)
    out["md_state_age_bin"] = pd.cut(
        out["md_since_state_change"],
        bins=[-np.inf, 50.0, 150.0, 400.0, np.inf],
        labels=["0-50", "50-150", "150-400", "400+"],
    ).astype(str)
    return out


def summarize_conditional_segments(segments: pd.DataFrame) -> pd.DataFrame:
    if segments.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    group_cols = ["state0", "transition_type", "amp_bin"]
    for keys, g in segments.groupby(group_cols, dropna=False):
        state0, transition_type, amp_bin = keys
        d = g["d_delta_smooth"].to_numpy(float)
        rows.append(
            {
                "state0": state0,
                "transition_type": transition_type,
                "amp_bin": amp_bin,
                "n": int(len(g)),
                "mean_abs_dVsh": float(np.nanmean(g["abs_dVsh"])),
                "median_abs_dVsh": float(np.nanmedian(g["abs_dVsh"])),
                "mean_d_delta": float(np.nanmean(d)),
                "median_d_delta": float(np.nanmedian(d)),
                "frac_d_delta_up": float(np.nanmean(d > 0.0)),
                "frac_d_delta_down": float(np.nanmean(d < 0.0)),
                "mean_abs_d_delta": float(np.nanmean(np.abs(d))),
                "corr_abs_dVsh_abs_d_delta": safe_corr(g["abs_dVsh"], np.abs(d)),
                "corr_oriented_amp_d_delta": safe_corr(g["oriented_amp"], d),
                "corr_signed_amp_by_state_d_delta": safe_corr(g["signed_amp_by_state"], d),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["state0", "transition_type", "amp_bin"]).reset_index(drop=True)


def summarize_memory_segments(segments: pd.DataFrame) -> pd.DataFrame:
    if segments.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    use = segments.loc[segments["prev_transition_type"].ne("none")].copy()
    if use.empty:
        return pd.DataFrame()
    group_cols = ["state0", "prev_transition_type", "transition_type", "amp_bin"]
    for keys, g in use.groupby(group_cols, dropna=False):
        state0, prev_transition_type, transition_type, amp_bin = keys
        d = g["d_delta_smooth"].to_numpy(float)
        rows.append(
            {
                "state0": state0,
                "prev_transition_type": prev_transition_type,
                "transition_type": transition_type,
                "amp_bin": amp_bin,
                "n": int(len(g)),
                "mean_abs_dVsh": float(np.nanmean(g["abs_dVsh"])),
                "mean_prev_abs_dVsh": float(np.nanmean(g["prev_abs_dVsh"])),
                "mean_amp_ratio_vs_prev": float(np.nanmean(g["amp_ratio_vs_prev"])),
                "mean_amp_diff_vs_prev": float(np.nanmean(g["amp_diff_vs_prev"])),
                "mean_oriented_amp_diff_vs_prev": float(np.nanmean(g["oriented_amp_diff_vs_prev"])),
                "mean_d_delta": float(np.nanmean(d)),
                "median_d_delta": float(np.nanmedian(d)),
                "frac_d_delta_up": float(np.nanmean(d > 0.0)),
                "frac_d_delta_down": float(np.nanmean(d < 0.0)),
                "mean_abs_d_delta": float(np.nanmean(np.abs(d))),
                "corr_abs_dVsh_abs_d_delta": safe_corr(g["abs_dVsh"], np.abs(d)),
                "corr_amp_diff_d_delta": safe_corr(g["amp_diff_vs_prev"], d),
                "corr_oriented_amp_diff_d_delta": safe_corr(g["oriented_amp_diff_vs_prev"], d),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["state0", "prev_transition_type", "transition_type", "amp_bin"]).reset_index(drop=True)


def summarize_phase_memory_segments(segments: pd.DataFrame) -> pd.DataFrame:
    if segments.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    use = segments.loc[segments["prev_transition_type"].ne("none")].copy()
    if use.empty:
        return pd.DataFrame()
    group_cols = ["state0", "state_age_bin", "motif2", "amp_bin", "amp_trend_vs_prev"]
    for keys, g in use.groupby(group_cols, dropna=False):
        state0, state_age_bin, motif2, amp_bin, amp_trend = keys
        d = g["d_delta_smooth"].to_numpy(float)
        frac_up = float(np.nanmean(d > 0.0))
        frac_down = float(np.nanmean(d < 0.0))
        rows.append(
            {
                "state0": state0,
                "state_age_bin": state_age_bin,
                "motif2": motif2,
                "amp_bin": amp_bin,
                "amp_trend_vs_prev": amp_trend,
                "n": int(len(g)),
                "median_d_delta": float(np.nanmedian(d)),
                "frac_d_delta_up": frac_up,
                "frac_d_delta_down": frac_down,
                "sign_purity": float(max(frac_up, frac_down)),
                "majority_sign": "up" if frac_up >= frac_down else "down",
                "mean_abs_d_delta": float(np.nanmean(np.abs(d))),
                "mean_abs_dVsh": float(np.nanmean(g["abs_dVsh"])),
                "mean_amp_diff_vs_prev": float(np.nanmean(g["amp_diff_vs_prev"])),
                "mean_md_since_state_change": float(np.nanmean(g["md_since_state_change"])),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["state0", "state_age_bin", "motif2", "amp_bin", "amp_trend_vs_prev"]).reset_index(drop=True)


def summarize_sign_purity(segments: pd.DataFrame, min_n: int = 8) -> dict[str, Any]:
    if segments.empty:
        return {
            "phase_cells_n": 0,
            "phase_cells_min_n": 0,
            "phase_weighted_sign_purity": float("nan"),
            "phase_weighted_sign_purity_high_amp": float("nan"),
        }
    phase = summarize_phase_memory_segments(segments)
    if phase.empty:
        return {
            "phase_cells_n": 0,
            "phase_cells_min_n": 0,
            "phase_weighted_sign_purity": float("nan"),
            "phase_weighted_sign_purity_high_amp": float("nan"),
        }
    enough = phase.loc[phase["n"] >= int(min_n)].copy()
    high = enough.loc[enough["amp_bin"].eq("high")]

    def weighted_purity(df: pd.DataFrame) -> float:
        if df.empty:
            return float("nan")
        return float(np.average(df["sign_purity"].to_numpy(float), weights=df["n"].to_numpy(float)))

    return {
        "phase_cells_n": int(len(phase)),
        "phase_cells_min_n": int(len(enough)),
        "phase_weighted_sign_purity": weighted_purity(enough),
        "phase_weighted_sign_purity_high_amp": weighted_purity(high),
    }


def summarize_segments(well: str, seq: pd.DataFrame, events: pd.DataFrame, landmarks: pd.DataFrame, covered: pd.DataFrame, segments: pd.DataFrame) -> dict[str, Any]:
    eval_seq = seq.iloc[1:].copy() if len(seq) > 1 else seq.copy()
    out: dict[str, Any] = {
        "well": well,
        "n_rows": int(len(seq)),
        "n_eval_rows": int(len(eval_seq)),
        "anchor_tvt": float(seq["anchor_tvt"].iloc[0]) if len(seq) else np.nan,
        "anchor_rmse": float(np.sqrt(np.nanmean(np.square(eval_seq["delta_tvt_anchor"].to_numpy(float))))) if len(eval_seq) else np.nan,
        "delta_min": float(np.nanmin(eval_seq["delta_tvt_anchor"])) if len(eval_seq) else np.nan,
        "delta_max": float(np.nanmax(eval_seq["delta_tvt_anchor"])) if len(eval_seq) else np.nan,
        "n_vsh_events": int(len(events)),
        "n_segments": int(len(segments)),
        "n_landmarks": int(len(landmarks)),
        "n_anchor_crossings": int((landmarks.get("landmark_type", pd.Series(dtype=str)) == "anchor_crossing").sum()) if len(landmarks) else 0,
        "n_positive_extrema": int((landmarks.get("landmark_type", pd.Series(dtype=str)) == "positive_extremum").sum()) if len(landmarks) else 0,
        "n_negative_extrema": int((landmarks.get("landmark_type", pd.Series(dtype=str)) == "negative_extremum").sum()) if len(landmarks) else 0,
        "landmark_nearest_vsh_md_median": float(np.nanmedian(covered["nearest_vsh_event_abs_md"])) if len(covered) else np.nan,
        "landmark_nearest_vsh_md_p90": float(np.nanpercentile(covered["nearest_vsh_event_abs_md"], 90)) if len(covered) else np.nan,
    }
    if len(segments):
        out.update(
            {
                "corr_dVsh_d_delta_smooth": safe_corr(segments["dVsh"], segments["d_delta_smooth"]),
                "corr_abs_dVsh_abs_d_delta_smooth": safe_corr(segments["abs_dVsh"], np.abs(segments["d_delta_smooth"].to_numpy(float))),
                "corr_dGR_d_delta_smooth": safe_corr(segments["dGR"], segments["d_delta_smooth"]),
                "sign_acc_dVsh_d_delta": sign_accuracy(segments["dVsh"], segments["d_delta_smooth"]),
                "sign_acc_minus_dVsh_d_delta": sign_accuracy(-segments["dVsh"].to_numpy(float), segments["d_delta_smooth"]),
                "median_abs_d_delta_per_segment": float(np.nanmedian(np.abs(segments["d_delta_smooth"]))),
                "p90_abs_d_delta_per_segment": float(np.nanpercentile(np.abs(segments["d_delta_smooth"]), 90)),
                "median_abs_dVsh_per_segment": float(np.nanmedian(segments["abs_dVsh"])),
                "p90_abs_dVsh_per_segment": float(np.nanpercentile(segments["abs_dVsh"], 90)),
                "corr_oriented_amp_d_delta": safe_corr(segments["oriented_amp"], segments["d_delta_smooth"]),
                "corr_signed_amp_by_state_d_delta": safe_corr(segments["signed_amp_by_state"], segments["d_delta_smooth"]),
                "corr_amp_diff_vs_prev_d_delta": safe_corr(segments["amp_diff_vs_prev"], segments["d_delta_smooth"]),
                "corr_oriented_amp_diff_vs_prev_d_delta": safe_corr(segments["oriented_amp_diff_vs_prev"], segments["d_delta_smooth"]),
            }
        )
        out.update(summarize_sign_purity(segments))
    return out


def plot_step01(
    well: str,
    seq: pd.DataFrame,
    events: pd.DataFrame,
    landmarks: pd.DataFrame,
    segments: pd.DataFrame,
    summary: dict[str, Any],
    out_dir: Path,
) -> Path:
    md = seq["MD"].to_numpy(float)
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(17, 15),
        sharex=False,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.0, 0.9, 1.1]},
    )
    md_min = float(np.nanmin(md))
    md_max = float(np.nanmax(md))
    ax = axes[0]
    ax.plot(md, seq["GR"].to_numpy(float), color="0.75", lw=0.55, label="GR raw")
    ax.plot(md, seq["GR_smooth"].to_numpy(float), color="black", lw=0.95, label="GR smooth")
    ax.set_ylabel("GR")
    ax.set_xlim(md_min, md_max)
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, seq["Vsh_used"].to_numpy(float), color="0.78", lw=0.55, label="Vsh raw unclipped")
    ax.plot(md, seq["Vsh_smooth"].to_numpy(float), color="black", lw=0.95, label="Vsh smooth")
    peaks = events.loc[events["event_type"].eq("peak")] if len(events) else pd.DataFrame()
    troughs = events.loc[events["event_type"].eq("trough")] if len(events) else pd.DataFrame()
    if len(peaks):
        ax.scatter(peaks["MD"], peaks["Vsh_smooth"], color="tab:red", s=18, label="Vsh peaks", zorder=3)
    if len(troughs):
        ax.scatter(troughs["MD"], troughs["Vsh_smooth"], color="tab:blue", s=18, label="Vsh troughs", zorder=3)
    ax.axhline(0.0, color="0.55", lw=0.7, ls=":")
    ax.axhline(1.0, color="0.55", lw=0.7, ls=":")
    ax.set_ylabel("Vsh / IGR")
    ax.set_xlim(md_min, md_max)
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, seq["TVT"].to_numpy(float), color="black", lw=1.0, label="TVT true")
    ax.plot(md, seq["anchor_tvt"].to_numpy(float), color="tab:green", lw=0.9, label="anchor")
    ax.set_ylabel("TVT")
    ax.set_xlim(md_min, md_max)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[3]
    ax.plot(md, seq["delta_tvt_anchor"].to_numpy(float), color="0.65", lw=0.65, label="delta raw")
    ax.plot(md, seq["delta_smooth"].to_numpy(float), color="black", lw=1.0, label="delta smooth")
    ax.axhline(0.0, color="0.25", lw=0.8)
    for role, color in ROLE_COLORS.items():
        if role == "neutral" or not len(landmarks):
            continue
        g = landmarks.loc[landmarks["landmark_type"].eq(role)]
        if len(g):
            ax.scatter(g["MD"], g["delta_smooth"], color=color, marker="D", s=42, edgecolors="black", linewidths=0.4, label=role, zorder=4)
    ax.set_ylabel("TVT-anchor")
    ax.set_xlim(md_min, md_max)
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[4]
    if len(segments):
        colors = np.where(segments["d_delta_smooth"].to_numpy(float) >= 0.0, "tab:red", "tab:blue")
        ax.scatter(segments["dVsh"], segments["d_delta_smooth"], c=colors, s=np.clip(segments["dMD"].to_numpy(float), 8, 80), alpha=0.65)
        ax.axhline(0.0, color="0.3", lw=0.8)
        ax.axvline(0.0, color="0.3", lw=0.8)
        ax.set_xlabel("segment dVsh")
        ax.set_ylabel("segment d(TVT-anchor)")
        ax.set_title(
            f"corr={summary.get('corr_dVsh_d_delta_smooth', np.nan):.3f} | "
            f"corr(state*amp)={summary.get('corr_signed_amp_by_state_d_delta', np.nan):.3f}"
        )
    ax.grid(alpha=0.18)

    fig.suptitle(
        f"{well}: step01 visual Vsh/TVT event audit | "
        f"anchor RMSE={summary.get('anchor_rmse', np.nan):.2f} | events={summary.get('n_vsh_events', 0)}",
        fontsize=13,
    )
    fig.tight_layout()
    path = out_dir / f"{well}_step01_vsh_tvt_event_audit.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def self_test() -> None:
    events = pd.DataFrame(
        {
            "event_id": [0, 1, 2],
            "event_type": ["start", "peak", "trough"],
            "MD": [0.0, 10.0, 20.0],
            "GR_smooth": [50.0, 70.0, 40.0],
            "Vsh_smooth": [0.2, 0.8, 0.1],
            "delta": [0.0, 5.0, -2.0],
            "delta_smooth": [0.0, 4.0, -1.0],
        }
    )
    seg = build_event_segments(events)
    assert len(seg) == 2, "expected two event segments"
    assert np.isclose(float(seg.iloc[0]["dVsh"]), 0.6), "wrong dVsh"
    assert np.isclose(float(seg.iloc[1]["d_delta_smooth"]), -5.0), "wrong d_delta"
    seg = add_segment_state_and_amplitude(seg, CFG())
    assert str(seg.iloc[0]["prev_transition_type"]) == "none", "first segment should have no previous transition"
    assert str(seg.iloc[1]["prev_transition_type"]) == "start->peak", "wrong previous transition"
    assert "event_age_in_state" in seg.columns, "missing phase age feature"
    assert "motif2" in seg.columns, "missing motif feature"
    assert np.isclose(safe_corr([1, 2, 3], [1, 2, 3]), 1.0), "safe_corr identity failed"
    assert np.isclose(sign_accuracy([1, -2], [3, -4]), 1.0), "sign_accuracy failed"
    print("[self-test] passed segment construction and scalar metrics")


def run_one_well(well: str, cfg: CFG, out_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=well,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
    )
    points, vsh_summary = analyze_well(well, vsh_cfg)
    top_cfg = topology_cfg(cfg)
    seq = build_sequence(points, vsh_summary, top_cfg)
    landmarks = build_topology_landmarks(seq, top_cfg)
    events = build_vsh_events(seq, vsh_summary, top_cfg)
    events = assign_nearest_landmarks(events, landmarks, float(cfg.match_window_md))
    covered = landmark_coverage(landmarks, events)
    segments = add_segment_state_and_amplitude(build_event_segments(events), cfg)
    conditional = summarize_conditional_segments(segments)
    memory = summarize_memory_segments(segments)
    phase_memory = summarize_phase_memory_segments(segments)
    summary = summarize_segments(well, seq, events, landmarks, covered, segments)

    seq.to_csv(out_dir / f"{well}_sequence.csv", index=False)
    events.to_csv(out_dir / f"{well}_vsh_events.csv", index=False)
    segments.to_csv(out_dir / f"{well}_event_segments.csv", index=False)
    conditional.to_csv(out_dir / f"{well}_conditional_segment_summary.csv", index=False)
    memory.to_csv(out_dir / f"{well}_memory_segment_summary.csv", index=False)
    phase_memory.to_csv(out_dir / f"{well}_phase_memory_segment_summary.csv", index=False)
    landmarks.to_csv(out_dir / f"{well}_topology_landmarks.csv", index=False)
    covered.to_csv(out_dir / f"{well}_landmark_coverage.csv", index=False)
    fig = plot_step01(well, seq, events, landmarks, segments, summary, out_dir)
    return summary, [fig]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--vsh-smooth-half-width-md", type=float, default=CFG.vsh_smooth_half_width_md)
    parser.add_argument("--gr-smooth-half-width-md", type=float, default=CFG.gr_smooth_half_width_md)
    parser.add_argument("--delta-smooth-half-width-md", type=float, default=CFG.delta_smooth_half_width_md)
    parser.add_argument("--min-vsh-event-separation-md", type=float, default=CFG.min_vsh_event_separation_md)
    parser.add_argument("--min-delta-event-separation-md", type=float, default=CFG.min_delta_event_separation_md)
    parser.add_argument("--near-anchor-eps-ft", type=float, default=CFG.near_anchor_eps_ft)
    parser.add_argument("--plot-known", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        vsh_smooth_half_width_md=args.vsh_smooth_half_width_md,
        gr_smooth_half_width_md=args.gr_smooth_half_width_md,
        delta_smooth_half_width_md=args.delta_smooth_half_width_md,
        min_vsh_event_separation_md=args.min_vsh_event_separation_md,
        min_delta_event_separation_md=args.min_delta_event_separation_md,
        near_anchor_eps_ft=args.near_anchor_eps_ft,
        plot_known=bool(args.plot_known),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    rows = []
    figs: list[Path] = []
    for well in choose_wells(cfg):
        print(f"[step01] {well}")
        row, well_figs = run_one_well(well, cfg, out_dir)
        rows.append(row)
        figs.extend(well_figs)
        print(
            pd.DataFrame([row])[
                [
                    "well",
                    "anchor_rmse",
                    "n_vsh_events",
                    "n_segments",
                    "n_landmarks",
                    "corr_dVsh_d_delta_smooth",
                    "corr_abs_dVsh_abs_d_delta_smooth",
                    "sign_acc_minus_dVsh_d_delta",
                    "phase_weighted_sign_purity",
                    "phase_weighted_sign_purity_high_amp",
                ]
            ].to_string(index=False)
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "step01_summary.csv", index=False)
    report = [
        "# Step01 Visual Vsh/TVT Event Audit",
        "",
        "No prediction. This report audits Vsh event-to-event changes versus `TVT-anchor` dynamics.",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report.extend(f"- `{p.as_posix()}`" for p in figs)
    (out_dir / "step01_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[step01] wrote {out_dir}")


if __name__ == "__main__":
    main()
