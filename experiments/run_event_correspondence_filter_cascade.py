#!/usr/bin/env python3
"""Filter cascade for horizontal-GR event to typewell-event correspondence.

This script tests the next bottleneck before wiring anchors into PF/Viterbi:

    horizontal GR events -> candidate typewell events -> successive filters

The synthetic mode is the primary validation surface because the true
correspondence is known.  Real train mode is diagnostic only: it uses TVT for
labels after generating candidates, never to build candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.run_gr_horizontal_event_detector import detect_horizontal_gr_events
from rogii.config import CFG
from rogii.gr_signal_processing import interpolate_internal
from rogii.io import discover_wells, load_horizontal_well, load_typewell
from rogii.table_store import write_table


STEP_TYPES = {"upward_gr_step", "downward_gr_step", "boundary"}
BAD_EVENT_TYPES = {"gap_edge_risk", "plateau_transition"}


@dataclass(frozen=True)
class SyntheticAlignmentCase:
    case_id: int
    md: np.ndarray
    tvt_grid: np.ndarray
    typewell_gr: np.ndarray
    horizontal_gr: np.ndarray
    true_tvt: np.ndarray
    coarse_min: float
    coarse_max: float


def finite_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 5:
        return 0.0
    x = x[m] - float(np.mean(x[m]))
    y = y[m] - float(np.mean(y[m]))
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if den <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(x * y) / den, -1.0, 1.0))


def robust_scale(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    out = np.zeros(len(y), dtype=np.float32)
    m = np.isfinite(y)
    if int(m.sum()) < 3:
        return out
    med = float(np.nanmedian(y[m]))
    mad = float(np.nanmedian(np.abs(y[m] - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 1e-9:
        scale = float(np.nanstd(y[m]))
    if not np.isfinite(scale) or scale <= 1e-9:
        return out
    out[m] = ((y[m] - med) / scale).astype(np.float32)
    return out


def window_at(x: np.ndarray, center: int, radius: int) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    if len(y) == 0:
        return np.zeros(2 * int(radius) + 1, dtype=np.float32)
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=int)
    idx = np.clip(int(center) + offsets, 0, len(y) - 1)
    w = y[idx].astype(np.float32)
    return w


def event_family(event_type: str) -> str:
    if event_type in STEP_TYPES:
        return "step"
    if event_type == "texture_change":
        return "texture"
    if event_type in BAD_EVENT_TYPES:
        return "risky"
    return "other"


def type_compatible(h_type: str, t_type: str) -> bool:
    hf = event_family(h_type)
    tf = event_family(t_type)
    if hf == "risky" or tf == "risky":
        return False
    if hf == tf:
        return True
    # Texture changes often surround smoothed steps; keep them as weakly compatible.
    return {hf, tf} == {"step", "texture"}


def polarity_compatible(h_type: str, t_type: str, h_pol: float, t_pol: float) -> bool:
    if event_family(h_type) != "step" or event_family(t_type) != "step":
        return True
    if abs(float(h_pol)) < 0.5 or abs(float(t_pol)) < 0.5:
        return True
    return np.sign(float(h_pol)) == np.sign(float(t_pol))


def make_typewell_curve(rng: np.random.Generator, n_tvt: int, n_events: int) -> tuple[np.ndarray, np.ndarray]:
    event_pos = sorted(rng.choice(np.arange(80, n_tvt - 80), size=n_events, replace=False).tolist())
    bounds = [0] + event_pos + [n_tvt]
    gr = np.zeros(n_tvt, dtype=float)
    level = float(rng.uniform(55, 125))
    for a, b in zip(bounds[:-1], bounds[1:]):
        level = float(np.clip(level + rng.choice([-1, 1]) * rng.uniform(15, 45), 25, 190))
        t = np.linspace(-0.5, 0.5, b - a)
        rough = gaussian_filter1d(rng.normal(0, rng.uniform(1.5, 5.0), size=b - a), sigma=1.5, mode="nearest")
        gr[a:b] = level + rng.normal(0, 7) * t + rough
    gr = gaussian_filter1d(gr, sigma=1.0, mode="nearest")
    return gr, np.asarray(event_pos, dtype=np.int32)


def make_synthetic_case(args: argparse.Namespace, case_id: int, rng: np.random.Generator) -> SyntheticAlignmentCase:
    n_tvt = int(args.n_tvt)
    n_md = int(args.n_md)
    typewell_gr, _ = make_typewell_curve(
        rng,
        n_tvt=n_tvt,
        n_events=int(rng.integers(args.min_typewell_events, args.max_typewell_events + 1)),
    )
    tvt_grid = np.arange(n_tvt, dtype=float)
    span = float(rng.uniform(args.tvt_span_min, args.tvt_span_max))
    start = float(rng.uniform(80, n_tvt - span - 80))
    md = np.arange(n_md, dtype=float)
    progress = np.linspace(0.0, 1.0, n_md)
    curvature = rng.uniform(-0.18, 0.18) * span * np.sin(np.pi * progress)
    local_wobble = rng.uniform(0, 10) * np.sin(2 * np.pi * progress * rng.uniform(1.0, 3.0))
    true_tvt = start + span * progress + curvature + local_wobble
    true_tvt = np.clip(true_tvt, 0, n_tvt - 1)

    horizontal_gr = np.interp(true_tvt, tvt_grid, typewell_gr)
    horizontal_gr = args.gr_scale_min + (args.gr_scale_max - args.gr_scale_min) * rng.random() * horizontal_gr
    horizontal_gr += rng.normal(0, args.horizontal_noise, size=n_md)
    horizontal_gr += gaussian_filter1d(rng.normal(0, args.lowfreq_noise, size=n_md), sigma=40, mode="nearest")

    if rng.random() < args.missing_case_prob:
        for _ in range(int(rng.integers(1, args.max_missing_gaps + 1))):
            g0 = int(rng.integers(30, n_md - 30))
            gl = int(rng.integers(args.missing_len_min, args.missing_len_max + 1))
            horizontal_gr[g0 : min(n_md, g0 + gl)] = np.nan

    if rng.random() < args.plateau_case_prob:
        p0 = int(rng.integers(30, n_md - 80))
        pl = int(rng.integers(25, 100))
        p1 = min(n_md, p0 + pl)
        horizontal_gr[p0:p1] = np.nanmedian(horizontal_gr[max(0, p0 - 20) : min(n_md, p1 + 20)])

    coarse_min = float(max(0.0, np.nanmin(true_tvt) - args.coarse_pad))
    coarse_max = float(min(n_tvt - 1.0, np.nanmax(true_tvt) + args.coarse_pad))
    return SyntheticAlignmentCase(
        case_id=case_id,
        md=md,
        tvt_grid=tvt_grid,
        typewell_gr=typewell_gr,
        horizontal_gr=horizontal_gr,
        true_tvt=true_tvt,
        coarse_min=coarse_min,
        coarse_max=coarse_max,
    )


def detect_case_events(
    horizontal_gr: np.ndarray,
    md: np.ndarray,
    typewell_gr: np.ndarray,
    tvt_grid: np.ndarray,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    h_events, h_samples = detect_horizontal_gr_events(
        horizontal_gr,
        md=md,
        min_distance=args.h_min_distance,
        max_events=args.h_max_events,
        min_confidence=args.h_min_confidence,
    )
    t_events, t_samples = detect_horizontal_gr_events(
        typewell_gr,
        md=tvt_grid,
        min_distance=args.t_min_distance,
        max_events=args.t_max_events,
        min_confidence=args.t_min_confidence,
    )
    return h_events, h_samples, t_events, t_samples


def build_pair_table(
    case_id: str | int,
    h_events: pd.DataFrame,
    t_events: pd.DataFrame,
    h_signal: np.ndarray,
    t_signal: np.ndarray,
    h_axis: np.ndarray,
    t_axis: np.ndarray,
    coarse_min: float,
    coarse_max: float,
    args: argparse.Namespace,
    true_tvt: np.ndarray | None = None,
) -> pd.DataFrame:
    if len(h_events) == 0 or len(t_events) == 0:
        return pd.DataFrame()

    h_raw = interpolate_internal(h_signal).imputed
    t_raw = interpolate_internal(t_signal).imputed
    h_z = robust_scale(h_raw)
    t_z = robust_scale(t_raw)
    h_d = robust_scale(np.gradient(h_z))
    t_d = robust_scale(np.gradient(t_z))
    h_low = gaussian_filter1d(h_z, sigma=8.0, mode="nearest")
    t_low = gaussian_filter1d(t_z, sigma=8.0, mode="nearest")

    rows = []
    band_width = max(float(coarse_max - coarse_min), 1e-6)
    h_denom = max(float(np.nanmax(h_axis) - np.nanmin(h_axis)), 1e-6)

    for hi, he in h_events.reset_index(drop=True).iterrows():
        h_idx = int(he["index"])
        h_progress = (float(he["md"]) - float(np.nanmin(h_axis))) / h_denom
        h_true_tvt = float(np.interp(h_idx, np.arange(len(h_axis), dtype=float), true_tvt)) if true_tvt is not None else np.nan
        for ti, te in t_events.reset_index(drop=True).iterrows():
            tvt = float(te["md"])
            in_band = float(coarse_min) <= tvt <= float(coarse_max)
            t_progress = (tvt - float(coarse_min)) / band_width

            raw_corr = finite_corr(
                window_at(h_z, h_idx, args.window_radius),
                window_at(t_z, int(te["index"]), args.window_radius),
            )
            deriv_corr = finite_corr(
                window_at(h_d, h_idx, args.window_radius),
                window_at(t_d, int(te["index"]), args.window_radius),
            )
            low_corr = finite_corr(
                window_at(h_low, h_idx, args.window_radius),
                window_at(t_low, int(te["index"]), args.window_radius),
            )
            shape_score = float(np.clip(0.45 * (raw_corr + 1) / 2 + 0.35 * (deriv_corr + 1) / 2 + 0.20 * (low_corr + 1) / 2, 0, 1))
            progress_score = float(np.clip(1.0 - abs(h_progress - t_progress), 0.0, 1.0))
            quality = float(
                np.sqrt(max(float(he["confidence"]), 0.0) * max(float(te["confidence"]), 0.0))
                * (1.0 - 0.7 * max(float(he["nan_frac_local"]), float(te["nan_frac_local"])))
                * (1.0 - 0.6 * max(float(he["gap_edge_risk"]), float(te["gap_edge_risk"])))
                * (1.0 - 0.4 * max(float(he["plateau_risk"]), float(te["plateau_risk"])))
            )
            quality = float(np.clip(quality, 0.0, 1.0))
            type_ok = type_compatible(str(he["event_type"]), str(te["event_type"]))
            pol_ok = polarity_compatible(str(he["event_type"]), str(te["event_type"]), float(he["polarity"]), float(te["polarity"]))
            score = float(
                0.34 * quality
                + 0.34 * shape_score
                + 0.18 * progress_score
                + 0.08 * float(type_ok)
                + 0.06 * float(pol_ok)
            )
            is_positive = bool(np.isfinite(h_true_tvt) and abs(tvt - h_true_tvt) <= float(args.positive_tvt_tol))
            rows.append(
                {
                    "case_id": case_id,
                    "h_event_id": int(hi),
                    "t_event_id": int(ti),
                    "h_index": h_idx,
                    "h_md": float(he["md"]),
                    "t_index": int(te["index"]),
                    "t_tvt": tvt,
                    "true_tvt_at_h": h_true_tvt,
                    "abs_tvt_error": abs(tvt - h_true_tvt) if np.isfinite(h_true_tvt) else np.nan,
                    "is_positive": is_positive,
                    "coarse_min": float(coarse_min),
                    "coarse_max": float(coarse_max),
                    "in_coarse_band": bool(in_band),
                    "h_event_type": str(he["event_type"]),
                    "t_event_type": str(te["event_type"]),
                    "type_compatible": bool(type_ok),
                    "polarity_compatible": bool(pol_ok),
                    "h_confidence": float(he["confidence"]),
                    "t_confidence": float(te["confidence"]),
                    "quality_score": quality,
                    "raw_corr": raw_corr,
                    "deriv_corr": deriv_corr,
                    "low_corr": low_corr,
                    "shape_score": shape_score,
                    "progress_score": progress_score,
                    "h_nan_frac": float(he["nan_frac_local"]),
                    "t_nan_frac": float(te["nan_frac_local"]),
                    "h_gap_edge": float(he["gap_edge_risk"]),
                    "t_gap_edge": float(te["gap_edge_risk"]),
                    "h_plateau": float(he["plateau_risk"]),
                    "t_plateau": float(te["plateau_risk"]),
                    "score": score,
                }
            )
    return pd.DataFrame(rows)


def apply_stage_filter(df: pd.DataFrame, stage: str, args: argparse.Namespace) -> pd.Series:
    if len(df) == 0:
        return pd.Series([], dtype=bool)
    keep = pd.Series(True, index=df.index)
    if stage == "all_pairs":
        return keep
    if stage == "coarse_band":
        return df["in_coarse_band"].astype(bool)
    if stage == "quality":
        return (
            df["in_coarse_band"].astype(bool)
            & (df["h_confidence"] >= args.filter_h_conf)
            & (df["t_confidence"] >= args.filter_t_conf)
            & (df[["h_nan_frac", "t_nan_frac"]].max(axis=1) <= args.filter_max_nan)
            & (df[["h_gap_edge", "t_gap_edge"]].max(axis=1) <= args.filter_max_gap)
            & (df[["h_plateau", "t_plateau"]].max(axis=1) <= args.filter_max_plateau)
        )
    if stage == "type_polarity":
        return apply_stage_filter(df, "quality", args) & df["type_compatible"].astype(bool) & df["polarity_compatible"].astype(bool)
    if stage == "window_shape":
        return (
            apply_stage_filter(df, "type_polarity", args)
            & (df["shape_score"] >= args.filter_shape_score)
            & (df["deriv_corr"] >= args.filter_deriv_corr)
        )
    if stage == "progress":
        return apply_stage_filter(df, "window_shape", args) & (df["progress_score"] >= args.filter_progress_score)
    if stage == "topk_per_event":
        base = df[apply_stage_filter(df, "progress", args)].copy()
        keep = pd.Series(False, index=df.index)
        if len(base):
            ranks = base.groupby(["case_id", "h_event_id"])["score"].rank(method="first", ascending=False)
            keep.loc[base.index[ranks <= int(args.topk_per_h_event)]] = True
        return keep
    if stage == "sequence_chain":
        return sequence_chain_filter(df, args)
    raise ValueError(f"unknown stage: {stage}")


def sequence_chain_filter(df: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    keep = pd.Series(False, index=df.index)
    if len(df) == 0:
        return keep

    base_mask = apply_stage_filter(df, "type_polarity", args) & (df["shape_score"] >= args.sequence_min_shape_score)
    base = df[base_mask].copy()
    if len(base) == 0:
        return keep

    for _, g in base.groupby("case_id", sort=False):
        best_score = -np.inf
        best_path: list[int] = []
        for orientation in (1.0, -1.0):
            gg = g.sort_values(["h_event_id", "t_tvt"], ascending=[True, orientation > 0]).copy()
            idx = gg.index.to_numpy()
            h = gg["h_event_id"].to_numpy(int)
            h_md = gg["h_md"].to_numpy(float)
            t = gg["t_tvt"].to_numpy(float)
            score = gg["score"].to_numpy(float)
            h_range = max(float(np.nanmax(h_md) - np.nanmin(h_md)), 1.0)
            t_range = max(float(np.nanmax(t) - np.nanmin(t)), 1.0)

            n = len(gg)
            dp = np.full(n, -np.inf, dtype=float)
            prev = np.full(n, -1, dtype=int)
            for i in range(n):
                dp[i] = score[i]
                for j in range(i):
                    if h[i] <= h[j]:
                        continue
                    dt_signed = orientation * (t[i] - t[j])
                    if dt_signed <= float(args.sequence_min_tvt_step):
                        continue
                    dh_norm = max((h_md[i] - h_md[j]) / h_range, 1e-6)
                    dt_norm = max(dt_signed / t_range, 1e-6)
                    spacing = float(np.exp(-0.5 * ((dh_norm - dt_norm) / max(args.sequence_spacing_sigma, 1e-6)) ** 2))
                    transition_bonus = float(args.sequence_transition_weight) * spacing
                    candidate = dp[j] + score[i] + transition_bonus
                    if candidate > dp[i]:
                        dp[i] = candidate
                        prev[i] = j

            if n == 0:
                continue
            end = int(np.nanargmax(dp))
            path = []
            cur = end
            while cur >= 0:
                path.append(int(idx[cur]))
                cur = int(prev[cur])
            path.reverse()
            path_score = float(dp[end]) + float(args.sequence_length_bonus) * len(path)
            if path_score > best_score:
                best_score = path_score
                best_path = path

        if best_path:
            keep.loc[best_path] = True
    return keep


def summarize_stage(df: pd.DataFrame, stage: str, keep: pd.Series) -> dict:
    kept = df[keep].copy()
    total_pos = int(df["is_positive"].sum()) if "is_positive" in df.columns else 0
    kept_pos = int(kept["is_positive"].sum()) if "is_positive" in kept.columns and len(kept) else 0
    total_h_pos = df.loc[df["is_positive"], ["case_id", "h_event_id"]].drop_duplicates() if "is_positive" in df.columns else pd.DataFrame()
    kept_h_pos = kept.loc[kept["is_positive"], ["case_id", "h_event_id"]].drop_duplicates() if "is_positive" in kept.columns and len(kept) else pd.DataFrame()

    top1_ok = np.nan
    top1_n = 0
    if len(kept) and "is_positive" in kept.columns:
        top = kept.sort_values("score", ascending=False).groupby(["case_id", "h_event_id"], as_index=False).head(1)
        top1_n = int(len(top))
        top1_ok = float(top["is_positive"].mean()) if len(top) else np.nan

    return {
        "stage": stage,
        "n_pairs": int(len(kept)),
        "n_positive_pairs": kept_pos,
        "pair_precision": float(kept_pos / max(len(kept), 1)),
        "pair_recall": float(kept_pos / max(total_pos, 1)) if total_pos else np.nan,
        "h_event_positive_coverage": float(len(kept_h_pos) / max(len(total_h_pos), 1)) if len(total_h_pos) else np.nan,
        "top1_accuracy": top1_ok,
        "top1_n_events": top1_n,
        "mean_score": float(kept["score"].mean()) if len(kept) else np.nan,
    }


def evaluate_cascade(pairs: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    stages = [
        "all_pairs",
        "coarse_band",
        "quality",
        "type_polarity",
        "window_shape",
        "progress",
        "topk_per_event",
        "sequence_chain",
    ]
    rows = []
    for stage in stages:
        rows.append(summarize_stage(pairs, stage, apply_stage_filter(pairs, stage, args)))
    return pd.DataFrame(rows)


def plot_synthetic_case(case: SyntheticAlignmentCase, h_events: pd.DataFrame, t_events: pd.DataFrame, pairs: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=False)
    ax[0].plot(case.tvt_grid, case.typewell_gr, color="tab:blue", lw=1.0)
    ax[0].axvspan(case.coarse_min, case.coarse_max, color="tab:orange", alpha=0.12, label="coarse band")
    if len(t_events):
        ax[0].scatter(t_events["md"], np.interp(t_events["md"], case.tvt_grid, case.typewell_gr), c="tab:red", s=18, label="typewell events")
    ax[0].set_ylabel("Typewell GR")
    ax[0].legend(loc="upper right")

    ax[1].plot(case.md, case.horizontal_gr, color="0.35", lw=0.9)
    if len(h_events):
        ax[1].scatter(h_events["md"], np.interp(h_events["md"], case.md, interpolate_internal(case.horizontal_gr).imputed), c="tab:red", s=18)
    ax[1].set_ylabel("Horizontal GR")

    ax[2].plot(case.md, case.true_tvt, color="tab:green", lw=1.2, label="true TVT path")
    if len(pairs):
        top = pairs[pairs["stage_final"]].sort_values("score", ascending=False).groupby("h_event_id", as_index=False).head(1)
        ax[2].scatter(top["h_md"], top["t_tvt"], c=np.where(top["is_positive"], "tab:green", "tab:red"), s=24, label="top filtered pair")
    ax[2].set_xlabel("MD")
    ax[2].set_ylabel("TVT")
    ax[2].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def process_synthetic_case(case_id: int, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(args.seed) + 1009 * int(case_id))
    case = make_synthetic_case(args, case_id, rng)
    h_events, _, t_events, _ = detect_case_events(case.horizontal_gr, case.md, case.typewell_gr, case.tvt_grid, args)
    pairs = build_pair_table(
        case_id=case.case_id,
        h_events=h_events,
        t_events=t_events,
        h_signal=case.horizontal_gr,
        t_signal=case.typewell_gr,
        h_axis=case.md,
        t_axis=case.tvt_grid,
        coarse_min=case.coarse_min,
        coarse_max=case.coarse_max,
        args=args,
        true_tvt=case.true_tvt,
    )
    if len(pairs):
        final_keep = apply_stage_filter(pairs, "sequence_chain", args)
        pairs["stage_final"] = final_keep
    metrics = evaluate_cascade(pairs, args) if len(pairs) else pd.DataFrame()
    if len(metrics):
        metrics.insert(0, "case_id", case_id)
    if case_id < args.save_plots:
        plot_synthetic_case(case, h_events, t_events, pairs, args.out_dir / "plots" / f"synthetic_case_{case_id:03d}.png")
    return pairs, metrics


def run_synthetic(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "plots").mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_synthetic_case)(case_id, args) for case_id in range(int(args.n_cases))
    )
    pair_frames = [p for p, _ in results if len(p)]
    metric_frames = [m for _, m in results if len(m)]
    pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    per_case = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    if len(pairs):
        write_table(pairs, args.out_dir / f"synthetic_pair_candidates.{args.pair_format}")
    if len(per_case):
        per_case.to_csv(args.out_dir / "synthetic_cascade_metrics_by_case.csv", index=False)
        summary = (
            per_case.groupby("stage", as_index=False)
            .agg(
                n_pairs=("n_pairs", "mean"),
                pair_precision=("pair_precision", "mean"),
                pair_recall=("pair_recall", "mean"),
                h_event_positive_coverage=("h_event_positive_coverage", "mean"),
                top1_accuracy=("top1_accuracy", "mean"),
                top1_n_events=("top1_n_events", "mean"),
                mean_score=("mean_score", "mean"),
            )
            .reset_index(drop=True)
        )
    else:
        summary = pd.DataFrame()
    summary.to_csv(args.out_dir / "synthetic_cascade_summary.csv", index=False)
    payload = {"mode": "synthetic", "n_cases": int(args.n_cases), "summary": summary.to_dict(orient="records")}
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


def coarse_band_from_visible(h: pd.DataFrame, tw: pd.DataFrame, args: argparse.Namespace) -> tuple[float, float]:
    if "TVT_input" not in h.columns or h["TVT_input"].notna().sum() == 0:
        return float(tw["TVT"].min()), float(tw["TVT"].max())
    anchor = float(h.loc[h["TVT_input"].notna(), "TVT_input"].iloc[-1])
    return max(float(tw["TVT"].min()), anchor - args.real_coarse_half_width), min(float(tw["TVT"].max()), anchor + args.real_coarse_half_width)


def process_real_well(well_id: str, split: str, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = load_horizontal_well(args.data_root / split / f"{well_id}__horizontal_well.csv")
    tw = load_typewell(args.data_root / split / f"{well_id}__typewell.csv")
    if not {"MD", "GR"}.issubset(h.columns) or not {"TVT", "GR"}.issubset(tw.columns):
        return pd.DataFrame(), pd.DataFrame()
    coarse_min, coarse_max = coarse_band_from_visible(h, tw, args)
    h_events, _, t_events, _ = detect_case_events(
        h["GR"].to_numpy(float),
        h["MD"].to_numpy(float),
        tw["GR"].to_numpy(float),
        tw["TVT"].to_numpy(float),
        args,
    )
    true_tvt = h["TVT"].to_numpy(float) if "TVT" in h.columns else None
    pairs = build_pair_table(
        case_id=well_id,
        h_events=h_events,
        t_events=t_events,
        h_signal=h["GR"].to_numpy(float),
        t_signal=tw["GR"].to_numpy(float),
        h_axis=h["MD"].to_numpy(float),
        t_axis=tw["TVT"].to_numpy(float),
        coarse_min=coarse_min,
        coarse_max=coarse_max,
        args=args,
        true_tvt=true_tvt,
    )
    if len(pairs):
        pairs.insert(0, "well_id", well_id)
        pairs.insert(1, "split", split)
        pairs["stage_final"] = apply_stage_filter(pairs, "sequence_chain", args)
    metrics = evaluate_cascade(pairs, args) if len(pairs) and true_tvt is not None else pd.DataFrame()
    if len(metrics):
        metrics.insert(0, "well_id", well_id)
        metrics.insert(1, "split", split)
    return pairs, metrics


def run_real(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wells = discover_wells(args.data_root, args.split)
    if args.max_wells > 0:
        wells = wells[: args.max_wells]
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_real_well)(wp.well_id, args.split, args) for wp in wells
    )
    pair_frames = [p for p, _ in results if len(p)]
    metric_frames = [m for _, m in results if len(m)]
    pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    if len(pairs):
        write_table(pairs, args.out_dir / f"real_pair_candidates.{args.pair_format}")
    if len(metrics):
        metrics.to_csv(args.out_dir / "real_cascade_metrics_by_well.csv", index=False)
        summary = metrics.groupby("stage", as_index=False).agg(
            n_pairs=("n_pairs", "mean"),
            pair_precision=("pair_precision", "mean"),
            pair_recall=("pair_recall", "mean"),
            h_event_positive_coverage=("h_event_positive_coverage", "mean"),
            top1_accuracy=("top1_accuracy", "mean"),
            top1_n_events=("top1_n_events", "mean"),
            mean_score=("mean_score", "mean"),
        )
    else:
        summary = pd.DataFrame(
            {
                "note": [
                    "No labeled metrics available. This is expected for test split without TVT."
                    if args.split == "test"
                    else "No metrics generated."
                ]
            }
        )
    summary.to_csv(args.out_dir / "real_cascade_summary.csv", index=False)
    payload = {"mode": "real", "split": args.split, "n_wells": int(len(wells)), "summary": summary.to_dict(orient="records")}
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out-dir", type=Path, default=CFG.OUTPUT_DIR / "event_correspondence_filter_cascade")
    ap.add_argument("--seed", type=int, default=CFG.SEED)
    ap.add_argument("--jobs", type=int, default=1)

    ap.add_argument("--n-cases", type=int, default=80)
    ap.add_argument("--n-md", type=int, default=650)
    ap.add_argument("--n-tvt", type=int, default=900)
    ap.add_argument("--min-typewell-events", type=int, default=7)
    ap.add_argument("--max-typewell-events", type=int, default=15)
    ap.add_argument("--tvt-span-min", type=float, default=180.0)
    ap.add_argument("--tvt-span-max", type=float, default=420.0)
    ap.add_argument("--coarse-pad", type=float, default=80.0)
    ap.add_argument("--horizontal-noise", type=float, default=7.0)
    ap.add_argument("--lowfreq-noise", type=float, default=8.0)
    ap.add_argument("--gr-scale-min", type=float, default=0.85)
    ap.add_argument("--gr-scale-max", type=float, default=1.20)
    ap.add_argument("--missing-case-prob", type=float, default=0.45)
    ap.add_argument("--max-missing-gaps", type=int, default=3)
    ap.add_argument("--missing-len-min", type=int, default=25)
    ap.add_argument("--missing-len-max", type=int, default=90)
    ap.add_argument("--plateau-case-prob", type=float, default=0.25)
    ap.add_argument("--positive-tvt-tol", type=float, default=14.0)

    ap.add_argument("--h-min-distance", type=int, default=24)
    ap.add_argument("--h-max-events", type=int, default=18)
    ap.add_argument("--h-min-confidence", type=float, default=0.20)
    ap.add_argument("--t-min-distance", type=int, default=18)
    ap.add_argument("--t-max-events", type=int, default=36)
    ap.add_argument("--t-min-confidence", type=float, default=0.18)
    ap.add_argument("--window-radius", type=int, default=22)

    ap.add_argument("--filter-h-conf", type=float, default=0.20)
    ap.add_argument("--filter-t-conf", type=float, default=0.18)
    ap.add_argument("--filter-max-nan", type=float, default=0.35)
    ap.add_argument("--filter-max-gap", type=float, default=0.30)
    ap.add_argument("--filter-max-plateau", type=float, default=0.85)
    ap.add_argument("--filter-shape-score", type=float, default=0.55)
    ap.add_argument("--filter-deriv-corr", type=float, default=-0.10)
    ap.add_argument("--filter-progress-score", type=float, default=0.40)
    ap.add_argument("--topk-per-h-event", type=int, default=3)
    ap.add_argument("--sequence-min-shape-score", type=float, default=0.48)
    ap.add_argument("--sequence-min-tvt-step", type=float, default=4.0)
    ap.add_argument("--sequence-spacing-sigma", type=float, default=0.28)
    ap.add_argument("--sequence-transition-weight", type=float, default=0.18)
    ap.add_argument("--sequence-length-bonus", type=float, default=0.04)

    ap.add_argument("--max-wells", type=int, default=40)
    ap.add_argument("--real-coarse-half-width", type=float, default=220.0)
    ap.add_argument("--save-plots", type=int, default=6)
    ap.add_argument("--pair-format", choices=["csv", "npz"], default="csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "synthetic":
        run_synthetic(args)
    else:
        run_real(args)


if __name__ == "__main__":
    main()
