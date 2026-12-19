#!/usr/bin/env python3
"""Audit whether local GR-amplitude extrema indicate TVT rises and falls.

This focuses on the visual hypothesis:

    peaks/troughs in local GR amplitude mark upward/downward TVT phases
    or TVT turning points.

It is deliberately event based.  For each well and each GR-amplitude scale:

* compute local GR amplitude = q_high(GR_smooth) - q_low(GR_smooth);
* smooth the amplitude curve;
* detect amplitude peaks and troughs with spacing/prominence filters;
* compare amplitude derivative sign with signed dTVT/dMD;
* compare trough->peak and peak->trough segments against signed TVT change;
* measure distance from amplitude extrema to TVT turning points.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tvt_hypothesis_bundle_real import Config as BundleConfig
from run_tvt_hypothesis_bundle_real import load_case


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/local_gr_amplitude_extrema_tvt_direction"
    jobs: int = 8
    max_wells: int = 0
    md_stride: int = 4
    typewell_step_ft: float = 4.0
    smooth_gr_md_ft: float = 32.0
    amp_windows_md_ft: str = "160,320,640"
    amp_smooth_md_ft: float = 240.0
    q_low: float = 0.10
    q_high: float = 0.90
    min_event_spacing_md_ft: float = 300.0
    min_prominence_frac: float = 0.20
    tvt_velocity_eps: float = 0.002
    turn_match_tolerance_md_ft: float = 400.0
    plot_examples: int = 18
    seed: int = 42


def parse_windows(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def discover_npz(data_dir: Path, max_wells: int) -> list[Path]:
    files = sorted(data_dir.glob("*.npz"))
    if int(max_wells) > 0:
        files = files[: int(max_wells)]
    return files


def fill_by_axis(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(axis) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros(len(axis), dtype=np.float32)
    if ok.sum() == 1:
        return np.full(len(axis), float(y[ok][0]), dtype=np.float32)
    order = np.argsort(axis[ok])
    xp = axis[ok][order]
    fp = y[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-9]
    xp = xp[keep]
    fp = fp[keep]
    return np.interp(axis, xp, fp, left=fp[0], right=fp[-1]).astype(np.float32)


def median_step(md: np.ndarray) -> float:
    d = np.diff(np.asarray(md, dtype=float))
    d = d[np.isfinite(d) & (d > 0)]
    return max(float(np.nanmedian(d)), 1e-6) if len(d) else 1.0


def rows_for_md(md: np.ndarray, width_md_ft: float) -> int:
    rows = max(3, int(round(float(width_md_ft) / median_step(md))))
    if rows % 2 == 0:
        rows += 1
    return rows


def rolling_mean(x: np.ndarray, rows: int) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return pd.Series(x).rolling(rows, center=True, min_periods=max(2, rows // 5)).mean().bfill().ffill().to_numpy(float)


def rolling_quantile(x: np.ndarray, rows: int, q: float) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return pd.Series(x).rolling(rows, center=True, min_periods=max(2, rows // 5)).quantile(q).bfill().ffill().to_numpy(float)


def gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = fill_by_axis(x, y)
    if len(y) < 3:
        return np.zeros(len(y), dtype=np.float32)
    return np.gradient(y, x).astype(np.float32)


def rmse(err: np.ndarray) -> float:
    err = np.asarray(err, dtype=float)
    m = np.isfinite(err)
    if m.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean(err[m] ** 2)))


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 8:
        return float("nan")
    xs = x[m]
    ys = y[m]
    if np.nanstd(xs) < 1e-10 or np.nanstd(ys) < 1e-10:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def sign_class(x: np.ndarray, eps: float) -> np.ndarray:
    return np.where(x > eps, 1, np.where(x < -eps, -1, 0))


def event_candidates(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    dy = np.diff(y)
    s = sign_class(dy, 1e-12)
    # Fill zero derivative signs to avoid missing broad flat extrema.
    for i in range(1, len(s)):
        if s[i] == 0:
            s[i] = s[i - 1]
    for i in range(len(s) - 2, -1, -1):
        if s[i] == 0:
            s[i] = s[i + 1]
    peaks = np.flatnonzero((s[:-1] > 0) & (s[1:] < 0)) + 1
    troughs = np.flatnonzero((s[:-1] < 0) & (s[1:] > 0)) + 1
    return peaks.astype(int), troughs.astype(int)


def filter_events(md: np.ndarray, y: np.ndarray, peaks: np.ndarray, troughs: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    events = [(int(i), "peak") for i in peaks] + [(int(i), "trough") for i in troughs]
    events.sort(key=lambda x: x[0])
    if not events:
        return peaks[:0], troughs[:0]
    y_range = max(float(np.nanpercentile(y, 95) - np.nanpercentile(y, 5)), 1e-6)
    min_prom = float(cfg.min_prominence_frac) * y_range
    min_spacing = float(cfg.min_event_spacing_md_ft)
    kept: list[tuple[int, str]] = []
    last_md = -np.inf
    for pos, kind in events:
        left = max(0, pos - rows_for_md(md, min_spacing))
        right = min(len(y), pos + rows_for_md(md, min_spacing) + 1)
        if kind == "peak":
            prom = float(y[pos] - np.nanmin(y[left:right]))
        else:
            prom = float(np.nanmax(y[left:right]) - y[pos])
        if prom < min_prom:
            continue
        if kept and float(md[pos] - last_md) < min_spacing:
            prev_pos, prev_kind = kept[-1]
            prev_score = abs(float(y[prev_pos] - np.nanmedian(y)))
            cur_score = abs(float(y[pos] - np.nanmedian(y)))
            if cur_score > prev_score:
                kept[-1] = (pos, kind)
                last_md = float(md[pos])
            continue
        kept.append((pos, kind))
        last_md = float(md[pos])
    p = np.asarray([i for i, k in kept if k == "peak"], dtype=int)
    t = np.asarray([i for i, k in kept if k == "trough"], dtype=int)
    return p, t


def tvt_turning_points(md: np.ndarray, delta: np.ndarray, hidden: np.ndarray, cfg: Config) -> np.ndarray:
    v = gradient(delta, md)
    idx = np.flatnonzero(hidden)
    if len(idx) < 3:
        return np.asarray([], dtype=int)
    s = sign_class(v[idx], float(cfg.tvt_velocity_eps))
    keep = s != 0
    idx = idx[keep]
    s = s[keep]
    if len(idx) < 3:
        return np.asarray([], dtype=int)
    turns = np.flatnonzero(s[1:] != s[:-1]) + 1
    return idx[turns].astype(int)


def nearest_distance_md(md: np.ndarray, positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(positions) == 0 or len(targets) == 0:
        return np.full(len(positions), np.nan, dtype=float)
    target_md = md[targets]
    out = []
    for p in positions:
        out.append(float(np.nanmin(np.abs(target_md - md[p]))))
    return np.asarray(out, dtype=float)


def segment_rows(
    well: str,
    md: np.ndarray,
    amp: np.ndarray,
    delta: np.ndarray,
    events: list[tuple[int, str]],
    scale: int,
    cfg: Config,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (i0, k0), (i1, k1) in zip(events[:-1], events[1:]):
        if i1 <= i0:
            continue
        d_amp = float(amp[i1] - amp[i0])
        d_tvt = float(delta[i1] - delta[i0])
        expected = 1 if d_amp > 0 else -1 if d_amp < 0 else 0
        actual = 1 if d_tvt > 0 else -1 if d_tvt < 0 else 0
        rows.append(
            {
                "well": well,
                "scale_md_ft": scale,
                "event0": k0,
                "event1": k1,
                "md0": float(md[i0]),
                "md1": float(md[i1]),
                "segment_md": float(md[i1] - md[i0]),
                "d_amp": d_amp,
                "d_tvt": d_tvt,
                "abs_d_tvt": abs(d_tvt),
                "amp_direction": expected,
                "tvt_direction": actual,
                "direction_match_raw": int(expected == actual and expected != 0),
                "direction_match_inverse": int(expected == -actual and expected != 0 and actual != 0),
            }
        )
    return rows


def process_file(path: str, cfg_dict: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        bcfg = BundleConfig(data_dir=cfg.data_dir, md_stride=cfg.md_stride, typewell_step_ft=cfg.typewell_step_ft)
        well, _ = load_case(Path(path), bcfg)
        md = np.asarray(well.md, dtype=float)
        gr = fill_by_axis(md, well.gr)
        tvt = fill_by_axis(md, well.tvt_true)
        anchor = int(well.anchor_index)
        anchor_tvt = float(well.tvt_input[anchor])
        hidden = (~well.observed_mask) & (np.arange(len(md)) > anchor)
        if hidden.sum() < 30:
            return [], [], None, "not enough hidden rows"
        delta = tvt - anchor_tvt
        tvt_velocity = gradient(delta, md)
        gr_smooth = rolling_mean(gr, rows_for_md(md, cfg.smooth_gr_md_ft))
        turns = tvt_turning_points(md, delta, hidden, cfg)
        summary_rows: list[dict[str, Any]] = []
        segment_out: list[dict[str, Any]] = []
        case: dict[str, Any] | None = None
        for scale in parse_windows(cfg.amp_windows_md_ft):
            scale_int = int(scale)
            rows = rows_for_md(md, scale)
            amp = rolling_quantile(gr_smooth, rows, cfg.q_high) - rolling_quantile(gr_smooth, rows, cfg.q_low)
            amp_smooth = rolling_mean(amp, rows_for_md(md, cfg.amp_smooth_md_ft))
            d_amp = gradient(amp_smooth, md)
            peaks, troughs = event_candidates(amp_smooth)
            event_mask = hidden.copy()
            peaks = peaks[event_mask[peaks]]
            troughs = troughs[event_mask[troughs]]
            peaks, troughs = filter_events(md, amp_smooth, peaks, troughs, cfg)
            events = [(int(i), "peak") for i in peaks] + [(int(i), "trough") for i in troughs]
            events.sort(key=lambda x: x[0])
            all_events = np.asarray([i for i, _ in events], dtype=int)
            dist_to_turn = nearest_distance_md(md, all_events, turns)

            d_amp_sign = sign_class(d_amp[hidden], np.nanpercentile(np.abs(d_amp[hidden]), 35))
            tvt_sign = sign_class(tvt_velocity[hidden], float(cfg.tvt_velocity_eps))
            valid = (d_amp_sign != 0) & (tvt_sign != 0)
            raw_match = float(np.mean(d_amp_sign[valid] == tvt_sign[valid])) if valid.any() else np.nan
            inverse_match = float(np.mean(d_amp_sign[valid] == -tvt_sign[valid])) if valid.any() else np.nan
            segment_out.extend(segment_rows(well.name, md, amp_smooth, delta, events, scale_int, cfg))
            summary_rows.append(
                {
                    "well": well.name,
                    "scale_md_ft": scale_int,
                    "n_hidden": int(hidden.sum()),
                    "h0_rmse": rmse(delta[hidden]),
                    "delta_p95_abs": float(np.nanpercentile(np.abs(delta[hidden]), 95)),
                    "n_amp_peaks": int(len(peaks)),
                    "n_amp_troughs": int(len(troughs)),
                    "n_tvt_turns": int(len(turns)),
                    "amp_event_count": int(len(all_events)),
                    "median_event_to_tvt_turn_md": float(np.nanmedian(dist_to_turn)) if len(dist_to_turn) else np.nan,
                    "frac_events_within_turn_tolerance": float(np.nanmean(dist_to_turn <= float(cfg.turn_match_tolerance_md_ft))) if len(dist_to_turn) else np.nan,
                    "corr_amp_tvt_delta": corr(amp_smooth[hidden], delta[hidden]),
                    "corr_amp_abs_delta": corr(amp_smooth[hidden], np.abs(delta[hidden])),
                    "corr_damp_tvt_velocity": corr(d_amp[hidden], tvt_velocity[hidden]),
                    "direction_match_raw_point": raw_match,
                    "direction_match_inverse_point": inverse_match,
                    "amp_range": float(np.nanpercentile(amp_smooth[hidden], 95) - np.nanpercentile(amp_smooth[hidden], 5)),
                }
            )
            if case is None and scale_int == 320:
                case = {
                    "well": well.name,
                    "md": md.astype(np.float32),
                    "gr": gr.astype(np.float32),
                    "gr_smooth": gr_smooth.astype(np.float32),
                    "delta": delta.astype(np.float32),
                    "tvt_velocity": tvt_velocity.astype(np.float32),
                    "amp": amp_smooth.astype(np.float32),
                    "d_amp": d_amp.astype(np.float32),
                    "hidden": hidden,
                    "anchor": anchor,
                    "peaks": peaks.astype(np.int32),
                    "troughs": troughs.astype(np.int32),
                    "turns": turns.astype(np.int32),
                    "h0_rmse": rmse(delta[hidden]),
                }
        return summary_rows, segment_out, case, None
    except Exception:
        return [], [], None, traceback.format_exc()


def plot_case(case: dict[str, Any], out_path: Path) -> None:
    md = case["md"]
    hidden = case["hidden"]
    anchor = int(case["anchor"])
    peaks = case["peaks"]
    troughs = case["troughs"]
    turns = case["turns"]
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["gr"], color="0.65", lw=0.45, label="GR raw")
    axes[0].plot(md, case["gr_smooth"], color="black", lw=0.9, label="GR smooth")
    axes[0].axvline(md[anchor], color="tab:green", lw=1)
    axes[0].fill_between(md, np.nanmin(case["gr"]), np.nanmax(case["gr"]), where=hidden, color="tab:orange", alpha=0.05)
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("GR")

    axes[1].plot(md, case["amp"], color="tab:purple", lw=1.1, label="local GR amplitude")
    axes[1].scatter(md[peaks], case["amp"][peaks], color="tab:red", s=28, label="amp peaks")
    axes[1].scatter(md[troughs], case["amp"][troughs], color="tab:blue", s=28, label="amp troughs")
    for t in turns:
        axes[1].axvline(md[t], color="0.25", lw=0.6, ls="--", alpha=0.45)
    axes[1].axvline(md[anchor], color="tab:green", lw=1)
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("Amplitude")

    axes[2].plot(md, case["delta"], color="black", lw=1.0, label="TVT-anchor")
    axes[2].scatter(md[peaks], case["delta"][peaks], color="tab:red", s=22)
    axes[2].scatter(md[troughs], case["delta"][troughs], color="tab:blue", s=22)
    for t in turns:
        axes[2].axvline(md[t], color="0.25", lw=0.6, ls="--", alpha=0.45)
    axes[2].axhline(0, color="0.3", lw=0.8)
    axes[2].axvline(md[anchor], color="tab:green", lw=1)
    axes[2].legend(fontsize=8)
    axes[2].set_ylabel("Delta TVT")

    axes[3].plot(md, case["d_amp"], color="tab:purple", lw=0.85, label="d amplitude / dMD")
    axes[3].plot(md, case["tvt_velocity"], color="black", lw=0.85, label="dTVT / dMD")
    axes[3].axhline(0, color="0.3", lw=0.8)
    axes[3].axvline(md[anchor], color="tab:green", lw=1)
    axes[3].legend(fontsize=8)
    axes[3].set_ylabel("Derivatives")
    axes[3].set_xlabel("MD")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle(f"{case['well']} | amp extrema vs TVT direction | H0 RMSE={case['h0_rmse']:.2f}")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_global(summary: pd.DataFrame, segments: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    for scale, g in summary.groupby("scale_md_ft"):
        axes[0, 0].scatter(g["corr_damp_tvt_velocity"], g["h0_rmse"], s=10, alpha=0.35, label=str(scale))
        axes[0, 1].scatter(g["direction_match_raw_point"], g["h0_rmse"], s=10, alpha=0.35)
        axes[0, 2].scatter(g["median_event_to_tvt_turn_md"], g["h0_rmse"], s=10, alpha=0.35)
        axes[1, 0].scatter(g["amp_event_count"], g["n_tvt_turns"], s=10, alpha=0.35)
        axes[1, 1].scatter(g["corr_amp_tvt_delta"], g["h0_rmse"], s=10, alpha=0.35)
        axes[1, 2].scatter(g["corr_amp_abs_delta"], g["h0_rmse"], s=10, alpha=0.35)
    labels = [
        ("corr(dAmp, dTVT/dMD)", "H0 RMSE"),
        ("point sign match dAmp vs dTVT", "H0 RMSE"),
        ("event distance to nearest TVT turn (MD)", "H0 RMSE"),
        ("# amplitude events", "# TVT turns"),
        ("corr(Amp, TVT-anchor)", "H0 RMSE"),
        ("corr(Amp, |TVT-anchor|)", "H0 RMSE"),
    ]
    for ax, (xlab, ylab) in zip(axes.ravel(), labels):
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(title="scale", fontsize=8)
    path = out_dir / "amplitude_extrema_global_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    if not segments.empty:
        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        seg = segments.groupby("scale_md_ft")[["direction_match_raw", "direction_match_inverse"]].mean().reset_index()
        x = np.arange(len(seg))
        ax.bar(x - 0.18, seg["direction_match_raw"], width=0.36, label="raw same direction")
        ax.bar(x + 0.18, seg["direction_match_inverse"], width=0.36, label="inverse direction")
        ax.set_xticks(x)
        ax.set_xticklabels(seg["scale_md_ft"].astype(str))
        ax.set_xlabel("Amplitude scale MD ft")
        ax.set_ylabel("Segment direction match rate")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        path = out_dir / "segment_direction_match_by_scale.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def summarize(summary: pd.DataFrame, segments: pd.DataFrame, figures: list[Path], out_dir: Path, cfg: Config, errors: dict[str, str]) -> None:
    summary.to_csv(out_dir / "amplitude_extrema_well_scale_metrics.csv", index=False)
    segments.to_csv(out_dir / "amplitude_extrema_segments.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    by_scale = (
        summary.groupby("scale_md_ft")
        .agg(
            n=("well", "size"),
            median_corr_damp_tvt_velocity=("corr_damp_tvt_velocity", "median"),
            median_abs_corr_damp_tvt_velocity=("corr_damp_tvt_velocity", lambda s: float(np.nanmedian(np.abs(s)))),
            median_direction_match_raw_point=("direction_match_raw_point", "median"),
            median_direction_match_inverse_point=("direction_match_inverse_point", "median"),
            median_event_to_tvt_turn_md=("median_event_to_tvt_turn_md", "median"),
            median_frac_events_near_turn=("frac_events_within_turn_tolerance", "median"),
            median_corr_amp_tvt_delta=("corr_amp_tvt_delta", "median"),
            median_abs_corr_amp_tvt_delta=("corr_amp_tvt_delta", lambda s: float(np.nanmedian(np.abs(s)))),
        )
        .reset_index()
    )
    if segments.empty:
        segment_scale = pd.DataFrame()
    else:
        segment_scale = (
            segments.groupby("scale_md_ft")
            .agg(
                n_segments=("well", "size"),
                raw_direction_match=("direction_match_raw", "mean"),
                inverse_direction_match=("direction_match_inverse", "mean"),
                median_abs_d_tvt=("abs_d_tvt", "median"),
            )
            .reset_index()
        )
    by_scale.to_csv(out_dir / "amplitude_extrema_by_scale.csv", index=False)
    segment_scale.to_csv(out_dir / "amplitude_extrema_segment_by_scale.csv", index=False)
    summary_json = {
        "config": asdict(cfg),
        "n_well_scale_rows": int(len(summary)),
        "n_segment_rows": int(len(segments)),
        "errors": int(len(errors)),
        "by_scale": by_scale.to_dict(orient="records"),
        "segment_by_scale": segment_scale.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    lines = [
        "# Local GR Amplitude Extrema vs TVT Direction",
        "",
        "This audit tests whether peaks/troughs in local GR amplitude indicate TVT rises, falls, or turning points.",
        "",
        "## By Scale",
        "",
        "```csv",
        by_scale.to_csv(index=False),
        "```",
        "",
        "## Segment Direction Matches",
        "",
        "```csv",
        segment_scale.to_csv(index=False),
        "```",
        "",
        "## Strongest |corr(dAmp, dTVT/dMD)| Cases",
        "",
        "```csv",
        summary.assign(abs_corr=lambda d: d["corr_damp_tvt_velocity"].abs())
        .sort_values("abs_corr", ascending=False)
        .head(20)[
            [
                "well",
                "scale_md_ft",
                "h0_rmse",
                "corr_damp_tvt_velocity",
                "direction_match_raw_point",
                "direction_match_inverse_point",
                "median_event_to_tvt_turn_md",
                "n_amp_peaks",
                "n_amp_troughs",
                "n_tvt_turns",
            ]
        ]
        .to_csv(index=False),
        "```",
        "",
        "## Figures",
        "",
    ]
    for p in figures:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = discover_npz(Path(cfg.data_dir), cfg.max_wells)
    summary_rows: list[dict[str, Any]] = []
    segment_rows_out: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, str(path), cfg_dict): path for path in files}
        for n, fut in enumerate(as_completed(futs), 1):
            srows, segs, case, err = fut.result()
            summary_rows.extend(srows)
            segment_rows_out.extend(segs)
            if case is not None:
                cases.append(case)
            if err is not None:
                errors[futs[fut].stem] = err
            if n % 50 == 0:
                print(f"[amp-extrema] {n}/{len(files)} rows={len(summary_rows)} segs={len(segment_rows_out)} errors={len(errors)}", flush=True)
    summary = pd.DataFrame(summary_rows)
    segments = pd.DataFrame(segment_rows_out)
    figures = plot_global(summary, segments, out_dir)
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(exist_ok=True)
    if not summary.empty:
        picks = (
            summary.assign(abs_corr=lambda d: d["corr_damp_tvt_velocity"].abs())
            .sort_values("abs_corr", ascending=False)["well"]
            .drop_duplicates()
            .head(int(cfg.plot_examples))
            .tolist()
        )
    else:
        picks = []
    case_by_well = {str(c["well"]): c for c in cases}
    for well in picks:
        case = case_by_well.get(str(well))
        if case is None:
            continue
        path = plot_dir / f"{well}_amp_extrema_tvt_direction.png"
        plot_case(case, path)
        figures.append(path)
    summarize(summary, segments, figures, out_dir, cfg, errors)
    print((out_dir / "report.md").read_text(encoding="utf-8").split("## Strongest")[0], flush=True)
    print(f"[amp-extrema] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        arg = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(arg, action="store_true" if not v else "store_false")
        else:
            p.add_argument(arg, type=type(v), default=v)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
