#!/usr/bin/env python3
"""Horizontal GR event detector with synthetic validation and real-well QC plots.

This script isolates the current bottleneck:

    Can we detect reliable events in horizontal GR before matching to typewell?

It intentionally does not solve TVT.  It produces candidate event anchors with
QC fields that a later matcher can use or reject.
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
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.config import CFG
from rogii.gr_signal_processing import interpolate_internal, rolling_mean_std
from rogii.io import discover_wells, load_horizontal_well


@dataclass(frozen=True)
class DetectedEvent:
    index: int
    md: float
    event_type: str
    confidence: float
    strength: float
    polarity: float
    width: float
    nan_frac_local: float
    plateau_risk: float
    gap_edge_risk: float
    multiscale_agreement: float
    low_value: float
    score_boundary: float
    score_texture: float


def robust_z(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    out = np.zeros(len(y), dtype=np.float32)
    m = np.isfinite(y)
    if int(m.sum()) < 3:
        return out
    med = float(np.nanmedian(y[m]))
    mad = float(np.nanmedian(np.abs(y[m] - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= eps:
        scale = float(np.nanstd(y[m]))
    if not np.isfinite(scale) or scale <= eps:
        return out
    out[m] = ((y[m] - med) / scale).astype(np.float32)
    return out


def minmax01(x: np.ndarray, qlo: float = 50.0, qhi: float = 98.0) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    lo = float(np.nanpercentile(y, qlo))
    hi = float(np.nanpercentile(y, qhi))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-9:
        return np.zeros(len(y), dtype=np.float32)
    return np.clip((y - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def local_fraction(mask: np.ndarray, radius: int) -> np.ndarray:
    x = np.asarray(mask, dtype=float)
    if len(x) == 0:
        return x
    w = 2 * int(radius) + 1
    kernel = np.ones(w, dtype=float)
    count = np.convolve(np.ones(len(x), dtype=float), kernel, mode="same")
    return (np.convolve(x, kernel, mode="same") / np.maximum(count, 1.0)).astype(np.float32)


def plateau_risk_score(x: np.ndarray, eps_quantile: float = 15.0, radius: int = 8) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    if len(y) < 3:
        return np.zeros(len(y), dtype=np.float32)
    d = np.abs(np.diff(y, prepend=y[0]))
    eps = float(np.nanpercentile(d[np.isfinite(d)], eps_quantile)) if np.isfinite(d).any() else 0.0
    eps = max(eps, 0.02)
    return local_fraction(d <= eps, radius=radius)


def gap_edge_score(missing_mask: np.ndarray, radius: int = 8) -> np.ndarray:
    m = np.asarray(missing_mask, dtype=bool)
    if len(m) == 0:
        return np.zeros(0, dtype=np.float32)
    edge = np.zeros(len(m), dtype=bool)
    if len(m) > 1:
        edge[1:] |= m[1:] != m[:-1]
        edge[:-1] |= m[1:] != m[:-1]
    return local_fraction(edge, radius=radius)


def multiscale_boundary_components(
    x: np.ndarray,
    sigmas: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = robust_z(x)
    first = []
    second = []
    signed = []
    for sigma in sigmas:
        d1 = gaussian_filter1d(z, sigma=float(sigma), order=1, mode="nearest") * float(sigma)
        d2 = gaussian_filter1d(z, sigma=float(sigma), order=2, mode="nearest") * float(sigma) * float(sigma)
        first.append(np.abs(d1))
        second.append(np.abs(d2))
        signed.append(d1)
    f = np.vstack(first)
    s = np.vstack(second)
    signed_arr = np.vstack(signed)
    score = minmax01(0.70 * np.nanmax(f, axis=0) + 0.30 * np.nanmax(s, axis=0))
    # Agreement: how many scales independently see a high derivative.
    scale_thr = np.nanpercentile(f, 75, axis=1)[:, None]
    agreement = np.mean(f >= scale_thr, axis=0).astype(np.float32)
    polarity = np.sign(np.nanmean(signed_arr, axis=0)).astype(np.float32)
    return score.astype(np.float32), agreement, polarity, np.nanmax(f, axis=0).astype(np.float32), np.nanmax(s, axis=0).astype(np.float32)


def texture_change_score(x: np.ndarray, short_window: int = 15, long_window: int = 51) -> np.ndarray:
    _, std_short = rolling_mean_std(np.asarray(x, dtype=float), window=int(short_window))
    _, std_long = rolling_mean_std(np.asarray(x, dtype=float), window=int(long_window))
    ds = np.abs(std_short - std_long)
    return minmax01(ds).astype(np.float32)


def classify_event(polarity: float, texture: float, plateau_risk: float, gap_edge: float) -> str:
    if gap_edge >= 0.25:
        return "gap_edge_risk"
    if plateau_risk >= 0.75:
        return "plateau_transition"
    if texture >= 0.65:
        return "texture_change"
    if polarity > 0:
        return "upward_gr_step"
    if polarity < 0:
        return "downward_gr_step"
    return "boundary"


def detect_horizontal_gr_events(
    gr: np.ndarray,
    md: np.ndarray | None = None,
    sigmas: tuple[float, ...] = (2.0, 5.0, 10.0, 18.0),
    min_distance: int = 18,
    max_events: int = 24,
    local_radius: int = 16,
    min_confidence: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig = interpolate_internal(np.asarray(gr, dtype=float))
    x = sig.imputed
    md_arr = np.arange(len(x), dtype=float) if md is None else np.asarray(md, dtype=float)

    low = gaussian_filter1d(robust_z(x), sigma=8.0, mode="nearest")
    boundary, agreement, polarity, d1_max, d2_max = multiscale_boundary_components(x, sigmas=sigmas)
    texture = texture_change_score(x)
    plateau = plateau_risk_score(x, radius=max(4, local_radius // 2))
    gap_edge = gap_edge_score(sig.missing_mask, radius=max(4, local_radius // 2))
    nan_local = local_fraction(sig.missing_mask, radius=local_radius)

    score_raw = 0.62 * boundary + 0.25 * texture + 0.13 * agreement
    reliability = (1.0 - 0.85 * nan_local) * (1.0 - 0.65 * gap_edge) * (1.0 - 0.35 * plateau)
    reliability = np.clip(reliability, 0.0, 1.0)
    confidence = np.clip(score_raw * reliability, 0.0, 1.0).astype(np.float32)

    peaks, props = find_peaks(
        confidence,
        distance=int(min_distance),
        prominence=max(0.03, 0.15 * float(np.nanstd(confidence))),
    )
    peaks = peaks[confidence[peaks] >= float(min_confidence)]
    if len(peaks) > max_events:
        peaks = peaks[np.argsort(confidence[peaks])[::-1][:max_events]]
    peaks = np.asarray(sorted(peaks), dtype=np.int32)

    rows = []
    for p in peaks:
        width = float(props.get("widths", np.full(len(peaks), np.nan))[0]) if "widths" in props else float("nan")
        rows.append(
            DetectedEvent(
                index=int(p),
                md=float(md_arr[p]) if p < len(md_arr) else float(p),
                event_type=classify_event(float(polarity[p]), float(texture[p]), float(plateau[p]), float(gap_edge[p])),
                confidence=float(confidence[p]),
                strength=float(score_raw[p]),
                polarity=float(polarity[p]),
                width=width,
                nan_frac_local=float(nan_local[p]),
                plateau_risk=float(plateau[p]),
                gap_edge_risk=float(gap_edge[p]),
                multiscale_agreement=float(agreement[p]),
                low_value=float(low[p]),
                score_boundary=float(boundary[p]),
                score_texture=float(texture[p]),
            ).__dict__
        )

    samples = pd.DataFrame(
        {
            "index": np.arange(len(x), dtype=int),
            "MD": md_arr,
            "GR_raw": np.asarray(gr, dtype=float),
            "GR_imputed": x,
            "GR_low_z": low,
            "boundary_score": boundary,
            "texture_score": texture,
            "event_confidence": confidence,
            "nan_frac_local": nan_local,
            "plateau_risk": plateau,
            "gap_edge_risk": gap_edge,
            "multiscale_agreement": agreement,
            "polarity": polarity,
            "d1_max": d1_max,
            "d2_max": d2_max,
        }
    )
    return pd.DataFrame(rows), samples


def synth_piecewise_gr(
    rng: np.random.Generator,
    n: int,
    n_events: int,
    contamination: float,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    event_pos = sorted(rng.choice(np.arange(60, n - 60), size=n_events, replace=False).tolist())
    bounds = [0] + event_pos + [n]
    levels = []
    cur = float(rng.uniform(35, 140))
    for _ in range(len(bounds) - 1):
        cur = np.clip(cur + rng.choice([-1, 1]) * rng.uniform(18, 55), 20, 180)
        levels.append(cur)
    gr = np.zeros(n, dtype=float)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        local = np.linspace(-0.5, 0.5, b - a)
        trend = rng.normal(0, 10) * local
        rough = gaussian_filter1d(rng.normal(0, 3 + 4 * contamination, size=b - a), sigma=1.0, mode="nearest")
        gr[a:b] = levels[i] + trend + rough
    gr = gaussian_filter1d(gr, sigma=1.0, mode="nearest")
    gr += gaussian_filter1d(rng.normal(0, 6 * contamination, size=n), sigma=20, mode="nearest")

    artifact_rows = []
    if rng.random() < 0.8 * contamination:
        for _ in range(int(rng.integers(1, 4))):
            start = int(rng.integers(10, n - 30))
            width = int(rng.integers(8, 45))
            if rng.random() < 0.55:
                gr[start : start + width] = np.nan
                kind = "nan_gap"
            else:
                gr[start : start + width] = np.nanmedian(gr)
                kind = "plateau"
            artifact_rows.append({"start": start, "end": min(n - 1, start + width - 1), "kind": kind})

    true_events = []
    for p in event_pos:
        before = np.nanmedian(gr[max(0, p - 20) : p])
        after = np.nanmedian(gr[p : min(n, p + 20)])
        true_events.append(
            {
                "index": int(p),
                "kind": "true_boundary",
                "polarity": float(np.sign(after - before)),
            }
        )
    return gr, np.asarray(event_pos, dtype=np.int32), pd.DataFrame(true_events + artifact_rows)


def greedy_match_events(pred: np.ndarray, true: np.ndarray, tolerance: int) -> tuple[int, int, int, list[tuple[int, int]]]:
    pred = sorted([int(x) for x in pred])
    true = sorted([int(x) for x in true])
    used = set()
    pairs = []
    for p in pred:
        best = None
        best_d = int(tolerance) + 1
        for j, t in enumerate(true):
            if j in used:
                continue
            d = abs(p - t)
            if d <= tolerance and d < best_d:
                best = j
                best_d = d
        if best is not None:
            used.add(best)
            pairs.append((p, true[best]))
    tp = len(pairs)
    fp = len(pred) - tp
    fn = len(true) - tp
    return tp, fp, fn, pairs


def run_synthetic(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    rows = []
    all_events = []
    for case_id in range(args.n_cases):
        gr, true_idx, truth = synth_piecewise_gr(
            rng,
            n=args.n_points,
            n_events=int(rng.integers(args.min_true_events, args.max_true_events + 1)),
            contamination=float(rng.uniform(0, args.contamination_max)),
        )
        pred, samples = detect_horizontal_gr_events(
            gr,
            md=np.arange(len(gr), dtype=float),
            min_distance=args.min_distance,
            max_events=args.max_events,
            min_confidence=args.min_confidence,
        )
        tp, fp, fn, pairs = greedy_match_events(pred["index"].to_numpy(int) if len(pred) else np.array([], int), true_idx, args.tolerance)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append(
            {
                "case_id": case_id,
                "n_true": int(len(true_idx)),
                "n_pred": int(len(pred)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "mean_abs_match_error": float(np.mean([abs(a - b) for a, b in pairs])) if pairs else np.nan,
            }
        )
        if case_id < args.save_example_cases:
            d = pred.copy()
            if len(d):
                d["case_id"] = case_id
            all_events.append(d)
            plot_event_case(args.out_dir / "plots" / f"synthetic_case_{case_id:03d}.png", samples, pred, true_idx)

    metrics = pd.DataFrame(rows)
    summary = {
        "mode": "synthetic",
        "n_cases": int(len(metrics)),
        "precision_mean": float(metrics["precision"].mean()),
        "recall_mean": float(metrics["recall"].mean()),
        "f1_mean": float(metrics["f1"].mean()),
        "mean_abs_match_error": float(np.nanmean(metrics["mean_abs_match_error"])),
        "n_true_total": int(metrics["n_true"].sum()),
        "n_pred_total": int(metrics["n_pred"].sum()),
        "tp_total": int(metrics["tp"].sum()),
        "fp_total": int(metrics["fp"].sum()),
        "fn_total": int(metrics["fn"].sum()),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "plots").mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out_dir / "synthetic_case_metrics.csv", index=False)
    if all_events:
        pd.concat(all_events, ignore_index=True).to_csv(args.out_dir / "synthetic_example_events.csv", index=False)
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def plot_event_case(path: Path, samples: pd.DataFrame, events: pd.DataFrame, true_idx: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = samples["MD"].to_numpy(float)
    fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    ax[0].plot(x, samples["GR_raw"], color="0.65", lw=0.8, label="raw")
    ax[0].plot(x, samples["GR_imputed"], color="tab:blue", lw=1.0, label="imputed")
    if true_idx is not None:
        for p in true_idx:
            if 0 <= int(p) < len(x):
                ax[0].axvline(x[int(p)], color="tab:green", lw=1.1, alpha=0.55)
    if len(events):
        ax[0].scatter(events["md"], np.interp(events["md"], x, samples["GR_imputed"]), c="tab:red", s=24, zorder=5, label="detected")
    ax[0].set_ylabel("GR")
    ax[0].legend(loc="upper right")

    ax[1].plot(x, samples["boundary_score"], label="boundary", color="tab:orange")
    ax[1].plot(x, samples["texture_score"], label="texture", color="tab:purple", alpha=0.8)
    ax[1].plot(x, samples["event_confidence"], label="confidence", color="tab:red", lw=1.2)
    ax[1].set_ylabel("score")
    ax[1].legend(loc="upper right")

    ax[2].plot(x, samples["nan_frac_local"], label="nan local", color="tab:gray")
    ax[2].plot(x, samples["plateau_risk"], label="plateau risk", color="tab:brown")
    ax[2].plot(x, samples["gap_edge_risk"], label="gap edge", color="tab:pink")
    ax[2].set_ylabel("QC")
    ax[2].set_xlabel("MD / sample index")
    ax[2].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def process_real_well(data_root: Path, split: str, well_id: str, args: argparse.Namespace) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    h = load_horizontal_well(data_root / split / f"{well_id}__horizontal_well.csv")
    if not {"MD", "GR"}.issubset(h.columns):
        return pd.DataFrame(), {"well_id": well_id, "status": "missing_columns"}, pd.DataFrame()
    gr = h["GR"].to_numpy(float)
    md = h["MD"].to_numpy(float)
    events, samples = detect_horizontal_gr_events(
        gr,
        md=md,
        min_distance=args.min_distance,
        max_events=args.max_events,
        min_confidence=args.min_confidence,
    )
    if len(events):
        events.insert(0, "well_id", well_id)
        events.insert(1, "split", split)
    summary = {
        "well_id": well_id,
        "split": split,
        "status": "ok",
        "n_rows": int(len(h)),
        "n_events": int(len(events)),
        "mean_confidence": float(events["confidence"].mean()) if len(events) else np.nan,
        "max_confidence": float(events["confidence"].max()) if len(events) else np.nan,
        "mean_nan_frac_event": float(events["nan_frac_local"].mean()) if len(events) else np.nan,
        "mean_plateau_risk_event": float(events["plateau_risk"].mean()) if len(events) else np.nan,
        "mean_gap_edge_risk_event": float(events["gap_edge_risk"].mean()) if len(events) else np.nan,
        "gr_frac_missing": float(np.mean(~np.isfinite(gr))),
    }
    samples.insert(0, "well_id", well_id)
    samples.insert(1, "split", split)
    if args.plot_real:
        plot_event_case(args.out_dir / "plots" / f"{split}_{well_id}.png", samples, events.rename(columns={"index": "idx"}), None)
    return events, summary, samples


def run_real(args: argparse.Namespace) -> None:
    wells = discover_wells(args.data_root, args.split)
    if args.max_wells > 0:
        wells = wells[: args.max_wells]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "plots").mkdir(parents=True, exist_ok=True)

    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_real_well)(args.data_root, args.split, wp.well_id, args) for wp in wells
    )
    events = [r[0] for r in results if len(r[0])]
    summaries = [r[1] for r in results]
    samples = [r[2] for r in results if len(r[2]) and args.save_samples]

    pd.DataFrame(summaries).to_csv(args.out_dir / "real_event_summary_by_well.csv", index=False)
    if events:
        pd.concat(events, ignore_index=True).to_csv(args.out_dir / "real_detected_events.csv", index=False)
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(args.out_dir / "real_event_sample_scores.csv", index=False)

    ok = pd.DataFrame(summaries)
    ok = ok[ok["status"] == "ok"] if len(ok) else ok
    summary = {
        "mode": "real",
        "split": args.split,
        "n_wells": int(len(ok)),
        "mean_events_per_well": float(ok["n_events"].mean()) if len(ok) else np.nan,
        "median_events_per_well": float(ok["n_events"].median()) if len(ok) else np.nan,
        "mean_event_confidence": float(ok["mean_confidence"].mean()) if len(ok) else np.nan,
        "mean_gr_frac_missing": float(ok["gr_frac_missing"].mean()) if len(ok) else np.nan,
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out-dir", type=Path, default=CFG.OUTPUT_DIR / "gr_horizontal_event_detector")
    ap.add_argument("--seed", type=int, default=CFG.SEED)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--min-distance", type=int, default=18)
    ap.add_argument("--max-events", type=int, default=24)
    ap.add_argument("--min-confidence", type=float, default=0.25)
    ap.add_argument("--n-cases", type=int, default=100)
    ap.add_argument("--n-points", type=int, default=900)
    ap.add_argument("--min-true-events", type=int, default=5)
    ap.add_argument("--max-true-events", type=int, default=12)
    ap.add_argument("--contamination-max", type=float, default=0.75)
    ap.add_argument("--tolerance", type=int, default=18)
    ap.add_argument("--save-example-cases", type=int, default=8)
    ap.add_argument("--max-wells", type=int, default=20)
    ap.add_argument("--plot-real", action="store_true")
    ap.add_argument("--save-samples", action="store_true")
    args = ap.parse_args()

    if args.mode == "synthetic":
        run_synthetic(args)
    else:
        run_real(args)


if __name__ == "__main__":
    main()
