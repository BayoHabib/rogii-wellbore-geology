#!/usr/bin/env python3
"""Feasibility audit for local GR-event to Typewell-event matching."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_neighbor_dip_structural_kriging_oof import (
    NeighborDipConfig,
    load_cases as load_kriging_cases,
    neighbor_delta_curve,
)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    scale = max(float(np.nanstd(x)), float(np.nanmedian(np.abs(x - med)) * 1.4826), 1e-3)
    return ((np.nan_to_num(x, nan=med) - med) / scale).astype(np.float32)


def robust_scale(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return 1.0
    q25, q75 = np.quantile(x, [0.25, 0.75])
    return float(max(q75 - q25, np.std(x), 1e-3))


def events(axis: np.ndarray, signal: np.ndarray, smooth_ft: float, min_distance_ft: float) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(axis) & np.isfinite(signal)
    x, y = axis[ok], signal[ok]
    order = np.argsort(x); x, y = x[order], y[order]
    step = np.diff(x); step = step[np.isfinite(step) & (step > 0)]
    step_ft = float(np.median(step)) if len(step) else 1.0
    ys = gaussian_filter1d(y, max(0.5, smooth_ft / step_ft), mode="nearest")
    scale = max(float(np.std(ys)), 1e-3)
    dist = max(1, int(round(min_distance_ft / step_ft)))
    prom = max(0.15 * scale, 1e-3)
    pi = find_peaks(ys, distance=dist, prominence=prom)[0]
    ti = find_peaks(-ys, distance=dist, prominence=prom)[0]
    return np.r_[x[pi], x[ti]], np.r_[np.ones(len(pi)), -np.ones(len(ti))]


def signature(axis: np.ndarray, signal: np.ndarray, center: float, half_width: float, n: int = 65) -> np.ndarray | None:
    grid = np.linspace(center - half_width, center + half_width, n)
    ok = np.isfinite(axis) & np.isfinite(signal)
    if ok.sum() < 4 or center < np.nanmin(axis[ok]) or center > np.nanmax(axis[ok]):
        return None
    order = np.argsort(axis[ok]); x, y = axis[ok][order], signal[ok][order]
    return robust_z(np.interp(grid, x, y))


def ncc(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or len(a) < 8 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return -1.0
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))


def local_scale(axis: np.ndarray, signal: np.ndarray, center: float, half_width: float) -> float:
    ok = np.isfinite(axis) & np.isfinite(signal)
    if ok.sum() < 4:
        return 1.0
    order = np.argsort(axis[ok]); x, y = axis[ok][order], signal[ok][order]
    grid = np.linspace(center - half_width, center + half_width, 65)
    if center < x[0] or center > x[-1]:
        return 1.0
    return robust_scale(np.interp(grid, x, y))


def candidate_score(
    query: np.ndarray | None,
    candidate: np.ndarray | None,
    query_scale: float,
    candidate_scale: float,
) -> float:
    shape = ncc(query, candidate)
    if query is None or candidate is None:
        return shape
    derivative = ncc(np.gradient(query), np.gradient(candidate))
    scale_ratio = abs(np.log(max(query_scale, 1e-6) / max(candidate_scale, 1e-6)))
    # Shape dominates; scale and derivative only break near-ties.
    return float(shape + 0.20 * derivative + 0.10 * np.exp(-scale_ratio))


def viterbi_sequence(
    score_rows: list[list[tuple[float, float, int]]],
    jump_scale_ft: float,
    jump_weight: float,
) -> list[tuple[float, float, int]]:
    """Select an ordered-in-MD event sequence; TVT reversals remain allowed."""
    if not score_rows:
        return []
    dp = [np.asarray([s[0] for s in row], dtype=float) for row in score_rows]
    back: list[np.ndarray] = [np.full(len(row), -1, dtype=np.int64) for row in score_rows]
    for i in range(1, len(score_rows)):
        prev_tvts = np.asarray([s[1] for s in score_rows[i - 1]], dtype=float)
        cur_tvts = np.asarray([s[1] for s in score_rows[i]], dtype=float)
        trans = -float(jump_weight) * np.abs(cur_tvts[:, None] - prev_tvts[None, :]) / max(jump_scale_ft, 1e-6)
        values = dp[i - 1][None, :] + trans
        back[i] = np.argmax(values, axis=1)
        dp[i] = dp[i] + np.max(values, axis=1)
    j = int(np.argmax(dp[-1]))
    out = [score_rows[-1][j]]
    for i in range(len(score_rows) - 1, 0, -1):
        j = int(back[i][j])
        out.append(score_rows[i - 1][j])
    return list(reversed(out))


def global_path_score(
    event_md: np.ndarray,
    event_tvt: np.ndarray,
    anchor_md: float,
    anchor_tvt: float,
    md: np.ndarray,
    gr: np.ndarray,
    type_tvt: np.ndarray,
    type_gr: np.ndarray,
) -> float:
    """Score the complete GR signal induced by a piecewise TVT path."""
    knots_md = np.r_[anchor_md, event_md]
    knots_tvt = np.r_[anchor_tvt, event_tvt]
    order = np.argsort(knots_md)
    knots_md, knots_tvt = knots_md[order], knots_tvt[order]
    keep = np.r_[True, np.diff(knots_md) > 1e-6]
    knots_md, knots_tvt = knots_md[keep], knots_tvt[keep]
    m = (md >= knots_md[0]) & (md <= knots_md[-1]) & np.isfinite(md) & np.isfinite(gr)
    if m.sum() < 16:
        return -1.0
    positions = np.flatnonzero(m)
    if len(positions) > 512:
        positions = positions[np.linspace(0, len(positions) - 1, 512).astype(int)]
        m = np.zeros_like(m, dtype=bool)
        m[positions] = True
    pred_tvt = np.interp(md[m], knots_md, knots_tvt)
    pred_gr = np.interp(pred_tvt, type_tvt, type_gr, left=np.nan, right=np.nan)
    ok = np.isfinite(pred_gr)
    if ok.sum() < 16:
        return -1.0
    obs = robust_z(gr[m][ok]); pred = robust_z(pred_gr[ok])
    shape = ncc(obs, pred)
    derivative = ncc(np.gradient(obs), np.gradient(pred))
    return float(0.75 * shape + 0.25 * derivative)


def coordinate_global_path(
    candidate_rows: list[list[tuple[float, float, int]]],
    event_md: np.ndarray,
    md: np.ndarray,
    gr: np.ndarray,
    anchor_md: float,
    anchor_tvt: float,
    type_tvt: np.ndarray,
    type_gr: np.ndarray,
    iterations: int = 3,
) -> tuple[np.ndarray, float]:
    """Refine one path against the full projected GR signal."""
    chosen = np.zeros(len(candidate_rows), dtype=np.int64)
    for i, row in enumerate(candidate_rows):
        chosen[i] = int(np.argmax([s[0] for s in row]))

    def score(indices: np.ndarray) -> float:
        tvt_path = np.asarray([candidate_rows[i][int(indices[i])][1] for i in range(len(indices))])
        local = float(np.mean([candidate_rows[i][int(indices[i])][0] for i in range(len(indices))]))
        return global_path_score(event_md, tvt_path, anchor_md, anchor_tvt, md, gr, type_tvt, type_gr) + 0.10 * local

    best = score(chosen)
    for _ in range(iterations):
        improved = False
        for i, row in enumerate(candidate_rows):
            current = int(chosen[i])
            for j in range(min(len(row), 16)):
                chosen[i] = j
                value = score(chosen)
                if value > best:
                    best, current, improved = value, j, True
            chosen[i] = current
        if not improved:
            break
    return np.asarray([candidate_rows[i][int(chosen[i])][1] for i in range(len(chosen))]), best


def analyze(
    path: Path,
    half_width: float,
    smooth_ft: float,
    min_distance_ft: float,
    jump_weight: float,
    same_sign_only: bool,
    candidate_spacing_ft: float,
    krig_target: dict | None = None,
    krig_cases: list[dict] | None = None,
    krig_weight: float = 0.0,
    krig_scale_ft: float = 20.0,
) -> list[dict[str, float | str]]:
    data = np.load(path, allow_pickle=True)
    md, hg = np.asarray(data["h_MD"], float), np.asarray(data["h_GR"], float)
    h_z = np.asarray(data["h_Z"], float)
    tvt, tg = np.asarray(data["t_TVT"], float), np.asarray(data["t_GR"], float)
    inp = np.asarray(data["h_TVT_input"], float)
    vis = np.asarray(data["h_visible_mask"], bool)
    known = np.flatnonzero(np.isfinite(inp))
    if len(known) < 4:
        return []
    anchor_tvt = float(inp[known[-1]])
    h_event, h_sign = events(md, hg, smooth_ft, min_distance_ft)
    t_event, t_sign = events(tvt, tg, smooth_ft, min_distance_ft)
    grid = np.arange(np.nanmin(tvt), np.nanmax(tvt) + candidate_spacing_ft, candidate_spacing_ft)
    t_event = np.unique(np.r_[t_event, grid])
    t_sign = np.zeros(len(t_event), dtype=float)
    rows = []
    score_rows: list[list[tuple[float, float, int]]] = []
    candidate_rows: list[list[tuple[float, float, int]]] = []
    event_mds: list[float] = []
    pending: list[dict[str, float | str]] = []
    krig_prior_by_md: dict[float, float] = {}
    if krig_target is not None and krig_cases is not None and krig_weight != 0.0:
        # The prior is computed from other wells only.  It is a soft TVT
        # preference; the measured GR similarity remains the main evidence.
        rel_md_events = np.asarray(h_event - float(krig_target["anchor_md"]), dtype=float)
        delta_a, _ = neighbor_delta_curve(
            krig_target,
            rel_md_events,
            krig_cases,
            NeighborDipConfig(),
        )
        z_event = np.interp(h_event, md, h_z)
        prior_tvt = float(krig_target["anchor_a"]) + delta_a - z_event
        krig_prior_by_md = {float(m): float(t) for m, t in zip(h_event, prior_tvt)}
    for i, (m, sign) in enumerate(zip(h_event, h_sign)):
        if m <= md[known[-1]] or not np.isfinite(m):
            continue
        q = signature(md, hg, m, half_width)
        if q is None:
            continue
        scores = []
        q_scale = local_scale(md, hg, m, half_width)
        prior_tvt = krig_prior_by_md.get(float(m), np.nan)
        for j, (t, tsign) in enumerate(zip(t_event, t_sign)):
            if same_sign_only and sign != tsign:
                continue
            c = signature(tvt, tg, t, half_width)
            score = candidate_score(q, c, q_scale, local_scale(tvt, tg, t, half_width))
            if np.isfinite(prior_tvt) and krig_weight != 0.0:
                score -= float(krig_weight) * abs(float(t) - prior_tvt) / max(float(krig_scale_ft), 1e-6)
            scores.append((score, float(t), j))
        if not scores:
            continue
        scores.sort(reverse=True)
        score_rows.append(scores)
        candidate_rows.append(scores[:8])
        event_mds.append(float(m))
        true_tvt = float(np.interp(m, md, np.asarray(data["h_TVT"], float)))
        top = scores[:64]
        oracle_match = next((k for k, s in enumerate(scores) if abs(s[1] - true_tvt) <= 5.0), None)
        pending.append({
            "well": path.stem, "event_id": i, "md": float(m), "sign": float(sign),
            "true_tvt": true_tvt, "anchor_tvt": anchor_tvt,
            "selected_tvt": top[0][1], "selected_score": top[0][0],
            "oracle_score": max(s[0] for s in scores),
            "oracle_rank": float(1 + oracle_match) if oracle_match is not None else np.nan,
            "selected_error": abs(top[0][1] - true_tvt),
            "top64_recall_1ft": float(any(abs(s[1] - true_tvt) <= 1.0 for s in top)),
            "top64_recall_5ft": float(any(abs(s[1] - true_tvt) <= 5.0 for s in top)),
            "krig_prior_tvt": float(prior_tvt) if np.isfinite(prior_tvt) else np.nan,
            "krig_prior_error": abs(float(prior_tvt) - true_tvt) if np.isfinite(prior_tvt) else np.nan,
        })
    if score_rows:
        selected = viterbi_sequence(score_rows, half_width, jump_weight)
        event_md_arr = np.asarray(event_mds, dtype=float)
        global_path, global_score = coordinate_global_path(
            candidate_rows, event_md_arr, md, hg, float(md[known[-1]]), anchor_tvt,
            np.asarray(tvt, float), np.asarray(tg, float), iterations=1
        )
        for row, choice in zip(pending, selected):
            row["sequence_tvt"] = choice[1]
            row["sequence_score"] = choice[0]
            row["sequence_error"] = abs(choice[1] - row["true_tvt"])
        for row, tvt_choice in zip(pending, global_path):
            row["global_path_tvt"] = float(tvt_choice)
            row["global_path_score"] = float(global_score)
            row["global_path_error"] = abs(float(tvt_choice) - row["true_tvt"])
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/event_tvt_candidate_matching"))
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--half-width-ft", type=float, default=32.0)
    ap.add_argument("--smooth-ft", type=float, default=4.0)
    ap.add_argument("--min-distance-ft", type=float, default=16.0)
    ap.add_argument("--jump-weight", type=float, default=0.15)
    ap.add_argument("--same-sign-only", action="store_true")
    ap.add_argument("--candidate-spacing-ft", type=float, default=8.0)
    ap.add_argument("--krig-data-dir", type=Path, default=Path("data/raw/rogii-wellbore-geology-prediction/train"))
    ap.add_argument("--krig-weight", type=float, default=0.0, help="soft kriging penalty weight; 0 disables it")
    ap.add_argument("--krig-scale-ft", type=float, default=20.0)
    args = ap.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.data_dir.glob("*.npz")); paths = paths[:args.max_wells] if args.max_wells else paths
    krig_cases = load_kriging_cases(args.krig_data_dir, 0) if args.krig_weight != 0.0 else []
    krig_by_well = {str(c["well"]): c for c in krig_cases}
    rows = []
    for p in paths:
        target = krig_by_well.get(p.stem)
        rows.extend(analyze(
            p, args.half_width_ft, args.smooth_ft, args.min_distance_ft,
            args.jump_weight, args.same_sign_only, args.candidate_spacing_ft,
            target, krig_cases, args.krig_weight, args.krig_scale_ft,
        ))
    df = pd.DataFrame(rows); df.to_csv(args.out_dir / "event_matches.csv", index=False)
    if df.empty:
        print("No events matched"); return
    print({"wells": int(df.well.nunique()), "events": len(df), "top64_recall_1ft": float(df.top64_recall_1ft.mean()), "top64_recall_5ft": float(df.top64_recall_5ft.mean()), "local_rmse": float(np.sqrt(np.mean(df.selected_error**2))), "sequence_rmse": float(np.sqrt(np.mean(df.sequence_error**2))), "sequence_median_abs_error": float(df.sequence_error.median()), "oracle_rank_median": float(df.oracle_rank.median())})
    print(df.groupby("sign").agg(events=("event_id", "size"), recall5=("top64_recall_5ft", "mean"), local_rmse=("selected_error", lambda x: float(np.sqrt(np.mean(x**2)))), sequence_rmse=("sequence_error", lambda x: float(np.sqrt(np.mean(x**2)))), median_rank=("oracle_rank", "median")).to_string())


if __name__ == "__main__":
    main()
