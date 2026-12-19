#!/usr/bin/env python3
"""Decode ranked GR/typewell event correspondences with an anchor-constrained Viterbi.

The EventListRanker gives a distribution over typewell candidates for each
horizontal GR event.  This script treats those distributions as soft TVT anchor
observations, then decodes a continuous 1 ft TVT path on a discrete TVT lattice.

This is deliberately not a pointwise GR lookup:
  * visible TVT_input tail samples are hard/near-hard observations;
  * ranked event matches are sparse probabilistic observations;
  * Viterbi supplies the continuity prior between anchors;
  * anchor_hold/tail_linear remain baseline references for gating and metrics.

The synthetic mode is a first sanity gate before real OOF runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.config import CFG  # noqa: E402
from rogii.io import discover_wells, load_horizontal_well  # noqa: E402
from rogii.table_store import read_table, write_table  # noqa: E402


@dataclass(frozen=True)
class EventObservation:
    row: int
    md: float
    tvt: np.ndarray
    prob: np.ndarray
    top_score: float
    margin: float
    entropy: float


@dataclass(frozen=True)
class DecodeProblem:
    well_id: str
    h: pd.DataFrame
    event_obs: list[EventObservation]


def rmse(yhat: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(yhat) & np.isfinite(y)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yhat[m] - y[m]) ** 2)))


def mae(yhat: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(yhat) & np.isfinite(y)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.mean(np.abs(yhat[m] - y[m])))


def prediction_start_index(h: pd.DataFrame) -> int:
    if "TVT_input" not in h.columns:
        return len(h)
    missing = h["TVT_input"].isna().to_numpy()
    idx = np.flatnonzero(missing)
    return int(idx[0]) if len(idx) else len(h)


def eval_mask(h: pd.DataFrame) -> np.ndarray:
    if "TVT_input" not in h.columns:
        return np.zeros(len(h), dtype=bool)
    out = h["TVT_input"].isna().to_numpy().copy()
    if "TVT" in h.columns:
        out &= h["TVT"].notna().to_numpy()
    return out


def fit_tail_linear(h: pd.DataFrame, tail_ft: float) -> tuple[float, float] | None:
    if "TVT_input" not in h.columns:
        return None
    vis = h["TVT_input"].notna().to_numpy()
    if int(vis.sum()) < 2:
        return None
    d = h.loc[vis, ["MD", "TVT_input"]].copy()
    md_max = float(d["MD"].max())
    tail = d[d["MD"] >= md_max - float(tail_ft)]
    if len(tail) < 2:
        tail = d.tail(min(len(d), 50))
    x = tail["MD"].to_numpy(float)
    y = tail["TVT_input"].to_numpy(float)
    if len(np.unique(x)) < 2:
        return None
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(slope), float(intercept)


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def normalize_prob(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    s = float(p.sum())
    if s <= 0:
        return np.full(len(p), 1.0 / max(len(p), 1), dtype=float)
    return p / s


def normalized_entropy(p: np.ndarray) -> float:
    p = normalize_prob(p)
    if len(p) <= 1:
        return 0.0
    return float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum() / np.log(len(p)))


def event_key_series(df: pd.DataFrame) -> pd.Series:
    if "event_key" in df.columns:
        return df["event_key"].astype(str)
    left = df["well_id"].astype(str) if "well_id" in df.columns else df["case_id"].astype(str)
    return left + "::" + df["h_event_id"].astype(str)


def nearest_row(md: np.ndarray, value: float) -> int:
    if len(md) == 0 or not np.isfinite(value):
        return -1
    return int(np.argmin(np.abs(md - float(value))))


def build_event_observations(pred: pd.DataFrame, h: pd.DataFrame, args: argparse.Namespace) -> tuple[list[EventObservation], pd.DataFrame]:
    if len(pred) == 0:
        return [], pd.DataFrame()
    df = pred.copy()
    if "event_key" not in df.columns:
        df["event_key"] = event_key_series(df)
    score_col = args.score_col
    if score_col not in df.columns:
        raise ValueError(f"score column {score_col!r} not present in predictions")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce").fillna(0.0)
    md = h["MD"].to_numpy(float)
    rows: list[EventObservation] = []
    ranked_frames = []
    for event_key, g in df.groupby("event_key", sort=False):
        gg = g.copy()
        gg["t_tvt"] = pd.to_numeric(gg["t_tvt"], errors="coerce")
        gg["h_md"] = pd.to_numeric(gg["h_md"], errors="coerce")
        gg = gg[np.isfinite(gg["t_tvt"]) & np.isfinite(gg["h_md"])].copy()
        if len(gg) == 0:
            continue
        gg = gg.sort_values(score_col, ascending=False).reset_index(drop=True)
        top_score = float(gg.loc[0, score_col])
        top2_score = float(gg.loc[1, score_col]) if len(gg) > 1 else 0.0
        margin = top_score - top2_score
        if top_score < float(args.min_score) or margin < float(args.min_margin):
            continue
        if "h_confidence" in gg.columns and float(pd.to_numeric(gg.loc[0, "h_confidence"], errors="coerce")) < float(args.min_h_confidence):
            continue
        if "h_nan_frac" in gg.columns and float(pd.to_numeric(gg.loc[0, "h_nan_frac"], errors="coerce")) > float(args.max_h_nan_frac):
            continue
        top = gg.head(int(args.top_k)).copy()
        prob = normalize_prob(top[score_col].to_numpy(float))
        tvt = top["t_tvt"].to_numpy(float)
        h_md = float(top["h_md"].iloc[0])
        row = nearest_row(md, h_md)
        if row < 0:
            continue
        ent = normalized_entropy(prob)
        rows.append(
            EventObservation(
                row=row,
                md=float(md[row]),
                tvt=tvt.astype(float),
                prob=prob.astype(float),
                top_score=top_score,
                margin=margin,
                entropy=ent,
            )
        )
        top["event_key"] = event_key
        top["candidate_rank"] = np.arange(1, len(top) + 1)
        top["candidate_prob_norm"] = prob
        top["top_score"] = top_score
        top["score_margin"] = margin
        top["event_entropy_topk"] = ent
        top["anchor_row"] = row
        top["anchor_md"] = float(md[row])
        ranked_frames.append(top)
    ranked = pd.concat(ranked_frames, ignore_index=True) if ranked_frames else pd.DataFrame()
    return rows, ranked


def make_state_grid(
    h: pd.DataFrame,
    event_obs: list[EventObservation],
    start: int,
    stop: int,
    anchor_hold: float,
    args: argparse.Namespace,
) -> np.ndarray:
    vals = [float(anchor_hold)]
    if "TVT_input" in h.columns:
        yv = h.loc[start:stop - 1, "TVT_input"].to_numpy(float)
        vals.extend(yv[np.isfinite(yv)].tolist())
    for obs in event_obs:
        vals.extend(obs.tvt[np.isfinite(obs.tvt)].tolist())
    vals_arr = np.asarray(vals, dtype=float)
    vals_arr = vals_arr[np.isfinite(vals_arr)]
    if len(vals_arr) == 0:
        vals_arr = np.asarray([0.0], dtype=float)
    lo = min(float(anchor_hold) - float(args.state_radius_ft), float(np.nanmin(vals_arr)) - float(args.state_margin_ft))
    hi = max(float(anchor_hold) + float(args.state_radius_ft), float(np.nanmax(vals_arr)) + float(args.state_margin_ft))
    step = float(args.grid_step_ft)
    n_states = int(math.floor((hi - lo) / step)) + 1
    if n_states > int(args.max_states):
        step = max(step, (hi - lo) / max(int(args.max_states) - 1, 1))
        n_states = int(math.floor((hi - lo) / step)) + 1
    grid = lo + step * np.arange(n_states, dtype=float)
    return grid.astype(float)


def stable_neg_log_mixture(grid: np.ndarray, centers: np.ndarray, prob: np.ndarray, sigma: float) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    prob = normalize_prob(prob)
    good = np.isfinite(centers) & np.isfinite(prob) & (prob > 0)
    if not good.any():
        return np.zeros(len(grid), dtype=float)
    centers = centers[good]
    prob = normalize_prob(prob[good])
    z = np.log(np.clip(prob, 1e-12, 1.0))[None, :] - 0.5 * ((grid[:, None] - centers[None, :]) / max(float(sigma), 1e-6)) ** 2
    m = z.max(axis=1)
    logp = m + np.log(np.exp(z - m[:, None]).sum(axis=1))
    out = -logp
    return out - float(np.nanmin(out))


def add_event_emissions(
    emission: np.ndarray,
    grid: np.ndarray,
    segment_rows: np.ndarray,
    segment_md: np.ndarray,
    event_obs: list[EventObservation],
    event_weight: float,
    args: argparse.Namespace,
) -> None:
    row_to_local = {int(r): i for i, r in enumerate(segment_rows.tolist())}
    for obs in event_obs:
        if obs.row not in row_to_local:
            continue
        local = row_to_local[obs.row]
        sigma = float(args.event_sigma_ft) * (1.0 + float(args.entropy_sigma_weight) * obs.entropy)
        cost = stable_neg_log_mixture(grid, obs.tvt, obs.prob, sigma=sigma)
        conf = (max(obs.top_score, 1e-6) ** float(args.event_prob_power)) * (1.0 + float(args.margin_weight) * max(obs.margin, 0.0))
        weight = float(event_weight) * conf
        if float(args.event_md_sigma_ft) <= 0:
            emission[local] += weight * cost
        else:
            md0 = float(obs.md)
            spread = np.exp(-0.5 * ((segment_md - md0) / max(float(args.event_md_sigma_ft), 1e-6)) ** 2)
            emission += (weight * spread[:, None]) * cost[None, :]


def viterbi_decode(
    md: np.ndarray,
    grid: np.ndarray,
    emission: np.ndarray,
    preferred_slope: float,
    transition_sigma_per_ft: float,
    max_jump_ft_per_ft: float,
    transition_weight: float,
) -> tuple[np.ndarray, float]:
    n, s = emission.shape
    if n == 0 or s == 0:
        return np.array([], dtype=float), float("nan")
    step = float(np.median(np.diff(grid))) if len(grid) > 1 else 1.0
    max_dm = float(np.nanmax(np.diff(md))) if len(md) > 1 else 1.0
    max_jump = max(float(max_jump_ft_per_ft) * max(max_dm, 1.0), step)
    max_offset = max(1, int(math.ceil(max_jump / max(step, 1e-6))) + 1)
    offsets = np.arange(-max_offset, max_offset + 1, dtype=int)
    prev_cost = emission[0].astype(float).copy()
    back = np.zeros((n, s), dtype=np.int32)
    idx = np.arange(s)
    for i in range(1, n):
        dm = max(float(md[i] - md[i - 1]), 1e-6)
        preferred_delta = float(preferred_slope) * dm
        sigma = max(float(transition_sigma_per_ft) * dm, max(step, 1e-6) * 0.5)
        best = np.full(s, np.inf, dtype=float)
        best_prev = np.zeros(s, dtype=np.int32)
        for off in offsets:
            prev_idx = idx - off
            valid = (prev_idx >= 0) & (prev_idx < s)
            if not valid.any():
                continue
            delta = grid[idx[valid]] - grid[prev_idx[valid]]
            trans = float(transition_weight) * 0.5 * ((delta - preferred_delta) / sigma) ** 2
            cand = prev_cost[prev_idx[valid]] + trans
            cur_idx = idx[valid]
            improve = cand < best[cur_idx]
            if improve.any():
                improved_idx = cur_idx[improve]
                best[improved_idx] = cand[improve]
                best_prev[improved_idx] = prev_idx[valid][improve]
        prev_cost = best + emission[i]
        back[i] = best_prev
    path_idx = np.zeros(n, dtype=np.int32)
    path_idx[-1] = int(np.nanargmin(prev_cost))
    best_cost = float(prev_cost[path_idx[-1]])
    for i in range(n - 1, 0, -1):
        path_idx[i - 1] = int(back[i, path_idx[i]])
    return grid[path_idx], best_cost


def build_emission(
    h: pd.DataFrame,
    grid: np.ndarray,
    segment_rows: np.ndarray,
    event_obs: list[EventObservation],
    anchor_hold: float,
    tail_pred: np.ndarray,
    event_weight: float,
    baseline_weight: float,
    args: argparse.Namespace,
) -> np.ndarray:
    n = len(segment_rows)
    s = len(grid)
    emission = np.zeros((n, s), dtype=float)
    if float(baseline_weight) > 0:
        ref = tail_pred[segment_rows]
        ref = np.where(np.isfinite(ref), ref, anchor_hold)
        emission += float(baseline_weight) * 0.5 * ((grid[None, :] - ref[:, None]) / max(float(args.baseline_sigma_ft), 1e-6)) ** 2
    if "TVT_input" in h.columns:
        tvt_input = h["TVT_input"].to_numpy(float)
        vis_tvt = tvt_input[segment_rows]
        vis = np.isfinite(vis_tvt)
        if vis.any():
            emission[vis] += float(args.visible_weight) * 0.5 * (
                (grid[None, :] - vis_tvt[vis, None]) / max(float(args.visible_sigma_ft), 1e-6)
            ) ** 2
    add_event_emissions(emission, grid, segment_rows, h["MD"].to_numpy(float)[segment_rows], event_obs, event_weight, args)
    return emission


def process_problem(problem: DecodeProblem, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    h = problem.h.copy()
    well_id = str(problem.well_id)
    if "MD" not in h.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    md = h["MD"].to_numpy(float)
    out = pd.DataFrame(
        {
            "well_id": well_id,
            "row_index": h["row_index"].to_numpy(int) if "row_index" in h.columns else np.arange(len(h), dtype=int),
            "MD": md,
            "eval_mask": eval_mask(h),
        }
    )
    if "TVT" in h.columns:
        out["TVT_true"] = h["TVT"].to_numpy(float)
    if "TVT_input" in h.columns:
        out["TVT_input"] = h["TVT_input"].to_numpy(float)

    vis = h["TVT_input"].notna().to_numpy() if "TVT_input" in h.columns else np.zeros(len(h), bool)
    if vis.any():
        last_vis_idx = int(np.flatnonzero(vis)[-1])
        anchor_hold = float(h.loc[last_vis_idx, "TVT_input"])
    else:
        last_vis_idx = 0
        anchor_hold = float(np.nanmedian(h["TVT"].to_numpy(float))) if "TVT" in h.columns else 0.0
    out["pred_anchor_hold"] = anchor_hold

    tail_fit = fit_tail_linear(h, float(args.tail_linear_ft))
    if tail_fit is None:
        tail_pred = np.full(len(h), anchor_hold, dtype=float)
        preferred_slope = 0.0
    else:
        preferred_slope, intercept = tail_fit
        tail_pred = preferred_slope * md + intercept
    out["pred_tail_linear"] = tail_pred

    start_md = float(md[last_vis_idx]) - max(float(args.visible_tail_ft), 0.0)
    start_candidates = np.flatnonzero(md >= start_md)
    start = int(start_candidates[0]) if len(start_candidates) else max(0, last_vis_idx)
    stop = len(h)
    segment_rows = np.arange(start, stop, dtype=int)
    relevant_events = [obs for obs in problem.event_obs if start <= obs.row < stop]
    grid = make_state_grid(h, relevant_events, start, stop, anchor_hold, args)
    pred_columns: dict[str, np.ndarray] = {}

    for ew in args.event_weight_values:
        for bw in args.baseline_weight_values:
            for ts in args.transition_sigma_values:
                method = (
                    f"pred_event_viterbi"
                    f"_ew{str(float(ew)).replace('.', 'p')}"
                    f"_bw{str(float(bw)).replace('.', 'p')}"
                    f"_ts{str(float(ts)).replace('.', 'p')}"
                )
                emission = build_emission(
                    h,
                    grid,
                    segment_rows,
                    relevant_events,
                    anchor_hold,
                    tail_pred,
                    event_weight=float(ew),
                    baseline_weight=float(bw),
                    args=args,
                )
                path, cost = viterbi_decode(
                    md=md[segment_rows],
                    grid=grid,
                    emission=emission,
                    preferred_slope=preferred_slope,
                    transition_sigma_per_ft=float(ts),
                    max_jump_ft_per_ft=float(args.max_jump_ft_per_ft),
                    transition_weight=float(args.transition_weight),
                )
                pred = np.full(len(h), anchor_hold, dtype=float)
                pred[segment_rows] = path
                pred_columns[method] = pred
                anchor_ref = out["pred_anchor_hold"].to_numpy(float)
                for cap in args.correction_caps:
                    cname = int(round(float(cap)))
                    raw = anchor_ref + np.clip(pred - anchor_ref, -float(cap), float(cap))
                    pred_columns[f"{method}_clip{cname}"] = raw
                    gate_mask = out["eval_mask"].to_numpy(bool)
                    delta_abs_mean = float(np.nanmean(np.abs(raw[gate_mask] - anchor_ref[gate_mask]))) if gate_mask.any() else 0.0
                    for thr in args.gate_delta_thresholds:
                        tname = str(float(thr)).replace(".", "p")
                        pred_columns[f"{method}_clip{cname}_gate_delta{tname}"] = raw if delta_abs_mean >= float(thr) else anchor_ref

    if pred_columns:
        out = pd.concat([out, pd.DataFrame(pred_columns)], axis=1)

    y = out["TVT_true"].to_numpy(float) if "TVT_true" in out.columns else np.full(len(out), np.nan)
    m = out["eval_mask"].to_numpy(bool)
    metric_rows = []
    for col in [c for c in out.columns if c.startswith("pred_")]:
        yh = out[col].to_numpy(float)
        metric_rows.append(
            {
                "well_id": well_id,
                "method": col,
                "n_eval": int(m.sum()),
                "rmse": rmse(yh[m], y[m]),
                "mae": mae(yh[m], y[m]),
                "bias": float(np.nanmean(yh[m] - y[m])) if int(m.sum()) else np.nan,
                "n_event_anchors": int(len(relevant_events)),
                "n_grid_states": int(len(grid)),
                "grid_min": float(grid.min()) if len(grid) else np.nan,
                "grid_max": float(grid.max()) if len(grid) else np.nan,
            }
        )
    metrics = pd.DataFrame(metric_rows)
    anchor_rows = []
    for obs in relevant_events:
        for rank, (tvt, prob) in enumerate(zip(obs.tvt, obs.prob), start=1):
            anchor_rows.append(
                {
                    "well_id": well_id,
                    "anchor_row": int(obs.row),
                    "anchor_md": float(obs.md),
                    "candidate_rank": int(rank),
                    "anchor_tvt": float(tvt),
                    "candidate_prob": float(prob),
                    "top_score": float(obs.top_score),
                    "score_margin": float(obs.margin),
                    "event_entropy_topk": float(obs.entropy),
                }
            )
    anchors = pd.DataFrame(anchor_rows)
    return out, metrics, anchors


def aggregate_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in metrics.groupby("method", sort=False):
        n = pd.to_numeric(g["n_eval"], errors="coerce").fillna(0.0).to_numpy(float)
        r = pd.to_numeric(g["rmse"], errors="coerce").to_numpy(float)
        valid = np.isfinite(r) & (n > 0)
        pooled = np.sqrt(np.sum(n[valid] * r[valid] ** 2) / np.sum(n[valid])) if valid.any() else np.nan
        rows.append(
            {
                "method": method,
                "n_wells": int(valid.sum()),
                "n_eval": int(np.sum(n[valid])) if valid.any() else 0,
                "pooled_rmse": float(pooled) if np.isfinite(pooled) else np.nan,
                "mean_rmse": float(np.nanmean(r[valid])) if valid.any() else np.nan,
                "median_rmse": float(np.nanmedian(r[valid])) if valid.any() else np.nan,
                "n_gt_20": int(np.sum(r[valid] > 20.0)) if valid.any() else 0,
                "n_gt_30": int(np.sum(r[valid] > 30.0)) if valid.any() else 0,
                "mean_event_anchors": float(np.nanmean(g["n_event_anchors"])) if len(g) else np.nan,
                "mean_grid_states": float(np.nanmean(g["n_grid_states"])) if len(g) else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("pooled_rmse")


def load_real_problems(args: argparse.Namespace) -> tuple[list[DecodeProblem], pd.DataFrame]:
    pred = read_table(args.predictions)
    if "well_id" not in pred.columns:
        pred["well_id"] = pred["case_id"].astype(str)
    pred["well_id"] = pred["well_id"].astype(str)
    wells = sorted(pred["well_id"].unique().tolist())
    available = {wp.well_id for wp in discover_wells(args.data_root, args.split)}
    wells = [w for w in wells if w in available]
    if args.max_wells > 0:
        wells = wells[: int(args.max_wells)]
        pred = pred[pred["well_id"].isin(wells)].copy()
    problems = []
    ranked_frames = []
    for well_id in wells:
        h_path = args.data_root / args.split / f"{well_id}__horizontal_well.csv"
        h = load_horizontal_well(h_path)
        g = pred[pred["well_id"] == well_id].copy()
        obs, ranked = build_event_observations(g, h, args)
        problems.append(DecodeProblem(well_id=well_id, h=h, event_obs=obs))
        if len(ranked):
            ranked["well_id"] = well_id
            ranked_frames.append(ranked)
    ranked_all = pd.concat(ranked_frames, ignore_index=True) if ranked_frames else pd.DataFrame()
    return problems, ranked_all


def make_synthetic_problems(args: argparse.Namespace) -> tuple[list[DecodeProblem], pd.DataFrame]:
    rng = np.random.default_rng(int(args.seed))
    problems: list[DecodeProblem] = []
    ranked_frames = []
    for wi in range(int(args.synthetic_wells)):
        well_id = f"synthetic_{wi:04d}"
        n = int(args.synthetic_len)
        visible_n = int(args.synthetic_visible)
        md = np.arange(n, dtype=float)
        anchor = 100.0 + rng.normal(0, 3)
        drift = rng.normal(0.015, 0.012) * np.maximum(md - visible_n, 0)
        curve = anchor + 9.0 * np.sin((md - visible_n) / 180.0 + rng.normal()) + drift
        curve[:visible_n] = anchor + 0.02 * (md[:visible_n] - visible_n) + rng.normal(0, 0.15, size=visible_n)
        tvt_input = np.full(n, np.nan, dtype=float)
        tvt_input[:visible_n] = curve[:visible_n]
        h = pd.DataFrame(
            {
                "MD": md,
                "GR": rng.normal(80, 12, size=n),
                "TVT": curve + rng.normal(0, 0.25, size=n),
                "TVT_input": tvt_input,
                "row_index": np.arange(n, dtype=int),
            }
        )
        pred_rows = []
        event_id = 0
        for row in range(visible_n + 40, n, int(args.synthetic_event_spacing)):
            true_tvt = float(curve[row])
            offsets = np.asarray([0.0, -45.0, 45.0, -90.0, 90.0, rng.normal(0, 25)], dtype=float)
            rng.shuffle(offsets)
            candidates = true_tvt + offsets + rng.normal(0, 4.0, size=len(offsets))
            raw = np.exp(-np.abs(candidates - true_tvt) / 18.0)
            raw = 0.75 * raw + 0.25 * rng.random(len(raw))
            prob = normalize_prob(raw)
            # Occasionally force a plausible alias above the true candidate.
            if rng.random() < 0.18:
                j = int(np.argmax(np.abs(candidates - true_tvt)))
                prob[j] += float(prob.max()) * 1.25
                prob = normalize_prob(prob)
            for cj, (cand, p) in enumerate(zip(candidates, prob)):
                pred_rows.append(
                    {
                        "well_id": well_id,
                        "event_key": f"{well_id}::{event_id}",
                        "h_event_id": event_id,
                        "h_md": float(md[row]),
                        "t_tvt": float(cand),
                        "model_prob": float(p),
                        "score": float(p),
                        "is_positive": float(abs(cand - true_tvt) <= 15.0),
                        "abs_tvt_error": float(abs(cand - true_tvt)),
                    }
                )
            event_id += 1
        pred = pd.DataFrame(pred_rows)
        obs, ranked = build_event_observations(pred, h, args)
        problems.append(DecodeProblem(well_id=well_id, h=h, event_obs=obs))
        ranked_frames.append(ranked)
    ranked_all = pd.concat(ranked_frames, ignore_index=True) if ranked_frames else pd.DataFrame()
    return problems, ranked_all


def run_decode(args: argparse.Namespace, problems: list[DecodeProblem], ranked: pd.DataFrame) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        (
            f"[event-viterbi] mode={args.mode} wells={len(problems)} "
            f"top_k={args.top_k} grid_step={args.grid_step_ft} "
            f"event_weights={args.event_weight_values} baseline_weights={args.baseline_weight_values} "
            f"transition_sigmas={args.transition_sigma_values}"
        ),
        flush=True,
    )
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_problem)(p, args) for p in problems
    )
    line_frames = [x for x, _, _ in results if len(x)]
    metric_frames = [x for _, x, _ in results if len(x)]
    anchor_frames = [x for _, _, x in results if len(x)]
    line = pd.concat(line_frames, ignore_index=True) if line_frames else pd.DataFrame()
    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    anchors = pd.concat(anchor_frames, ignore_index=True) if anchor_frames else pd.DataFrame()
    summary = aggregate_summary(metrics) if len(metrics) else pd.DataFrame()

    write_table(line, args.out_dir / f"line_predictions.{args.prediction_format}")
    write_table(anchors, args.out_dir / f"selected_event_anchor_candidates.{args.prediction_format}")
    write_table(ranked, args.out_dir / f"ranked_event_candidates.{args.prediction_format}")
    metrics.to_csv(args.out_dir / "per_well_metrics.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_method.csv", index=False)
    payload = {
        "mode": args.mode,
        "predictions": str(args.predictions) if args.predictions else None,
        "n_wells": int(len(problems)),
        "summary": summary.to_dict(orient="records"),
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2)[:10000], flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="real")
    ap.add_argument("--predictions", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")

    ap.add_argument("--score-col", default="model_prob")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--min-margin", type=float, default=0.0)
    ap.add_argument("--min-h-confidence", type=float, default=0.0)
    ap.add_argument("--max-h-nan-frac", type=float, default=1.0)

    ap.add_argument("--grid-step-ft", type=float, default=1.0)
    ap.add_argument("--max-states", type=int, default=241)
    ap.add_argument("--state-radius-ft", type=float, default=120.0)
    ap.add_argument("--state-margin-ft", type=float, default=25.0)
    ap.add_argument("--visible-tail-ft", type=float, default=350.0)
    ap.add_argument("--visible-weight", type=float, default=80.0)
    ap.add_argument("--visible-sigma-ft", type=float, default=1.5)
    ap.add_argument("--tail-linear-ft", type=float, default=350.0)

    ap.add_argument("--event-weight-values", type=parse_float_list, default=parse_float_list("2,5,10"))
    ap.add_argument("--event-sigma-ft", type=float, default=18.0)
    ap.add_argument("--event-prob-power", type=float, default=1.0)
    ap.add_argument("--entropy-sigma-weight", type=float, default=0.75)
    ap.add_argument("--margin-weight", type=float, default=2.0)
    ap.add_argument("--event-md-sigma-ft", type=float, default=0.0)

    ap.add_argument("--baseline-weight-values", type=parse_float_list, default=parse_float_list("0,0.02,0.05"))
    ap.add_argument("--baseline-sigma-ft", type=float, default=35.0)
    ap.add_argument("--transition-sigma-values", type=parse_float_list, default=parse_float_list("1,2"))
    ap.add_argument("--transition-weight", type=float, default=1.0)
    ap.add_argument("--max-jump-ft-per-ft", type=float, default=2.0)
    ap.add_argument("--correction-caps", type=parse_float_list, default=parse_float_list("10,20,40,80"))
    ap.add_argument("--gate-delta-thresholds", type=parse_float_list, default=parse_float_list("7.5,9,12"))

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic-wells", type=int, default=80)
    ap.add_argument("--synthetic-len", type=int, default=900)
    ap.add_argument("--synthetic-visible", type=int, default=220)
    ap.add_argument("--synthetic-event-spacing", type=int, default=75)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "real":
        if args.predictions is None:
            raise ValueError("--predictions is required in real mode")
        problems, ranked = load_real_problems(args)
    else:
        problems, ranked = make_synthetic_problems(args)
    run_decode(args, problems, ranked)


if __name__ == "__main__":
    main()
