#!/usr/bin/env python3
"""Particle filter with event-match anchors as probabilistic attractors.

This experiment tests a more expressive alternative to the current Viterbi
decoder.  EventListRanker matches are not treated as hard TVT observations.
They define sparse, uncertain attractor fields.  Particles carry both TVT and a
latent slope/action, so the filter can represent "go up", "hold", and "go down"
without pretending the true dTVT/dMD is known.

The script has a synthetic mode used as a sanity gate and a real OOF mode that
consumes EventListRanker pair predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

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
class PFProblem:
    well_id: str
    h: pd.DataFrame
    event_obs: list[EventObservation]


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


def eval_mask(h: pd.DataFrame) -> np.ndarray:
    if "TVT_input" not in h.columns:
        return np.zeros(len(h), dtype=bool)
    out = h["TVT_input"].isna().to_numpy().copy()
    if "TVT" in h.columns:
        out &= h["TVT"].notna().to_numpy()
    return out


def last_visible_anchor(h: pd.DataFrame) -> tuple[int, float]:
    if "TVT_input" not in h.columns:
        y = h["TVT"].to_numpy(float) if "TVT" in h.columns else np.array([0.0])
        return 0, float(np.nanmedian(y))
    vis = h["TVT_input"].notna().to_numpy()
    if not vis.any():
        y = h["TVT"].to_numpy(float) if "TVT" in h.columns else np.array([0.0])
        return 0, float(np.nanmedian(y))
    idx = int(np.flatnonzero(vis)[-1])
    return idx, float(h.loc[idx, "TVT_input"])


def fit_tail_slope(h: pd.DataFrame, tail_ft: float) -> float:
    if "TVT_input" not in h.columns or "MD" not in h.columns:
        return 0.0
    vis = h["TVT_input"].notna().to_numpy()
    if int(vis.sum()) < 2:
        return 0.0
    d = h.loc[vis, ["MD", "TVT_input"]].copy()
    md_max = float(d["MD"].max())
    d = d[d["MD"] >= md_max - float(tail_ft)]
    if len(d) < 2:
        d = h.loc[vis, ["MD", "TVT_input"]].tail(min(int(vis.sum()), 50))
    x = d["MD"].to_numpy(float)
    y = d["TVT_input"].to_numpy(float)
    if len(np.unique(x)) < 2:
        return 0.0
    slope, _ = np.polyfit(x, y, 1)
    return float(slope) if np.isfinite(slope) else 0.0


def event_key_series(df: pd.DataFrame) -> pd.Series:
    if "event_key" in df.columns:
        return df["event_key"].astype(str)
    left = df["well_id"].astype(str) if "well_id" in df.columns else df["case_id"].astype(str)
    return left + "::" + df["h_event_id"].astype(str)


def nearest_row(md: np.ndarray, value: float) -> int:
    if len(md) == 0 or not np.isfinite(value):
        return -1
    return int(np.argmin(np.abs(md - float(value))))


def build_event_observations(pred: pd.DataFrame, h: pd.DataFrame, args: argparse.Namespace) -> list[EventObservation]:
    if len(pred) == 0:
        return []
    df = pred.copy()
    if "event_key" not in df.columns:
        df["event_key"] = event_key_series(df)
    if args.score_col not in df.columns:
        raise ValueError(f"score column {args.score_col!r} not present")
    df[args.score_col] = pd.to_numeric(df[args.score_col], errors="coerce").fillna(0.0)
    md = h["MD"].to_numpy(float)
    rows: list[EventObservation] = []
    for _, g in df.groupby("event_key", sort=False):
        gg = g.copy()
        gg["t_tvt"] = pd.to_numeric(gg["t_tvt"], errors="coerce")
        gg["h_md"] = pd.to_numeric(gg["h_md"], errors="coerce")
        gg = gg[np.isfinite(gg["t_tvt"]) & np.isfinite(gg["h_md"])].copy()
        if len(gg) == 0:
            continue
        gg = gg.sort_values(args.score_col, ascending=False).reset_index(drop=True)
        top_score = float(gg.loc[0, args.score_col])
        top2_score = float(gg.loc[1, args.score_col]) if len(gg) > 1 else 0.0
        margin = top_score - top2_score
        if top_score < float(args.min_score) or margin < float(args.min_margin):
            continue
        if "h_confidence" in gg.columns and float(pd.to_numeric(gg.loc[0, "h_confidence"], errors="coerce")) < float(args.min_h_confidence):
            continue
        if "h_nan_frac" in gg.columns and float(pd.to_numeric(gg.loc[0, "h_nan_frac"], errors="coerce")) > float(args.max_h_nan_frac):
            continue
        top = gg.head(int(args.top_k))
        prob = normalize_prob(top[args.score_col].to_numpy(float))
        tvt = top["t_tvt"].to_numpy(float)
        row = nearest_row(md, float(top["h_md"].iloc[0]))
        if row < 0:
            continue
        rows.append(
            EventObservation(
                row=row,
                md=float(md[row]),
                tvt=tvt.astype(float),
                prob=prob.astype(float),
                top_score=top_score,
                margin=margin,
                entropy=normalized_entropy(prob),
            )
        )
    return sorted(rows, key=lambda e: e.row)


def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def event_log_likelihood(tvt: np.ndarray, obs: EventObservation, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-6)
    centers = obs.tvt[np.isfinite(obs.tvt)]
    if len(centers) == 0:
        return np.zeros(len(tvt), dtype=float)
    prob = normalize_prob(obs.prob[: len(obs.tvt)][np.isfinite(obs.tvt)])
    z = np.log(np.clip(prob, 1e-12, 1.0))[None, :] - 0.5 * ((tvt[:, None] - centers[None, :]) / sigma) ** 2
    return logsumexp(z, axis=1)


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, positions, side="left")


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, q, side="left").clip(0, len(v) - 1)])


def event_by_row(event_obs: list[EventObservation], n_rows: int) -> dict[int, list[EventObservation]]:
    out: dict[int, list[EventObservation]] = {}
    for obs in event_obs:
        if 0 <= obs.row < n_rows:
            out.setdefault(int(obs.row), []).append(obs)
    return out


def run_particle_filter(problem: PFProblem, args: argparse.Namespace, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = problem.h.copy()
    well_id = problem.well_id
    md = h["MD"].to_numpy(float)
    n = len(h)
    last_vis, anchor = last_visible_anchor(h)
    start = int(last_vis)
    rows = np.arange(start, n, dtype=int)
    event_map = event_by_row(problem.event_obs, n)
    rng = np.random.default_rng(seed)
    n_particles = int(args.n_particles)
    action_values = np.asarray(args.action_slopes, dtype=float)
    action_prob = normalize_prob(np.asarray(args.action_probs, dtype=float))
    if len(action_prob) != len(action_values):
        action_prob = np.full(len(action_values), 1.0 / max(len(action_values), 1))

    tail_slope = fit_tail_slope(h, float(args.tail_linear_ft))
    tvt = anchor + rng.normal(0.0, float(args.init_sigma_ft), size=n_particles)
    slope = tail_slope + rng.normal(0.0, float(args.init_slope_sigma), size=n_particles)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=float)

    mean_pred = np.full(n, anchor, dtype=float)
    median_pred = np.full(n, anchor, dtype=float)
    q10 = np.full(n, anchor, dtype=float)
    q90 = np.full(n, anchor, dtype=float)
    ess_arr = np.full(n, np.nan, dtype=float)
    event_ll_count = np.zeros(n, dtype=int)
    selected_action_mean = np.full(n, np.nan, dtype=float)

    prev_row = start
    for row in rows:
        dm = max(float(md[row] - md[prev_row]), 1e-6) if row != prev_row else 1.0
        actions = rng.choice(action_values, size=n_particles, p=action_prob)
        selected_action_mean[row] = float(np.mean(actions))
        slope = (
            float(args.slope_persistence) * slope
            + (1.0 - float(args.slope_persistence)) * actions
            + rng.normal(0.0, float(args.slope_noise) * math.sqrt(dm), size=n_particles)
        )
        slope = np.clip(slope, -float(args.max_abs_slope), float(args.max_abs_slope))
        tvt = tvt + slope * dm + rng.normal(0.0, float(args.process_sigma_ft) * math.sqrt(dm), size=n_particles)

        logw = np.log(np.clip(weights, 1e-300, 1.0))
        if float(args.anchor_prior_weight) > 0:
            logw += float(args.anchor_prior_weight) * (-0.5 * ((tvt - anchor) / max(float(args.anchor_prior_sigma_ft), 1e-6)) ** 2)

        for obs in event_map.get(int(row), []):
            sigma = float(args.event_sigma_ft) * (1.0 + float(args.entropy_sigma_weight) * obs.entropy)
            ll = event_log_likelihood(tvt, obs, sigma)
            conf = (max(obs.top_score, 1e-6) ** float(args.event_prob_power)) * (
                1.0 + float(args.margin_weight) * max(obs.margin, 0.0)
            )
            logw += float(args.event_weight) * conf * ll
            event_ll_count[row] += 1
            if float(args.attractor_alpha) > 0:
                centers = obs.tvt[np.isfinite(obs.tvt)]
                if len(centers):
                    p = normalize_prob(obs.prob[: len(obs.tvt)][np.isfinite(obs.tvt)])
                    target = rng.choice(centers, size=n_particles, p=p)
                    alpha = float(args.attractor_alpha) * min(conf, float(args.max_attractor_conf))
                    tvt = tvt + alpha * (target - tvt)

        lw_max = float(np.max(logw))
        w = np.exp(logw - lw_max)
        sw = float(w.sum())
        if sw <= 0 or not np.isfinite(sw):
            weights = np.full(n_particles, 1.0 / n_particles)
        else:
            weights = w / sw
        ess = 1.0 / float(np.sum(weights * weights))
        ess_arr[row] = ess
        if ess < float(args.resample_ess_frac) * n_particles:
            idx = systematic_resample(weights, rng)
            tvt = tvt[idx] + rng.normal(0.0, float(args.roughen_tvt_ft), size=n_particles)
            slope = slope[idx] + rng.normal(0.0, float(args.roughen_slope), size=n_particles)
            weights = np.full(n_particles, 1.0 / n_particles)

        mean_pred[row] = float(np.sum(weights * tvt))
        median_pred[row] = weighted_quantile(tvt, weights, 0.5)
        q10[row] = weighted_quantile(tvt, weights, 0.1)
        q90[row] = weighted_quantile(tvt, weights, 0.9)
        prev_row = int(row)

    out = pd.DataFrame(
        {
            "well_id": well_id,
            "row_index": h["row_index"].to_numpy(int) if "row_index" in h.columns else np.arange(n, dtype=int),
            "MD": md,
            "eval_mask": eval_mask(h),
            "pred_anchor_hold": anchor,
            "pred_pf_mean": mean_pred,
            "pred_pf_median": median_pred,
            "pred_pf_q10": q10,
            "pred_pf_q90": q90,
            "pf_ess": ess_arr,
            "pf_event_count": event_ll_count,
            "pf_action_mean": selected_action_mean,
        }
    )
    if "TVT" in h.columns:
        out["TVT_true"] = h["TVT"].to_numpy(float)
    if "TVT_input" in h.columns:
        out["TVT_input"] = h["TVT_input"].to_numpy(float)

    y = out["TVT_true"].to_numpy(float) if "TVT_true" in out.columns else np.full(n, np.nan)
    m = out["eval_mask"].to_numpy(bool)
    metric_rows = []
    for col in ["pred_anchor_hold", "pred_pf_mean", "pred_pf_median"]:
        yh = out[col].to_numpy(float)
        metric_rows.append(
            {
                "well_id": well_id,
                "method": col,
                "n_eval": int(m.sum()),
                "rmse": rmse(yh[m], y[m]),
                "mae": mae(yh[m], y[m]),
                "bias": float(np.nanmean(yh[m] - y[m])) if int(m.sum()) else np.nan,
                "n_event_anchors": int(len(problem.event_obs)),
                "mean_ess": float(np.nanmean(ess_arr[m])) if int(m.sum()) else np.nan,
                "event_rows": int(np.sum(event_ll_count > 0)),
            }
        )
    return out, pd.DataFrame(metric_rows)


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
                "mean_ess": float(np.nanmean(g["mean_ess"])) if "mean_ess" in g.columns else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("pooled_rmse")


def make_synthetic_problem(well_id: str, seed: int, args: argparse.Namespace) -> PFProblem:
    rng = np.random.default_rng(seed)
    n_visible = int(args.synthetic_visible)
    n_eval = int(args.synthetic_eval)
    n = n_visible + n_eval
    md = np.arange(n, dtype=float)
    tvt = np.full(n, 100.0, dtype=float)
    slope = np.zeros(n, dtype=float)
    # Piecewise latent actions: hold, climb, drop, recover.
    cuts = [n_visible, n_visible + n_eval // 4, n_visible + n_eval // 2, n_visible + 3 * n_eval // 4, n]
    slopes = rng.choice([0.0, 0.015, -0.015, 0.025, -0.025], size=4, replace=True)
    for a, b, s in zip(cuts[:-1], cuts[1:], slopes):
        slope[a:b] = s
    for i in range(1, n):
        tvt[i] = tvt[i - 1] + slope[i] + rng.normal(0.0, 0.04)
    tvt_input = tvt.copy()
    tvt_input[n_visible:] = np.nan
    h = pd.DataFrame({"MD": md, "TVT": tvt, "TVT_input": tvt_input, "row_index": np.arange(n, dtype=int)})
    event_obs = []
    for row in range(n_visible + 40, n, int(args.synthetic_event_spacing)):
        true_center = tvt[row] + rng.normal(0.0, float(args.synthetic_anchor_noise))
        alias_offsets = rng.choice([-45.0, -30.0, 30.0, 45.0], size=2, replace=False)
        centers = np.array([true_center, true_center + alias_offsets[0], true_center + alias_offsets[1]], dtype=float)
        if rng.random() < float(args.synthetic_alias_frac):
            centers[[0, 1]] = centers[[1, 0]]
            prob = np.array([0.55, 0.35, 0.10], dtype=float)
        else:
            prob = np.array([0.70, 0.20, 0.10], dtype=float)
        event_obs.append(
            EventObservation(
                row=row,
                md=float(md[row]),
                tvt=centers,
                prob=normalize_prob(prob),
                top_score=float(prob[0]),
                margin=float(prob[0] - prob[1]),
                entropy=normalized_entropy(prob),
            )
        )
    return PFProblem(well_id=well_id, h=h, event_obs=event_obs)


def build_real_problems(args: argparse.Namespace) -> list[PFProblem]:
    pred = read_table(args.predictions)
    if "well_id" not in pred.columns:
        pred["well_id"] = pred["case_id"].astype(str)
    pred["well_id"] = pred["well_id"].astype(str)
    available = {wp.well_id for wp in discover_wells(args.data_root, args.split)}
    wells = [w for w in sorted(pred["well_id"].unique().tolist()) if w in available]
    if args.max_wells > 0:
        wells = wells[: int(args.max_wells)]
    problems = []
    for w in wells:
        h_path = args.data_root / args.split / f"{w}__horizontal_well.csv"
        h = load_horizontal_well(h_path)
        obs = build_event_observations(pred[pred["well_id"] == w].copy(), h, args)
        problems.append(PFProblem(well_id=w, h=h, event_obs=obs))
    return problems


def run_synthetic(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    problems = [make_synthetic_problem(f"syn_{i:04d}", int(args.seed) + i, args) for i in range(int(args.synthetic_wells))]
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(run_particle_filter)(p, args, int(args.seed) + 10000 + i) for i, p in enumerate(problems)
    )
    lines = pd.concat([x for x, _ in results], ignore_index=True)
    metrics = pd.concat([m for _, m in results], ignore_index=True)
    return lines, metrics


def run_real(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    problems = build_real_problems(args)
    print(f"[event-attractor-pf] real wells={len(problems)} particles={args.n_particles}", flush=True)
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(run_particle_filter)(p, args, int(args.seed) + i) for i, p in enumerate(problems)
    )
    lines = pd.concat([x for x, _ in results], ignore_index=True) if results else pd.DataFrame()
    metrics = pd.concat([m for _, m in results], ignore_index=True) if results else pd.DataFrame()
    return lines, metrics


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--score-col", default="model_prob")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--min-margin", type=float, default=0.0)
    ap.add_argument("--min-h-confidence", type=float, default=0.0)
    ap.add_argument("--max-h-nan-frac", type=float, default=1.0)

    ap.add_argument("--n-particles", type=int, default=768)
    ap.add_argument("--init-sigma-ft", type=float, default=0.5)
    ap.add_argument("--init-slope-sigma", type=float, default=0.01)
    ap.add_argument("--tail-linear-ft", type=float, default=350.0)
    ap.add_argument("--action-slopes", type=parse_float_list, default=parse_float_list("-0.03,-0.015,0,0.015,0.03"))
    ap.add_argument("--action-probs", type=parse_float_list, default=parse_float_list("0.12,0.18,0.40,0.18,0.12"))
    ap.add_argument("--slope-persistence", type=float, default=0.92)
    ap.add_argument("--slope-noise", type=float, default=0.0015)
    ap.add_argument("--max-abs-slope", type=float, default=0.08)
    ap.add_argument("--process-sigma-ft", type=float, default=0.04)

    ap.add_argument("--event-weight", type=float, default=0.55)
    ap.add_argument("--event-sigma-ft", type=float, default=14.0)
    ap.add_argument("--entropy-sigma-weight", type=float, default=1.0)
    ap.add_argument("--event-prob-power", type=float, default=1.0)
    ap.add_argument("--margin-weight", type=float, default=0.0)
    ap.add_argument("--attractor-alpha", type=float, default=0.025)
    ap.add_argument("--max-attractor-conf", type=float, default=2.0)
    ap.add_argument("--anchor-prior-weight", type=float, default=0.004)
    ap.add_argument("--anchor-prior-sigma-ft", type=float, default=18.0)
    ap.add_argument("--resample-ess-frac", type=float, default=0.45)
    ap.add_argument("--roughen-tvt-ft", type=float, default=0.3)
    ap.add_argument("--roughen-slope", type=float, default=0.002)

    ap.add_argument("--synthetic-wells", type=int, default=64)
    ap.add_argument("--synthetic-visible", type=int, default=160)
    ap.add_argument("--synthetic-eval", type=int, default=720)
    ap.add_argument("--synthetic-event-spacing", type=int, default=80)
    ap.add_argument("--synthetic-anchor-noise", type=float, default=4.0)
    ap.add_argument("--synthetic-alias-frac", type=float, default=0.25)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "real" and args.predictions is None:
        raise ValueError("--predictions is required in real mode")
    print(
        (
            f"[event-attractor-pf] mode={args.mode} out={args.out_dir} particles={args.n_particles} "
            f"event_weight={args.event_weight} alpha={args.attractor_alpha}"
        ),
        flush=True,
    )
    lines, metrics = run_synthetic(args) if args.mode == "synthetic" else run_real(args)
    summary = aggregate_summary(metrics)
    write_table(lines, args.out_dir / f"line_predictions.{args.prediction_format}")
    metrics.to_csv(args.out_dir / "per_well_metrics.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_method.csv", index=False)
    payload = {
        "mode": args.mode,
        "n_lines": int(len(lines)),
        "n_wells": int(metrics["well_id"].nunique()) if len(metrics) else 0,
        "summary": summary.to_dict(orient="records"),
        "params": {
            "n_particles": int(args.n_particles),
            "event_weight": float(args.event_weight),
            "event_sigma_ft": float(args.event_sigma_ft),
            "attractor_alpha": float(args.attractor_alpha),
            "anchor_prior_weight": float(args.anchor_prior_weight),
            "action_slopes": [float(x) for x in args.action_slopes],
            "action_probs": [float(x) for x in args.action_probs],
        },
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2)[:12000], flush=True)


if __name__ == "__main__":
    main()
