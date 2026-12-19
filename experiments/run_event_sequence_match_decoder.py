#!/usr/bin/env python3
"""Sequence-constrained decoder for EventListRanker GR/typewell matches.

EventListRanker scores each horizontal event's candidate typewell matches mostly
locally.  This script adds the missing inductive bias: a well's event matches
should form a coherent TVT sequence, not independent aliases.

For each well:
  event state = one candidate typewell event for one horizontal event
  emission    = -log(EventListRanker probability)
  transition  = TVT jump / MD rate / curvature penalties

The output keeps the original candidate table but adds `seq_score` and
`seq_selected`, so downstream decoders can use `--score-col seq_score`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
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


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x) & (x > 0), x, 0.0)
    s = float(x.sum())
    if s <= 0:
        return np.full(len(x), 1.0 / max(len(x), 1), dtype=float)
    return x / s


def event_key_series(df: pd.DataFrame) -> pd.Series:
    if "event_key" in df.columns:
        return df["event_key"].astype(str)
    left = df["well_id"].astype(str) if "well_id" in df.columns else df["case_id"].astype(str)
    return left + "::" + df["h_event_id"].astype(str)


def prediction_start_index(h: pd.DataFrame) -> int:
    if "TVT_input" not in h.columns:
        return len(h)
    missing = h["TVT_input"].isna().to_numpy()
    idx = np.flatnonzero(missing)
    return int(idx[0]) if len(idx) else len(h)


def tail_slope(h: pd.DataFrame, tail_ft: float) -> float:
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


def build_candidate_lists(df: pd.DataFrame, score_col: str, max_candidates: int) -> list[pd.DataFrame]:
    d = df.copy()
    if "event_key" not in d.columns:
        d["event_key"] = event_key_series(d)
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce").fillna(0.0)
    d["h_md"] = pd.to_numeric(d["h_md"], errors="coerce")
    d["t_tvt"] = pd.to_numeric(d["t_tvt"], errors="coerce")
    d = d[np.isfinite(d["h_md"]) & np.isfinite(d["t_tvt"])].copy()
    lists = []
    for _, g in d.groupby("event_key", sort=False):
        gg = g.sort_values(score_col, ascending=False).head(int(max_candidates)).copy()
        if len(gg) == 0:
            continue
        lists.append(gg)
    lists.sort(key=lambda g: float(pd.to_numeric(g["h_md"], errors="coerce").median()))
    return lists


def transition_cost(
    prev_tvt: np.ndarray,
    cur_tvt: np.ndarray,
    dm: float,
    preferred_slope: float,
    rate_sigma: float,
    max_abs_rate: float,
    jump_weight: float,
) -> np.ndarray:
    dm = max(float(dm), 1.0)
    delta = cur_tvt[None, :] - prev_tvt[:, None]
    rate = delta / dm
    preferred = float(preferred_slope)
    cost = 0.5 * ((rate - preferred) / max(float(rate_sigma), 1e-6)) ** 2
    cost += float(jump_weight) * np.abs(delta) / max(dm, 1.0)
    if float(max_abs_rate) > 0:
        cost += 1.0e6 * (np.abs(rate) > float(max_abs_rate))
    return cost


def decode_one_setting(
    lists: list[pd.DataFrame],
    score_col: str,
    preferred_slope: float,
    rate_sigma: float,
    max_abs_rate: float,
    jump_weight: float,
    curvature_weight: float,
    local_weight: float,
    lock_min_score: float,
    lock_min_margin: float,
    lock_penalty: float,
) -> tuple[list[int], float]:
    n = len(lists)
    if n == 0:
        return [], float("nan")
    tvts = [pd.to_numeric(g["t_tvt"], errors="coerce").to_numpy(float) for g in lists]
    mds = [float(pd.to_numeric(g["h_md"], errors="coerce").median()) for g in lists]
    probs = [normalize(pd.to_numeric(g[score_col], errors="coerce").fillna(0.0).to_numpy(float)) for g in lists]
    costs = []
    for p in probs:
        c = float(local_weight) * (-np.log(np.clip(p, 1e-9, 1.0)))
        margin = float(p[0] - p[1]) if len(p) > 1 else 1.0
        if float(lock_penalty) > 0 and (float(p[0]) >= float(lock_min_score) or margin >= float(lock_min_margin)):
            c[1:] += float(lock_penalty)
        costs.append(c)
    dp = costs[0].astype(float).copy()
    backs: list[np.ndarray] = []
    prev_delta_best: np.ndarray | None = None
    for i in range(1, n):
        trans = transition_cost(
            tvts[i - 1],
            tvts[i],
            dm=mds[i] - mds[i - 1],
            preferred_slope=preferred_slope,
            rate_sigma=rate_sigma,
            max_abs_rate=max_abs_rate,
            jump_weight=jump_weight,
        )
        if curvature_weight > 0 and prev_delta_best is not None:
            cur_delta = tvts[i][None, :] - tvts[i - 1][:, None]
            # Use previous best incoming delta per previous state as a cheap
            # second-order smoothness approximation.
            trans += float(curvature_weight) * np.abs(cur_delta - prev_delta_best[:, None]) / max(mds[i] - mds[i - 1], 1.0)
        total = dp[:, None] + trans
        bp = np.argmin(total, axis=0)
        best_prev = total[bp, np.arange(len(tvts[i]))]
        if i == 1:
            prev_delta_best = tvts[i] - tvts[i - 1][bp]
        else:
            prev_delta_best = tvts[i] - tvts[i - 1][bp]
        dp = best_prev + costs[i]
        backs.append(bp.astype(np.int32))
    path = [0] * n
    path[-1] = int(np.argmin(dp))
    best = float(dp[path[-1]])
    for i in range(n - 1, 0, -1):
        path[i - 1] = int(backs[i - 1][path[i]])
    return path, best


def score_path_abs_error(lists: list[pd.DataFrame], path: list[int]) -> tuple[float, float]:
    errs = []
    hits = []
    for g, j in zip(lists, path):
        if "abs_tvt_error" not in g.columns:
            continue
        err = float(pd.to_numeric(g.iloc[int(j)]["abs_tvt_error"], errors="coerce"))
        if np.isfinite(err):
            errs.append(err)
            hits.append(float(err <= 30.0))
    if not errs:
        return float("nan"), float("nan")
    return float(np.mean(errs)), float(np.mean(hits))


def process_well(well_id: str, pred_well: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    h_path = args.data_root / args.split / f"{well_id}__horizontal_well.csv"
    h = load_horizontal_well(h_path) if h_path.exists() else pd.DataFrame()
    slope = tail_slope(h, float(args.tail_linear_ft)) if len(h) else 0.0
    lists = build_candidate_lists(pred_well, args.score_col, int(args.max_candidates))
    if len(lists) == 0:
        out = pred_well.copy()
        out["seq_score"] = pd.to_numeric(out.get(args.score_col, 0.0), errors="coerce").fillna(0.0)
        out["seq_selected"] = 0
        out["seq_rank"] = np.nan
        return out, pd.DataFrame()

    rows = []
    selected_path: list[int] | None = None
    selected_cost = float("inf")
    for rate_sigma in args.rate_sigma_values:
        for jump_weight in args.jump_weight_values:
            for curvature_weight in args.curvature_weight_values:
                path, cost = decode_one_setting(
                    lists,
                    args.score_col,
                    preferred_slope=slope * float(args.tail_slope_weight),
                    rate_sigma=float(rate_sigma),
                    max_abs_rate=float(args.max_abs_rate),
                    jump_weight=float(jump_weight),
                    curvature_weight=float(curvature_weight),
                    local_weight=float(args.local_weight),
                    lock_min_score=float(args.lock_min_score),
                    lock_min_margin=float(args.lock_min_margin),
                    lock_penalty=float(args.lock_penalty),
                )
                mean_abs, hit30 = score_path_abs_error(lists, path)
                rows.append(
                    {
                        "well_id": well_id,
                        "rate_sigma": float(rate_sigma),
                        "jump_weight": float(jump_weight),
                        "curvature_weight": float(curvature_weight),
                        "path_cost": float(cost),
                        "n_events": int(len(path)),
                        "seq_top1_abs_tvt_error": mean_abs,
                        "seq_top1_within_30ft": hit30,
                    }
                )
                if (
                    abs(float(rate_sigma) - float(args.selected_rate_sigma)) < 1e-12
                    and abs(float(jump_weight) - float(args.selected_jump_weight)) < 1e-12
                    and abs(float(curvature_weight) - float(args.selected_curvature_weight)) < 1e-12
                ):
                    selected_path = path
                    selected_cost = float(cost)

    if selected_path is None:
        selected_path, selected_cost = decode_one_setting(
            lists,
            args.score_col,
            preferred_slope=slope * float(args.tail_slope_weight),
            rate_sigma=float(args.selected_rate_sigma),
            max_abs_rate=float(args.max_abs_rate),
            jump_weight=float(args.selected_jump_weight),
            curvature_weight=float(args.selected_curvature_weight),
            local_weight=float(args.local_weight),
            lock_min_score=float(args.lock_min_score),
            lock_min_margin=float(args.lock_min_margin),
            lock_penalty=float(args.lock_penalty),
        )
        mean_abs, hit30 = score_path_abs_error(lists, selected_path)
        rows.append(
            {
                "well_id": well_id,
                "rate_sigma": float(args.selected_rate_sigma),
                "jump_weight": float(args.selected_jump_weight),
                "curvature_weight": float(args.selected_curvature_weight),
                "path_cost": float(selected_cost),
                "n_events": int(len(selected_path)),
                "seq_top1_abs_tvt_error": mean_abs,
                "seq_top1_within_30ft": hit30,
            }
        )

    out = pred_well.copy()
    if "event_key" not in out.columns:
        out["event_key"] = event_key_series(out)
    out["seq_score"] = pd.to_numeric(out.get(args.score_col, 0.0), errors="coerce").fillna(0.0).to_numpy(float)
    out["seq_selected"] = 0
    out["seq_rank"] = np.nan
    out["seq_path_cost"] = selected_cost
    if selected_path is not None:
        for g, j in zip(lists, selected_path):
            idx = g.index[int(j)]
            selected_tvt = float(pd.to_numeric(g.iloc[int(j)]["t_tvt"], errors="coerce"))
            out.loc[idx, "seq_selected"] = 1
            out.loc[idx, "seq_rank"] = 1
            if args.sequence_score_mode == "hard":
                out.loc[g.index, "seq_score"] = (
                    pd.to_numeric(out.loc[g.index, args.score_col], errors="coerce").fillna(0.0).to_numpy(float)
                    * float(args.nonselected_scale)
                )
                out.loc[idx, "seq_score"] = 1.0
            else:
                tvt = pd.to_numeric(out.loc[g.index, "t_tvt"], errors="coerce").to_numpy(float)
                local = pd.to_numeric(out.loc[g.index, args.score_col], errors="coerce").fillna(0.0).to_numpy(float)
                sigma = max(float(args.path_tvt_sigma), 1e-6)
                path_prior = np.exp(-0.5 * ((tvt - selected_tvt) / sigma) ** 2)
                factor = 1.0 + float(args.selected_boost) * path_prior
                out.loc[g.index, "seq_score"] = local * factor
    metrics = pd.DataFrame(rows)
    if len(metrics):
        metrics["selected_setting"] = (
            (np.abs(metrics["rate_sigma"] - float(args.selected_rate_sigma)) < 1e-12)
            & (np.abs(metrics["jump_weight"] - float(args.selected_jump_weight)) < 1e-12)
            & (np.abs(metrics["curvature_weight"] - float(args.selected_curvature_weight)) < 1e-12)
        ).astype(int)
    return out, metrics


def rank_metrics(df: pd.DataFrame, score_col: str) -> dict:
    if "abs_tvt_error" not in df.columns:
        return {}
    rows = []
    d = df.copy()
    if "event_key" not in d.columns:
        d["event_key"] = event_key_series(d)
    for _, g in d.groupby("event_key", sort=False):
        gg = g.copy()
        gg["abs_tvt_error"] = pd.to_numeric(gg["abs_tvt_error"], errors="coerce")
        gg[score_col] = pd.to_numeric(gg[score_col], errors="coerce")
        gg = gg[np.isfinite(gg["abs_tvt_error"]) & np.isfinite(gg[score_col])]
        if len(gg) == 0:
            continue
        ranked = gg.sort_values(score_col, ascending=False)
        top_abs = float(ranked["abs_tvt_error"].iloc[0])
        rows.append(
            {
                "top1_abs_tvt_error": top_abs,
                "top1_within_30ft": float(top_abs <= 30.0),
                "oracle_abs_tvt_error": float(ranked["abs_tvt_error"].min()),
            }
        )
    r = pd.DataFrame(rows)
    if len(r) == 0:
        return {}
    return {
        f"{score_col}_events": int(len(r)),
        f"{score_col}_top1_abs_tvt_error": float(r["top1_abs_tvt_error"].mean()),
        f"{score_col}_top1_within_30ft": float(r["top1_within_30ft"].mean()),
        f"{score_col}_oracle_abs_tvt_error": float(r["oracle_abs_tvt_error"].mean()),
        f"{score_col}_oracle_gap": float((r["top1_abs_tvt_error"] - r["oracle_abs_tvt_error"]).mean()),
    }


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    if len(metrics) == 0:
        return pd.DataFrame()
    keys = ["rate_sigma", "jump_weight", "curvature_weight"]
    rows = []
    for vals, g in metrics.groupby(keys):
        selected = g[g["selected_setting"] == 1] if "selected_setting" in g.columns else g
        rows.append(
            {
                "rate_sigma": vals[0],
                "jump_weight": vals[1],
                "curvature_weight": vals[2],
                "n_wells": int(g["well_id"].nunique()),
                "mean_event_abs": float(g["seq_top1_abs_tvt_error"].mean()),
                "mean_event_hit30": float(g["seq_top1_within_30ft"].mean()),
                "selected_wells": int(selected["well_id"].nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values(["mean_event_abs", "mean_event_hit30"], ascending=[True, False])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--score-col", default="model_prob")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--rate-sigma-values", type=parse_float_list, default=parse_float_list("0.25,0.5,1.0"))
    ap.add_argument("--jump-weight-values", type=parse_float_list, default=parse_float_list("0,0.03,0.08"))
    ap.add_argument("--curvature-weight-values", type=parse_float_list, default=parse_float_list("0,0.03"))
    ap.add_argument("--selected-rate-sigma", type=float, default=0.5)
    ap.add_argument("--selected-jump-weight", type=float, default=0.0)
    ap.add_argument("--selected-curvature-weight", type=float, default=0.0)
    ap.add_argument("--local-weight", type=float, default=2.5)
    ap.add_argument("--lock-min-score", type=float, default=0.55)
    ap.add_argument("--lock-min-margin", type=float, default=0.25)
    ap.add_argument("--lock-penalty", type=float, default=8.0)
    ap.add_argument("--max-abs-rate", type=float, default=2.0)
    ap.add_argument("--tail-linear-ft", type=float, default=350.0)
    ap.add_argument("--tail-slope-weight", type=float, default=0.0)
    ap.add_argument("--sequence-score-mode", choices=["soft", "hard"], default="soft")
    ap.add_argument("--selected-boost", type=float, default=4.0)
    ap.add_argument("--path-tvt-sigma", type=float, default=15.0)
    ap.add_argument("--nonselected-scale", type=float, default=1.0e-4)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred = read_table(args.predictions)
    if "well_id" not in pred.columns:
        pred["well_id"] = pred["case_id"].astype(str)
    pred["well_id"] = pred["well_id"].astype(str)
    available = {wp.well_id for wp in discover_wells(args.data_root, args.split)}
    wells = [w for w in sorted(pred["well_id"].unique().tolist()) if w in available]
    if args.max_wells > 0:
        wells = wells[: int(args.max_wells)]
        pred = pred[pred["well_id"].isin(wells)].copy()
    print(
        (
            f"[event-seq] predictions={args.predictions} wells={len(wells)} pairs={len(pred)} "
            f"max_candidates={args.max_candidates} rate_sigma={args.rate_sigma_values} "
            f"jump_weight={args.jump_weight_values} curvature={args.curvature_weight_values}"
        ),
        flush=True,
    )
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_well)(w, pred[pred["well_id"] == w].copy(), args) for w in wells
    )
    pred_out = pd.concat([p for p, _ in results if len(p)], ignore_index=True) if results else pd.DataFrame()
    metrics = pd.concat([m for _, m in results if len(m)], ignore_index=True) if results else pd.DataFrame()
    summary_by_setting = summarize(metrics)
    global_metrics = {}
    if len(pred_out):
        global_metrics.update(rank_metrics(pred_out, args.score_col))
        global_metrics.update(rank_metrics(pred_out, "seq_score"))
    payload = {
        "predictions": str(args.predictions),
        "n_wells": int(len(wells)),
        "n_pairs": int(len(pred)),
        "selected_rate_sigma": float(args.selected_rate_sigma),
        "selected_jump_weight": float(args.selected_jump_weight),
        "selected_curvature_weight": float(args.selected_curvature_weight),
        "sequence_score_mode": str(args.sequence_score_mode),
        "selected_boost": float(args.selected_boost),
        "path_tvt_sigma": float(args.path_tvt_sigma),
        **global_metrics,
        "best_settings": summary_by_setting.head(20).to_dict(orient="records") if len(summary_by_setting) else [],
    }
    write_table(pred_out, args.out_dir / f"sequenced_predictions.{args.prediction_format}")
    metrics.to_csv(args.out_dir / "per_well_sequence_settings.csv", index=False)
    summary_by_setting.to_csv(args.out_dir / "summary_by_setting.csv", index=False)
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2)[:10000], flush=True)


if __name__ == "__main__":
    main()
