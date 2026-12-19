#!/usr/bin/env python3
"""Sequence/motif matcher above event-level GR/typewell correspondences.

EventListRanker scores one horizontal event against one typewell event.  This
script scores short event phrases:

    peak -> plateau -> drop -> quiet -> break

against typewell event phrases.  The goal is to produce segment-level
correspondences that are closer to how a geologist validates a match: order,
polarity, relative spacing, local pair evidence, and data quality together.

The script includes a synthetic mode before real OOF application.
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
from rogii.io import discover_wells  # noqa: E402
from rogii.table_store import read_table, write_table  # noqa: E402


EVENT_POLARITY = {
    "upward_gr_step": 1,
    "upward_step": 1,
    "rise": 1,
    "peak": 1,
    "high_plateau": 1,
    "downward_gr_step": -1,
    "downward_step": -1,
    "drop": -1,
    "trough": -1,
    "low_plateau": -1,
    "quiet": 0,
    "plateau": 0,
    "break": 0,
}


@dataclass(frozen=True)
class EventTables:
    h: pd.DataFrame
    t: pd.DataFrame
    pair: pd.DataFrame
    pair_lookup: dict[tuple[int, int], dict[str, float | str | bool]]


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def safe_float(x, default: float = np.nan) -> float:
    try:
        y = float(x)
    except Exception:
        return default
    return y if np.isfinite(y) else default


def event_key_series(df: pd.DataFrame) -> pd.Series:
    if "event_key" in df.columns:
        return df["event_key"].astype(str)
    left = df["well_id"].astype(str) if "well_id" in df.columns else df["case_id"].astype(str)
    return left + "::" + df["h_event_id"].astype(str)


def event_polarity(event_type: str) -> int:
    s = str(event_type)
    if s in EVENT_POLARITY:
        return int(EVENT_POLARITY[s])
    if "up" in s or "peak" in s:
        return 1
    if "down" in s or "trough" in s or "drop" in s:
        return -1
    return 0


def type_similarity(h_type: str, t_type: str) -> float:
    h_type = str(h_type)
    t_type = str(t_type)
    if h_type == t_type:
        return 1.0
    hp = event_polarity(h_type)
    tp = event_polarity(t_type)
    if hp != 0 and hp == tp:
        return 0.65
    if hp == 0 and tp == 0:
        return 0.55
    return 0.0


def normalize_prob(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x) & (x > 0), x, 0.0)
    s = float(x.sum())
    if s <= 0:
        return np.full(len(x), 1.0 / max(len(x), 1), dtype=float)
    return x / s


def sequence_spacing_score(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) <= 2 or len(b) <= 2:
        return 1.0
    da = np.diff(a)
    db = np.diff(b)
    if not np.isfinite(da).all() or not np.isfinite(db).all():
        return 0.0
    sa = float(np.sum(np.abs(da)))
    sb = float(np.sum(np.abs(db)))
    if sa <= 1e-9 or sb <= 1e-9:
        return 0.0
    ra = da / sa
    rb = db / sb
    return float(np.exp(-4.0 * np.mean(np.abs(ra - rb))))


def mean_valid(xs: list[float], default: float = 0.0) -> float:
    arr = np.asarray(xs, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float(default)
    return float(np.mean(arr))


def build_event_tables(df: pd.DataFrame) -> EventTables:
    d = df.copy()
    if "event_key" not in d.columns:
        d["event_key"] = event_key_series(d)
    d["h_event_id"] = pd.to_numeric(d["h_event_id"], errors="coerce").astype("Int64")
    d["t_event_id"] = pd.to_numeric(d["t_event_id"], errors="coerce").astype("Int64")
    d = d[d["h_event_id"].notna() & d["t_event_id"].notna()].copy()
    d["h_event_id"] = d["h_event_id"].astype(int)
    d["t_event_id"] = d["t_event_id"].astype(int)

    h_cols = ["h_event_id", "h_index", "h_md", "h_event_type", "h_confidence", "h_nan_frac", "h_gap_edge", "h_plateau", "true_tvt_at_h"]
    t_cols = ["t_event_id", "t_index", "t_tvt", "t_event_type", "t_confidence", "t_nan_frac", "t_gap_edge", "t_plateau"]
    h_cols = [c for c in h_cols if c in d.columns]
    t_cols = [c for c in t_cols if c in d.columns]

    h = (
        d[h_cols]
        .sort_values(["h_event_id"])
        .groupby("h_event_id", as_index=False)
        .first()
        .sort_values("h_md")
        .reset_index(drop=True)
    )
    t = (
        d[t_cols]
        .sort_values(["t_event_id"])
        .groupby("t_event_id", as_index=False)
        .first()
        .sort_values("t_tvt")
        .reset_index(drop=True)
    )

    score_cols = [
        "model_prob",
        "score",
        "quality_score",
        "raw_corr",
        "deriv_corr",
        "low_corr",
        "shape_score",
        "progress_score",
        "type_compatible",
        "polarity_compatible",
        "abs_tvt_error",
        "is_positive",
        "coarse_min",
        "coarse_max",
        "in_coarse_band",
    ]
    keep_cols = ["h_event_id", "t_event_id", "h_md", "t_tvt", *[c for c in score_cols if c in d.columns]]
    pair = d[keep_cols].copy()
    if "model_prob" not in pair.columns:
        pair["model_prob"] = pd.to_numeric(pair.get("score", 0.0), errors="coerce").fillna(0.0)
    pair_lookup: dict[tuple[int, int], dict[str, float | str | bool]] = {}
    for _, r in pair.iterrows():
        key = (int(r["h_event_id"]), int(r["t_event_id"]))
        pair_lookup[key] = r.to_dict()
    return EventTables(h=h, t=t, pair=pair, pair_lookup=pair_lookup)


def score_motif(
    h_win: pd.DataFrame,
    t_win: pd.DataFrame,
    lookup: dict[tuple[int, int], dict[str, float | str | bool]],
    args: argparse.Namespace,
) -> dict[str, float]:
    pair_probs = []
    pair_scores = []
    shape_scores = []
    corr_scores = []
    type_scores = []
    quality_scores = []
    progress_scores = []
    band_scores = []
    abs_errors = []
    positive_hits = []

    for (_, hr), (_, tr) in zip(h_win.iterrows(), t_win.iterrows()):
        hid = int(hr["h_event_id"])
        tid = int(tr["t_event_id"])
        pr = lookup.get((hid, tid), {})
        p = safe_float(pr.get("model_prob", pr.get("score", 0.0)), 0.0)
        pair_probs.append(float(np.clip(p, 0.0, 1.0)))
        pair_scores.append(safe_float(pr.get("score", p), p))
        shape_scores.append(safe_float(pr.get("shape_score", np.nan), np.nan))
        raw = safe_float(pr.get("raw_corr", np.nan), np.nan)
        der = safe_float(pr.get("deriv_corr", np.nan), np.nan)
        low = safe_float(pr.get("low_corr", np.nan), np.nan)
        corr_scores.append(mean_valid([(raw + 1.0) / 2.0, (der + 1.0) / 2.0, (low + 1.0) / 2.0], default=np.nan))
        type_scores.append(type_similarity(str(hr.get("h_event_type", "")), str(tr.get("t_event_type", ""))))
        hq = safe_float(hr.get("h_confidence", 1.0), 1.0)
        tq = safe_float(tr.get("t_confidence", 1.0), 1.0)
        h_nan = safe_float(hr.get("h_nan_frac", 0.0), 0.0)
        t_nan = safe_float(tr.get("t_nan_frac", 0.0), 0.0)
        h_gap = safe_float(hr.get("h_gap_edge", 0.0), 0.0)
        t_gap = safe_float(tr.get("t_gap_edge", 0.0), 0.0)
        quality_scores.append(float(np.clip(math.sqrt(max(hq, 0.0) * max(tq, 0.0)) * (1 - 0.5 * max(h_nan, t_nan)) * (1 - 0.5 * max(h_gap, t_gap)), 0.0, 1.0)))
        progress_scores.append(safe_float(pr.get("progress_score", np.nan), np.nan))
        if "in_coarse_band" in pr:
            band_scores.append(float(bool(pr.get("in_coarse_band"))))
        if "abs_tvt_error" in pr:
            abs_errors.append(safe_float(pr.get("abs_tvt_error"), np.nan))
        if "is_positive" in pr:
            positive_hits.append(float(bool(pr.get("is_positive"))))

    prob_score = mean_valid(pair_probs)
    log_prob_score = mean_valid([math.log(max(p, 1e-6)) for p in pair_probs], default=math.log(1e-6))
    log_prob_score = float(np.clip((log_prob_score - math.log(1e-6)) / (0.0 - math.log(1e-6)), 0.0, 1.0))
    pair_score = mean_valid(pair_scores)
    shape_score = mean_valid(shape_scores, default=prob_score)
    corr_score = mean_valid(corr_scores, default=shape_score)
    type_score = mean_valid(type_scores)
    quality_score = mean_valid(quality_scores, default=1.0)
    spacing_score = sequence_spacing_score(h_win["h_md"].to_numpy(float), t_win["t_tvt"].to_numpy(float))
    progress_score = mean_valid(progress_scores, default=1.0)
    band_score = mean_valid(band_scores, default=1.0)
    progress_score = 0.5 * progress_score + 0.5 * band_score
    if float(args.min_band_fraction) > 0 and band_scores and band_score < float(args.min_band_fraction):
        progress_score *= 0.1

    motif_score = (
        float(args.w_prob) * prob_score
        + float(args.w_logprob) * log_prob_score
        + float(args.w_shape) * shape_score
        + float(args.w_corr) * corr_score
        + float(args.w_type) * type_score
        + float(args.w_spacing) * spacing_score
        + float(args.w_quality) * quality_score
        + float(args.w_pair_score) * pair_score
        + float(args.w_progress) * progress_score
    )
    denom = (
        float(args.w_prob)
        + float(args.w_logprob)
        + float(args.w_shape)
        + float(args.w_corr)
        + float(args.w_type)
        + float(args.w_spacing)
        + float(args.w_quality)
        + float(args.w_pair_score)
        + float(args.w_progress)
    )
    motif_score = motif_score / max(denom, 1e-9)
    return {
        "motif_score": float(motif_score),
        "prob_score": float(prob_score),
        "log_prob_score": float(log_prob_score),
        "pair_score": float(pair_score),
        "shape_score": float(shape_score),
        "corr_score": float(corr_score),
        "type_score": float(type_score),
        "spacing_score": float(spacing_score),
        "quality_score": float(quality_score),
        "mean_abs_tvt_error": mean_valid(abs_errors, default=np.nan),
        "positive_rate": mean_valid(positive_hits, default=np.nan),
    }


def motif_windows(events: pd.DataFrame, length: int) -> list[pd.DataFrame]:
    if len(events) < int(length):
        return []
    return [events.iloc[i : i + int(length)].copy() for i in range(0, len(events) - int(length) + 1)]


def top_type_candidates_by_h(pair: pd.DataFrame, top_n: int, score_col: str) -> dict[int, set[int]]:
    score = score_col if score_col in pair.columns else ("model_prob" if "model_prob" in pair.columns else "score")
    out: dict[int, set[int]] = {}
    for hid, g in pair.groupby("h_event_id", sort=False):
        gg = g.sort_values(score, ascending=False).head(int(top_n))
        out[int(hid)] = set(pd.to_numeric(gg["t_event_id"], errors="coerce").dropna().astype(int).tolist())
    return out


def top_pair_rows_by_h(pair: pd.DataFrame, top_n: int, score_col: str) -> dict[int, pd.DataFrame]:
    score = score_col if score_col in pair.columns else ("model_prob" if "model_prob" in pair.columns else "score")
    out: dict[int, pd.DataFrame] = {}
    for hid, g in pair.groupby("h_event_id", sort=False):
        out[int(hid)] = g.sort_values(score, ascending=False).head(int(top_n)).copy()
    return out


def passes_prefilter(h_win: pd.DataFrame, t_win: pd.DataFrame, top_by_h: dict[int, set[int]], min_hits: int) -> bool:
    if int(min_hits) <= 0:
        return True
    hits = 0
    for (_, hr), (_, tr) in zip(h_win.iterrows(), t_win.iterrows()):
        hid = int(hr["h_event_id"])
        tid = int(tr["t_event_id"])
        if tid in top_by_h.get(hid, set()):
            hits += 1
    return hits >= int(min_hits)


def candidate_subsequences_for_h_window(
    h_win: pd.DataFrame,
    top_rows_by_h: dict[int, pd.DataFrame],
    t_events: pd.DataFrame,
    args: argparse.Namespace,
) -> list[pd.DataFrame]:
    lists = []
    for _, hr in h_win.iterrows():
        hid = int(hr["h_event_id"])
        g = top_rows_by_h.get(hid)
        if g is None or len(g) == 0:
            return []
        lists.append(g)
    out: list[pd.DataFrame] = []
    max_candidates = int(args.max_subsequence_candidates_per_h_window)
    t_lookup = t_events.set_index("t_event_id", drop=False)

    def rec(pos: int, prev_tvt: float, chosen: list[pd.Series]) -> None:
        if len(out) >= max_candidates:
            return
        if pos == len(lists):
            rows = []
            for r in chosen:
                tid = int(r["t_event_id"])
                if tid in t_lookup.index:
                    rows.append(t_lookup.loc[tid])
                else:
                    rows.append(pd.Series({"t_event_id": tid, "t_tvt": safe_float(r.get("t_tvt"), np.nan), "t_event_type": r.get("t_event_type", "")}))
            out.append(pd.DataFrame(rows).reset_index(drop=True))
            return
        for _, r in lists[pos].iterrows():
            tvt = safe_float(r.get("t_tvt"), np.nan)
            if not np.isfinite(tvt):
                continue
            if pos > 0 and tvt <= prev_tvt + float(args.min_subsequence_tvt_step):
                continue
            rec(pos + 1, tvt, [*chosen, r])

    rec(0, -np.inf, [])
    return out


def rank_metrics(df: pd.DataFrame, score_col: str, error_col: str = "mean_abs_tvt_error") -> dict:
    if len(df) == 0 or error_col not in df.columns:
        return {}
    rows = []
    for _, g in df.groupby("h_motif_key", sort=False):
        gg = g.copy()
        gg[score_col] = pd.to_numeric(gg[score_col], errors="coerce")
        gg[error_col] = pd.to_numeric(gg[error_col], errors="coerce")
        gg = gg[np.isfinite(gg[score_col]) & np.isfinite(gg[error_col])]
        if len(gg) == 0:
            continue
        ranked = gg.sort_values(score_col, ascending=False)
        top_err = float(ranked[error_col].iloc[0])
        rows.append(
            {
                "top1_mean_abs_tvt_error": top_err,
                "top1_within_20ft": float(top_err <= 20.0),
                "top1_within_30ft": float(top_err <= 30.0),
                "oracle_mean_abs_tvt_error": float(ranked[error_col].min()),
            }
        )
    r = pd.DataFrame(rows)
    if len(r) == 0:
        return {}
    return {
        "n_motifs": int(len(r)),
        "top1_mean_abs_tvt_error": float(r["top1_mean_abs_tvt_error"].mean()),
        "top1_within_20ft": float(r["top1_within_20ft"].mean()),
        "top1_within_30ft": float(r["top1_within_30ft"].mean()),
        "oracle_mean_abs_tvt_error": float(r["oracle_mean_abs_tvt_error"].mean()),
        "oracle_gap": float((r["top1_mean_abs_tvt_error"] - r["oracle_mean_abs_tvt_error"]).mean()),
    }


def process_well(well_id: str, pred_well: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = build_event_tables(pred_well)
    h = tables.h
    t = tables.t
    top_by_h = top_type_candidates_by_h(tables.pair, int(args.prefilter_top_t_per_h), args.prefilter_score_col)
    top_rows_by_h = top_pair_rows_by_h(tables.pair, int(args.subsequence_top_t_per_h), args.prefilter_score_col)
    rows = []
    for length in args.motif_lengths:
        h_windows = motif_windows(h, int(length))
        t_windows = motif_windows(t, int(length)) if args.typewell_sequence_mode == "consecutive" else []
        if not h_windows:
            continue
        for h_i, hw in enumerate(h_windows):
            candidates = []
            min_hits = min(int(args.min_aligned_prefilter_hits), int(length))
            if args.typewell_sequence_mode == "subsequence":
                candidate_windows = candidate_subsequences_for_h_window(hw, top_rows_by_h, t, args)
            else:
                candidate_windows = t_windows
            for t_i, tw in enumerate(candidate_windows):
                if not passes_prefilter(hw, tw, top_by_h, min_hits):
                    continue
                s = score_motif(hw, tw, tables.pair_lookup, args)
                true_tvt = pd.to_numeric(hw.get("true_tvt_at_h", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
                t_tvt = pd.to_numeric(tw["t_tvt"], errors="coerce").to_numpy(float)
                if len(true_tvt) == len(t_tvt) and np.isfinite(true_tvt).any():
                    err = np.abs(t_tvt - true_tvt)
                    s["mean_abs_tvt_error"] = float(np.nanmean(err))
                    s["start_abs_tvt_error"] = float(abs(t_tvt[0] - true_tvt[0])) if np.isfinite(true_tvt[0]) else np.nan
                    s["end_abs_tvt_error"] = float(abs(t_tvt[-1] - true_tvt[-1])) if np.isfinite(true_tvt[-1]) else np.nan
                    s["true_start_tvt"] = float(true_tvt[0]) if np.isfinite(true_tvt[0]) else np.nan
                    s["true_end_tvt"] = float(true_tvt[-1]) if np.isfinite(true_tvt[-1]) else np.nan
                else:
                    s["start_abs_tvt_error"] = np.nan
                    s["end_abs_tvt_error"] = np.nan
                    s["true_start_tvt"] = np.nan
                    s["true_end_tvt"] = np.nan
                candidates.append(
                    {
                        "well_id": well_id,
                        "motif_len": int(length),
                        "h_motif_id": int(h_i),
                        "t_motif_id": int(t_i),
                        "h_motif_key": f"{well_id}::L{int(length)}::H{int(h_i)}",
                        "h_start_event_id": int(hw["h_event_id"].iloc[0]),
                        "h_end_event_id": int(hw["h_event_id"].iloc[-1]),
                        "t_start_event_id": int(tw["t_event_id"].iloc[0]),
                        "t_end_event_id": int(tw["t_event_id"].iloc[-1]),
                        "h_start_md": float(hw["h_md"].iloc[0]),
                        "h_end_md": float(hw["h_md"].iloc[-1]),
                        "t_start_tvt": float(tw["t_tvt"].iloc[0]),
                        "t_end_tvt": float(tw["t_tvt"].iloc[-1]),
                        "h_type_sequence": "->".join(hw["h_event_type"].astype(str).tolist()) if "h_event_type" in hw.columns else "",
                        "t_type_sequence": "->".join(tw["t_event_type"].astype(str).tolist()) if "t_event_type" in tw.columns else "",
                        **s,
                    }
                )
            if candidates:
                cand = pd.DataFrame(candidates).sort_values("motif_score", ascending=False).head(int(args.top_motifs_per_h_window))
                rows.append(cand)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out):
        out["motif_rank"] = out.groupby("h_motif_key")["motif_score"].rank(method="first", ascending=False).astype(int)
    summary = pd.DataFrame(
        [
            {
                "well_id": well_id,
                "n_h_events": int(len(h)),
                "n_t_events": int(len(t)),
                "n_motif_candidates": int(len(out)),
                **rank_metrics(out, "motif_score"),
            }
        ]
    )
    return out, summary


def make_synthetic_pairs(args: argparse.Namespace) -> pd.DataFrame:
    rng = np.random.default_rng(int(args.seed))
    tokens = ["peak", "plateau", "drop", "quiet", "break", "rise", "trough"]
    rows = []
    for wi in range(int(args.synthetic_wells)):
        well_id = f"syn_{wi:04d}"
        n_t = int(args.synthetic_type_events)
        base_motifs = [
            ["peak", "plateau", "drop", "quiet", "break"],
            ["rise", "plateau", "drop", "quiet"],
            ["trough", "rise", "peak", "drop"],
            ["quiet", "break", "rise", "plateau"],
        ]
        t_types: list[str] = []
        while len(t_types) < n_t:
            if rng.random() < 0.75:
                t_types.extend(base_motifs[int(rng.integers(0, len(base_motifs)))])
            else:
                t_types.append(tokens[int(rng.integers(0, len(tokens)))])
        t_types = t_types[:n_t]
        t_tvt = np.cumsum(rng.uniform(8, 28, size=n_t)) + 1000.0
        start = int(rng.integers(5, max(6, n_t - int(args.synthetic_h_events) - 5)))
        true_ids = np.arange(start, start + int(args.synthetic_h_events))
        h_types = [t_types[i] for i in true_ids]
        h_md = np.cumsum(rng.uniform(45, 130, size=len(h_types))) + 10000.0
        true_tvt = t_tvt[true_ids] + rng.normal(0, float(args.synthetic_tvt_noise), size=len(true_ids))
        for hi, (ht, hmd, truth) in enumerate(zip(h_types, h_md, true_tvt)):
            for ti, (tt, tvt) in enumerate(zip(t_types, t_tvt)):
                type_s = type_similarity(ht, tt)
                dist_to_truth = abs(tvt - truth)
                same_repeated = type_s > 0.5
                alias_boost = 0.20 * float(same_repeated) * float(rng.random() < float(args.synthetic_alias_frac))
                local = math.exp(-dist_to_truth / max(float(args.synthetic_pair_tau), 1e-6))
                model_prob = np.clip(0.10 + 0.55 * type_s + 0.35 * local + alias_boost + rng.normal(0, 0.06), 0.001, 0.999)
                rows.append(
                    {
                        "well_id": well_id,
                        "case_id": well_id,
                        "h_event_id": hi,
                        "t_event_id": ti,
                        "h_index": hi,
                        "h_md": float(hmd),
                        "t_index": ti,
                        "t_tvt": float(tvt),
                        "true_tvt_at_h": float(truth),
                        "abs_tvt_error": float(dist_to_truth),
                        "is_positive": bool(dist_to_truth <= 20.0),
                        "h_event_type": ht,
                        "t_event_type": tt,
                        "h_confidence": float(rng.uniform(0.65, 1.0)),
                        "t_confidence": float(rng.uniform(0.65, 1.0)),
                        "h_nan_frac": 0.0,
                        "t_nan_frac": 0.0,
                        "h_gap_edge": 0.0,
                        "t_gap_edge": 0.0,
                        "h_plateau": float(ht == "plateau"),
                        "t_plateau": float(tt == "plateau"),
                        "type_compatible": bool(type_s > 0.0),
                        "polarity_compatible": bool(event_polarity(ht) == event_polarity(tt)),
                        "quality_score": float(rng.uniform(0.65, 1.0)),
                        "raw_corr": float(np.clip(2 * type_s - 1 + rng.normal(0, 0.25), -1, 1)),
                        "deriv_corr": float(np.clip(2 * type_s - 1 + rng.normal(0, 0.25), -1, 1)),
                        "low_corr": float(np.clip(2 * type_s - 1 + rng.normal(0, 0.20), -1, 1)),
                        "shape_score": float(np.clip(type_s + rng.normal(0, 0.10), 0, 1)),
                        "progress_score": float(local),
                        "score": float(model_prob),
                        "model_prob": float(model_prob),
                        "event_key": f"{well_id}::{hi}",
                    }
                )
    return pd.DataFrame(rows)


def run_synthetic(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = make_synthetic_pairs(args)
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_well)(str(w), pairs[pairs["well_id"] == w].copy(), args)
        for w in sorted(pairs["well_id"].unique())
    )
    pred = pd.concat([p for p, _ in results if len(p)], ignore_index=True) if results else pd.DataFrame()
    summary = pd.concat([s for _, s in results if len(s)], ignore_index=True) if results else pd.DataFrame()
    return pred, summary


def run_real(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = read_table(args.predictions)
    if "well_id" not in pairs.columns:
        pairs["well_id"] = pairs["case_id"].astype(str)
    pairs["well_id"] = pairs["well_id"].astype(str)
    available = {wp.well_id for wp in discover_wells(args.data_root, args.split)}
    wells = [w for w in sorted(pairs["well_id"].unique()) if w in available]
    if int(args.max_wells) > 0:
        wells = wells[: int(args.max_wells)]
        pairs = pairs[pairs["well_id"].isin(wells)].copy()
    print(f"[motif] real wells={len(wells)} pairs={len(pairs)}", flush=True)
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_well)(w, pairs[pairs["well_id"] == w].copy(), args) for w in wells
    )
    pred = pd.concat([p for p, _ in results if len(p)], ignore_index=True) if results else pd.DataFrame()
    summary = pd.concat([s for _, s in results if len(s)], ignore_index=True) if results else pd.DataFrame()
    return pred, summary


def aggregate_summary(per_well: pd.DataFrame, pred: pd.DataFrame) -> dict:
    out = {
        "n_wells": int(per_well["well_id"].nunique()) if len(per_well) else 0,
        "n_candidates": int(len(pred)),
    }
    metric = rank_metrics(pred, "motif_score")
    out.update({f"global_{k}": v for k, v in metric.items()})
    if len(per_well):
        for col in ["top1_mean_abs_tvt_error", "top1_within_20ft", "top1_within_30ft", "oracle_mean_abs_tvt_error", "oracle_gap"]:
            if col in per_well.columns:
                out[f"mean_well_{col}"] = float(pd.to_numeric(per_well[col], errors="coerce").mean())
    return out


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

    ap.add_argument("--motif-lengths", type=parse_int_list, default=parse_int_list("3,4,5"))
    ap.add_argument("--top-motifs-per-h-window", type=int, default=12)
    ap.add_argument("--typewell-sequence-mode", choices=["subsequence", "consecutive"], default="subsequence")
    ap.add_argument("--prefilter-score-col", default="model_prob")
    ap.add_argument("--prefilter-top-t-per-h", type=int, default=14)
    ap.add_argument("--min-aligned-prefilter-hits", type=int, default=1)
    ap.add_argument("--subsequence-top-t-per-h", type=int, default=5)
    ap.add_argument("--max-subsequence-candidates-per-h-window", type=int, default=2500)
    ap.add_argument("--min-subsequence-tvt-step", type=float, default=-1e-6)
    ap.add_argument("--w-prob", type=float, default=0.24)
    ap.add_argument("--w-logprob", type=float, default=0.12)
    ap.add_argument("--w-shape", type=float, default=0.14)
    ap.add_argument("--w-corr", type=float, default=0.10)
    ap.add_argument("--w-type", type=float, default=0.16)
    ap.add_argument("--w-spacing", type=float, default=0.14)
    ap.add_argument("--w-quality", type=float, default=0.06)
    ap.add_argument("--w-pair-score", type=float, default=0.04)
    ap.add_argument("--w-progress", type=float, default=0.0)

    ap.add_argument("--synthetic-wells", type=int, default=64)
    ap.add_argument("--synthetic-type-events", type=int, default=80)
    ap.add_argument("--synthetic-h-events", type=int, default=28)
    ap.add_argument("--synthetic-alias-frac", type=float, default=0.35)
    ap.add_argument("--synthetic-tvt-noise", type=float, default=2.0)
    ap.add_argument("--synthetic-pair-tau", type=float, default=30.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "real" and args.predictions is None:
        raise ValueError("--predictions is required in real mode")
    print(f"[motif] mode={args.mode} lengths={args.motif_lengths} out={args.out_dir}", flush=True)
    pred, per_well = run_synthetic(args) if args.mode == "synthetic" else run_real(args)
    payload = {
        "mode": args.mode,
        "motif_lengths": [int(x) for x in args.motif_lengths],
        **aggregate_summary(per_well, pred),
    }
    write_table(pred, args.out_dir / f"motif_predictions.{args.prediction_format}")
    per_well.to_csv(args.out_dir / "per_well_summary.csv", index=False)
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
