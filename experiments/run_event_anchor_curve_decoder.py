#!/usr/bin/env python3
"""Decode ranked GR event correspondences into 1 ft TVT curves.

The event-list ranker answers a local question:
    for this horizontal GR event, which typewell event is most likely?

This script answers the deployed question:
    do those ranked event anchors produce a better continuous TVT curve?

It is intentionally conservative:
  * TVT_input visible samples are hard anchors.
  * Event anchors are soft, confidence-weighted anchors.
  * The curve is decoded with robust local-linear smoothing over MD.
  * Several smoothing bandwidths are evaluated in one run.

For train OOF, true TVT is used only for metrics.  The curve construction uses
only MD, TVT_input, and ranked event predictions.
"""

from __future__ import annotations

import argparse
import json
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
class AnchorSet:
    md: np.ndarray
    tvt: np.ndarray
    weight: np.ndarray
    fixed: np.ndarray
    source: np.ndarray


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


def aggregate_duplicate_anchors(anchors: AnchorSet) -> AnchorSet:
    df = pd.DataFrame(
        {
            "md": anchors.md,
            "tvt": anchors.tvt,
            "weight": anchors.weight,
            "fixed": anchors.fixed.astype(int),
            "source": anchors.source.astype(str),
        }
    )
    df = df[np.isfinite(df["md"]) & np.isfinite(df["tvt"]) & np.isfinite(df["weight"]) & (df["weight"] > 0)].copy()
    if len(df) == 0:
        return anchors
    rows = []
    for md, g in df.groupby("md", sort=True):
        w = g["weight"].to_numpy(float)
        y = g["tvt"].to_numpy(float)
        fixed = bool(g["fixed"].max() > 0)
        rows.append(
            {
                "md": float(md),
                "tvt": float(np.sum(w * y) / max(float(w.sum()), 1e-12)),
                "weight": float(w.sum()),
                "fixed": fixed,
                "source": "+".join(sorted(set(g["source"].astype(str).tolist()))),
            }
        )
    out = pd.DataFrame(rows)
    return AnchorSet(
        md=out["md"].to_numpy(float),
        tvt=out["tvt"].to_numpy(float),
        weight=out["weight"].to_numpy(float),
        fixed=out["fixed"].to_numpy(bool),
        source=out["source"].to_numpy(str),
    )


def local_linear_predict(
    x_eval: np.ndarray,
    x_anchor: np.ndarray,
    y_anchor: np.ndarray,
    weight: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    x = np.asarray(x_eval, dtype=float)
    xa = np.asarray(x_anchor, dtype=float)
    ya = np.asarray(y_anchor, dtype=float)
    wa = np.asarray(weight, dtype=float)
    if len(xa) == 0:
        return np.full(len(x), np.nan, dtype=float)
    dx = xa[None, :] - x[:, None]
    w = wa[None, :] * np.exp(-0.5 * (dx / max(float(bandwidth), 1e-6)) ** 2)
    s0 = w.sum(axis=1)
    s1 = (w * dx).sum(axis=1)
    s2 = (w * dx * dx).sum(axis=1)
    t0 = (w * ya[None, :]).sum(axis=1)
    t1 = (w * dx * ya[None, :]).sum(axis=1)
    den = s0 * s2 - s1 * s1
    out = np.full(len(x), np.nan, dtype=float)
    good = (s0 > 1e-12) & (np.abs(den) > 1e-12)
    out[good] = (t0[good] * s2[good] - t1[good] * s1[good]) / den[good]
    weak = (s0 > 1e-12) & ~good
    out[weak] = t0[weak] / s0[weak]
    if np.isnan(out).any():
        nearest = np.argmin(np.abs(dx), axis=1)
        out = np.where(np.isfinite(out), out, ya[nearest])
    return out


def robust_local_linear_predict(
    x_eval: np.ndarray,
    anchors: AnchorSet,
    bandwidth: float,
    huber_ft: float,
    iterations: int,
) -> np.ndarray:
    a = aggregate_duplicate_anchors(anchors)
    if len(a.md) == 0:
        return np.full(len(x_eval), np.nan, dtype=float)
    w = a.weight.astype(float).copy()
    base_w = w.copy()
    for _ in range(max(0, int(iterations))):
        pred_at_anchors = local_linear_predict(a.md, a.md, a.tvt, w, bandwidth)
        residual = np.abs(pred_at_anchors - a.tvt)
        factor = np.ones_like(w)
        event = ~a.fixed
        factor[event] = np.minimum(1.0, float(huber_ft) / np.maximum(residual[event], 1e-6))
        w = np.where(a.fixed, base_w, base_w * factor)
    return local_linear_predict(x_eval, a.md, a.tvt, w, bandwidth)


def selected_event_anchors(pred: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(pred) == 0:
        return pd.DataFrame(), pd.DataFrame()
    df = pred.copy()
    if "event_key" not in df.columns:
        df["event_key"] = df["well_id"].astype(str) + "::" + df["h_event_id"].astype(str)
    df[args.score_col] = pd.to_numeric(df[args.score_col], errors="coerce").fillna(0.0)
    rows = []
    all_ranked = []
    for event_key, g in df.groupby("event_key", sort=False):
        gg = g.sort_values(args.score_col, ascending=False).reset_index(drop=True)
        top = gg.iloc[0].copy()
        top2 = float(gg.loc[1, args.score_col]) if len(gg) > 1 else 0.0
        top_score = float(top[args.score_col])
        top["event_key"] = event_key
        top["top_score"] = top_score
        top["top2_score"] = top2
        top["score_margin"] = top_score - top2
        rows.append(top)
        gg["candidate_rank"] = np.arange(1, len(gg) + 1)
        all_ranked.append(gg)
    top_df = pd.DataFrame(rows)
    ranked = pd.concat(all_ranked, ignore_index=True) if all_ranked else pd.DataFrame()
    keep = np.ones(len(top_df), dtype=bool)
    keep &= pd.to_numeric(top_df["top_score"], errors="coerce").fillna(0.0).to_numpy(float) >= float(args.min_score)
    keep &= pd.to_numeric(top_df["score_margin"], errors="coerce").fillna(0.0).to_numpy(float) >= float(args.min_margin)
    if "h_confidence" in top_df.columns:
        keep &= pd.to_numeric(top_df["h_confidence"], errors="coerce").fillna(0.0).to_numpy(float) >= float(args.min_h_confidence)
    if "h_nan_frac" in top_df.columns:
        keep &= pd.to_numeric(top_df["h_nan_frac"], errors="coerce").fillna(1.0).to_numpy(float) <= float(args.max_h_nan_frac)
    top_df = top_df[keep].copy()
    return top_df, ranked


def build_anchors(h: pd.DataFrame, event_top: pd.DataFrame, args: argparse.Namespace) -> AnchorSet:
    md_parts = []
    tvt_parts = []
    w_parts = []
    fixed_parts = []
    source_parts = []

    if "TVT_input" in h.columns:
        vis = h["TVT_input"].notna().to_numpy()
        d = h.loc[vis, ["MD", "TVT_input"]].copy()
        if len(d):
            start = prediction_start_index(h)
            ps_md = float(h.loc[max(0, start - 1), "MD"]) if start > 0 else float(d["MD"].max())
            tail = d[d["MD"] >= ps_md - float(args.visible_tail_ft)]
            if len(tail) == 0:
                tail = d.tail(1)
            if int(args.visible_stride) > 1 and len(tail) > 2:
                tail = tail.iloc[:: int(args.visible_stride)].copy()
                last_visible = d.tail(1)
                if float(last_visible["MD"].iloc[0]) not in set(tail["MD"].astype(float).tolist()):
                    tail = pd.concat([tail, last_visible], ignore_index=True)
            md_parts.append(tail["MD"].to_numpy(float))
            tvt_parts.append(tail["TVT_input"].to_numpy(float))
            w_parts.append(np.full(len(tail), float(args.visible_weight), dtype=float))
            fixed_parts.append(np.ones(len(tail), dtype=bool))
            source_parts.append(np.full(len(tail), "visible", dtype=object))

    if len(event_top):
        prob = pd.to_numeric(event_top["top_score"], errors="coerce").fillna(0.0).to_numpy(float)
        margin = pd.to_numeric(event_top["score_margin"], errors="coerce").fillna(0.0).to_numpy(float)
        conf = np.clip(prob, 1e-6, 1.0) ** float(args.event_prob_power)
        conf *= 1.0 + float(args.margin_weight) * np.maximum(margin, 0.0)
        md = pd.to_numeric(event_top["h_md"], errors="coerce").to_numpy(float)
        tvt = pd.to_numeric(event_top["t_tvt"], errors="coerce").to_numpy(float)
        good = np.isfinite(md) & np.isfinite(tvt) & np.isfinite(conf)
        if good.any():
            md_parts.append(md[good])
            tvt_parts.append(tvt[good])
            w_parts.append(float(args.event_weight) * conf[good])
            fixed_parts.append(np.zeros(int(good.sum()), dtype=bool))
            source_parts.append(np.full(int(good.sum()), "event", dtype=object))

    if not md_parts:
        return AnchorSet(
            md=np.array([], dtype=float),
            tvt=np.array([], dtype=float),
            weight=np.array([], dtype=float),
            fixed=np.array([], dtype=bool),
            source=np.array([], dtype=object),
        )
    return AnchorSet(
        md=np.concatenate(md_parts).astype(float),
        tvt=np.concatenate(tvt_parts).astype(float),
        weight=np.concatenate(w_parts).astype(float),
        fixed=np.concatenate(fixed_parts).astype(bool),
        source=np.concatenate(source_parts).astype(object),
    )


def process_well(well_id: str, pred: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    h_path = args.data_root / args.split / f"{well_id}__horizontal_well.csv"
    if not h_path.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    h = load_horizontal_well(h_path)
    if "MD" not in h.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    g = pred[pred["well_id"].astype(str) == str(well_id)].copy()
    event_top, ranked = selected_event_anchors(g, args)
    anchors = build_anchors(h, event_top, args)
    md = h["MD"].to_numpy(float)
    out = pd.DataFrame(
        {
            "well_id": str(well_id),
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
        anchor_hold = float(h.loc[vis, "TVT_input"].iloc[-1])
        out["pred_anchor_hold"] = anchor_hold
    else:
        out["pred_anchor_hold"] = np.nan
    tail_fit = fit_tail_linear(h, args.tail_linear_ft) if "TVT_input" in h.columns else None
    if tail_fit is None:
        out["pred_tail_linear"] = out["pred_anchor_hold"].to_numpy(float)
    else:
        slope, intercept = tail_fit
        out["pred_tail_linear"] = slope * md + intercept

    for bw in args.bandwidths:
        col = f"pred_event_kernel_bw{int(round(float(bw)))}"
        if len(anchors.md) == 0:
            out[col] = out["pred_anchor_hold"].to_numpy(float)
        else:
            out[col] = robust_local_linear_predict(
                md,
                anchors,
                bandwidth=float(bw),
                huber_ft=float(args.huber_ft),
                iterations=int(args.robust_iterations),
            )
        anchor_ref = out["pred_anchor_hold"].to_numpy(float)
        if np.isfinite(anchor_ref).any():
            raw = out[col].to_numpy(float)
            for cap in args.correction_caps:
                cap_name = int(round(float(cap)))
                out[f"{col}_clip{cap_name}"] = anchor_ref + np.clip(raw - anchor_ref, -float(cap), float(cap))

    gate_mask = out["eval_mask"].to_numpy(bool) if "eval_mask" in out.columns else np.ones(len(out), dtype=bool)
    anchor_ref = out["pred_anchor_hold"].to_numpy(float)
    if np.isfinite(anchor_ref).any() and args.gate_delta_thresholds:
        event_cols = [c for c in out.columns if c.startswith("pred_event_kernel_") and "_clip" in c]
        for col in event_cols:
            raw = out[col].to_numpy(float)
            delta = raw[gate_mask] - anchor_ref[gate_mask]
            delta_abs_mean = float(np.nanmean(np.abs(delta))) if len(delta) else 0.0
            for thr in args.gate_delta_thresholds:
                thr_name = str(float(thr)).replace(".", "p")
                gated_col = f"{col}_gate_delta{thr_name}"
                out[gated_col] = raw if delta_abs_mean >= float(thr) else anchor_ref

    metric_rows = []
    m = out["eval_mask"].to_numpy(bool)
    y = out["TVT_true"].to_numpy(float) if "TVT_true" in out.columns else np.full(len(out), np.nan)
    for col in [c for c in out.columns if c.startswith("pred_")]:
        yh = out[col].to_numpy(float)
        metric_rows.append(
            {
                "well_id": str(well_id),
                "method": col,
                "n_eval": int(m.sum()),
                "rmse": rmse(yh[m], y[m]),
                "mae": mae(yh[m], y[m]),
                "bias": float(np.nanmean(yh[m] - y[m])) if int(m.sum()) else np.nan,
                "n_event_anchors": int(len(event_top)),
                "n_all_pairs": int(len(g)),
                "n_anchor_points": int(len(anchors.md)),
            }
        )
    metrics = pd.DataFrame(metric_rows)

    anchor_df = pd.DataFrame(
        {
            "well_id": str(well_id),
            "anchor_md": anchors.md,
            "anchor_tvt": anchors.tvt,
            "anchor_weight": anchors.weight,
            "anchor_fixed": anchors.fixed,
            "anchor_source": anchors.source,
        }
    )
    return out, metrics, anchor_df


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
            }
        )
    return pd.DataFrame(rows).sort_values("pooled_rmse")


def parse_bandwidths(text: str) -> list[float]:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("--bandwidths cannot be empty")
    return vals


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--score-col", default="model_prob")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--min-margin", type=float, default=0.0)
    ap.add_argument("--min-h-confidence", type=float, default=0.0)
    ap.add_argument("--max-h-nan-frac", type=float, default=1.0)
    ap.add_argument("--bandwidths", type=parse_bandwidths, default=parse_bandwidths("80,160,320,640"))
    ap.add_argument("--correction-caps", type=parse_float_list, default=parse_float_list("30,60,100"))
    ap.add_argument("--gate-delta-thresholds", type=parse_float_list, default=parse_float_list(""))
    ap.add_argument("--visible-tail-ft", type=float, default=350.0)
    ap.add_argument("--visible-stride", type=int, default=8)
    ap.add_argument("--visible-weight", type=float, default=30.0)
    ap.add_argument("--event-weight", type=float, default=8.0)
    ap.add_argument("--event-prob-power", type=float, default=1.0)
    ap.add_argument("--margin-weight", type=float, default=2.0)
    ap.add_argument("--huber-ft", type=float, default=60.0)
    ap.add_argument("--robust-iterations", type=int, default=3)
    ap.add_argument("--tail-linear-ft", type=float, default=350.0)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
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

    print(
        (
            f"[curve-decoder] predictions={args.predictions} wells={len(wells)} "
            f"pairs={len(pred)} score_col={args.score_col} bandwidths={args.bandwidths}"
        ),
        flush=True,
    )
    results = Parallel(n_jobs=max(1, int(args.jobs)), prefer="processes")(
        delayed(process_well)(w, pred[pred["well_id"] == w].copy(), args) for w in wells
    )
    line_frames = [x for x, _, _ in results if len(x)]
    metric_frames = [x for _, x, _ in results if len(x)]
    anchor_frames = [x for _, _, x in results if len(x)]
    line = pd.concat(line_frames, ignore_index=True) if line_frames else pd.DataFrame()
    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    anchors = pd.concat(anchor_frames, ignore_index=True) if anchor_frames else pd.DataFrame()
    summary = aggregate_summary(metrics) if len(metrics) else pd.DataFrame()

    write_table(line, args.out_dir / f"line_predictions.{args.prediction_format}")
    write_table(anchors, args.out_dir / f"selected_anchors.{args.prediction_format}")
    metrics.to_csv(args.out_dir / "per_well_metrics.csv", index=False)
    summary.to_csv(args.out_dir / "summary_by_method.csv", index=False)
    payload = {
        "predictions": str(args.predictions),
        "n_wells": int(len(wells)),
        "n_pairs": int(len(pred)),
        "score_col": args.score_col,
        "bandwidths": [float(x) for x in args.bandwidths],
        "summary": summary.to_dict(orient="records"),
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2)[:8000], flush=True)


if __name__ == "__main__":
    main()
