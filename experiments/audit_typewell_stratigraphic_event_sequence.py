#!/usr/bin/env python3
"""Audit Typewell as a stratigraphic event sequence.

This is the first "deeper context" audit.  It does not train a model and does
not try to align raw GR_h to GR_typewell directly.

Question:
    When TVT_true(MD) is projected onto the Typewell, does the horizontal well
    read a coherent sequence of Typewell GR events?

Procedure per well:
  1. Smooth Typewell GR(TVT).
  2. Detect significant extrema and build native event intervals.
  3. Project each horizontal TVT_true(MD) onto the Typewell event interval.
  4. Measure the resulting event trajectory:
       - residence time per event,
       - event jumps,
       - reversals/backtracking,
       - compression/expansion of MD span vs Typewell TVT span,
       - whether large TVT drift happens by long residence, event jump, or both.

This is heavily parallelized because each well is independent.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_typewell_stratigraphic_event_sequence"
    wells: str = ""
    max_wells: int = 0
    mask: str = "eval"
    workers: int = 0
    smooth_window_tvt_ft: float = 8.0
    min_event_sep_tvt_ft: float = 12.0
    min_event_swing_gr_z: float = 0.35
    min_segment_tvt_ft: float = 2.0
    stable_event_jump: int = 0
    diagnostic_wells: int = 24
    export_point_level: bool = False
    seed: int = 7


def parse_wells(text: str) -> list[str] | None:
    wells = [w.strip() for w in text.split(",") if w.strip()]
    return wells or None


def load_paths(npz_root: Path, split: str, wells: list[str] | None) -> list[Path]:
    if wells:
        return [npz_root / split / f"{w}.npz" for w in wells]
    index_path = npz_root / f"{split}_index.json"
    if index_path.exists():
        rows = json.loads(index_path.read_text(encoding="utf-8"))
        paths: list[Path] = []
        for row in rows:
            p = Path(str(row["path"]).replace("\\", "/"))
            paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
        return sorted(paths, key=lambda p: p.stem)
    return sorted((npz_root / split).glob("*.npz"))


def robust_z(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(y)
    mad = np.nanmedian(np.abs(y - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = np.nanstd(y)
    if not np.isfinite(scale) or scale < 1e-6:
        return np.zeros_like(y, dtype=np.float32)
    return np.nan_to_num((y - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    xp = x[m]
    fp = y[m]
    order = np.argsort(xp)
    xp = xp[order]
    fp = fp[order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def ffill_bfill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    finite = np.isfinite(out)
    if not np.any(finite):
        return np.full_like(out, np.nan)
    idx = np.where(finite, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = out[idx]
    finite = np.isfinite(out)
    idx = np.where(finite, np.arange(len(out)), len(out) - 1)
    idx = np.minimum.accumulate(idx[::-1])[::-1]
    return out[idx]


def rolling_window_from_axis(axis: np.ndarray, width: float) -> int:
    axis = np.asarray(axis, dtype=np.float64)
    d = np.diff(axis[np.isfinite(axis)])
    d = np.abs(d[d != 0])
    step = float(np.nanmedian(d)) if len(d) else 0.5
    if not np.isfinite(step) or step <= 1e-6:
        step = 0.5
    win = max(3, int(round(float(width) / step)))
    if win % 2 == 0:
        win += 1
    return win


def smooth_by_axis(axis: np.ndarray, y: np.ndarray, width: float) -> np.ndarray:
    win = rolling_window_from_axis(axis, width)
    s = pd.Series(np.asarray(y, dtype=np.float64))
    out = s.rolling(win, center=True, min_periods=max(2, win // 4)).median()
    out = out.rolling(win, center=True, min_periods=max(2, win // 4)).mean()
    arr = out.to_numpy(np.float64)
    m = np.isfinite(arr)
    if int(m.sum()) < 2:
        return np.asarray(y, dtype=np.float32)
    return np.interp(axis, axis[m], arr[m], left=arr[m][0], right=arr[m][-1]).astype(np.float32)


def finite_typewell(t_tvt: np.ndarray, t_gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(t_tvt) & np.isfinite(t_gr)
    tvt = np.asarray(t_tvt[m], dtype=np.float64)
    gr = np.asarray(t_gr[m], dtype=np.float64)
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    keep = np.concatenate([[True], np.diff(tvt) > 1e-9])
    return tvt[keep].astype(np.float32), gr[keep].astype(np.float32)


def select_mask(h_tvt: np.ndarray, h_gr: np.ndarray, h_tvt_input: np.ndarray, z: Any, cfg: CFG) -> np.ndarray:
    base = np.isfinite(h_tvt) & np.isfinite(h_gr)
    if cfg.mask == "all":
        return base
    if cfg.mask == "visible":
        visible = z["h_visible_mask"].astype(bool) if "h_visible_mask" in z.files else np.isfinite(h_tvt_input)
        return base & visible
    if cfg.mask == "eval":
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        return base & eval_mask
    raise ValueError(f"Unknown mask: {cfg.mask}")


def detect_events(tvt: np.ndarray, gr_z_smooth: np.ndarray, cfg: CFG) -> pd.DataFrame:
    tvt = np.asarray(tvt, dtype=np.float64)
    y = np.asarray(gr_z_smooth, dtype=np.float64)
    if len(tvt) < 5:
        return pd.DataFrame()
    dy = np.diff(y)
    sign = np.sign(dy)
    # Fill flat zones with nearest non-zero derivative sign.
    for i in range(1, len(sign)):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    for i in range(len(sign) - 2, -1, -1):
        if sign[i] == 0:
            sign[i] = sign[i + 1]
    raw: list[tuple[int, str]] = [(0, "start")]
    for i in range(1, len(sign)):
        if sign[i - 1] > 0 and sign[i] < 0:
            raw.append((i, "peak"))
        elif sign[i - 1] < 0 and sign[i] > 0:
            raw.append((i, "trough"))
    raw.append((len(tvt) - 1, "end"))

    kept: list[tuple[int, str]] = []
    for idx, typ in raw:
        if not kept:
            kept.append((idx, typ))
            continue
        last_idx, last_typ = kept[-1]
        sep = abs(float(tvt[idx] - tvt[last_idx]))
        swing = abs(float(y[idx] - y[last_idx]))
        if typ in {"start", "end"} or sep >= cfg.min_event_sep_tvt_ft or swing >= cfg.min_event_swing_gr_z:
            kept.append((idx, typ))
        else:
            # For two same-direction close extrema, keep the more extreme one.
            if typ == last_typ == "peak" and y[idx] > y[last_idx]:
                kept[-1] = (idx, typ)
            elif typ == last_typ == "trough" and y[idx] < y[last_idx]:
                kept[-1] = (idx, typ)

    # Remove intervals that are too short by merging their right boundary.
    cleaned: list[tuple[int, str]] = []
    for idx, typ in kept:
        if cleaned and abs(float(tvt[idx] - tvt[cleaned[-1][0]])) < cfg.min_segment_tvt_ft and typ != "end":
            continue
        cleaned.append((idx, typ))
    if cleaned[-1][0] != len(tvt) - 1:
        cleaned.append((len(tvt) - 1, "end"))

    return pd.DataFrame(
        {
            "event_order": np.arange(len(cleaned), dtype=int),
            "type_idx": [int(i) for i, _ in cleaned],
            "event_type": [str(t) for _, t in cleaned],
            "event_tvt": [float(tvt[i]) for i, _ in cleaned],
            "event_gr_z": [float(y[i]) for i, _ in cleaned],
        }
    )


def build_segments(well: str, events: pd.DataFrame, tvt: np.ndarray, gr_z: np.ndarray, gr_z_smooth: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if len(events) < 2:
        return pd.DataFrame()
    for sid, (a, b) in enumerate(zip(events.iloc[:-1].itertuples(index=False), events.iloc[1:].itertuples(index=False))):
        i0 = int(a.type_idx)
        i1 = int(b.type_idx)
        if i1 <= i0:
            continue
        sl = slice(i0, i1 + 1)
        span = float(tvt[i1] - tvt[i0])
        rows.append(
            {
                "well": well,
                "segment_id": sid,
                "start_event_type": str(a.event_type),
                "end_event_type": str(b.event_type),
                "type_idx_start": i0,
                "type_idx_end": i1,
                "tvt_start": float(tvt[i0]),
                "tvt_end": float(tvt[i1]),
                "tvt_span": span,
                "gr_z_start": float(gr_z_smooth[i0]),
                "gr_z_end": float(gr_z_smooth[i1]),
                "gr_z_delta": float(gr_z_smooth[i1] - gr_z_smooth[i0]),
                "gr_z_mean": float(np.nanmean(gr_z[sl])),
                "gr_z_range": float(np.nanmax(gr_z[sl]) - np.nanmin(gr_z[sl])),
            }
        )
    return pd.DataFrame(rows)


def segment_ids_for_tvt(values: np.ndarray, segments: pd.DataFrame) -> np.ndarray:
    starts = segments["tvt_start"].to_numpy(np.float64)
    ends = segments["tvt_end"].to_numpy(np.float64)
    # Typewell TVT axis is ascending in our caches.
    idx = np.searchsorted(ends, values, side="right")
    idx = np.clip(idx, 0, len(segments) - 1)
    outside = ~np.isfinite(values) | (values < starts[0]) | (values > ends[-1])
    idx = idx.astype(np.int64)
    idx[outside] = -1
    return idx


def compress_runs(segment_id: np.ndarray, md: np.ndarray, tvt: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    valid = segment_id >= 0
    if int(valid.sum()) == 0:
        return pd.DataFrame()
    idx = np.flatnonzero(valid)
    seg = segment_id[idx]
    start = 0
    for i in range(1, len(seg) + 1):
        if i == len(seg) or seg[i] != seg[start]:
            ii = idx[start:i]
            rows.append(
                {
                    "run_id": len(rows),
                    "segment_id": int(seg[start]),
                    "n_rows": int(len(ii)),
                    "md_start": float(md[ii[0]]),
                    "md_end": float(md[ii[-1]]),
                    "md_span": float(md[ii[-1]] - md[ii[0]]),
                    "tvt_start": float(tvt[ii[0]]),
                    "tvt_end": float(tvt[ii[-1]]),
                    "tvt_span": float(tvt[ii[-1]] - tvt[ii[0]]),
                }
            )
            start = i
    return pd.DataFrame(rows)


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {"mean": np.nan, "median": np.nan, "p90": np.nan, "p95": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "max": float(np.max(y)),
    }


def analyze_one(path_str: str, cfg_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = CFG(**cfg_dict)
    path = Path(path_str)
    try:
        with np.load(path, allow_pickle=False) as z:
            well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
            md = z["h_MD"].astype(np.float64)
            h_gr = z["h_GR"].astype(np.float64)
            h_tvt = z["h_TVT"].astype(np.float64)
            h_tvt_input = z["h_TVT_input"].astype(np.float64)
            t_tvt_raw = z["t_TVT"].astype(np.float64)
            t_gr_raw = z["t_GR"].astype(np.float64)
            mask = select_mask(h_tvt, h_gr, h_tvt_input, z, cfg)

        t_tvt, t_gr = finite_typewell(t_tvt_raw, t_gr_raw)
        if len(t_tvt) < 8 or int(mask.sum()) < 8:
            return {"summary": {"well": path.stem, "valid": False, "reason": "too_few_points"}, "points": [], "runs": [], "segments": [], "events": []}

        t_gr_z = robust_z(t_gr)
        t_gr_z_s = smooth_by_axis(t_tvt, t_gr_z, cfg.smooth_window_tvt_ft)
        events = detect_events(t_tvt, t_gr_z_s, cfg)
        segments = build_segments(well, events, t_tvt, t_gr_z, t_gr_z_s)
        if len(segments) < 2:
            return {"summary": {"well": well, "valid": False, "reason": "too_few_segments"}, "points": [], "runs": [], "segments": [], "events": []}

        rows = np.flatnonzero(mask)
        h_md = md[rows]
        h_true = h_tvt[rows]
        anchor = ffill_bfill(h_tvt_input)[rows]
        seg_id = segment_ids_for_tvt(h_true, segments)
        anchor_seg_id = segment_ids_for_tvt(anchor, segments)
        point = pd.DataFrame(
            {
                "well": well,
                "row_id": rows,
                "MD": h_md,
                "TVT_true": h_true,
                "TVT_anchor": anchor,
                "segment_id": seg_id,
                "anchor_segment_id": anchor_seg_id,
                "segment_delta_from_anchor": seg_id.astype(float) - anchor_seg_id.astype(float),
            }
        )
        point = point[point["segment_id"] >= 0].reset_index(drop=True)
        if len(point) < 4:
            return {"summary": {"well": well, "valid": False, "reason": "no_projected_points"}, "points": [], "runs": [], "segments": [], "events": []}

        runs = compress_runs(point["segment_id"].to_numpy(int), point["MD"].to_numpy(float), point["TVT_true"].to_numpy(float))
        if not runs.empty:
            runs.insert(0, "well", well)
            seg_span_map = segments.set_index("segment_id")["tvt_span"].to_dict()
            runs["typewell_segment_tvt_span"] = runs["segment_id"].map(seg_span_map).astype(float)
            runs["compression_md_per_tvt"] = runs["md_span"] / np.maximum(np.abs(runs["typewell_segment_tvt_span"]), 1e-6)

        trans = np.diff(point["segment_id"].to_numpy(int))
        nz_trans = trans[trans != 0]
        backward = nz_trans[nz_trans < 0]
        forward = nz_trans[nz_trans > 0]
        abs_jump = np.abs(nz_trans)
        anchor_rmse = float(np.sqrt(np.nanmean((point["TVT_anchor"] - point["TVT_true"]) ** 2)))
        summary: dict[str, Any] = {
            "well": well,
            "valid": True,
            "n_eval_rows": int(len(point)),
            "n_typewell_events": int(len(events)),
            "n_typewell_segments": int(len(segments)),
            "anchor_rmse_on_mask": anchor_rmse,
            "n_segment_runs": int(len(runs)),
            "n_segment_transitions": int(len(nz_trans)),
            "segment_transition_frac": float(len(nz_trans) / max(len(point) - 1, 1)),
            "backward_transition_frac": float(len(backward) / max(len(nz_trans), 1)) if len(nz_trans) else 0.0,
            "forward_transition_frac": float(len(forward) / max(len(nz_trans), 1)) if len(nz_trans) else 0.0,
            "max_forward_jump_segments": float(np.max(forward)) if len(forward) else 0.0,
            "max_backward_jump_segments": float(np.min(backward)) if len(backward) else 0.0,
            "unique_segments_visited": int(point["segment_id"].nunique()),
            "segment_visit_fraction": float(point["segment_id"].nunique() / max(len(segments), 1)),
            "true_segment_delta_from_anchor_median": float(np.nanmedian(np.abs(point["segment_delta_from_anchor"]))),
        }
        for name, arr in [
            ("abs_segment_jump", abs_jump.astype(float)),
            ("run_md_span", runs["md_span"].to_numpy(float) if not runs.empty else np.array([])),
            ("run_tvt_span", np.abs(runs["tvt_span"].to_numpy(float)) if not runs.empty else np.array([])),
            ("run_compression_md_per_tvt", runs["compression_md_per_tvt"].to_numpy(float) if not runs.empty else np.array([])),
            ("segment_tvt_span", np.abs(segments["tvt_span"].to_numpy(float))),
            ("segment_gr_z_range", segments["gr_z_range"].to_numpy(float)),
        ]:
            for stat, val in safe_stats(arr).items():
                summary[f"{name}_{stat}"] = val

        events_out = events.copy()
        events_out.insert(0, "well", well)
        segments_out = segments.copy()
        return {
            "summary": summary,
            "points": point.to_dict("records"),
            "runs": runs.to_dict("records") if not runs.empty else [],
            "segments": segments_out.to_dict("records"),
            "events": events_out.to_dict("records"),
        }
    except Exception as exc:
        return {"summary": {"well": path.stem, "valid": False, "reason": f"error:{type(exc).__name__}:{exc}"}, "points": [], "runs": [], "segments": [], "events": []}


def plot_global(out_dir: Path, per: pd.DataFrame, runs: pd.DataFrame) -> None:
    valid = per[per["valid"].astype(bool)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Typewell stratigraphic event sequence audit", fontsize=14)
    axes[0, 0].hist(valid["unique_segments_visited"].dropna(), bins=60, color="#1f77b4", alpha=0.75)
    axes[0, 0].set_title("Unique Typewell event-segments visited")
    axes[0, 0].set_xlabel("segments")
    axes[0, 0].set_ylabel("wells")

    axes[0, 1].hist(valid["segment_transition_frac"].dropna(), bins=60, color="#2ca02c", alpha=0.75)
    axes[0, 1].set_title("Fraction of MD steps changing event segment")
    axes[0, 1].set_xlabel("transition fraction")
    axes[0, 1].set_ylabel("wells")

    axes[1, 0].hist(valid["backward_transition_frac"].dropna(), bins=60, color="#d62728", alpha=0.75)
    axes[1, 0].set_title("Backward transitions among segment changes")
    axes[1, 0].set_xlabel("fraction")
    axes[1, 0].set_ylabel("wells")

    if not runs.empty:
        axes[1, 1].hist(np.clip(runs["compression_md_per_tvt"].to_numpy(float), 0, 500), bins=80, color="0.35", alpha=0.75)
    axes[1, 1].set_title("Run compression: MD span / Typewell TVT span")
    axes[1, 1].set_xlabel("clipped [0,500]")
    axes[1, 1].set_ylabel("runs")
    fig.savefig(out_dir / "global_typewell_stratigraphic_event_sequence.png", dpi=160)
    plt.close(fig)


def plot_well(out_dir: Path, well: str, points: pd.DataFrame, segments: pd.DataFrame, events: pd.DataFrame) -> None:
    if points.empty or segments.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    fig.suptitle(f"{well} | Typewell event sequence projection", fontsize=14)
    axes[0].plot(points["MD"], points["TVT_true"], color="black", lw=1.1, label="TVT_true")
    axes[0].plot(points["MD"], points["TVT_anchor"], color="#2ca02c", lw=0.9, label="anchor")
    axes[0].set_ylabel("TVT")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].step(points["MD"], points["segment_id"], where="post", color="#1f77b4", lw=1.0, label="true Typewell segment")
    axes[1].step(points["MD"], points["anchor_segment_id"], where="post", color="#2ca02c", lw=0.8, label="anchor segment")
    axes[1].set_ylabel("segment id")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)

    axes[2].plot(segments["tvt_start"], segments["segment_id"], color="0.4", lw=0.8)
    axes[2].scatter(events["event_tvt"], events["event_order"], s=12, c=np.where(events["event_type"].eq("peak"), "#d62728", "#1f77b4"), alpha=0.8)
    axes[2].set_xlabel("Typewell TVT")
    axes[2].set_ylabel("event order")
    axes[2].set_title("Typewell event skeleton")
    axes[2].grid(alpha=0.2)
    fig.savefig(out_dir / f"{well}_typewell_event_sequence.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = CFG()
    for key, value in asdict(defaults).items():
        arg = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true", default=value)
        elif isinstance(value, int):
            ap.add_argument(arg, type=int, default=value)
        elif isinstance(value, float):
            ap.add_argument(arg, type=float, default=value)
        else:
            ap.add_argument(arg, default=value)
    args = ap.parse_args()
    cfg = CFG(**vars(args))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_paths(Path(cfg.npz_root), cfg.split, parse_wells(cfg.wells))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]
    workers = int(cfg.workers) if cfg.workers and cfg.workers > 0 else max(1, min(os.cpu_count() or 1, 12))
    cfg_dict = asdict(cfg)

    summaries: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    print(f"[typewell-events] wells={len(paths)} workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(analyze_one, str(p), cfg_dict) for p in paths]
        for i, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            summaries.append(res["summary"])
            point_rows.extend(res["points"])
            run_rows.extend(res["runs"])
            segment_rows.extend(res["segments"])
            event_rows.extend(res["events"])
            if i % 50 == 0 or i == len(futs):
                print(f"[typewell-events] {i}/{len(futs)}", flush=True)

    per = pd.DataFrame(summaries)
    points = pd.DataFrame(point_rows)
    runs = pd.DataFrame(run_rows)
    segments = pd.DataFrame(segment_rows)
    events = pd.DataFrame(event_rows)
    per.to_csv(out_dir / "per_well_typewell_stratigraphic_event_sequence.csv", index=False)
    if cfg.export_point_level and not points.empty:
        points.to_csv(out_dir / "point_level_typewell_stratigraphic_event_sequence.csv", index=False)
    elif not points.empty:
        points.sample(min(len(points), 200_000), random_state=cfg.seed).to_csv(out_dir / "point_level_sample.csv", index=False)
    if not runs.empty:
        runs.to_csv(out_dir / "run_level_typewell_stratigraphic_event_sequence.csv", index=False)
    if not segments.empty:
        segments.to_csv(out_dir / "typewell_event_segments.csv", index=False)
    if not events.empty:
        events.to_csv(out_dir / "typewell_events.csv", index=False)

    if not per.empty:
        plot_global(out_dir, per, runs)
    if cfg.diagnostic_wells > 0 and not points.empty:
        valid_wells = per[per["valid"].astype(bool)].sort_values("anchor_rmse_on_mask", ascending=False)["well"].head(cfg.diagnostic_wells).tolist()
        for well in valid_wells:
            plot_well(
                out_dir,
                well,
                points[points["well"].eq(well)],
                segments[segments["well"].eq(well)],
                events[events["well"].eq(well)],
            )

    valid = per[per["valid"].astype(bool)] if "valid" in per else pd.DataFrame()
    lines = [
        "# Typewell Stratigraphic Event Sequence Audit",
        "",
        "This model-free audit segments the Typewell GR curve into event intervals and projects `TVT_true(MD)` onto that event skeleton.",
        "",
        f"- wells: {len(paths)}",
        f"- valid wells: {len(valid)}",
        f"- workers: {workers}",
        f"- mask: `{cfg.mask}`",
        f"- smooth window: {cfg.smooth_window_tvt_ft:g} ft TVT",
        f"- min event separation: {cfg.min_event_sep_tvt_ft:g} ft TVT",
    ]
    if len(valid):
        lines += [
            "",
            "## Global Metrics",
            "",
            f"- median Typewell events/well: {valid['n_typewell_events'].median():.1f}",
            f"- median event segments/well: {valid['n_typewell_segments'].median():.1f}",
            f"- median unique segments visited: {valid['unique_segments_visited'].median():.1f}",
            f"- median segment transition fraction: {valid['segment_transition_frac'].median():.4f}",
            f"- median backward transition fraction: {valid['backward_transition_frac'].median():.4f}",
            f"- median run MD span: {valid['run_md_span_median'].median():.1f} ft",
            f"- median run TVT span: {valid['run_tvt_span_median'].median():.2f} ft",
            f"- median compression MD/TVT: {valid['run_compression_md_per_tvt_median'].median():.1f}",
        ]
    lines += [
        "",
        "## Files",
        "",
        "- `per_well_typewell_stratigraphic_event_sequence.csv`",
        "- `typewell_events.csv`",
        "- `typewell_event_segments.csv`",
        "- `run_level_typewell_stratigraphic_event_sequence.csv`",
        "- `point_level_sample.csv`",
        "- `global_typewell_stratigraphic_event_sequence.png`",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
