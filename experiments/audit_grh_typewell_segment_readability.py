#!/usr/bin/env python3
"""Audit whether GR_h can directly identify the current Typewell event segment.

This builds on `audit_typewell_stratigraphic_event_sequence.py`.

Instead of asking raw GR_h to read an exact TVT, we ask a coarser question:

    Does a horizontal GR motif identify the Typewell stratigraphic segment
    that contains TVT_true?

For each well:
  1. Segment Typewell GR(TVT) into event intervals.
  2. Project TVT_true(MD) to the true Typewell segment id.
  3. Compare each GR_h motif to every Typewell segment descriptor.
  4. Report true segment rank, top-k recall, neighbor recall, and alias margins.

The script is parallelized at well level.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_typewell_stratigraphic_event_sequence import (  # noqa: E402
    CFG as EventCFG,
    build_segments,
    detect_events,
    finite_typewell,
    ffill_bfill,
    finite_interp,
    robust_z,
    segment_ids_for_tvt,
    select_mask,
    smooth_by_axis,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_grh_typewell_segment_readability"
    wells: str = ""
    max_wells: int = 0
    workers: int = 0
    mask: str = "eval"
    max_rows_per_well: int = 384
    motif_windows_md_ft: str = "75,150,300"
    descriptor_points: int = 96
    topk: str = "1,3,5,10"
    neighbor_tolerance_segments: int = 1
    diagnostic_wells: int = 24
    seed: int = 7
    smooth_window_tvt_ft: float = 8.0
    min_event_sep_tvt_ft: float = 12.0
    min_event_swing_gr_z: float = 0.35
    min_segment_tvt_ft: float = 2.0


def parse_wells(text: str) -> list[str] | None:
    out = [w.strip() for w in text.split(",") if w.strip()]
    return out or None


def parse_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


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


def choose_rows(mask: np.ndarray, max_rows: int) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if max_rows <= 0 or len(idx) <= max_rows:
        return idx
    pos = np.linspace(0, len(idx) - 1, max_rows)
    return idx[np.rint(pos).astype(int)]


def normalized_descriptor(y: np.ndarray, include_derivative: bool = True) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = y - float(np.mean(y))
    s = float(np.std(y))
    if not np.isfinite(s) or s < 1e-6:
        s = 1.0
    y = y / s
    parts = [y]
    if include_derivative:
        dy = np.gradient(y).astype(np.float32)
        dy = dy - float(np.mean(dy))
        ns = float(np.linalg.norm(dy))
        if np.isfinite(ns) and ns > 1e-6:
            dy = dy / ns
        parts.append(0.5 * dy)
    v = np.concatenate(parts).astype(np.float32)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-6:
        return np.zeros_like(v)
    return v / n


def sample_window_descriptor(axis: np.ndarray, signal_z: np.ndarray, center: float, window: float, n: int) -> np.ndarray:
    rel = np.linspace(-0.5 * float(window), 0.5 * float(window), int(n), dtype=np.float32)
    vals = finite_interp(float(center) + rel, axis, signal_z)
    return normalized_descriptor(vals)


def segment_descriptors(tvt: np.ndarray, gr_z: np.ndarray, segments: pd.DataFrame, n: int) -> np.ndarray:
    desc: list[np.ndarray] = []
    for r in segments.itertuples(index=False):
        grid = np.linspace(float(r.tvt_start), float(r.tvt_end), int(n), dtype=np.float32)
        vals = finite_interp(grid, tvt, gr_z)
        desc.append(normalized_descriptor(vals))
    if not desc:
        return np.empty((0, 2 * int(n)), dtype=np.float32)
    return np.stack(desc).astype(np.float32)


def rank_metrics(scores: np.ndarray, true_seg: np.ndarray, topk: list[int], neighbor_tol: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    n_seg = scores.shape[1]
    for i, seg in enumerate(true_seg.astype(int)):
        if seg < 0 or seg >= n_seg:
            continue
        s = scores[i]
        true_score = float(s[seg])
        rank = 1 + int(np.sum(s > true_score))
        arg = int(np.argmax(s))
        neigh = abs(arg - seg) <= int(neighbor_tol)
        outside = np.ones(n_seg, dtype=bool)
        lo = max(0, seg - int(neighbor_tol))
        hi = min(n_seg, seg + int(neighbor_tol) + 1)
        outside[lo:hi] = False
        best_alias = float(np.max(s[outside])) if np.any(outside) else np.nan
        row = {
            "local_row": i,
            "true_segment": int(seg),
            "argmax_segment": arg,
            "rank_true_segment": float(rank),
            "argmax_abs_segment_error": float(abs(arg - seg)),
            "argmax_neighbor_hit": int(neigh),
            "true_score": true_score,
            "best_alias_score": best_alias,
            "true_minus_best_alias_margin": true_score - best_alias,
        }
        for k in topk:
            row[f"top{k}"] = int(rank <= k)
        rows.append(row)
    return pd.DataFrame(rows)


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {"mean": np.nan, "median": np.nan, "p90": np.nan}
    return {"mean": float(np.mean(y)), "median": float(np.median(y)), "p90": float(np.percentile(y, 90))}


def analyze_one(path_str: str, cfg_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = CFG(**cfg_dict)
    path = Path(path_str)
    event_cfg = EventCFG(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        mask=cfg.mask,
        smooth_window_tvt_ft=cfg.smooth_window_tvt_ft,
        min_event_sep_tvt_ft=cfg.min_event_sep_tvt_ft,
        min_event_swing_gr_z=cfg.min_event_swing_gr_z,
        min_segment_tvt_ft=cfg.min_segment_tvt_ft,
    )
    try:
        with np.load(path, allow_pickle=False) as z:
            well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
            md = z["h_MD"].astype(np.float64)
            h_gr = z["h_GR"].astype(np.float64)
            h_tvt = z["h_TVT"].astype(np.float64)
            h_tvt_input = z["h_TVT_input"].astype(np.float64)
            t_tvt_raw = z["t_TVT"].astype(np.float64)
            t_gr_raw = z["t_GR"].astype(np.float64)
            mask = select_mask(h_tvt, h_gr, h_tvt_input, z, event_cfg)
        rows = choose_rows(mask, cfg.max_rows_per_well)
        if len(rows) < 8:
            return {"summary": [{"well": well, "valid": False, "reason": "too_few_rows"}], "points": [], "diag": {}}

        t_tvt, t_gr = finite_typewell(t_tvt_raw, t_gr_raw)
        t_gr_z = robust_z(t_gr)
        t_gr_z_s = smooth_by_axis(t_tvt, t_gr_z, cfg.smooth_window_tvt_ft)
        events = detect_events(t_tvt, t_gr_z_s, event_cfg)
        segments = build_segments(well, events, t_tvt, t_gr_z, t_gr_z_s)
        if len(segments) < 3:
            return {"summary": [{"well": well, "valid": False, "reason": "too_few_segments"}], "points": [], "diag": {}}

        true_seg = segment_ids_for_tvt(h_tvt[rows], segments)
        valid = true_seg >= 0
        rows = rows[valid]
        true_seg = true_seg[valid]
        if len(rows) < 8:
            return {"summary": [{"well": well, "valid": False, "reason": "no_projected_rows"}], "points": [], "diag": {}}

        h_gr_z = robust_z(h_gr)
        seg_desc = segment_descriptors(t_tvt, t_gr_z, segments, cfg.descriptor_points)
        windows = parse_floats(cfg.motif_windows_md_ft)
        topk = parse_ints(cfg.topk)
        anchor = ffill_bfill(h_tvt_input)[rows]
        anchor_rmse = float(np.sqrt(np.nanmean((anchor - h_tvt[rows]) ** 2)))

        summaries: list[dict[str, Any]] = []
        points: list[dict[str, Any]] = []
        diag_scores: dict[str, Any] = {}
        for window in windows:
            h_desc = np.stack(
                [sample_window_descriptor(md, h_gr_z, float(md[i]), window, cfg.descriptor_points) for i in rows]
            ).astype(np.float32)
            scores = h_desc @ seg_desc.T
            metr = rank_metrics(scores, true_seg, topk, cfg.neighbor_tolerance_segments)
            if metr.empty:
                continue
            metr.insert(0, "well", well)
            metr.insert(1, "motif_window_md_ft", float(window))
            metr["MD"] = md[rows[metr["local_row"].to_numpy(int)]]
            metr["TVT_true"] = h_tvt[rows[metr["local_row"].to_numpy(int)]]
            metr["TVT_anchor"] = anchor[metr["local_row"].to_numpy(int)]
            points.extend(metr.to_dict("records"))
            summary: dict[str, Any] = {
                "well": well,
                "valid": True,
                "motif_window_md_ft": float(window),
                "n_rows": int(len(metr)),
                "n_segments": int(len(segments)),
                "unique_true_segments": int(len(np.unique(true_seg))),
                "anchor_rmse_on_sample": anchor_rmse,
            }
            for col in ["rank_true_segment", "argmax_abs_segment_error", "true_minus_best_alias_margin"]:
                for stat, val in safe_stats(metr[col].to_numpy(float)).items():
                    summary[f"{col}_{stat}"] = val
            summary["neighbor_hit_frac"] = float(metr["argmax_neighbor_hit"].mean())
            for k in topk:
                summary[f"recall_top{k}"] = float(metr[f"top{k}"].mean())
            summaries.append(summary)
            if len(diag_scores) < 2 and (window == windows[0] or window == windows[-1]):
                diag_scores[f"{window:g}ft"] = scores.astype(np.float32)

        return {
            "summary": summaries,
            "points": points,
            "diag": {
                "well": well,
                "md": md[rows].astype(float).tolist(),
                "true_seg": true_seg.astype(int).tolist(),
                "anchor_seg": segment_ids_for_tvt(anchor, segments).astype(int).tolist(),
                "n_segments": int(len(segments)),
                "scores": {k: v.tolist() for k, v in diag_scores.items()},
            },
        }
    except Exception as exc:
        return {"summary": [{"well": path.stem, "valid": False, "reason": f"{type(exc).__name__}:{exc}"}], "points": [], "diag": {}}


def plot_global(out_dir: Path, per: pd.DataFrame) -> None:
    valid = per[per["valid"].astype(bool)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("GR_h direct readability of Typewell event segment", fontsize=14)
    for w, g in valid.groupby("motif_window_md_ft"):
        label = f"{w:g} ft"
        axes[0, 0].hist(np.clip(g["rank_true_segment_median"], 1, 80), bins=50, alpha=0.45, label=label)
        axes[0, 1].hist(g["recall_top5"], bins=np.linspace(0, 1, 41), alpha=0.45, label=label)
        axes[1, 0].hist(g["neighbor_hit_frac"], bins=np.linspace(0, 1, 41), alpha=0.45, label=label)
    axes[0, 0].set_title("Median true segment rank")
    axes[0, 0].set_xlabel("rank clipped [1,80]")
    axes[0, 0].set_ylabel("wells")
    axes[0, 1].set_title("Recall@5")
    axes[0, 1].set_xlabel("fraction")
    axes[1, 0].set_title("Argmax within +/- neighbor segment")
    axes[1, 0].set_xlabel("fraction")
    best = valid.sort_values("motif_window_md_ft").groupby("well").tail(1)
    axes[1, 1].scatter(best["anchor_rmse_on_sample"], best["rank_true_segment_median"], s=12, alpha=0.45)
    axes[1, 1].set_xlabel("anchor RMSE")
    axes[1, 1].set_ylabel("median true segment rank")
    axes[1, 1].set_title("Segment readability vs anchor quality")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out_dir / "global_grh_typewell_segment_readability.png", dpi=160)
    plt.close(fig)


def plot_diag(out_dir: Path, diag: dict[str, Any]) -> None:
    if not diag or not diag.get("scores"):
        return
    md = np.asarray(diag["md"], dtype=float)
    true_seg = np.asarray(diag["true_seg"], dtype=float)
    anchor_seg = np.asarray(diag["anchor_seg"], dtype=float)
    scores = {k: np.asarray(v, dtype=np.float32) for k, v in diag["scores"].items()}
    fig, axes = plt.subplots(len(scores) + 1, 1, figsize=(14, 4 + 3.5 * len(scores)), constrained_layout=True)
    fig.suptitle(f"{diag['well']} | GR_h -> Typewell segment readability", fontsize=14)
    axes[0].step(md, true_seg, where="post", color="black", lw=1.0, label="true segment")
    axes[0].step(md, anchor_seg, where="post", color="#2ca02c", lw=0.8, label="anchor segment")
    axes[0].set_ylabel("segment id")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    for ax, (name, score) in zip(axes[1:], scores.items()):
        finite = score[np.isfinite(score)]
        lo, hi = np.percentile(finite, [2, 98]) if finite.size else (-1, 1)
        ax.imshow(score.T, origin="lower", aspect="auto", cmap="viridis", vmin=lo, vmax=hi, extent=[md[0], md[-1], 0, score.shape[1] - 1])
        ax.step(md, true_seg, where="post", color="white", lw=1.0)
        ax.set_ylabel("candidate segment")
        ax.set_title(f"motif window {name}")
    axes[-1].set_xlabel("MD")
    fig.savefig(out_dir / f"{diag['well']}_grh_typewell_segment_readability.png", dpi=150)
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
    workers = cfg.workers if cfg.workers > 0 else max(1, min(os.cpu_count() or 1, 12))
    cfg_dict = asdict(cfg)
    summaries: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []
    print(f"[segment-readability] wells={len(paths)} workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(analyze_one, str(p), cfg_dict) for p in paths]
        for i, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            summaries.extend(res["summary"])
            points.extend(res["points"])
            if res.get("diag") and len(diags) < cfg.diagnostic_wells:
                diags.append(res["diag"])
            if i % 50 == 0 or i == len(futs):
                print(f"[segment-readability] {i}/{len(futs)}", flush=True)

    per = pd.DataFrame(summaries)
    point = pd.DataFrame(points)
    per.to_csv(out_dir / "per_well_grh_typewell_segment_readability.csv", index=False)
    if not point.empty:
        point.sample(min(len(point), 200_000), random_state=cfg.seed).to_csv(out_dir / "point_level_sample.csv", index=False)
    if not per.empty:
        plot_global(out_dir, per)
    for diag in diags:
        plot_diag(out_dir, diag)

    valid = per[per["valid"].astype(bool)] if "valid" in per else pd.DataFrame()
    lines = [
        "# GR_h Typewell Segment Readability Audit",
        "",
        "Model-free audit: compare horizontal GR motifs to Typewell event-segment descriptors.",
        "",
        f"- wells: {len(paths)}",
        f"- valid method-well rows: {len(valid)}",
        f"- workers: {workers}",
        f"- motif windows MD: {cfg.motif_windows_md_ft}",
    ]
    if len(valid):
        lines += ["", "## Global Metrics", ""]
        for w, g in valid.groupby("motif_window_md_ft"):
            lines += [
                f"### motif {w:g} ft",
                f"- median true segment rank: {g['rank_true_segment_median'].median():.1f}",
                f"- median recall@3: {g['recall_top3'].median():.3f}",
                f"- median recall@5: {g['recall_top5'].median():.3f}",
                f"- median neighbor hit: {g['neighbor_hit_frac'].median():.3f}",
                f"- median alias margin: {g['true_minus_best_alias_margin_median'].median():.3f}",
                "",
            ]
    lines += [
        "## Files",
        "",
        "- `per_well_grh_typewell_segment_readability.csv`",
        "- `point_level_sample.csv`",
        "- `global_grh_typewell_segment_readability.png`",
        "- `*_grh_typewell_segment_readability.png` diagnostic figures",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
