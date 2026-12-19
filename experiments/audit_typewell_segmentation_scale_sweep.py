#!/usr/bin/env python3
"""Parallel robustness sweep for Typewell event segmentation.

The previous event-sequence audit depends on a specific segmentation scale.
This script tests whether the qualitative conclusions survive changes in:

  - Typewell GR smoothing scale,
  - minimum TVT separation between events,
  - minimum GR-z swing between events.

It reuses the model-free event projection from
`audit_typewell_stratigraphic_event_sequence.py` and runs many
well/configuration pairs in parallel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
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

from experiments.audit_typewell_stratigraphic_event_sequence import CFG as EventCFG  # noqa: E402
from experiments.audit_typewell_stratigraphic_event_sequence import analyze_one  # noqa: E402


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_typewell_segmentation_scale_sweep"
    wells: str = ""
    max_wells: int = 0
    workers: int = 0
    mask: str = "eval"
    smooth_windows_tvt_ft: str = "4,8,16,32"
    min_event_sep_tvt_ft: str = "8,12,24,48"
    min_event_swing_gr_z: str = "0.2,0.35,0.6"
    min_segment_tvt_ft: float = 2.0
    diagnostic_configs: int = 0


def parse_csv_floats(text: str) -> list[float]:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty float list: {text!r}")
    return vals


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


def make_event_cfg(base: CFG, smooth: float, sep: float, swing: float) -> dict[str, Any]:
    return asdict(
        EventCFG(
            npz_root=base.npz_root,
            split=base.split,
            out_dir=base.out_dir,
            mask=base.mask,
            smooth_window_tvt_ft=float(smooth),
            min_event_sep_tvt_ft=float(sep),
            min_event_swing_gr_z=float(swing),
            min_segment_tvt_ft=float(base.min_segment_tvt_ft),
            diagnostic_wells=0,
            export_point_level=False,
        )
    )


def analyze_pair(path: str, cfg_dict: dict[str, Any], config_id: int, smooth: float, sep: float, swing: float) -> dict[str, Any]:
    res = analyze_one(path, cfg_dict)
    summary = dict(res["summary"])
    summary.update(
        {
            "config_id": int(config_id),
            "smooth_window_tvt_ft": float(smooth),
            "min_event_sep_tvt_ft": float(sep),
            "min_event_swing_gr_z": float(swing),
        }
    )
    return summary


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = values.to_numpy(float)
    w = weights.to_numpy(float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(v[m], weights=w[m]))


def summarize_by_config(per: pd.DataFrame) -> pd.DataFrame:
    valid = per[per["valid"].astype(bool)].copy()
    rows: list[dict[str, Any]] = []
    for keys, g in valid.groupby(["config_id", "smooth_window_tvt_ft", "min_event_sep_tvt_ft", "min_event_swing_gr_z"]):
        config_id, smooth, sep, swing = keys
        row: dict[str, Any] = {
            "config_id": int(config_id),
            "smooth_window_tvt_ft": float(smooth),
            "min_event_sep_tvt_ft": float(sep),
            "min_event_swing_gr_z": float(swing),
            "n_valid_wells": int(len(g)),
        }
        for col in [
            "n_typewell_events",
            "n_typewell_segments",
            "unique_segments_visited",
            "segment_transition_frac",
            "backward_transition_frac",
            "run_md_span_median",
            "run_tvt_span_median",
            "run_compression_md_per_tvt_median",
            "segment_visit_fraction",
            "true_segment_delta_from_anchor_median",
        ]:
            if col in g:
                vals = g[col].to_numpy(float)
                vals = vals[np.isfinite(vals)]
                row[f"{col}_median"] = float(np.median(vals)) if len(vals) else float("nan")
                row[f"{col}_p90"] = float(np.percentile(vals, 90)) if len(vals) else float("nan")
        if "n_eval_rows" in g and "segment_transition_frac" in g:
            row["segment_transition_frac_weighted"] = weighted_mean(g["segment_transition_frac"], g["n_eval_rows"])
        if "n_eval_rows" in g and "backward_transition_frac" in g:
            row["backward_transition_frac_weighted"] = weighted_mean(g["backward_transition_frac"], g["n_eval_rows"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["smooth_window_tvt_ft", "min_event_sep_tvt_ft", "min_event_swing_gr_z"])


def summarize_stability(per: pd.DataFrame) -> pd.DataFrame:
    valid = per[per["valid"].astype(bool)].copy()
    rows: list[dict[str, Any]] = []
    for well, g in valid.groupby("well"):
        row: dict[str, Any] = {"well": well, "n_configs": int(len(g))}
        for col in [
            "unique_segments_visited",
            "segment_transition_frac",
            "backward_transition_frac",
            "run_md_span_median",
            "run_tvt_span_median",
            "run_compression_md_per_tvt_median",
        ]:
            if col not in g:
                continue
            vals = g[col].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                row[f"{col}_median"] = float(np.median(vals))
                row[f"{col}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                row[f"{col}_min"] = float(np.min(vals))
                row[f"{col}_max"] = float(np.max(vals))
            else:
                row[f"{col}_median"] = float("nan")
                row[f"{col}_iqr"] = float("nan")
                row[f"{col}_min"] = float("nan")
                row[f"{col}_max"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(out_dir: Path, by_cfg: pd.DataFrame, stability: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Typewell segmentation scale-sweep robustness", fontsize=14)

    sc = axes[0, 0].scatter(
        by_cfg["n_typewell_segments_median"],
        by_cfg["unique_segments_visited_median"],
        c=by_cfg["smooth_window_tvt_ft"],
        s=55,
        cmap="viridis",
    )
    axes[0, 0].set_xlabel("median Typewell segments")
    axes[0, 0].set_ylabel("median unique segments visited")
    axes[0, 0].set_title("Visited segments vs segmentation granularity")
    fig.colorbar(sc, ax=axes[0, 0], label="smooth ft")

    axes[0, 1].scatter(
        by_cfg["n_typewell_segments_median"],
        by_cfg["segment_transition_frac_median"],
        c=by_cfg["min_event_sep_tvt_ft"],
        s=55,
        cmap="plasma",
    )
    axes[0, 1].set_xlabel("median Typewell segments")
    axes[0, 1].set_ylabel("median transition fraction")
    axes[0, 1].set_title("Transition sparsity across scales")

    axes[1, 0].hist(stability["unique_segments_visited_iqr"].dropna(), bins=50, color="#1f77b4", alpha=0.75)
    axes[1, 0].set_xlabel("IQR across configs")
    axes[1, 0].set_ylabel("wells")
    axes[1, 0].set_title("Stability of unique segments visited")

    axes[1, 1].hist(stability["segment_transition_frac_iqr"].dropna(), bins=50, color="#2ca02c", alpha=0.75)
    axes[1, 1].set_xlabel("IQR across configs")
    axes[1, 1].set_ylabel("wells")
    axes[1, 1].set_title("Stability of transition fraction")

    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    fig.savefig(out_dir / "global_typewell_segmentation_scale_sweep.png", dpi=160)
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

    smooths = parse_csv_floats(cfg.smooth_windows_tvt_ft)
    seps = parse_csv_floats(cfg.min_event_sep_tvt_ft)
    swings = parse_csv_floats(cfg.min_event_swing_gr_z)
    configs: list[tuple[int, float, float, float, dict[str, Any]]] = []
    for cid, (smooth, sep, swing) in enumerate(product(smooths, seps, swings)):
        configs.append((cid, smooth, sep, swing, make_event_cfg(cfg, smooth, sep, swing)))

    workers = cfg.workers if cfg.workers > 0 else max(1, min(os.cpu_count() or 1, 12))
    total = len(paths) * len(configs)
    print(f"[seg-sweep] wells={len(paths)} configs={len(configs)} tasks={total} workers={workers}", flush=True)

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = []
        for path in paths:
            for cid, smooth, sep, swing, ecfg in configs:
                futs.append(ex.submit(analyze_pair, str(path), ecfg, cid, smooth, sep, swing))
        for i, fut in enumerate(as_completed(futs), start=1):
            rows.append(fut.result())
            if i % 500 == 0 or i == total:
                print(f"[seg-sweep] {i}/{total}", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(out_dir / "per_well_config_typewell_segmentation_scale_sweep.csv", index=False)
    by_cfg = summarize_by_config(per)
    by_cfg.to_csv(out_dir / "config_summary_typewell_segmentation_scale_sweep.csv", index=False)
    stability = summarize_stability(per)
    stability.to_csv(out_dir / "well_stability_typewell_segmentation_scale_sweep.csv", index=False)
    plot_summary(out_dir, by_cfg, stability)

    lines = [
        "# Typewell Segmentation Scale Sweep",
        "",
        "Parallel robustness audit for Typewell event segmentation.",
        "",
        f"- wells: {len(paths)}",
        f"- configs: {len(configs)}",
        f"- tasks: {total}",
        f"- workers: {workers}",
    ]
    if len(by_cfg):
        lines += [
            "",
            "## Across Configuration Medians",
            "",
            f"- median of median Typewell segments: {by_cfg['n_typewell_segments_median'].median():.1f}",
            f"- median of median unique segments visited: {by_cfg['unique_segments_visited_median'].median():.1f}",
            f"- median of median transition fraction: {by_cfg['segment_transition_frac_median'].median():.4f}",
            f"- median of median run MD span: {by_cfg['run_md_span_median_median'].median():.1f} ft",
            f"- median of median run TVT span: {by_cfg['run_tvt_span_median_median'].median():.2f} ft",
        ]
    if len(stability):
        lines += [
            "",
            "## Per-Well Stability Across Configurations",
            "",
            f"- median IQR unique segments visited: {stability['unique_segments_visited_iqr'].median():.2f}",
            f"- median IQR transition fraction: {stability['segment_transition_frac_iqr'].median():.5f}",
            f"- median IQR run MD span: {stability['run_md_span_median_iqr'].median():.1f} ft",
            f"- median IQR run TVT span: {stability['run_tvt_span_median_iqr'].median():.2f} ft",
        ]
    lines += [
        "",
        "## Files",
        "",
        "- `per_well_config_typewell_segmentation_scale_sweep.csv`",
        "- `config_summary_typewell_segmentation_scale_sweep.csv`",
        "- `well_stability_typewell_segmentation_scale_sweep.csv`",
        "- `global_typewell_segmentation_scale_sweep.png`",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
