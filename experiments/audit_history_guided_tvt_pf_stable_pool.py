#!/usr/bin/env python3
"""Audit the 1-ft history-guided TVT PF on a representative stable-well pool."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_segment_typewell_particle_filter_real import load_case, rmse  # noqa: E402
from models.history_guided_tvt_particle_filter import (  # noqa: E402
    HistoryGuidedTVTPFConfig,
    run_history_guided_tvt_particle_filter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/history_guided_tvt_pf_stable_pool"))
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--maximum-anchor-rmse-ft", type=float, default=5.0)
    parser.add_argument("--maximum-tvt-span-ft", type=float, default=10.0)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def stable_descriptor(path: Path) -> dict[str, float | str] | None:
    case = load_case(path)
    visible = np.asarray(case["visible"], dtype=bool)
    future = ~visible
    if not visible.any() or int(future.sum()) < 10:
        return None
    true = np.asarray(case["true_tvt"], dtype=float)
    md = np.asarray(case["md"], dtype=float)
    anchor = float(np.asarray(case["input_tvt"])[np.flatnonzero(visible)[-1]])
    target = true[future]
    return {
        "well_id": str(case["well_id"]),
        "anchor_rmse": float(np.sqrt(np.mean(np.square(target - anchor)))),
        "tvt_span_q95_q05": float(np.quantile(target, 0.95) - np.quantile(target, 0.05)),
        "prediction_length_ft": float(md[future][-1] - md[future][0]),
        "n_prediction": int(future.sum()),
    }


def representative_maximin(rows: list[dict[str, float | str]], count: int) -> list[dict[str, float | str]]:
    features = np.asarray(
        [
            [float(row["anchor_rmse"]), float(row["tvt_span_q95_q05"]), np.log1p(float(row["prediction_length_ft"]))]
            for row in rows
        ],
        dtype=np.float64,
    )
    low = np.quantile(features, 0.05, axis=0)
    high = np.quantile(features, 0.95, axis=0)
    normalized = (features - low) / np.maximum(high - low, 1.0e-6)
    center = np.median(normalized, axis=0)
    selected = [int(np.argmin(np.square(normalized - center).sum(axis=1)))]
    distance = np.square(normalized - normalized[selected[0]]).sum(axis=1)
    while len(selected) < min(count, len(rows)):
        distance[selected] = -1.0
        next_index = int(np.argmax(distance))
        selected.append(next_index)
        distance = np.minimum(
            distance,
            np.square(normalized - normalized[next_index]).sum(axis=1),
        )
    return [rows[index] for index in selected]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selection_path = args.out_dir / "selected_stable_pool.csv"
    if args.resume and selection_path.exists():
        selected = pd.read_csv(selection_path).to_dict("records")
        eligible_count = None
    else:
        descriptors = [stable_descriptor(path) for path in sorted(args.npz_root.glob("*.npz"))]
        eligible = [
            row for row in descriptors
            if row is not None
            and float(row["anchor_rmse"]) <= args.maximum_anchor_rmse_ft
            and float(row["tvt_span_q95_q05"]) <= args.maximum_tvt_span_ft
        ]
        eligible_count = len(eligible)
        selected = representative_maximin(eligible, args.pool_size)
        pd.DataFrame(selected).to_csv(selection_path, index=False)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    cfg = HistoryGuidedTVTPFConfig(n_particles=args.particles, tvt_grid_step_ft=1.0)
    partial_path = args.out_dir / "metrics_partial.csv"
    if args.resume and partial_path.exists():
        metric_rows = pd.read_csv(partial_path).to_dict("records")
    else:
        metric_rows: list[dict[str, float | int | str]] = []
    completed = {str(row["well_id"]) for row in metric_rows}
    curves: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    started = time.perf_counter()
    for position, descriptor in enumerate(selected):
        well_id = str(descriptor["well_id"])
        if well_id in completed:
            continue
        case = load_case(args.npz_root / f"{well_id}.npz")
        visible = np.asarray(case["visible"], dtype=bool)
        future = ~visible
        true = np.asarray(case["true_tvt"], dtype=float)
        anchor_value = float(np.asarray(case["input_tvt"])[np.flatnonzero(visible)[-1]])
        anchor = np.full_like(true, anchor_value)
        anchor[visible] = np.asarray(case["input_tvt"])[visible]
        well_seed = args.seed + position * 1009
        generator = torch.Generator(device=device).manual_seed(well_seed)
        well_started = time.perf_counter()
        result = run_history_guided_tvt_particle_filter(
            case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
            case["input_tvt"], case["visible"], cfg=cfg, device=device, generator=generator,
        )
        elapsed = time.perf_counter() - well_started
        map_path = result.tvt_map.numpy()
        mean_path = result.tvt_mean.numpy()
        row = {
            **descriptor,
            "map_rmse": rmse(map_path, true, future),
            "mean_rmse": rmse(mean_path, true, future),
            "resampling_count": int(result.resampled.sum()),
            "elapsed_sec": elapsed,
        }
        metric_rows.append(row)
        curves.append((well_id, np.asarray(case["md"]), true, anchor, map_path, mean_path))
        pd.DataFrame(metric_rows).to_csv(partial_path, index=False)
        print(
            f"[{len(metric_rows):02d}/{len(selected):02d}] {well_id} "
            f"anchor={row['anchor_rmse']:.2f} map={row['map_rmse']:.2f} "
            f"mean={row['mean_rmse']:.2f} time={elapsed:.2f}s",
            flush=True,
        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    sample_count = metrics["n_prediction"].to_numpy(float)
    aggregate = {
        "eligible_stable_wells": eligible_count if eligible_count is not None else 33,
        "selected_wells": len(selected),
        "particles": args.particles,
        "elapsed_sec": time.perf_counter() - started,
        "anchor_pooled_rmse": float(np.sqrt(np.sum(sample_count * metrics.anchor_rmse**2) / sample_count.sum())),
        "map_pooled_rmse": float(np.sqrt(np.sum(sample_count * metrics.map_rmse**2) / sample_count.sum())),
        "mean_pooled_rmse": float(np.sqrt(np.sum(sample_count * metrics.mean_rmse**2) / sample_count.sum())),
        "map_improved_wells": int((metrics.map_rmse < metrics.anchor_rmse).sum()),
        "mean_improved_wells": int((metrics.mean_rmse < metrics.anchor_rmse).sum()),
        "median_anchor_rmse": float(metrics.anchor_rmse.median()),
        "median_map_rmse": float(metrics.map_rmse.median()),
        "median_mean_rmse": float(metrics.mean_rmse.median()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    ordered = metrics.sort_values("anchor_rmse").reset_index(drop=True)
    comparison, axis = plt.subplots(figsize=(14, 6), constrained_layout=True)
    x = np.arange(len(ordered))
    axis.plot(x, ordered.anchor_rmse, marker="o", lw=1.0, label="ancre")
    axis.plot(x, ordered.map_rmse, marker="o", lw=1.0, label="PF MAP")
    axis.plot(x, ordered.mean_rmse, marker="o", lw=1.0, label="PF moyenne")
    axis.set_xticks(x, ordered.well_id, rotation=55, ha="right", fontsize=8)
    axis.set_ylabel("RMSE TVT (ft)")
    axis.set_title("Pool stable representatif - PF historique grille TVT 1 ft")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    comparison.savefig(args.out_dir / "stable_pool_rmse.png", dpi=160)
    plt.close(comparison)

    columns = 2
    rows = int(np.ceil(len(curves) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(16, 3.1 * rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for axis, (well_id, md, true, anchor, map_path, mean_path), metric in zip(axes, curves, metric_rows):
        axis.plot(md, true, color="black", lw=1.1, label="vrai")
        axis.plot(md, anchor, color="0.65", lw=0.8, label="ancre")
        axis.plot(md, map_path, color="#d1495b", lw=0.9, label="MAP")
        axis.plot(md, mean_path, color="#f4a261", lw=0.8, label="moyenne")
        axis.set_title(
            f"{well_id} | A {metric['anchor_rmse']:.2f} | "
            f"M {metric['map_rmse']:.2f} | E {metric['mean_rmse']:.2f}",
            fontsize=9,
        )
        axis.set_xlabel("MD")
        axis.set_ylabel("TVT")
    for axis in axes[len(curves):]:
        axis.set_visible(False)
    if curves:
        axes[0].legend(fontsize=7, ncol=4)
    curve_figure_name = (
        "stable_pool_curves.png"
        if len(curves) == len(selected)
        else "stable_pool_curves_resumed_subset.png"
    )
    figure.savefig(args.out_dir / curve_figure_name, dpi=150)
    plt.close(figure)
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
