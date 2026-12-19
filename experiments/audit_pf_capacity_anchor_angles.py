#!/usr/bin/env python3
"""Audit PF bank capacity and TVT-candidate angles relative to the anchor."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.canonical_signal_data import split_real_well_typewell_grouped_fold  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    build_global_curve_bank,
    collate_global_curve_banks,
    select_nested_diverse_curve_indices,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import reconstruct_pf_lineages  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--particles", type=int, default=2048)
    parser.add_argument("--candidate-counts", type=int, nargs="+", default=(64, 128, 256))
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _even_subset(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or limit >= len(paths):
        return paths
    indices = np.linspace(0, len(paths) - 1, limit).round().astype(int)
    return [paths[int(index)] for index in indices]


def _sign_changes(delta: np.ndarray, threshold: float = 2.0) -> int:
    sign = np.zeros(len(delta), dtype=np.int8)
    sign[delta > threshold] = 1
    sign[delta < -threshold] = -1
    sign = sign[sign != 0]
    return int(np.sum(sign[1:] != sign[:-1])) if len(sign) > 1 else 0


def _regime(truth: np.ndarray, anchor: float) -> tuple[str, float, int, float]:
    delta = np.asarray(truth, dtype=np.float64) - float(anchor)
    anchor_rmse = float(np.sqrt(np.mean(delta**2)))
    changes = _sign_changes(delta)
    delta_range = float(np.quantile(delta, 0.95) - np.quantile(delta, 0.05))
    if anchor_rmse <= 5.0:
        regime = "stable"
    elif changes >= 2 and delta_range >= 10.0:
        regime = "oscillating"
    else:
        regime = "mixed"
    return regime, anchor_rmse, changes, delta_range


def _gr_noise_ratio(md: np.ndarray, gr: np.ndarray) -> float:
    grid = np.arange(float(md[0]), float(md[-1]) + 1.0, 1.0)
    signal = np.interp(grid, md, gr)
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smooth = np.convolve(np.pad(signal, (2, 2), mode="edge"), kernel, mode="valid")
    residual = signal - smooth
    robust = lambda value: 1.4826 * float(np.median(np.abs(value - np.median(value))))
    return robust(residual) / max(robust(smooth), 1.0e-6)


def _angle_descriptors(paths: np.ndarray, md: np.ndarray, scales: tuple[float, ...]) -> np.ndarray:
    """Mean absolute secant angle in degrees at physical MD scales."""
    paths = np.asarray(paths, dtype=np.float64)
    md = np.asarray(md, dtype=np.float64)
    descriptors: list[np.ndarray] = []
    for scale in scales:
        previous = np.searchsorted(md, md - float(scale), side="left")
        index = np.arange(len(md))
        valid = index > previous
        denominator = md[index[valid]] - md[previous[valid]]
        delta = paths[:, index[valid]] - paths[:, previous[valid]]
        angle = np.degrees(np.arctan2(delta, denominator[None]))
        descriptors.append(np.mean(np.abs(angle), axis=1))
    return np.stack(descriptors, axis=1)


def _pooled(values: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else float("nan")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    all_paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_typewell_grouped_fold(
        all_paths, args.fold, args.n_folds, args.split_seed
    )
    validation_paths = _even_subset(validation_paths, args.limit)
    counts = tuple(sorted(set(max(2, int(value)) for value in args.candidate_counts)))
    max_count = counts[-1]
    config = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        include_anchor_candidate=True,
        store_segment_particles=True,
    )
    rows: list[dict[str, object]] = []
    started_all = time.perf_counter()
    scales = (32.0, 64.0, 128.0, 256.0)
    for well_index, source_path in enumerate(validation_paths):
        started = time.perf_counter()
        case = load_pf_real_case(source_path)
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
        generator = torch.Generator(device=device).manual_seed(
            args.seed + int(source_path.stem[:8], 16)
        )
        result = run_segment_typewell_particle_filter(
            case["md"], case["z"], case["gr"], case["typewell_tvt"],
            case["typewell_gr"], case["input_tvt"], visible,
            cfg=config, device=device, generator=generator,
        )
        lineages, cumulative_score = reconstruct_pf_lineages(result, anchor_tvt)
        paths = lineages.numpy().astype(np.float32)
        scores = cumulative_score.numpy().astype(np.float32)
        md = np.asarray(case["md"], dtype=np.float32)[anchor_index:]
        observed = np.asarray(case["gr"], dtype=np.float32)[anchor_index:]
        truth = np.asarray(case["true_tvt"], dtype=np.float32)[anchor_index:]
        order = select_nested_diverse_curve_indices(paths, scores, max_count)
        selected_paths = paths[order]
        angles = _angle_descriptors(selected_paths, md, scales)
        regime, anchor_rmse, sign_changes, delta_range = _regime(truth, anchor_tvt)
        row: dict[str, object] = {
            "well_id": source_path.stem,
            "regime": regime,
            "anchor_rmse_ft": anchor_rmse,
            "delta_sign_changes": sign_changes,
            "delta_range_ft": delta_range,
            "gr_noise_ratio_4ft": _gr_noise_ratio(md, observed),
            "prediction_length_ft": float(md[-1] - md[0]),
        }
        for count in counts:
            candidates = selected_paths[:count]
            bank = build_global_curve_bank(
                md=md,
                observed_gr=observed,
                candidate_tvt=candidates,
                typewell_tvt=np.asarray(case["typewell_tvt"]),
                typewell_gr=np.asarray(case["typewell_gr"]),
                true_tvt=truth,
                max_points=args.max_points,
            )
            batch = _move(collate_global_curve_banks([bank]), device)
            with torch.inference_mode():
                output = model(batch)
            score = output["score"][0].float().cpu().numpy()
            error = bank["candidate_error_ft"].numpy()
            selected_index = int(np.argmax(score))
            oracle_index = int(np.argmin(error))
            row[f"selected_rmse_k{count}_ft"] = float(error[selected_index])
            row[f"oracle_rmse_k{count}_ft"] = float(error[oracle_index])
            row[f"selected_angle128_k{count}_deg"] = float(angles[selected_index, 2])
            row[f"oracle_angle128_k{count}_deg"] = float(angles[oracle_index, 2])
            row[f"oracle_rank_k{count}"] = int(
                np.where(np.argsort(score)[::-1] == oracle_index)[0][0] + 1
            )
        rows.append(row)
        print(
            f"[{well_index + 1}/{len(validation_paths)}] {source_path.stem} "
            f"regime={regime} oracle64={row[f'oracle_rmse_k{counts[0]}_ft']:.2f} "
            f"oracle{max_count}={row[f'oracle_rmse_k{max_count}_ft']:.2f} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )

    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    regimes = ("stable", "mixed", "oscillating")
    summary: dict[str, object] = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(rows),
        "particles": args.particles,
        "candidate_counts": counts,
        "elapsed_sec": time.perf_counter() - started_all,
        "by_regime": {},
    }
    for regime in ("all", *regimes):
        subset = rows if regime == "all" else [row for row in rows if row["regime"] == regime]
        if not subset:
            continue
        metrics: dict[str, object] = {"wells": len(subset)}
        for count in counts:
            metrics[f"oracle_rmse_k{count}_ft"] = _pooled(
                [float(row[f"oracle_rmse_k{count}_ft"]) for row in subset]
            )
            metrics[f"selected_rmse_k{count}_ft"] = _pooled(
                [float(row[f"selected_rmse_k{count}_ft"]) for row in subset]
            )
            metrics[f"median_oracle_rank_k{count}"] = float(
                np.median([row[f"oracle_rank_k{count}"] for row in subset])
            )
        metrics["median_gr_noise_ratio_4ft"] = float(
            np.median([row["gr_noise_ratio_4ft"] for row in subset])
        )
        summary["by_regime"][regime] = metrics
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for regime, color in zip(regimes, ("#16a34a", "#f59e0b", "#dc2626")):
        metrics = summary["by_regime"].get(regime)
        if not metrics:
            continue
        axes[0].plot(counts, [metrics[f"oracle_rmse_k{k}_ft"] for k in counts], marker="o", color=color, label=regime)
        axes[1].plot(counts, [metrics[f"selected_rmse_k{k}_ft"] for k in counts], marker="o", color=color, label=regime)
    axes[0].set_title("PF bank oracle versus retained curves")
    axes[1].set_title("Ranker v2 versus retained curves")
    for ax in axes[:2]:
        ax.set_xlabel("K curves")
        ax.set_ylabel("pooled RMSE TVT (ft)")
        ax.legend()
        ax.grid(alpha=0.25)
    angle_data = [
        [float(row[f"oracle_angle128_k{max_count}_deg"]) for row in rows if row["regime"] == regime]
        for regime in regimes
    ]
    axes[2].boxplot(angle_data, tick_labels=regimes, showfliers=False)
    axes[2].set_title("Oracle angle relative to anchor, 128 ft")
    axes[2].set_ylabel("mean absolute angle (degrees)")
    figure.tight_layout()
    figure.savefig(args.out_dir / "capacity_angle_audit.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
