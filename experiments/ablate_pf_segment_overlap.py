#!/usr/bin/env python3
"""Ablate physically overlapping PF scoring windows on one real well."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.global_pf_curve_data import select_diverse_curve_indices  # noqa: E402
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import reconstruct_pf_lineages  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=2048)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument(
        "--segment-lengths-ft",
        type=float,
        nargs="+",
        help="optional segment-length sweep; overrides --segment-ft",
    )
    parser.add_argument("--overlaps-ft", type=float, nargs="+", default=(0.0, 32.0, 64.0, 96.0))
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _rmse(paths: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(paths - truth[None]), axis=1))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    case = load_pf_real_case(args.npz)
    visible = np.asarray(case["visible"], dtype=bool)
    anchor_index = int(np.flatnonzero(visible)[-1])
    anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
    truth = np.asarray(case["true_tvt"], dtype=np.float32)[anchor_index:]
    device = torch.device(args.device)
    rows: list[dict[str, float | int]] = []
    segment_lengths = args.segment_lengths_ft or [args.segment_ft]
    for segment_length in segment_lengths:
        for overlap in args.overlaps_ft:
            if overlap >= segment_length:
                continue
            cfg = SegmentParticleFilterConfig(
                n_particles=args.particles,
                segment_length_ft=float(segment_length),
                segment_overlap_ft=float(overlap),
                include_anchor_candidate=True,
                store_segment_particles=True,
            )
            generator = torch.Generator(device=device).manual_seed(
                args.seed + int(args.npz.stem[:8], 16)
            )
            started = time.perf_counter()
            result = run_segment_typewell_particle_filter(
                case["md"], case["z"], case["gr"],
                case["typewell_tvt"], case["typewell_gr"],
                case["input_tvt"], visible,
                cfg=cfg, device=device, generator=generator,
            )
            paths, cumulative_score = reconstruct_pf_lineages(result, anchor_tvt)
            path_array = paths.numpy().astype(np.float32)
            score_array = cumulative_score.numpy().astype(np.float32)
            errors = _rmse(path_array, truth)
            selected = select_diverse_curve_indices(path_array, score_array, args.candidates)
            map_path = result.tvt_map.numpy()[anchor_index:]
            rows.append(
                {
                    "segment_ft": float(segment_length),
                    "overlap_ft": float(overlap),
                    "segments": int(len(result.segment_end_index)),
                    "all_particle_oracle_rmse_ft": float(np.min(errors)),
                    "bank64_oracle_rmse_ft": float(np.min(errors[selected])),
                    "pf_map_rmse_ft": float(np.sqrt(np.mean(np.square(map_path - truth)))),
                    "anchor_rmse_ft": float(np.sqrt(np.mean(np.square(anchor_tvt - truth)))),
                    "elapsed_sec": float(time.perf_counter() - started),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    with (args.out_dir / "overlap_ablation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
