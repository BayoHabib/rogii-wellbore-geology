#!/usr/bin/env python3
"""Measure physical homogeneity of top-k differentiable reconstruction paths."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_differentiable_tvt_reconstruction_feasibility import (
    anchored_candidate_paths,
    reconstruction_scores,
)
from models.canonical_signal_data import (
    make_physical_real_case,
    split_real_well_typewell_grouped_fold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--candidates", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


def pairwise_rmse(paths: np.ndarray) -> np.ndarray:
    difference = paths[:, None] - paths[None]
    return np.sqrt(np.mean(difference**2, axis=2))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_paths = sorted(args.npz_root.glob("*.npz"))
    _, validation = split_real_well_typewell_grouped_fold(
        all_paths, args.fold, args.n_folds, args.split_seed
    )
    rows = []
    for well_index, path in enumerate(validation):
        case = make_physical_real_case(path, 1.0, 0.5, 0.05)
        future = np.asarray(case["future_mask"], dtype=bool)
        md = np.asarray(case["md"], dtype=np.float64)[future]
        truth = np.asarray(case["true_tvt"], dtype=np.float64)[future]
        observed = np.asarray(case["h_gr"], dtype=np.float64)[future]
        tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float64)
        typewell = np.asarray(case["t_gr"], dtype=np.float64)
        rng = np.random.default_rng(args.seed + 1009 * well_index)
        candidates = anchored_candidate_paths(truth, md, args.candidates, rng)
        projected = np.asarray(
            [
                np.interp(
                    np.clip(candidate, tvt_grid[0], tvt_grid[-1]),
                    tvt_grid,
                    typewell,
                )
                for candidate in candidates
            ]
        )
        scores = reconstruction_scores(projected, observed)["combined"]
        top = np.argsort(scores, kind="stable")[: args.top_k]
        top_paths = candidates[top]
        distances = pairwise_rmse(top_paths)
        triangle = distances[np.triu_indices(args.top_k, k=1)]
        truth_rmse = np.sqrt(np.mean((top_paths - truth[None]) ** 2, axis=1))
        rows.append(
            {
                "well_id": path.stem,
                "topk_diameter_rmse_ft": float(np.max(triangle)),
                "topk_median_pairwise_rmse_ft": float(np.median(triangle)),
                "topk_rms_pointwise_std_ft": float(
                    np.sqrt(np.mean(np.var(top_paths, axis=0)))
                ),
                "topk_endpoint_range_ft": float(
                    np.max(top_paths[:, -1]) - np.min(top_paths[:, -1])
                ),
                "topk_best_truth_rmse_ft": float(np.min(truth_rmse)),
                "top1_truth_rmse_ft": float(truth_rmse[0]),
                "truth_in_topk": bool(0 in top),
                "top1_top5_score_gap": float(scores[top[-1]] - scores[top[0]]),
            }
        )

    diameter = np.asarray([row["topk_diameter_rmse_ft"] for row in rows])
    endpoint = np.asarray([row["topk_endpoint_range_ft"] for row in rows])
    summary = {
        "wells": len(rows),
        "candidate_count": int(args.candidates),
        "top_k": int(args.top_k),
        "diameter_rmse_ft": {
            "median": float(np.median(diameter)),
            "p75": float(np.quantile(diameter, 0.75)),
            "p90": float(np.quantile(diameter, 0.90)),
            "p95": float(np.quantile(diameter, 0.95)),
            "maximum": float(np.max(diameter)),
        },
        "homogeneous_fraction": {
            "diameter_le_1ft": float(np.mean(diameter <= 1.0)),
            "diameter_le_2ft": float(np.mean(diameter <= 2.0)),
            "diameter_le_5ft": float(np.mean(diameter <= 5.0)),
            "diameter_le_10ft": float(np.mean(diameter <= 10.0)),
        },
        "endpoint_range_ft": {
            "median": float(np.median(endpoint)),
            "p90": float(np.quantile(endpoint, 0.90)),
            "maximum": float(np.max(endpoint)),
        },
        "truth_in_topk_fraction": float(np.mean([row["truth_in_topk"] for row in rows])),
        "worst_diameter_wells": sorted(
            rows, key=lambda row: row["topk_diameter_rmse_ft"], reverse=True
        )[:10],
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
