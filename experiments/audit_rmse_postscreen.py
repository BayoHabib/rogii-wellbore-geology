#!/usr/bin/env python3
"""Post-screen canonical-shape PF candidates with observed-GR RMSE."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_full_pf_with_canonical_shape_score import smooth_width
from experiments.score_full_pf_curves_by_canonical_readout import (
    build_base,
    moving_average,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pf-root", type=Path, required=True)
    parser.add_argument("--well-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--top-k", type=int, nargs="+", default=(2, 4, 8, 16, 32, 64, 128, 256)
    )
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    return parser.parse_args()


def observed_gr(well_npz: Path, md: np.ndarray, smooth_ft: float) -> np.ndarray:
    base = build_base(well_npz)
    case = base.cases[0]
    values = np.interp(
        md,
        np.asarray(case["md"], dtype=np.float64),
        np.asarray(case["h_gr"], dtype=np.float64),
    ).astype(np.float32)
    return moving_average(values[None], smooth_width(md, smooth_ft))[0]


def row_rmse(rows: np.ndarray, reference: np.ndarray) -> np.ndarray:
    valid = np.isfinite(rows) & np.isfinite(reference[None])
    count = np.maximum(valid.sum(axis=1), 1)
    squared = np.where(valid, (rows - reference[None]) ** 2, 0.0)
    result = np.sqrt(squared.sum(axis=1) / count)
    result[valid.mean(axis=1) < 0.95] = np.inf
    return result


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ks = sorted(set(int(value) for value in args.top_k if int(value) > 0))
    cases = []
    for archive_path in sorted(args.pf_root.glob("*/full_pf_shape_scores.npz")):
        well_id = archive_path.parent.name
        well_path = args.well_root / f"{well_id}.npz"
        if not well_path.exists():
            raise FileNotFoundError(well_path)
        with np.load(archive_path, allow_pickle=False) as archive:
            md = np.asarray(archive["md"], dtype=np.float32)
            projected = np.asarray(archive["projected_gr"], dtype=np.float32)
            shape = np.asarray(archive["shape_error"], dtype=np.float64)
            tvt_error = np.asarray(archive["tvt_error"], dtype=np.float64)
            candidate_count = int(np.asarray(archive["paths"]).shape[0])
        observed = observed_gr(well_path, md, args.smooth_ft)
        rmse = row_rmse(projected, observed)
        order = np.argsort(shape[:candidate_count], kind="stable")
        shape_selected = int(order[0])
        rows = {
            "well_id": well_id,
            "points": int(len(md)),
            "shape_selected_rmse_ft": float(tvt_error[shape_selected]),
            "shape_selected_index": shape_selected,
            "truth_rmse_rank": int(
                np.sum(rmse[:candidate_count] < rmse[candidate_count]) + 1
            ),
        }
        for k in ks:
            shortlist = order[: min(k, candidate_count)]
            selected = int(shortlist[np.argmin(rmse[shortlist])])
            rows[f"k{k}_index"] = selected
            rows[f"k{k}_tvt_rmse_ft"] = float(tvt_error[selected])
            rows[f"k{k}_gr_rmse"] = float(rmse[selected])
        cases.append(rows)

    if not cases:
        raise RuntimeError(f"no PF archives found below {args.pf_root}")
    total_points = sum(int(row["points"]) for row in cases)
    pooled = {
        "shape_only": math.sqrt(
            sum(
                row["shape_selected_rmse_ft"] ** 2 * int(row["points"])
                for row in cases
            )
            / total_points
        )
    }
    for k in ks:
        pooled[f"top_{k}_then_rmse"] = math.sqrt(
            sum(
                row[f"k{k}_tvt_rmse_ft"] ** 2 * int(row["points"])
                for row in cases
            )
            / total_points
        )
    best_key = min(pooled, key=pooled.get)
    summary = {
        "pf_root": str(args.pf_root),
        "smooth_ft": float(args.smooth_ft),
        "pooled_tvt_rmse_ft": pooled,
        "best_configuration": best_key,
        "best_pooled_tvt_rmse_ft": float(pooled[best_key]),
        "cases": cases,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cases[0].keys())
        writer.writeheader()
        writer.writerows(cases)

    labels = ["shape"] + [f"K={k}" for k in ks]
    values = [pooled["shape_only"]] + [pooled[f"top_{k}_then_rmse"] for k in ks]
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(labels, values, marker="o")
    axis.set_ylabel("pooled TVT RMSE (ft)")
    axis.set_title("Observed-GR RMSE post-screen after canonical-shape shortlist")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.out_dir / "postscreen_by_k.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
