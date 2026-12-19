#!/usr/bin/env python3
"""Audit whether geometric tube penalties can separate anchors from aliases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        nargs=2,
        metavar=("PF_SCORES", "TUBE_CURVES"),
        required=True,
        help="May be repeated. TUBE_CURVES is optimized_anchor_tubes.npz.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--positive-rmse-ft", type=float, default=6.0)
    parser.add_argument("--amplitude-scale-ft", type=float, default=0.5)
    parser.add_argument("--slope-scale", type=float, default=0.01)
    parser.add_argument("--curvature-scale", type=float, default=0.001)
    return parser.parse_args()


def penalty_grid() -> np.ndarray:
    return np.unique(
        np.concatenate(
            [np.asarray([0.0]), np.logspace(-4.0, 1.0, 41, dtype=np.float64)]
        )
    )


def load_case(
    pf_path: Path,
    tube_path: Path,
    amplitude_scale: float,
    slope_scale: float,
    curvature_scale: float,
) -> dict[str, object]:
    with np.load(pf_path, allow_pickle=False) as pf:
        paths = np.asarray(pf["paths"], dtype=np.float64)
        truth = np.asarray(pf["truth"], dtype=np.float64)
        shape = np.asarray(pf["shape_error"], dtype=np.float64)
    with np.load(tube_path, allow_pickle=False) as tube:
        md = np.asarray(tube["md"], dtype=np.float64)
        anchor = np.asarray(tube["anchor"], dtype=np.float64)
        radii = np.asarray(tube["radii"], dtype=np.float64)
        curves = np.asarray(tube["curves"], dtype=np.float64)

    if not np.allclose(paths[0], anchor, atol=2.0e-3):
        raise ValueError(f"anchor mismatch between {pf_path} and {tube_path}")
    if shape.shape[0] != paths.shape[0] + 1:
        raise ValueError(f"expected the injected truth as final score in {pf_path}")

    deformations = curves - anchor[None]
    slope = np.gradient(deformations, md, axis=1)
    curvature = np.gradient(slope, md, axis=1)
    amplitude_penalty = np.mean(deformations**2, axis=1) / amplitude_scale**2
    slope_penalty = np.mean(slope**2, axis=1) / slope_scale**2
    curvature_penalty = np.mean(curvature**2, axis=1) / curvature_scale**2

    # The optimized script stores the unregularized shape error in its summary.
    summary_path = tube_path.with_name("summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    optimized_shape = np.asarray(
        [row["best_shape_error"] for row in summary["results"]], dtype=np.float64
    )
    if optimized_shape.shape != radii.shape:
        raise ValueError(f"radius/summary mismatch in {tube_path}")

    return {
        "well_id": pf_path.parent.name,
        "anchor_rmse_ft": float(np.sqrt(np.mean((anchor - truth) ** 2))),
        "alias_shape": float(np.min(shape[1:-1])),
        "anchor_shape": float(shape[0]),
        "truth_shape": float(shape[-1]),
        "radii": radii,
        "optimized_shape": optimized_shape,
        "amplitude_penalty": amplitude_penalty,
        "slope_penalty": slope_penalty,
        "curvature_penalty": curvature_penalty,
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        load_case(
            Path(pf_path),
            Path(tube_path),
            args.amplitude_scale_ft,
            args.slope_scale,
            args.curvature_scale,
        )
        for pf_path, tube_path in args.case
    ]
    for case in cases:
        case["expected_anchor"] = bool(
            float(case["anchor_rmse_ft"]) <= args.positive_rmse_ft
        )

    values = penalty_grid()
    best = None
    exact_count = 0
    grid_rows = []
    for lambda_a in values:
        for lambda_s in values:
            for lambda_c in values:
                correct = 0
                margin_sum = 0.0
                decisions = []
                for case in cases:
                    tube_scores = (
                        case["optimized_shape"]
                        + lambda_a * case["amplitude_penalty"]
                        + lambda_s * case["slope_penalty"]
                        + lambda_c * case["curvature_penalty"]
                    )
                    tube_score = float(
                        min(float(case["anchor_shape"]), float(np.min(tube_scores)))
                    )
                    alias_score = float(case["alias_shape"])
                    selects_anchor = tube_score < alias_score
                    expected = bool(case["expected_anchor"])
                    correct += int(selects_anchor == expected)
                    signed_margin = alias_score - tube_score
                    margin_sum += signed_margin if expected else -signed_margin
                    decisions.append(selects_anchor)
                row = {
                    "lambda_amplitude": float(lambda_a),
                    "lambda_slope": float(lambda_s),
                    "lambda_curvature": float(lambda_c),
                    "correct": int(correct),
                    "mean_signed_margin": float(margin_sum / len(cases)),
                    "decisions": decisions,
                }
                if correct == len(cases):
                    exact_count += 1
                if best is None or (correct, row["mean_signed_margin"]) > (
                    best["correct"],
                    best["mean_signed_margin"],
                ):
                    best = row
                grid_rows.append(row)

    if best is None:
        raise RuntimeError("empty calibration grid")
    case_rows = []
    for case, decision in zip(cases, best["decisions"]):
        tube_scores = (
            case["optimized_shape"]
            + best["lambda_amplitude"] * case["amplitude_penalty"]
            + best["lambda_slope"] * case["slope_penalty"]
            + best["lambda_curvature"] * case["curvature_penalty"]
        )
        index = int(np.argmin(tube_scores))
        tube_score = float(min(float(case["anchor_shape"]), float(tube_scores[index])))
        case_rows.append(
            {
                "well_id": case["well_id"],
                "anchor_rmse_ft": case["anchor_rmse_ft"],
                "expected_anchor": case["expected_anchor"],
                "selected_anchor": bool(decision),
                "alias_shape": case["alias_shape"],
                "regularized_anchor_score": tube_score,
                "best_radius_ft": float(case["radii"][index]),
                "unregularized_shape": float(case["optimized_shape"][index]),
            }
        )

    summary = {
        "positive_rmse_ft": float(args.positive_rmse_ft),
        "normalization": {
            "amplitude_scale_ft": float(args.amplitude_scale_ft),
            "slope_scale": float(args.slope_scale),
            "curvature_scale": float(args.curvature_scale),
        },
        "grid_values_per_penalty": int(len(values)),
        "grid_size": int(len(grid_rows)),
        "exact_separating_configurations": int(exact_count),
        "best": {key: value for key, value in best.items() if key != "decisions"},
        "cases": case_rows,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=case_rows[0].keys())
        writer.writeheader()
        writer.writerows(case_rows)

    labels = [str(row["well_id"]) for row in case_rows]
    positions = np.arange(len(labels))
    alias = np.asarray([row["alias_shape"] for row in case_rows])
    anchor = np.asarray([row["regularized_anchor_score"] for row in case_rows])
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.bar(positions - 0.18, anchor, width=0.36, label="regularized anchor tube")
    axis.bar(positions + 0.18, alias, width=0.36, label="best untouched alias")
    axis.set_xticks(positions, labels)
    axis.set_ylabel("score (lower is better)")
    axis.set_title("Best geometric-penalty calibration")
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.out_dir / "calibration.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
