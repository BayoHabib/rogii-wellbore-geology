#!/usr/bin/env python3
"""Visualize selected trajectories from the differentiable-TVΤ audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    parser.add_argument("--well-id", action="append", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--candidates", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_paths = sorted(args.npz_root.glob("*.npz"))
    _, validation = split_real_well_typewell_grouped_fold(
        all_paths, args.fold, args.n_folds, args.split_seed
    )
    validation_index = {path.stem: (index, path) for index, path in enumerate(validation)}
    missing = sorted(set(args.well_id) - set(validation_index))
    if missing:
        raise ValueError(f"wells are not in fold {args.fold}: {missing}")

    examples = []
    for well_id in args.well_id:
        well_index, path = validation_index[well_id]
        case = make_physical_real_case(path, 1.0, 0.5, 0.05)
        future = np.asarray(case["future_mask"], dtype=bool)
        md = np.asarray(case["md"], dtype=np.float64)[future]
        truth = np.asarray(case["true_tvt"], dtype=np.float64)[future]
        observed = np.asarray(case["h_gr"], dtype=np.float64)[future]
        tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float64)
        typewell = np.asarray(case["t_gr"], dtype=np.float64)
        rng = np.random.default_rng(args.seed + 1009 * well_index)
        paths = anchored_candidate_paths(truth, md, args.candidates, rng)
        projected = np.asarray(
            [
                np.interp(np.clip(row, tvt_grid[0], tvt_grid[-1]), tvt_grid, typewell)
                for row in paths
            ],
            dtype=np.float64,
        )
        scores = reconstruction_scores(projected, observed)["combined"]
        selected_index = int(np.argmin(scores))
        selected = paths[selected_index]
        rmse = float(np.sqrt(np.mean((selected - truth) ** 2)))
        truth_rank = int(np.sum(scores[1:] < scores[0]) + 1)
        examples.append(
            {
                "well_id": well_id,
                "md": md,
                "truth": truth,
                "selected": selected,
                "observed": observed,
                "truth_projected": projected[0],
                "selected_projected": projected[selected_index],
                "selected_index": selected_index,
                "truth_rank": truth_rank,
                "rmse_ft": rmse,
            }
        )

    columns = 2
    rows = int(np.ceil(len(examples) / columns))
    trajectory_figure, trajectory_axes = plt.subplots(
        rows, columns, figsize=(17, 4.3 * rows), squeeze=False
    )
    signal_figure, signal_axes = plt.subplots(
        rows, columns, figsize=(17, 4.3 * rows), squeeze=False
    )
    for trajectory_axis, signal_axis, example in zip(
        trajectory_axes.flat, signal_axes.flat, examples
    ):
        md = example["md"]
        trajectory_axis.plot(
            md, example["selected"], color="#dc2626", lw=1.5, label="selected"
        )
        trajectory_axis.plot(md, example["truth"], color="black", lw=1.8, label="truth")
        trajectory_axis.fill_between(
            md,
            example["truth"],
            example["selected"],
            color="#dc2626",
            alpha=0.12,
        )
        trajectory_axis.set_title(
            f"{example['well_id']} | RMSE {example['rmse_ft']:.2f} ft | "
            f"truth rank {example['truth_rank']}/{args.candidates}"
        )
        trajectory_axis.set_xlabel("MD (ft)")
        trajectory_axis.set_ylabel("TVT (ft)")
        trajectory_axis.grid(alpha=0.2)

        signal_axis.plot(md, example["observed"], color="#2563eb", lw=0.8, label="GR_h")
        signal_axis.plot(
            md,
            example["selected_projected"],
            color="#dc2626",
            lw=1.0,
            label="Typewell(selected TVT)",
        )
        signal_axis.plot(
            md,
            example["truth_projected"],
            color="black",
            lw=1.0,
            alpha=0.85,
            label="Typewell(true TVT)",
        )
        signal_axis.set_title(
            f"{example['well_id']} | selected candidate {example['selected_index']}"
        )
        signal_axis.set_xlabel("MD (ft)")
        signal_axis.set_ylabel("normalized GR")
        signal_axis.grid(alpha=0.2)

    for axes in (trajectory_axes, signal_axes):
        for axis in axes.flat[len(examples):]:
            axis.set_visible(False)
    trajectory_figure.legend(
        *trajectory_axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=2,
    )
    signal_figure.legend(
        *signal_axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=3,
    )
    trajectory_figure.suptitle("Differentiable reconstruction: selected TVT trajectories", y=0.995)
    signal_figure.suptitle("Observed GR and projected Typewell signals", y=0.995)
    trajectory_figure.tight_layout(rect=(0, 0, 1, 0.92))
    signal_figure.tight_layout(rect=(0, 0, 1, 0.92))
    trajectory_path = args.out_dir / "trajectory_examples.png"
    signal_path = args.out_dir / "signal_examples.png"
    trajectory_figure.savefig(trajectory_path, dpi=170)
    signal_figure.savefig(signal_path, dpi=170)
    plt.close(trajectory_figure)
    plt.close(signal_figure)

    summary = [
        {
            "well_id": example["well_id"],
            "selected_index": int(example["selected_index"]),
            "truth_rank": int(example["truth_rank"]),
            "rmse_ft": float(example["rmse_ft"]),
        }
        for example in examples
    ]
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
