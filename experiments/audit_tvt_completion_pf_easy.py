#!/usr/bin/env python3
"""Audit the dynamic-history 1-ft TVT completion search on easy wells."""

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

from experiments.run_segment_typewell_particle_filter_real import (  # noqa: E402
    load_case,
    project_for_plot,
    rmse,
)
from models.tvt_completion_particle_filter import (  # noqa: E402
    TVTCompletionPFConfig,
    run_tvt_completion_particle_filter,
)


DEFAULT_WELLS = ("fba7683c", "404c4384", "283269ac")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_completion_pf_easy_v1"))
    parser.add_argument("--well-ids", nargs="*", default=list(DEFAULT_WELLS))
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def ncc(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < 3:
        return float("nan")
    x = left[valid] - np.mean(left[valid])
    y = right[valid] - np.mean(right[valid])
    denominator = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / denominator) if denominator > 1.0e-8 else 0.0


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TVTCompletionPFConfig(
        beam_width=args.beam_width,
        completion_lengths_md_ft=(16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0),
        maximum_completion_steps=128,
    )
    rows: list[dict[str, float | int | str]] = []
    panels: list[tuple[dict, np.ndarray, np.ndarray, object]] = []
    for well_id in args.well_ids:
        case = load_case(args.npz_root / f"{well_id}.npz")
        visible = np.asarray(case["visible"], dtype=bool)
        future = ~visible
        true = np.asarray(case["true_tvt"], dtype=float)
        input_tvt = np.asarray(case["input_tvt"], dtype=float)
        anchor_index = int(np.flatnonzero(visible)[-1])
        anchor = np.full_like(true, input_tvt[anchor_index])
        anchor[visible] = input_tvt[visible]
        started = time.perf_counter()
        result = run_tvt_completion_particle_filter(
            case["md"],
            case["gr"],
            case["typewell_tvt"],
            case["typewell_gr"],
            case["input_tvt"],
            case["visible"],
            cfg=cfg,
            device=args.device,
        )
        elapsed = time.perf_counter() - started
        estimate = result.tvt_estimate.numpy()
        projected_anchor = project_for_plot(case, anchor)
        projected_estimate = project_for_plot(case, estimate)
        row = {
            "well_id": well_id,
            "n_prediction": int(future.sum()),
            "anchor_rmse_ft": rmse(anchor, true, future),
            "completion_rmse_ft": rmse(estimate, true, future),
            "anchor_gr_ncc": ncc(np.asarray(case["gr"]), projected_anchor, future),
            "completion_gr_ncc": ncc(np.asarray(case["gr"]), projected_estimate, future),
            "completion_count": int(result.completion_start_index.numel()),
            "evaluated_candidates": int(result.evaluated_candidates),
            "final_delta_tvt_ft": float(estimate[-1] - estimate[anchor_index]),
            "elapsed_sec": elapsed,
        }
        rows.append(row)
        panels.append((case, anchor, estimate, result))
        print(json.dumps(row), flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    weights = metrics.n_prediction.to_numpy(float)
    summary = {
        "wells": len(rows),
        "beam_width": cfg.beam_width,
        "anchor_pooled_rmse_ft": float(
            np.sqrt(np.sum(weights * metrics.anchor_rmse_ft.to_numpy() ** 2) / weights.sum())
        ),
        "completion_pooled_rmse_ft": float(
            np.sqrt(np.sum(weights * metrics.completion_rmse_ft.to_numpy() ** 2) / weights.sum())
        ),
        "improved_wells": int((metrics.completion_rmse_ft < metrics.anchor_rmse_ft).sum()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(len(panels), 2, figsize=(17, 4.2 * len(panels)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row_index, ((case, anchor, estimate, result), metric) in enumerate(zip(panels, rows)):
        md = np.asarray(case["md"])
        true = np.asarray(case["true_tvt"])
        projected_anchor = project_for_plot(case, anchor)
        projected_estimate = project_for_plot(case, estimate)
        tvt_axis, gr_axis = axes[row_index]
        tvt_axis.plot(md, true, color="black", lw=1.2, label="TVT vrai")
        tvt_axis.plot(md, anchor, color="0.65", lw=0.9, label="ancre prolongee")
        tvt_axis.plot(md, estimate, color="#d1495b", lw=1.0, label="completions +/-1 ft")
        for end in result.completion_end_index.numpy():
            tvt_axis.axvline(md[int(end)], color="#d1495b", alpha=0.12, lw=0.7)
        tvt_axis.set_title(
            f"{metric['well_id']} | RMSE ancre {metric['anchor_rmse_ft']:.2f} -> "
            f"completion {metric['completion_rmse_ft']:.2f} ft"
        )
        tvt_axis.set_xlabel("MD (ft)")
        tvt_axis.set_ylabel("TVT (ft)")
        tvt_axis.grid(alpha=0.2)
        gr_axis.plot(md, case["gr"], color="black", lw=0.85, label="GR_h")
        gr_axis.plot(md, projected_anchor, color="0.65", lw=0.75, label="Typewell(ancre)")
        gr_axis.plot(md, projected_estimate, color="#2a9d8f", lw=0.85, label="Typewell(TVT completion)")
        gr_axis.set_title(
            f"Matching GR | NCC {metric['anchor_gr_ncc']:.3f} -> {metric['completion_gr_ncc']:.3f}"
        )
        gr_axis.set_xlabel("MD (ft)")
        gr_axis.set_ylabel("GR")
        gr_axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8, ncol=3)
    axes[0, 1].legend(fontsize=8, ncol=3)
    figure.savefig(args.out_dir / "easy_completion_audit.png", dpi=170)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
