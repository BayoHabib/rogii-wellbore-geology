#!/usr/bin/env python3
"""Visualize GR matching for representative stable-pool PF outcomes."""

from __future__ import annotations

import argparse
import sys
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

from experiments.run_segment_typewell_particle_filter_real import load_case, project_for_plot  # noqa: E402
from models.history_guided_tvt_particle_filter import (  # noqa: E402
    HistoryGuidedTVTPFConfig,
    run_history_guided_tvt_particle_filter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/history_guided_tvt_pf_stable_pool20"))
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260724)
    return parser.parse_args()


def choose_cases(metrics: pd.DataFrame) -> pd.DataFrame:
    ranked = metrics.assign(delta=metrics.map_rmse - metrics.anchor_rmse).sort_values("delta")
    indices = [0, 1, len(ranked) // 2 - 1, len(ranked) // 2, len(ranked) - 2, len(ranked) - 1]
    return ranked.iloc[indices].drop_duplicates("well_id")


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.audit_dir / "metrics.csv")
    selection = pd.read_csv(args.audit_dir / "selected_stable_pool.csv")
    selection_position = {well: index for index, well in enumerate(selection.well_id.astype(str))}
    chosen = choose_cases(metrics)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    cfg = HistoryGuidedTVTPFConfig(n_particles=args.particles, tvt_grid_step_ft=1.0)
    outputs = []
    for row in chosen.itertuples(index=False):
        well_id = str(row.well_id)
        case = load_case(args.npz_root / f"{well_id}.npz")
        generator = torch.Generator(device=device).manual_seed(
            args.seed + selection_position[well_id] * 1009
        )
        result = run_history_guided_tvt_particle_filter(
            case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
            case["input_tvt"], case["visible"], cfg=cfg, device=device, generator=generator,
        )
        map_path = result.tvt_map.numpy()
        projected_map = project_for_plot(case, map_path)
        projected_true = project_for_plot(case, np.asarray(case["true_tvt"]))
        outputs.append((row, case, map_path, projected_map, projected_true))

    figure, axes = plt.subplots(len(outputs), 2, figsize=(18, 3.5 * len(outputs)), constrained_layout=True)
    axes = np.asarray(axes).reshape(len(outputs), 2)
    for row_axes, (row, case, map_path, projected_map, projected_true) in zip(axes, outputs):
        md = np.asarray(case["md"])
        gr = np.asarray(case["gr"])
        true_tvt = np.asarray(case["true_tvt"])
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        future = ~visible
        left, right = row_axes
        left.plot(md, true_tvt, color="black", lw=1.15, label="TVT vrai")
        left.plot(md, map_path, color="#d1495b", lw=0.95, label="TVT PF MAP")
        left.axvline(md[anchor_index], color="0.45", ls="--", lw=0.8)
        left.set_ylabel("TVT")
        left.set_title(
            f"{row.well_id} | ancre {row.anchor_rmse:.2f} | MAP {row.map_rmse:.2f} ft",
            fontsize=10,
        )
        left.legend(fontsize=7, ncol=2)

        right.plot(md, gr, color="#168f8a", lw=0.75, label="GR_h")
        right.plot(md, projected_map, color="#d1495b", lw=0.8, label="Typewell(TVT PF)")
        right.plot(md, projected_true, color="black", lw=0.7, alpha=0.65, label="Typewell(TVT vrai)")
        right.axvline(md[anchor_index], color="0.45", ls="--", lw=0.8)
        valid = future & np.isfinite(gr) & np.isfinite(projected_map)
        signal_rmse = float(np.sqrt(np.mean(np.square(gr[valid] - projected_map[valid]))))
        oracle_signal_rmse = float(np.sqrt(np.mean(np.square(gr[valid] - projected_true[valid]))))
        right.set_title(
            f"Matching GR | RMSE PF {signal_rmse:.1f} | oracle projeté {oracle_signal_rmse:.1f}",
            fontsize=10,
        )
        right.set_ylabel("GR")
        right.legend(fontsize=7, ncol=3)
    for axis in axes[-1]:
        axis.set_xlabel("MD")
    figure.savefig(args.audit_dir / "stable_pool_gr_matching_representative.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
