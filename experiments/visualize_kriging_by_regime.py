#!/usr/bin/env python3
"""Visualize the audited structural-kriging baseline across well regimes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_explicit_gr_roof_refinement import load_kriging_config
from audit_kriging_gr_similarity_correction import build_kriging_trajectory


DEFAULT_WELLS = (
    "283269ac,a9c9b150,ed6436d6,"
    "000d7d20,00bbac68,028d7b28,"
    "febb4411,4f3eb9e9,44a94013"
)
DEFAULT_REGIMES = (
    "stable,stable,stable,"
    "intermediate,intermediate,intermediate,"
    "difficult,difficult,difficult"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wells", default=DEFAULT_WELLS)
    parser.add_argument("--regimes", default=DEFAULT_REGIMES)
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--kriging-config",
        type=Path,
        default=Path("outputs/structural_kriging_blend_tail_clip003_full/config.json"),
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs/kriging_visualization_by_regime")
    )
    parser.add_argument("--visible-context-ft", type=float, default=256.0)
    args = parser.parse_args()

    wells = [value.strip() for value in args.wells.split(",") if value.strip()]
    regimes = [value.strip() for value in args.regimes.split(",") if value.strip()]
    if len(wells) != len(regimes):
        raise ValueError("--wells and --regimes must have equal lengths")
    order = ["stable", "intermediate", "difficult"]
    grouped = {regime: [] for regime in order}
    for well, regime in zip(wells, regimes):
        grouped.setdefault(regime, []).append(well)
    columns = max(len(grouped[regime]) for regime in order)

    cfg = load_kriging_config(args.kriging_config)
    figure, axes = plt.subplots(len(order), columns, figsize=(18, 12), squeeze=False)
    rows = []
    colors = {"stable": "#2563eb", "intermediate": "#ca8a04", "difficult": "#dc2626"}

    for row_index, regime in enumerate(order):
        for column_index in range(columns):
            axis = axes[row_index, column_index]
            if column_index >= len(grouped[regime]):
                axis.set_visible(False)
                continue
            well = grouped[regime][column_index]
            with np.load(args.data_dir / f"{well}.npz", allow_pickle=False) as data:
                md = np.asarray(data["h_MD"], dtype=np.float64)
                truth = np.asarray(data["h_TVT"], dtype=np.float64)
                tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
                visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
                baseline = build_kriging_trajectory(data, cfg)
            if baseline is None:
                raise RuntimeError(f"Invalid kriging baseline for {well}")
            eval_idx = np.asarray(baseline["eval_idx"], dtype=int)
            kriging = np.asarray(baseline["tvt_krig"], dtype=np.float64)
            residual = kriging - truth[eval_idx]
            rmse = float(np.sqrt(np.mean(residual**2)))
            bias = float(np.mean(residual))

            plot_mask = md >= float(baseline["anchor_md"]) - args.visible_context_ft
            visible_plot = visible & plot_mask
            axis.plot(md[plot_mask], truth[plot_mask], color="black", linewidth=1.1, label="TVT true (audit)")
            axis.plot(
                md[visible_plot], tvt_input[visible_plot], color="#16a34a", linewidth=2.0, label="TVT visible"
            )
            axis.plot(
                md[eval_idx], kriging, color=colors[regime], linewidth=1.5, label="Structural kriging"
            )
            axis.plot(
                md[eval_idx],
                np.full(len(eval_idx), float(baseline["anchor_tvt"])),
                color="#64748b",
                linestyle="--",
                linewidth=0.9,
                label="Anchor constant",
            )
            axis.axvline(float(baseline["anchor_md"]), color="#64748b", linewidth=0.8, alpha=0.8)
            axis.set_title(f"{well} | RMSE={rmse:.2f} ft | bias={bias:+.2f} ft", fontsize=10)
            axis.set_xlabel("MD (ft)")
            axis.set_ylabel("TVT (ft)")
            axis.grid(alpha=0.18)
            if row_index == 0 and column_index == 0:
                axis.legend(fontsize=8, loc="best")
            rows.append(
                {
                    "well": well,
                    "regime": regime,
                    "n_eval": len(eval_idx),
                    "kriging_rmse_ft": rmse,
                    "kriging_bias_ft": bias,
                    "anchor_tvt": float(baseline["anchor_tvt"]),
                    "anchor_md": float(baseline["anchor_md"]),
                }
            )
    figure.suptitle("Structural kriging by well regime", fontsize=15)
    for y, regime in zip((0.82, 0.50, 0.18), order):
        figure.text(
            0.012,
            y,
            regime.upper(),
            rotation=90,
            va="center",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=colors[regime],
        )
    figure.tight_layout(rect=(0.035, 0.0, 1.0, 0.97))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out_dir / "kriging_by_regime.png", dpi=180)
    plt.close(figure)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out_dir / "kriging_by_regime_metrics.csv", index=False)
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
