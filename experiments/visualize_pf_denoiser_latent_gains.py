#!/usr/bin/env python3
"""Compare baseline and denoiser-guided PF trajectories on selected wells."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--well-ids", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="Meilleurs gains du PF guide par le latent du reconstructeur",
    )
    return parser.parse_args()


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - median))
    if not np.isfinite(scale) or scale < 1.0e-6:
        scale = np.nanstd(values)
    return (values - median) / max(float(scale), 1.0e-6)


def rmse(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(prediction[mask] - target[mask]))))


def main() -> None:
    args = parse_args()
    wells = list(args.well_ids)
    figure, axes = plt.subplots(
        3,
        len(wells),
        figsize=(8.2 * len(wells), 11.5),
        squeeze=False,
        sharex="col",
    )
    colors = {"baseline": "#d97706", "latent": "#00798c", "truth": "#111827"}

    for column, well_id in enumerate(wells):
        baseline = pd.read_csv(args.baseline_dir / f"{well_id}_path.csv")
        latent = pd.read_csv(args.latent_dir / f"{well_id}_path.csv")
        md = baseline["MD"].to_numpy(float)
        true = baseline["TVT_true"].to_numpy(float)
        visible = baseline["visible"].astype(bool).to_numpy()
        future = ~visible
        baseline_tvt = baseline["PF_map"].to_numpy(float)
        latent_tvt = latent["PF_map"].to_numpy(float)
        anchor_md = float(md[np.flatnonzero(visible)[-1]])
        baseline_rmse = rmse(baseline_tvt, true, future)
        latent_rmse = rmse(latent_tvt, true, future)

        axis = axes[0, column]
        axis.plot(md, true, color=colors["truth"], lw=1.5, label="TVT vraie")
        axis.plot(md, baseline_tvt, color=colors["baseline"], lw=1.0, alpha=0.9, label="PF baseline")
        axis.plot(md, latent_tvt, color=colors["latent"], lw=1.15, label="PF + latent")
        axis.axvline(anchor_md, color="#6b7280", ls="--", lw=1.0)
        axis.set_title(
            f"{well_id} | RMSE {baseline_rmse:.2f} -> {latent_rmse:.2f} ft",
            fontsize=12,
        )
        axis.set_ylabel("TVT (ft)")
        axis.grid(alpha=0.18)
        axis.legend(loc="best", frameon=False, ncol=3, fontsize=9)

        axis = axes[1, column]
        baseline_error = np.abs(baseline_tvt - true)
        latent_error = np.abs(latent_tvt - true)
        axis.plot(md[future], baseline_error[future], color=colors["baseline"], lw=0.9, label="Erreur baseline")
        axis.plot(md[future], latent_error[future], color=colors["latent"], lw=0.9, label="Erreur latent")
        axis.fill_between(
            md[future],
            baseline_error[future],
            latent_error[future],
            where=latent_error[future] < baseline_error[future],
            color="#16a34a",
            alpha=0.18,
            label="Gain latent",
        )
        axis.axvline(anchor_md, color="#6b7280", ls="--", lw=1.0)
        axis.set_ylabel("Erreur |TVT| (ft)")
        axis.grid(alpha=0.18)
        axis.legend(loc="upper left", frameon=False, fontsize=9)

        axis = axes[2, column]
        observed = robust_z(baseline["GR_h"].to_numpy(float))
        projected_true = robust_z(baseline["GR_typewell_at_true"].to_numpy(float))
        projected_baseline = robust_z(baseline["GR_typewell_at_map"].to_numpy(float))
        projected_latent = robust_z(latent["GR_typewell_at_map"].to_numpy(float))
        axis.plot(md[future], observed[future], color="#6b7280", lw=0.75, alpha=0.75, label="GR_h")
        axis.plot(md[future], projected_true[future], color=colors["truth"], lw=0.8, alpha=0.8, label="Typewell @ TVT vraie")
        axis.plot(md[future], projected_baseline[future], color=colors["baseline"], lw=0.75, alpha=0.8, label="Typewell @ PF baseline")
        axis.plot(md[future], projected_latent[future], color=colors["latent"], lw=0.85, label="Typewell @ PF latent")
        axis.axvline(anchor_md, color="#6b7280", ls="--", lw=1.0)
        axis.set_xlabel("MD (ft)")
        axis.set_ylabel("GR robuste normalise")
        axis.grid(alpha=0.18)
        axis.legend(loc="upper right", frameon=False, fontsize=8, ncol=2)

    figure.suptitle(args.title, fontsize=16, y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
