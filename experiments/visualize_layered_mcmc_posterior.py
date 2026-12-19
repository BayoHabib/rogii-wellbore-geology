"""Visualize the fixed-topology layered joint-MCMC posterior."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.trajectory_typewell_signal import (
    LayerSegment,
    Typewell,
    build_gaussian_tool_kernel,
    resample_typewell,
    sample_layered_signal_mcmc,
    validate_typewell,
)


def main() -> None:
    case_path = Path("outputs/realistic_layer_change_synthetic/realistic_layer_change_case_10000ft.npz")
    typewell_path = Path("data/npz/rogii/train/000d7d20.npz")
    out = Path("outputs/realistic_layer_change_synthetic")
    out.mkdir(parents=True, exist_ok=True)

    with np.load(case_path, allow_pickle=False) as data:
        md = data["md"].astype(float)
        observed_gr = data["gr_h"].astype(float)
        true_tvt = data["tvt"].astype(float)
        layer_id = data["layer_id"].astype(int)
        boundaries = data["layer_boundaries"].astype(float)
        rates = data["layer_rates"].astype(float)
        offsets = data["layer_offsets"].astype(float)
        gains = data["layer_gains"].astype(float)
    with np.load(typewell_path, allow_pickle=False) as data:
        typewell = resample_typewell(validate_typewell(data["t_TVT"], data["t_GR"]), 0.5)

    starts = np.r_[md[0], boundaries]
    ends = np.r_[boundaries, md[-1]]
    segments = tuple(
        LayerSegment(float(start), float(end), i, float(rate), float(offset), float(gain), 0.0)
        for i, (start, end, rate, offset, gain) in enumerate(zip(starts, ends, rates, offsets, gains))
    )
    result = sample_layered_signal_mcmc(
        md,
        observed_gr,
        typewell,
        segments,
        np.random.default_rng(44),
        initial_tvt=float(true_tvt[0]),
        top_tvt=float(typewell.tvt[0]),
        bottom_tvt=float(typewell.tvt[-1]),
        tool_kernel=build_gaussian_tool_kernel(2.5, 1.0),
        n_samples=64,
        burn_in=400,
        thin=8,
        observation_sigma=3.0,
        max_abs_velocity=0.08,
    )
    residual = observed_gr - result.posterior_gr_mean
    rmse = float(np.sqrt(np.mean(residual**2)))

    fig, axes = plt.subplots(4, 1, figsize=(17, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, layer_id, color="tab:green", lw=1.0, drawstyle="steps-post")
    axes[0].set_ylabel("layer")
    axes[0].set_title(f"Layered MCMC posterior | acceptance={result.acceptance_rate:.3f} | GR RMSE={rmse:.2f} API")
    axes[1].plot(md, true_tvt - true_tvt[0], color="0.55", lw=1.0, label="synthetic truth")
    axes[1].plot(md, result.posterior_tvt_mean - result.posterior_tvt_mean[0], color="tab:blue", lw=0.9, label="posterior mean")
    axes[1].set_ylabel("TVT - anchor (ft)")
    axes[1].legend(fontsize=8)
    axes[2].plot(md, observed_gr, color="0.55", lw=0.7, label="observed synthetic GR_h")
    axes[2].plot(md, result.posterior_gr_mean, color="tab:orange", lw=0.9, label="posterior mean GR_h")
    axes[2].set_ylabel("GR (API)")
    axes[2].legend(fontsize=8)
    axes[3].plot(md, residual, color="tab:red", lw=0.75)
    axes[3].axhline(0.0, color="0.4", lw=0.6)
    axes[3].set_ylabel("residual (API)")
    axes[3].set_xlabel("MD (ft)")
    for ax in axes:
        for boundary in boundaries:
            ax.axvline(boundary, color="tab:red", ls="--", lw=0.55, alpha=0.65)
        ax.grid(alpha=0.22)
    fig.savefig(out / "layered_mcmc_posterior_10000ft.png", dpi=170)
    plt.close(fig)
    print(f"acceptance={result.acceptance_rate:.6f} rmse={rmse:.6f}")
    print(f"wrote {out / 'layered_mcmc_posterior_10000ft.png'}")


if __name__ == "__main__":
    main()
