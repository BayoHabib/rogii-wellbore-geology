"""Run multi-chain topology MCMC and produce the validation figure."""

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
    build_gaussian_tool_kernel,
    gelman_r_hat,
    resample_typewell,
    sample_layered_topology_mcmc,
    summarize_mcmc_diagnostics,
    validate_typewell,
)


def main() -> None:
    case_path = Path("outputs/realistic_layer_change_synthetic/realistic_layer_change_case_10000ft.npz")
    typewell_path = Path("data/npz/rogii/train/000d7d20.npz")
    out = Path("outputs/realistic_layer_change_synthetic")

    with np.load(case_path, allow_pickle=False) as data:
        md = data["md"].astype(float)
        observed_gr = data["gr_h"].astype(float)
        true_tvt = data["tvt"].astype(float)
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
    results = []
    for seed in (101, 202, 303):
        results.append(
            sample_layered_topology_mcmc(
                md,
                observed_gr,
                typewell,
                segments,
                np.random.default_rng(seed),
                initial_tvt=float(true_tvt[0]),
                top_tvt=float(typewell.tvt[0]),
                bottom_tvt=float(typewell.tvt[-1]),
                tool_kernel=build_gaussian_tool_kernel(2.5, 1.0),
                n_samples=96,
                burn_in=500,
                thin=6,
                observation_sigma=3.0,
                min_thickness_ft=300.0,
                max_abs_velocity=0.08,
                target_layer_count=float(len(segments)),
                layer_count_prior_sigma=0.75,
            )
        )

    count_chains = np.stack([result.layer_count_samples for result in results])[..., None]
    diagnostics = summarize_mcmc_diagnostics(
        count_chains,
        [result.acceptance_rate for result in results],
    )
    posterior_tvt = np.mean(np.stack([result.posterior_tvt_mean for result in results]), axis=0)
    posterior_gr = np.mean(np.stack([result.posterior_gr_mean for result in results]), axis=0)
    residual = observed_gr - posterior_gr
    rmse = float(np.sqrt(np.mean(residual**2)))

    fig = plt.figure(figsize=(17, 13), constrained_layout=True)
    grid = fig.add_gridspec(5, 1, height_ratios=[1.0, 1.0, 1.0, 0.65, 0.35])
    axes = [fig.add_subplot(grid[0, 0])]
    axes.extend([fig.add_subplot(grid[i, 0], sharex=axes[0]) for i in (1, 2)])
    axes.extend([fig.add_subplot(grid[3, 0]), fig.add_subplot(grid[4, 0])])
    axes[0].plot(md, true_tvt - true_tvt[0], color="0.55", lw=0.9, label="synthetic truth")
    axes[0].plot(md, posterior_tvt - posterior_tvt[0], color="tab:blue", lw=0.9, label="topology posterior mean")
    axes[0].set_ylabel("TVT - anchor")
    axes[0].legend(fontsize=8)
    axes[1].plot(md, observed_gr, color="0.55", lw=0.7, label="GR_h synthetic")
    axes[1].plot(md, posterior_gr, color="tab:orange", lw=0.9, label="posterior mean")
    axes[1].set_ylabel("GR (API)")
    axes[1].legend(fontsize=8)
    axes[2].plot(md, residual, color="tab:red", lw=0.75)
    axes[2].axhline(0.0, color="0.4", lw=0.6)
    axes[2].set_ylabel("residual")
    axes[2].set_xlabel("MD (ft)")
    axes[3].hist(np.concatenate([result.layer_count_samples for result in results]), bins=np.arange(0.5, 14.5, 1.0), color="tab:green", alpha=0.8)
    axes[3].set_ylabel("draws")
    axes[3].set_xlabel("number of layers")
    axes[4].axis("off")
    text = (
        f"3 chains | acceptance={diagnostics.acceptance_rate:.3f} | "
        f"R-hat(layer count)={diagnostics.r_hat[0]:.3f} | "
        f"ESS(layer count)={diagnostics.effective_sample_size[0]:.1f} | "
        f"GR RMSE={rmse:.2f} API"
    )
    axes[4].text(0.01, 0.5, text, fontsize=12, va="center")
    for ax in axes[:3]:
        for boundary in boundaries:
            ax.axvline(boundary, color="tab:red", ls="--", lw=0.55, alpha=0.55)
        ax.grid(alpha=0.22)
    fig.suptitle("Layered topology MCMC validation", fontsize=15)
    fig.savefig(out / "layered_topology_mcmc_validation.png", dpi=170)
    plt.close(fig)
    print(f"acceptance={diagnostics.acceptance_rate:.6f} rhat={diagnostics.r_hat[0]:.6f} ess={diagnostics.effective_sample_size[0]:.3f} rmse={rmse:.6f}")
    print(f"layer_counts={[result.layer_count_samples.tolist() for result in results]}")
    print(f"wrote {out / 'layered_topology_mcmc_validation.png'}")


if __name__ == "__main__":
    main()
