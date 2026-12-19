"""Validate topology MCMC without using the known synthetic layer count."""

from __future__ import annotations

import json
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
    build_gaussian_tool_kernel,
    gelman_r_hat,
    resample_typewell,
    sample_layer_count_from_population_prior,
    sample_layer_segments,
    sample_layered_topology_mcmc,
    summarize_mcmc_diagnostics,
    validate_typewell,
)


def main() -> None:
    case_path = Path("outputs/realistic_layer_change_synthetic/realistic_layer_change_case_10000ft.npz")
    typewell_path = Path("data/npz/rogii/train/000d7d20.npz")
    prior_path = Path("outputs/trajectory_priors/layer_priors.json")
    out = Path("outputs/realistic_layer_change_synthetic")
    with np.load(case_path, allow_pickle=False) as data:
        md = data["md"].astype(float)
        observed_gr = data["gr_h"].astype(float)
        true_tvt = data["tvt"].astype(float)
        true_boundaries = data["layer_boundaries"].astype(float)
    with np.load(typewell_path, allow_pickle=False) as data:
        typewell = resample_typewell(validate_typewell(data["t_TVT"], data["t_GR"]), 0.5)
    population = json.loads(prior_path.read_text(encoding="utf-8"))["population"]
    min_thickness = float(population["thickness_ft"]["p10"])
    max_thickness = float(population["thickness_ft"]["p90"])
    target_count = float(population["n_layers"]["p50"])

    results = []
    initial_counts = []
    for seed in (401, 502, 603):
        rng = np.random.default_rng(seed)
        initial_count = sample_layer_count_from_population_prior(population, rng)
        initial_counts.append(initial_count)
        segments = sample_layer_segments(
            md,
            rng,
            min_thickness_ft=min_thickness,
            max_thickness_ft=max_thickness,
            n_layers=initial_count,
        )
        results.append(
            sample_layered_topology_mcmc(
                md,
                observed_gr,
                typewell,
                segments,
                rng,
                initial_tvt=float(true_tvt[0]),
                top_tvt=float(typewell.tvt[0]),
                bottom_tvt=float(typewell.tvt[-1]),
                tool_kernel=build_gaussian_tool_kernel(2.5, 1.0),
                n_samples=32,
                burn_in=200,
                thin=5,
                observation_sigma=3.0,
                min_thickness_ft=min_thickness,
                max_abs_velocity=0.08,
                target_layer_count=target_count,
                layer_count_prior_sigma=1.0,
            )
        )

    count_chains = np.stack([result.layer_count_samples for result in results])[..., None]
    diagnostics = summarize_mcmc_diagnostics(count_chains, [result.acceptance_rate for result in results])
    posterior_tvt = np.mean(np.stack([result.posterior_tvt_mean for result in results]), axis=0)
    posterior_gr = np.mean(np.stack([result.posterior_gr_mean for result in results]), axis=0)
    residual = observed_gr - posterior_gr
    rmse = float(np.sqrt(np.mean(residual**2)))

    fig = plt.figure(figsize=(17, 13), constrained_layout=True)
    grid = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 0.65, 0.35])
    axes = [fig.add_subplot(grid[0, 0])]
    axes.extend([fig.add_subplot(grid[i, 0], sharex=axes[0]) for i in (1, 2)])
    axes.extend([fig.add_subplot(grid[3, 0]), fig.add_subplot(grid[4, 0])])
    axes[0].plot(md, true_tvt - true_tvt[0], color="0.55", lw=0.9, label="synthetic truth")
    axes[0].plot(md, posterior_tvt - posterior_tvt[0], color="tab:blue", lw=0.9, label="no-oracle posterior")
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
    axes[3].hist(np.concatenate([result.layer_count_samples for result in results]), bins=np.arange(0.5, 12.5, 1), color="tab:green", alpha=0.8)
    axes[3].axvline(target_count, color="tab:red", ls="--", lw=0.8, label="prior median")
    axes[3].set_ylabel("draws")
    axes[3].set_xlabel("number of layers")
    axes[3].legend(fontsize=8)
    axes[4].axis("off")
    axes[4].text(
        0.01,
        0.5,
        f"no oracle | initial counts={initial_counts} | acceptance={diagnostics.acceptance_rate:.3f} | R-hat={diagnostics.r_hat[0]:.3f} | ESS={diagnostics.effective_sample_size[0]:.1f} | GR RMSE={rmse:.2f} API | true layers={len(true_boundaries)+1}",
        fontsize=11,
        va="center",
    )
    for ax in axes[:3]:
        for boundary in true_boundaries:
            ax.axvline(boundary, color="tab:red", ls="--", lw=0.55, alpha=0.55)
        ax.grid(alpha=0.22)
    fig.suptitle("Layered topology MCMC without oracle layer count", fontsize=15)
    fig.savefig(out / "layered_topology_mcmc_no_oracle.png", dpi=170)
    plt.close(fig)
    print(f"initial_counts={initial_counts} acceptance={diagnostics.acceptance_rate:.6f} rhat={diagnostics.r_hat[0]:.6f} ess={diagnostics.effective_sample_size[0]:.3f} rmse={rmse:.6f}")
    print(f"wrote {out / 'layered_topology_mcmc_no_oracle.png'}")


if __name__ == "__main__":
    main()
