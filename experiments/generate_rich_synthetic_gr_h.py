"""Generate a small batch of rich synthetic TVT/GR_h trajectories."""

from __future__ import annotations

import argparse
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
    TrajectorySample,
    Typewell,
    apply_tool_response,
    build_gaussian_tool_kernel,
    enforce_tvt_bounds,
    generate_rich_velocity_profile,
    integrate_tvt_path,
    project_typewell_on_trajectory,
    resample_typewell,
    sample_calibrated_velocity_profiles_mcmc,
    sample_velocity_parameters_from_population_prior,
    validate_typewell,
)


def load_typewell(path: Path) -> Typewell:
    with np.load(path, allow_pickle=False) as data:
        return resample_typewell(validate_typewell(data["t_TVT"], data["t_GR"]), 0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="data/npz/rogii/train/000d7d20.npz")
    parser.add_argument("--length-ft", type=float, default=4000.0)
    parser.add_argument("--out-dir", default="outputs/rich_synthetic_gr_h")
    parser.add_argument("--priors", default="outputs/trajectory_priors/velocity_priors.json")
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    output_name = args.output_name or f"rich_synthetic_gr_h_{int(args.length_ft)}ft"
    rng = np.random.default_rng(20260717)
    typewell = load_typewell(Path(args.npz))
    with Path(args.priors).open("r", encoding="utf-8") as handle:
        population = json.load(handle)["population"]
    lo, hi = float(typewell.tvt[0]), float(typewell.tvt[-1])
    md = np.arange(0.0, float(args.length_ft), 1.0)
    initial_tvt = lo + 0.50 * (hi - lo)
    kernel = build_gaussian_tool_kernel(2.0, 1.0)

    names = ["rich_a", "rich_b", "mcmc_a", "mcmc_b"]
    modes = ["rich", "rich", "mcmc", "mcmc"]
    velocities = []
    tvt_paths = []
    gr_projection = []
    gr_tool = []

    for name, mode in zip(names, modes):
        velocity_config = sample_velocity_parameters_from_population_prior(
            population,
            rng,
            max_abs_cap=1.5,
        )
        reference = generate_rich_velocity_profile(
            md,
            rng,
            **velocity_config,
            event_count=7,
        )
        if mode == "mcmc":
            posterior = sample_calibrated_velocity_profiles_mcmc(
                md,
                reference,
                rng,
                n_samples=1,
                burn_in=500,
                thin=12,
                smooth_length_ft=20.0,
                min_period_ft=40.0,
                max_abs_velocity=velocity_config["max_abs_velocity"],
            )
            velocity = posterior.profiles[0]
        else:
            velocity = reference
        tvt = integrate_tvt_path(md, velocity, initial_tvt)
        tvt = enforce_tvt_bounds(md, tvt, lo, hi, mode="reflect")
        # Recompute the derivative after boundary handling so exported fields
        # remain mutually consistent at reflected sections.
        velocity = np.gradient(tvt, md)
        trajectory = TrajectorySample(md, velocity, tvt, ())
        raw = project_typewell_on_trajectory(trajectory, typewell, outside="clip")
        filtered = apply_tool_response(md, raw, kernel)
        velocities.append(velocity)
        tvt_paths.append(tvt)
        gr_projection.append(raw)
        gr_tool.append(filtered)
        print(f"{name}: tvt_range={np.ptp(tvt):.3f} ft, gr_range={np.ptp(filtered):.3f} API")

    arrays = {
        "md": md.astype(np.float32),
        "case_names": np.asarray(names),
        "case_modes": np.asarray(modes),
        "tvt": np.asarray(tvt_paths, dtype=np.float32),
        "d_tvt_d_md": np.asarray(velocities, dtype=np.float32),
        "gr_h_projection": np.asarray(gr_projection, dtype=np.float32),
        "gr_h_tool_response": np.asarray(gr_tool, dtype=np.float32),
    }
    np.savez_compressed(out / f"{output_name}.npz", **arrays)

    fig, axes = plt.subplots(len(names), 3, figsize=(17, 12), sharex=True, constrained_layout=True)
    for i, name in enumerate(names):
        delta = tvt_paths[i] - tvt_paths[i][0]
        axes[i, 0].plot(md, delta, color="tab:blue", lw=0.8)
        axes[i, 0].axhline(0.0, color="0.4", lw=0.6)
        axes[i, 0].set_ylabel(name)
        axes[i, 1].plot(md, velocities[i], color="tab:purple", lw=0.8)
        axes[i, 1].axhline(0.0, color="0.4", lw=0.6)
        axes[i, 2].plot(md, gr_projection[i], color="0.60", lw=0.7, label="projection")
        axes[i, 2].plot(md, gr_tool[i], color="tab:orange", lw=0.8, label="tool response")
        if i == 0:
            axes[i, 2].legend(fontsize=8)
        for j in range(3):
            axes[i, j].grid(alpha=0.22)
    axes[0, 0].set_title("TVT - TVT anchor")
    axes[0, 1].set_title("Synthetic dTVT / dMD")
    axes[0, 2].set_title("Synthetic GR_h")
    axes[-1, 0].set_xlabel("MD (ft)")
    axes[-1, 1].set_xlabel("MD (ft)")
    axes[-1, 2].set_xlabel("MD (ft)")
    fig.suptitle(f"Rich synthetic TVT and GR_h trajectories, {args.length_ft:g} ft", fontsize=14)
    fig.savefig(out / f"{output_name}.png", dpi=170)
    plt.close(fig)
    print(f"wrote {out / f'{output_name}.npz'}")
    print(f"wrote {out / f'{output_name}.png'}")


if __name__ == "__main__":
    main()
