"""Visualize continuous synthetic TVT trajectories and projected typewell GR."""

from __future__ import annotations

import argparse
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
    Typewell,
    apply_tool_response,
    build_gaussian_tool_kernel,
    generate_trajectory,
    project_typewell_on_trajectory,
    resample_typewell,
    validate_typewell,
)


def load_typewell(path: Path) -> Typewell:
    with np.load(path, allow_pickle=False) as z:
        return resample_typewell(validate_typewell(z["t_TVT"], z["t_GR"]), 0.5)


def make_case(
    name: str,
    regimes: tuple[str, ...],
    initial_tvt: float,
    top_tvt: float,
    bottom_tvt: float,
    typewell: Typewell,
    seed: int,
    length_ft: float,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    md = np.arange(0.0, float(length_ft), 1.0)
    trajectory = generate_trajectory(
        md,
        initial_tvt=initial_tvt,
        top_tvt=top_tvt,
        bottom_tvt=bottom_tvt,
        regimes=regimes,
        rng=np.random.default_rng(seed),
        min_duration_ft=180.0,
        max_duration_ft=320.0,
        transition_width_ft=45.0,
        oscillation_period_ft=180.0,
        boundary_mode="reflect",
    )
    raw = project_typewell_on_trajectory(trajectory, typewell, outside="clip")
    kernel = build_gaussian_tool_kernel(2.0, 1.0)
    filtered = apply_tool_response(md, raw, kernel)
    return name, md, trajectory.tvt, trajectory.velocity_tvt_per_md, raw, filtered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="data/npz/rogii/train/000d7d20.npz")
    parser.add_argument("--out-dir", default="outputs/trajectory_typewell_synthetic_visuals")
    parser.add_argument("--length-ft", type=float, default=4000.0)
    parser.add_argument("--output-name", default="gr_h_synthetic_4000ft")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    typewell = load_typewell(Path(args.npz))
    lo, hi = float(typewell.tvt[0]), float(typewell.tvt[-1])
    margin = max(4.0, 0.08 * (hi - lo))
    cases = [
        ("stable", ("stable",), lo + 0.50 * (hi - lo)),
        ("drift", ("drift_up",), lo + 0.30 * (hi - lo)),
        ("plateau", ("drift_up", "plateau", "drift_down"), lo + 0.35 * (hi - lo)),
        ("mixed", ("stable", "drift_up", "plateau", "drift_down"), lo + 0.45 * (hi - lo)),
        ("oscillating", ("oscillating",), lo + 0.50 * (hi - lo)),
        ("boundary", ("drift_down", "plateau", "drift_up"), lo + margin),
    ]

    records = []
    fig, axes = plt.subplots(len(cases), 3, figsize=(17, 16), constrained_layout=True)
    for row, (name, regimes, initial) in enumerate(cases):
        name, md, tvt, velocity, raw, filtered = make_case(
            name,
            regimes,
            initial,
            lo,
            hi,
            typewell,
            seed=100 + row,
            length_ft=args.length_ft,
        )
        tvt_delta = tvt - tvt[0]
        records.append((name, md, tvt, velocity, raw, filtered))
        axes[row, 0].plot(md, tvt_delta, color="tab:blue", lw=1.1)
        axes[row, 0].axhline(0.0, color="0.4", lw=0.7)
        axes[row, 0].set_ylabel(name)
        axes[row, 0].grid(alpha=0.25)

        axes[row, 1].plot(md, velocity, color="tab:purple", lw=1.0)
        axes[row, 1].axhline(0.0, color="0.4", lw=0.7)
        axes[row, 1].grid(alpha=0.25)

        axes[row, 2].plot(md, raw, color="0.55", lw=0.8, label="projection")
        axes[row, 2].plot(md, filtered, color="tab:orange", lw=1.0, label="tool response")
        axes[row, 2].grid(alpha=0.25)
        if row == 0:
            axes[row, 2].legend(fontsize=8)

    axes[0, 0].set_title("TVT trajectory relative to anchor")
    axes[0, 1].set_title("dTVT / dMD")
    axes[0, 2].set_title("Projected typewell GR")
    axes[-1, 0].set_xlabel("MD (ft), y = TVT - TVT_anchor (ft)")
    axes[-1, 1].set_xlabel("MD (ft)")
    axes[-1, 2].set_xlabel("MD (ft)")
    fig.suptitle("Continuous synthetic trajectory/typewell examples", fontsize=15)
    figure_path = out / f"{args.output_name}.png"
    fig.savefig(figure_path, dpi=170)
    plt.close(fig)
    npz_path = out / f"{args.output_name}.npz"
    np.savez_compressed(
        npz_path,
        length_ft=np.float32(args.length_ft),
        md=records[0][1].astype(np.float32),
        case_names=np.asarray([record[0] for record in records]),
        tvt=np.stack([record[2] for record in records]).astype(np.float32),
        d_tvt_d_md=np.stack([record[3] for record in records]).astype(np.float32),
        gr_h_projection=np.stack([record[4] for record in records]).astype(np.float32),
        gr_h_tool_response=np.stack([record[5] for record in records]).astype(np.float32),
    )
    print(f"wrote {figure_path}")
    print(f"wrote {npz_path}")


if __name__ == "__main__":
    main()
