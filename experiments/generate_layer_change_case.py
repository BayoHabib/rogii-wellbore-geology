"""Generate one synthetic well crossing several geological layers."""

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
    interpolate_typewell,
    integrate_tvt_path,
    resample_typewell,
    validate_typewell,
)


def load_typewell(path: Path) -> Typewell:
    with np.load(path, allow_pickle=False) as data:
        return resample_typewell(validate_typewell(data["t_TVT"], data["t_GR"]), 0.5)


def smooth_step(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="data/npz/rogii/train/000d7d20.npz")
    parser.add_argument("--length-ft", type=float, default=10000.0)
    parser.add_argument("--out-dir", default="outputs/layer_change_synthetic")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    typewell = load_typewell(Path(args.npz))
    md = np.arange(0.0, float(args.length_ft), 1.0)
    lo, hi = float(typewell.tvt[0]), float(typewell.tvt[-1])
    width = hi - lo
    centers = np.asarray([1800.0, 3600.0, 5400.0, 7000.0, 8400.0])
    centers = centers[centers < args.length_ft - 250.0]
    transition_ft = 100.0

    # Piecewise changes in dTVT/dMD, with smooth transitions at layer tops.
    velocity = np.full_like(md, 0.015)
    velocity += 0.020 * np.sin(2.0 * np.pi * md / 1300.0)
    jumps = np.asarray([0.045, -0.060, 0.075, -0.050, 0.040])[: len(centers)]
    for center, jump in zip(centers, jumps):
        velocity += jump * smooth_step((md - center) / transition_ft)
    velocity += np.random.default_rng(20260718).normal(0.0, 0.004, len(md))
    velocity = np.clip(velocity, -0.18, 0.18)

    initial_tvt = lo + 0.48 * width
    tvt = integrate_tvt_path(md, velocity, initial_tvt)
    # Reflect only after the layer path has been generated; no pointwise jump.
    period = 2.0 * width
    phase = np.mod(tvt - lo, period)
    tvt = lo + np.where(phase <= width, phase, period - phase)
    velocity = np.gradient(tvt, md)

    layer_id = np.searchsorted(centers, md, side="right")
    layer_offsets = np.asarray([0.0, 2.5, -3.5, 4.0, -2.0, 3.0])
    projected = interpolate_typewell(tvt, typewell, outside="clip")
    latent_gr = projected + layer_offsets[layer_id]
    filtered = apply_tool_response(md, latent_gr, build_gaussian_tool_kernel(2.0, 1.0))

    np.savez_compressed(
        out / "layer_change_case_10000ft.npz",
        md=md.astype(np.float32),
        tvt=tvt.astype(np.float32),
        d_tvt_d_md=velocity.astype(np.float32),
        layer_id=layer_id.astype(np.int16),
        gr_typewell_projection=projected.astype(np.float32),
        gr_h=filtered.astype(np.float32),
        layer_boundaries=centers.astype(np.float32),
    )

    fig, axes = plt.subplots(4, 1, figsize=(17, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, layer_id, color="tab:green", lw=1.0, drawstyle="steps-post")
    axes[0].set_ylabel("layer")
    axes[0].set_title("Synthetic layer changes")
    axes[1].plot(md, tvt - tvt[0], color="tab:blue", lw=0.9)
    axes[1].set_ylabel("TVT - anchor (ft)")
    axes[2].plot(md, velocity, color="tab:purple", lw=0.8)
    axes[2].axhline(0.0, color="0.4", lw=0.6)
    axes[2].set_ylabel("dTVT / dMD")
    axes[3].plot(md, projected, color="0.55", lw=0.8, label="typewell projection")
    axes[3].plot(md, filtered, color="tab:orange", lw=0.9, label="synthetic GR_h")
    axes[3].set_ylabel("GR (API)")
    axes[3].set_xlabel("MD (ft)")
    axes[3].legend(fontsize=8)
    for ax in axes:
        for center in centers:
            ax.axvline(center, color="tab:red", ls="--", lw=0.6, alpha=0.7)
        ax.grid(alpha=0.22)
    fig.savefig(out / "layer_change_case_10000ft.png", dpi=170)
    plt.close(fig)
    print(f"boundaries={centers.tolist()}")
    print(f"wrote {out / 'layer_change_case_10000ft.npz'}")
    print(f"wrote {out / 'layer_change_case_10000ft.png'}")


if __name__ == "__main__":
    main()
