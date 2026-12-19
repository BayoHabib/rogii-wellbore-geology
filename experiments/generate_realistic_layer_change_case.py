"""Generate a more realistic synthetic well crossing variable-thickness layers."""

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
    apply_layer_gr_transform,
    build_gaussian_tool_kernel,
    interpolate_typewell,
    integrate_tvt_path,
    generate_layer_velocity_profile,
    layer_ids_from_segments,
    resample_typewell,
    sample_layer_segments,
    validate_typewell,
)


def load_typewell(path: Path) -> Typewell:
    with np.load(path, allow_pickle=False) as data:
        return resample_typewell(validate_typewell(data["t_TVT"], data["t_GR"]), 0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="data/npz/rogii/train/000d7d20.npz")
    parser.add_argument("--length-ft", type=float, default=10000.0)
    parser.add_argument("--out-dir", default="outputs/realistic_layer_change_synthetic")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260718)
    typewell = load_typewell(Path(args.npz))
    md = np.arange(0.0, float(args.length_ft), 1.0)
    lo, hi = float(typewell.tvt[0]), float(typewell.tvt[-1])
    band = hi - lo

    segments = sample_layer_segments(
        md,
        rng,
        min_thickness_ft=850.0,
        max_thickness_ft=1750.0,
        velocity_rate_scale=0.012,
        gr_offset_scale=3.0,
        gr_gain_scale=0.035,
        warp_scale_ft=4.0,
    )
    layer_id = layer_ids_from_segments(md, segments)
    velocity = generate_layer_velocity_profile(
        md,
        segments,
        rng,
        transition_width_ft=180.0,
        correlated_noise_scale=0.006,
        correlation_length_ft=180.0,
        max_abs_velocity=0.08,
    )

    initial_tvt = lo + 0.38 * band
    tvt = integrate_tvt_path(md, velocity, initial_tvt)
    # Keep the path in the stratigraphic band without clipping every sample.
    if np.min(tvt) < lo or np.max(tvt) > hi:
        scale = min(
            (initial_tvt - lo) / max(initial_tvt - np.min(tvt), 1e-9),
            (hi - initial_tvt) / max(np.max(tvt) - initial_tvt, 1e-9),
            1.0,
        )
        velocity *= max(0.25, 0.92 * scale)
        tvt = integrate_tvt_path(md, velocity, initial_tvt)

    projected = interpolate_typewell(tvt, typewell, outside="clip")
    latent_gr = apply_layer_gr_transform(
        md,
        projected,
        layer_id,
        segments,
        rng,
        correlated_noise_scale=1.8,
        correlation_length_ft=70.0,
        md_step_ft=1.0,
    )
    gr_h = apply_tool_response(md, latent_gr, build_gaussian_tool_kernel(2.5, 1.0))
    boundaries = np.asarray([segment.start_md for segment in segments[1:]], dtype=np.float64)
    layer_count = len(segments)
    layer_rates = np.asarray([segment.velocity_rate for segment in segments])
    layer_offsets = np.asarray([segment.gr_offset for segment in segments])
    layer_gains = np.asarray([segment.gr_gain for segment in segments])

    np.savez_compressed(
        out / "realistic_layer_change_case_10000ft.npz",
        md=md.astype(np.float32),
        tvt=tvt.astype(np.float32),
        d_tvt_d_md=np.gradient(tvt, md).astype(np.float32),
        layer_id=layer_id.astype(np.int16),
        gr_typewell_projection=projected.astype(np.float32),
        gr_h=gr_h.astype(np.float32),
        layer_boundaries=boundaries.astype(np.float32),
        layer_rates=layer_rates.astype(np.float32),
        layer_offsets=layer_offsets.astype(np.float32),
        layer_gains=layer_gains.astype(np.float32),
    )

    fig, axes = plt.subplots(4, 1, figsize=(17, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, layer_id, color="tab:green", lw=1.0, drawstyle="steps-post")
    axes[0].set_ylabel("layer")
    axes[0].set_title("Realistic synthetic layer changes")
    axes[1].plot(md, tvt - tvt[0], color="tab:blue", lw=0.9)
    axes[1].set_ylabel("TVT - anchor (ft)")
    axes[2].plot(md, np.gradient(tvt, md), color="tab:purple", lw=0.8)
    axes[2].axhline(0.0, color="0.4", lw=0.6)
    axes[2].set_ylabel("dTVT / dMD")
    axes[3].plot(md, projected, color="0.55", lw=0.8, label="typewell projection")
    axes[3].plot(md, gr_h, color="tab:orange", lw=0.9, label="synthetic GR_h")
    axes[3].set_ylabel("GR (API)")
    axes[3].set_xlabel("MD (ft)")
    axes[3].legend(fontsize=8)
    for ax in axes:
        for boundary in boundaries:
            ax.axvline(boundary, color="tab:red", ls="--", lw=0.6, alpha=0.65)
        ax.grid(alpha=0.22)
    fig.savefig(out / "realistic_layer_change_case_10000ft.png", dpi=170)
    plt.close(fig)
    print(f"boundaries={np.round(boundaries, 1).tolist()}")
    print(f"layers={layer_count}")
    print(f"wrote {out / 'realistic_layer_change_case_10000ft.npz'}")
    print(f"wrote {out / 'realistic_layer_change_case_10000ft.png'}")


if __name__ == "__main__":
    main()
