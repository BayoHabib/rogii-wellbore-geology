#!/usr/bin/env python3
"""Probe smooth local deformations around the PF anchor lineage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_pf_curve_tube_score import (  # noqa: E402
    interpolate_typewell,
    shape_error,
    smooth_rows,
)
from experiments.score_full_pf_curves_by_canonical_readout import build_base  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pf-scores", type=Path, required=True)
    parser.add_argument("--well-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--anchor-index", type=int, default=0)
    parser.add_argument("--variants", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--radii-ft", type=float, nargs="+", default=(0.5, 1.0, 2.0, 3.0, 5.0, 8.0))
    parser.add_argument("--knot-counts", type=int, nargs="+", default=(5, 9, 17, 33))
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def random_deformation(
    count: int,
    length: int,
    knots: int,
    radius: float,
    *,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    controls = torch.randn(
        count, 1, knots, device=device, generator=generator
    )
    controls[:, :, 0] = 0.0
    deformation = F.interpolate(
        controls, size=length, mode="linear", align_corners=True
    )[:, 0]
    deformation -= deformation[:, :1]
    maximum = deformation.abs().amax(dim=1, keepdim=True).clamp_min(1.0e-6)
    fraction = 0.15 + 0.85 * torch.rand(
        count, 1, device=device, generator=generator
    )
    return deformation / maximum * (float(radius) * fraction)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    archive = np.load(args.pf_scores, allow_pickle=False)
    md = np.asarray(archive["md"], dtype=np.float32)
    paths = np.asarray(archive["paths"], dtype=np.float32)
    truth = np.asarray(archive["truth"], dtype=np.float32)
    reference = torch.as_tensor(
        np.asarray(archive["reconstructed_gr"], dtype=np.float32), device=device
    )[None]
    reconstruction_valid = torch.as_tensor(
        np.asarray(archive["reconstruction_valid"], dtype=bool), device=device
    )
    anchor = torch.as_tensor(
        paths[int(args.anchor_index)], device=device
    )
    base = build_base(args.well_npz)
    sample = base[0]
    typewell_tvt = sample["tvt_grid"].to(device=device, dtype=torch.float32)
    typewell_gr = sample["t_gr"].to(device=device, dtype=torch.float32)
    step_md = max(float(np.median(np.diff(md))), 1.0e-6)
    smooth_width = max(1, int(round(float(args.smooth_ft) / step_md)))
    if smooth_width % 2 == 0:
        smooth_width += 1

    existing_shape = np.asarray(archive["shape_error"], dtype=np.float32)
    best_existing = float(np.min(existing_shape[:-1]))
    truth_shape = float(existing_shape[-1])
    rows = []
    best_curve_by_radius: dict[float, np.ndarray] = {}
    for radius in sorted(set(float(value) for value in args.radii_ft)):
        best_error = float("inf")
        best_curve = None
        best_knots = None
        generated = 0
        knot_counts = tuple(int(value) for value in args.knot_counts)
        while generated < int(args.variants):
            count = min(int(args.batch_size), int(args.variants) - generated)
            knots = knot_counts[(generated // max(int(args.batch_size), 1)) % len(knot_counts)]
            deformation = random_deformation(
                count,
                len(md),
                knots,
                radius,
                device=device,
                generator=generator,
            )
            candidates = anchor[None] + deformation
            projected, valid = interpolate_typewell(
                candidates, typewell_tvt, typewell_gr
            )
            valid = valid & reconstruction_valid[None]
            projected = smooth_rows(projected, smooth_width)
            error = shape_error(projected, reference, valid)
            local = int(torch.argmin(error).item())
            local_error = float(error[local].item())
            if local_error < best_error:
                best_error = local_error
                best_curve = candidates[local].cpu().numpy()
                best_knots = knots
            generated += count
        if best_curve is None:
            raise RuntimeError("no local deformation was generated")
        best_curve_by_radius[radius] = best_curve
        rows.append(
            {
                "radius_ft": radius,
                "best_shape_error": best_error,
                "beats_best_existing_lineage": best_error < best_existing,
                "best_knots": int(best_knots),
                "best_tvt_rmse_ft": float(
                    np.sqrt(np.mean((best_curve - truth) ** 2))
                ),
                "maximum_deformation_ft": float(
                    np.max(np.abs(best_curve - paths[int(args.anchor_index)]))
                ),
            }
        )
    summary = {
        "well_id": args.well_npz.stem,
        "anchor_index": int(args.anchor_index),
        "anchor_tvt_rmse_ft": float(
            np.sqrt(np.mean((paths[int(args.anchor_index)] - truth) ** 2))
        ),
        "truth_shape_error": truth_shape,
        "best_existing_lineage_shape_error": best_existing,
        "variants_per_radius": int(args.variants),
        "results": rows,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "best_anchor_deformations.npz",
        md=md,
        truth=truth,
        anchor=paths[int(args.anchor_index)],
        radii=np.asarray([row["radius_ft"] for row in rows]),
        curves=np.stack([best_curve_by_radius[row["radius_ft"]] for row in rows]),
    )
    figure, axes = plt.subplots(2, 1, figsize=(15, 9))
    axes[0].plot(md, truth, color="black", lw=1.7, label="truth")
    axes[0].plot(md, paths[int(args.anchor_index)], color="#7c3aed", lw=1.0, label="anchor")
    for row in rows:
        radius = row["radius_ft"]
        axes[0].plot(md, best_curve_by_radius[radius], lw=0.7, alpha=0.65, label=f"radius {radius:g} ft")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(loc="best", ncol=4)
    axes[0].set_title("Best smooth local deformation around anchor")
    axes[1].plot(
        [row["radius_ft"] for row in rows],
        [row["best_shape_error"] for row in rows],
        marker="o",
        label="local tube",
    )
    axes[1].axhline(best_existing, color="#dc2626", ls="--", label="best existing lineage")
    axes[1].axhline(truth_shape, color="black", ls=":", label="truth injected")
    axes[1].set_xlabel("maximum local deformation (ft)")
    axes[1].set_ylabel("shape error")
    axes[1].legend(loc="best")
    figure.tight_layout()
    figure.savefig(args.out_dir / "diagnostic.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
