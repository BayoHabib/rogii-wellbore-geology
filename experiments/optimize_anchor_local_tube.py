#!/usr/bin/env python3
"""Optimize a smooth TVT deformation around an anchor using shape matching."""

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
    parser.add_argument("--radii-ft", type=float, nargs="+", default=(0.5, 1.0, 2.0, 3.0, 5.0))
    parser.add_argument("--knot-counts", type=int, nargs="+", default=(17, 33, 65))
    parser.add_argument("--restarts", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--amplitude-weight", type=float, default=0.002)
    parser.add_argument("--curvature-weight", type=float, default=0.001)
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(args.seed)
    archive = np.load(args.pf_scores, allow_pickle=False)
    md = np.asarray(archive["md"], dtype=np.float32)
    paths = np.asarray(archive["paths"], dtype=np.float32)
    truth = np.asarray(archive["truth"], dtype=np.float32)
    anchor = torch.as_tensor(paths[int(args.anchor_index)], device=device)
    reference = torch.as_tensor(
        np.asarray(archive["reconstructed_gr"], dtype=np.float32), device=device
    )[None]
    reconstruction_valid = torch.as_tensor(
        np.asarray(archive["reconstruction_valid"], dtype=bool), device=device
    )
    existing_shape = np.asarray(archive["shape_error"], dtype=np.float32)
    best_existing = float(np.min(existing_shape[:-1]))
    truth_shape = float(existing_shape[-1])
    base = build_base(args.well_npz)
    sample = base[0]
    typewell_tvt = sample["tvt_grid"].to(device=device, dtype=torch.float32)
    typewell_gr = sample["t_gr"].to(device=device, dtype=torch.float32)
    step_md = max(float(np.median(np.diff(md))), 1.0e-6)
    smooth_width = max(1, int(round(float(args.smooth_ft) / step_md)))
    if smooth_width % 2 == 0:
        smooth_width += 1

    rows = []
    best_curves = []
    for radius in sorted(set(float(value) for value in args.radii_ft)):
        radius_best_error = float("inf")
        radius_best_curve = None
        radius_best_knots = None
        for knot_count in (int(value) for value in args.knot_counts):
            controls = torch.nn.Parameter(
                0.02 * torch.randn(args.restarts, knot_count - 1, device=device)
            )
            optimizer = torch.optim.Adam([controls], lr=float(args.learning_rate))
            best_error = float("inf")
            best_curve = None
            for _ in range(int(args.steps)):
                optimizer.zero_grad(set_to_none=True)
                full_controls = torch.cat(
                    [controls.new_zeros(args.restarts, 1), controls], dim=1
                )
                interpolated = F.interpolate(
                    full_controls[:, None],
                    size=len(md),
                    mode="linear",
                    align_corners=True,
                )[:, 0]
                deformation = float(radius) * torch.tanh(interpolated)
                candidates = anchor[None] + deformation
                projected, valid = interpolate_typewell(
                    candidates, typewell_tvt, typewell_gr
                )
                valid = valid & reconstruction_valid[None]
                projected = smooth_rows(projected, smooth_width)
                errors = shape_error(projected, reference, valid)
                amplitude = deformation.square().mean(dim=1) / max(radius**2, 1.0e-6)
                if knot_count > 2:
                    curvature = (
                        full_controls[:, 2:]
                        - 2.0 * full_controls[:, 1:-1]
                        + full_controls[:, :-2]
                    ).square().mean(dim=1)
                else:
                    curvature = torch.zeros_like(amplitude)
                objective = (
                    errors
                    + float(args.amplitude_weight) * amplitude
                    + float(args.curvature_weight) * curvature
                ).mean()
                objective.backward()
                torch.nn.utils.clip_grad_norm_([controls], 1.0)
                optimizer.step()
                local = int(torch.argmin(errors.detach()).item())
                local_error = float(errors[local].detach().item())
                if local_error < best_error:
                    best_error = local_error
                    best_curve = candidates[local].detach().cpu().numpy()
            if best_error < radius_best_error:
                radius_best_error = best_error
                radius_best_curve = best_curve
                radius_best_knots = knot_count
        if radius_best_curve is None:
            raise RuntimeError("optimization produced no candidate")
        best_curves.append(radius_best_curve)
        rows.append(
            {
                "radius_ft": radius,
                "best_shape_error": radius_best_error,
                "beats_best_existing_lineage": radius_best_error < best_existing,
                "beats_truth_control": radius_best_error < truth_shape,
                "best_knots": int(radius_best_knots),
                "best_tvt_rmse_ft": float(
                    np.sqrt(np.mean((radius_best_curve - truth) ** 2))
                ),
                "maximum_deformation_ft": float(
                    np.max(
                        np.abs(
                            radius_best_curve - paths[int(args.anchor_index)]
                        )
                    )
                ),
            }
        )
    summary = {
        "well_id": args.well_npz.stem,
        "anchor_tvt_rmse_ft": float(
            np.sqrt(np.mean((paths[int(args.anchor_index)] - truth) ** 2))
        ),
        "truth_shape_error": truth_shape,
        "best_existing_lineage_shape_error": best_existing,
        "restarts": int(args.restarts),
        "steps": int(args.steps),
        "results": rows,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "optimized_anchor_tubes.npz",
        md=md,
        truth=truth,
        anchor=paths[int(args.anchor_index)],
        radii=np.asarray([row["radius_ft"] for row in rows]),
        curves=np.stack(best_curves),
    )
    figure, axes = plt.subplots(2, 1, figsize=(15, 9))
    axes[0].plot(md, truth, color="black", lw=1.7, label="truth")
    axes[0].plot(md, paths[int(args.anchor_index)], color="#7c3aed", lw=1.0, label="anchor")
    for row, curve in zip(rows, best_curves):
        axes[0].plot(md, curve, lw=0.75, alpha=0.7, label=f"radius {row['radius_ft']:g} ft")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(loc="best", ncol=4)
    axes[0].set_title("Gradient-optimized local tube around anchor")
    axes[1].plot(
        [row["radius_ft"] for row in rows],
        [row["best_shape_error"] for row in rows],
        marker="o",
        label="optimized tube",
    )
    axes[1].axhline(best_existing, color="#dc2626", ls="--", label="best PF lineage")
    axes[1].axhline(truth_shape, color="black", ls=":", label="truth injected")
    axes[1].set_xlabel("deformation bound (ft)")
    axes[1].set_ylabel("shape error")
    axes[1].legend(loc="best")
    figure.tight_layout()
    figure.savefig(args.out_dir / "diagnostic.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
