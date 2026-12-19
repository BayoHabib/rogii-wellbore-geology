#!/usr/bin/env python3
"""Run the decoupled TVT path refinement pass on one PF output."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.segment_typewell_path_refiner import PathRefinementConfig, refine_tvt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-file", type=Path, required=True)
    parser.add_argument("--npz-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--knot-spacing-ft", type=float, default=64.0)
    parser.add_argument("--max-delta-ft", type=float, default=12.0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.path_file)
    with np.load(args.npz_file, allow_pickle=False) as archive:
        typewell_tvt = np.asarray(archive["t_TVT"], dtype=np.float32)
        typewell_gr = np.asarray(archive["t_GR"], dtype=np.float32)
    order = np.argsort(typewell_tvt)
    typewell_tvt = typewell_tvt[order]
    typewell_gr = typewell_gr[order]
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    result = refine_tvt_path(
        table["MD"].to_numpy(np.float32),
        table["GR_h"].to_numpy(np.float32),
        typewell_tvt,
        typewell_gr,
        table["PF_map"].to_numpy(np.float32),
        table["visible"].to_numpy(bool),
        cfg=PathRefinementConfig(
            steps=args.steps,
            knot_spacing_ft=args.knot_spacing_ft,
            max_delta_ft=args.max_delta_ft,
        ),
        device=device,
    )
    output = table.copy()
    output["PF_refined"] = result.tvt_refined.numpy()
    output["PF_refinement_delta"] = result.delta.numpy()
    output.to_csv(args.out_dir / f"{args.path_file.stem}_refined.csv", index=False)
    np.savez_compressed(
        args.out_dir / f"{args.path_file.stem}_refinement.npz",
        tvt_initial=result.tvt_initial.numpy(),
        tvt_refined=result.tvt_refined.numpy(),
        delta=result.delta.numpy(),
        history=result.history.numpy(),
        initial_score=float(result.initial_score),
        refined_score=float(result.refined_score),
    )
    md = table["MD"].to_numpy(float)
    visible = table["visible"].to_numpy(bool)
    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True, constrained_layout=True)
    axes[0].plot(md, table["PF_map"], color="0.45", lw=1.0, label="PF map")
    axes[0].plot(md, result.tvt_refined.numpy(), color="#d1495b", lw=1.1, label="PF refined")
    if "TVT_true" in table:
        axes[0].plot(md, table["TVT_true"], color="black", lw=0.8, alpha=0.65, label="TVT true (audit)")
    axes[0].axvline(md[np.flatnonzero(visible)[-1]], color="black", ls="--", lw=0.8)
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best")
    axes[1].plot(md, table["GR_h"], color="0.2", lw=0.8, label="GR_h")
    axes[1].set_ylabel("GR_h")
    axes[1].set_xlabel("MD")
    axes[1].legend(loc="best")
    figure.savefig(args.out_dir / f"{args.path_file.stem}_refinement.png", dpi=160)
    plt.close(figure)
    print(f"device={device} initial_score={float(result.initial_score):.6f} refined_score={float(result.refined_score):.6f}")


if __name__ == "__main__":
    main()
