#!/usr/bin/env python3
"""Reduce GR_h-Typewell residuals with local Typewell-axis affine alignment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.local_typewell_affine_refiner import (  # noqa: E402
    TypewellAffineRefinementConfig,
    refine_typewell_affine_segment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-file", type=Path, required=True)
    parser.add_argument("--segments-file", type=Path, required=True)
    parser.add_argument("--npz-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rmse-threshold", type=float, default=25.0)
    parser.add_argument("--levels", type=int, default=5)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = pd.read_csv(args.path_file)
    segments = pd.read_csv(args.segments_file)
    with np.load(args.npz_file, allow_pickle=False) as archive:
        tw_tvt = np.asarray(archive["t_TVT"], dtype=np.float32).copy()
        tw_gr = np.asarray(archive["t_GR"], dtype=np.float32).copy()
    order = np.argsort(tw_tvt)
    tw_tvt, tw_gr = tw_tvt[order], tw_gr[order]
    md = path["MD"].to_numpy(float)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    gr_h = path["GR_h"].to_numpy(np.float32).copy()
    tvt_pf = path["PF_map"].to_numpy(np.float32).copy()
    projected = path["GR_typewell_at_map"].to_numpy(np.float32).copy()
    corrected_tvt = tvt_pf.copy()
    rows = []
    config = TypewellAffineRefinementConfig(
        rmse_threshold=args.rmse_threshold,
        refinement_levels=args.levels,
    )
    for segment in segments.to_dict("records"):
        start = int(np.searchsorted(md, float(segment["segment_start_MD"]), side="left"))
        end = int(np.searchsorted(md, float(segment["segment_end_MD"]), side="right") - 1)
        result = refine_typewell_affine_segment(
            gr_h[start : end + 1], tw_tvt, tw_gr, tvt_pf[start : end + 1],
            config=config, device=device,
        )
        projected[start : end + 1] = result.projected_refined.numpy()
        center = tvt_pf[start]
        corrected_tvt[start : end + 1] = center + float(result.scale) * (tvt_pf[start : end + 1] - center) + float(result.translation_ft)
        rows.append({
            "segment_start_MD": float(segment["segment_start_MD"]),
            "segment_end_MD": float(segment["segment_end_MD"]),
            "accepted": result.accepted,
            "scale": float(result.scale),
            "translation_ft": float(result.translation_ft),
            "rmse_before": float(result.base_rmse),
            "rmse_after": float(result.refined_rmse),
            "ncc_before": float(result.base_ncc),
            "ncc_after": float(result.refined_ncc),
        })
    output = path.copy()
    output["GR_typewell_affine_refined"] = projected
    output["GR_residual_before"] = gr_h - path["GR_typewell_at_map"].to_numpy(float)
    output["GR_residual_after"] = gr_h - projected
    output["TVT_affine_reading"] = corrected_tvt
    output.to_csv(args.out_dir / f"{args.path_file.stem}_affine_refined.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out_dir / f"{args.path_file.stem}_affine_segments.csv", index=False)
    print(f"device={device} segments={len(rows)} accepted={sum(bool(row['accepted']) for row in rows)}")


if __name__ == "__main__":
    main()
