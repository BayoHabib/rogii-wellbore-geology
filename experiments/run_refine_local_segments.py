#!/usr/bin/env python3
"""Apply constrained RMSE refinement segment by segment to a PF path."""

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

from models.segment_typewell_local_refiner import (  # noqa: E402
    LocalSegmentRefinementConfig,
    refine_local_segment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-file", type=Path, required=True)
    parser.add_argument("--segments-file", type=Path, required=True)
    parser.add_argument("--npz-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rmse-threshold", type=float, default=25.0)
    parser.add_argument("--candidates", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.path_file)
    segments = pd.read_csv(args.segments_file)
    with np.load(args.npz_file, allow_pickle=False) as archive:
        typewell_tvt = np.asarray(archive["t_TVT"], dtype=np.float32).copy()
        typewell_gr = np.asarray(archive["t_GR"], dtype=np.float32).copy()
    order = np.argsort(typewell_tvt)
    typewell_tvt, typewell_gr = typewell_tvt[order], typewell_gr[order]
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    path = torch.as_tensor(table["PF_map"].to_numpy(np.float32).copy(), device=device)
    config = LocalSegmentRefinementConfig(
        n_candidates=args.candidates,
        rmse_threshold=args.rmse_threshold,
    )
    rows = []
    for segment in segments.to_dict("records"):
        md = table["MD"].to_numpy(float)
        start = int(np.searchsorted(md, float(segment["segment_start_MD"])))
        end = int(np.searchsorted(md, float(segment["segment_end_MD"]), side="right") - 1)
        result = refine_local_segment(
            table["MD"].to_numpy(np.float32).copy(),
            table["GR_h"].to_numpy(np.float32).copy(),
            typewell_tvt,
            typewell_gr,
            path,
            start,
            end,
            config=config,
            device=device,
            generator=generator,
        )
        path = result.tvt_refined.to(device)
        rows.append({
            "segment_start_MD": float(segment["segment_start_MD"]),
            "segment_end_MD": float(segment["segment_end_MD"]),
            "accepted": result.accepted,
            "base_rmse": float(result.base_rmse),
            "refined_rmse": float(result.refined_rmse),
            "base_ncc": float(result.base_ncc),
            "refined_ncc": float(result.refined_ncc),
            "base_derivative_ncc": float(result.base_derivative_ncc),
            "refined_derivative_ncc": float(result.refined_derivative_ncc),
            "base_l1": float(result.base_l1),
            "refined_l1": float(result.refined_l1),
            "screened_count": result.screened_count,
            "feasible_count": result.feasible_count,
        })
    output = table.copy()
    output["PF_local_refined"] = path.detach().cpu().numpy()
    output["PF_local_delta"] = output["PF_local_refined"] - output["PF_map"]
    output.to_csv(args.out_dir / f"{args.path_file.stem}_local_refined.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out_dir / f"{args.path_file.stem}_local_segments.csv", index=False)
    print(f"device={device} segments={len(rows)} accepted={sum(bool(row['accepted']) for row in rows)}")


if __name__ == "__main__":
    main()
