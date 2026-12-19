#!/usr/bin/env python3
"""Recursive, constrained local refinement initialized by a PF baseline."""

from __future__ import annotations

import argparse
import json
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


def build_subsegments(md: np.ndarray, start_md: float, end_md: float, parts: int) -> list[tuple[int, int]]:
    edges = np.linspace(start_md, end_md, max(1, int(parts)) + 1)
    result = []
    for left, right in zip(edges[:-1], edges[1:]):
        start = int(np.searchsorted(md, left, side="left"))
        end = int(np.searchsorted(md, right, side="right") - 1)
        if end > start:
            result.append((start, end))
    return result


def segment_rmse(table: pd.DataFrame, path: torch.Tensor, start: int, end: int) -> float:
    mask = np.arange(len(table)) >= start
    mask &= np.arange(len(table)) <= end
    mask &= ~table["visible"].to_numpy(bool)
    target = table["TVT_true"].to_numpy(float)
    prediction = path.detach().cpu().numpy()
    valid = mask & np.isfinite(target) & np.isfinite(prediction)
    return float(np.sqrt(np.mean((prediction[valid] - target[valid]) ** 2))) if valid.any() else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-file", type=Path, required=True)
    parser.add_argument("--segments-file", type=Path, required=True)
    parser.add_argument("--npz-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-score-improvement", type=float, default=1.0e-3)
    parser.add_argument("--rmse-threshold", type=float, default=25.0)
    parser.add_argument("--candidates", type=int, default=512)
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
    md = table["MD"].to_numpy(np.float32).copy()
    gr = table["GR_h"].to_numpy(np.float32).copy()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    path = torch.as_tensor(table["PF_map"].to_numpy(np.float32).copy(), device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    history = []
    stale = 0
    previous_global = float("inf")
    accepted_total = 0

    for pass_index in range(max(1, int(args.passes))):
        parts = 2 ** pass_index
        candidates = int(args.candidates) * parts
        pass_rows = []
        for segment in segments.to_dict("records"):
            for start, end in build_subsegments(md, float(segment["segment_start_MD"]), float(segment["segment_end_MD"]), parts):
                result = refine_local_segment(
                    md, gr, typewell_tvt, typewell_gr, path, start, end,
                    config=LocalSegmentRefinementConfig(
                        n_candidates=candidates,
                        rmse_threshold=args.rmse_threshold,
                    ), device=device, generator=generator,
                )
                path = result.tvt_refined.to(device)
                accepted_total += int(result.accepted)
                pass_rows.append({
                    "pass": pass_index,
                    "start_index": start,
                    "end_index": end,
                    "accepted": result.accepted,
                    "base_rmse_gr": float(result.base_rmse),
                    "refined_rmse_gr": float(result.refined_rmse),
                    "screened_count": result.screened_count,
                    "feasible_count": result.feasible_count,
                })
        finite = [row["refined_rmse_gr"] for row in pass_rows if np.isfinite(row["refined_rmse_gr"])]
        global_score = float(np.mean(finite)) if finite else float("inf")
        improvement = previous_global - global_score if np.isfinite(previous_global) else float("inf")
        history.append({
            "pass": pass_index,
            "subdivision": parts,
            "candidates_per_segment": candidates,
            "segments": len(pass_rows),
            "accepted": int(sum(bool(row["accepted"]) for row in pass_rows)),
            "mean_segment_gr_rmse": global_score,
            "improvement": improvement,
        })
        pd.DataFrame(pass_rows).to_csv(args.out_dir / f"pass_{pass_index:02d}_segments.csv", index=False)
        if np.isfinite(improvement) and improvement < float(args.min_score_improvement):
            stale += 1
        else:
            stale = 0
        previous_global = global_score
        if stale >= int(args.patience):
            break

    output = table.copy()
    output["PF_recursive_refined"] = path.detach().cpu().numpy()
    output["PF_recursive_delta"] = output["PF_recursive_refined"] - output["PF_map"]
    output.to_csv(args.out_dir / f"{args.path_file.stem}_recursive_refined.csv", index=False)
    summary = {"device": str(device), "passes_completed": len(history), "accepted_total": accepted_total, "history": history}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
