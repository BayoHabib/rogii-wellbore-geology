"""Apply the existing global curve ranker to current PF candidate banks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for location in (ROOT, ROOT / "experiments"):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from models.global_pf_curve_data import build_global_curve_bank, collate_global_curve_banks
from models.global_pf_curve_data import select_diverse_curve_indices
from models.segment_typewell_particle_filter import interpolate_typewell_path
from experiments.visualize_global_pf_curve_ranker import _load_model, _move


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--candidate-count", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    rows = []
    curve_rows = []
    for path in sorted(args.bank_dir.glob("*_curve_bank_audit.npz")):
        well = path.name.replace("_curve_bank_audit.npz", "")
        data = np.load(path)
        visible = data["visible"].astype(bool)
        future = ~visible
        prior = data["prior"].astype(np.float32)
        bank_future = data["bank"].astype(np.float32)
        candidate_tvt = np.repeat(prior[None], len(bank_future), axis=0)
        candidate_tvt[:, future] = bank_future
        if 0 < args.candidate_count < len(candidate_tvt):
            prior_distance = np.sqrt(np.mean((candidate_tvt - prior[None]) ** 2, axis=1))
            indices = select_diverse_curve_indices(
                candidate_tvt, -prior_distance, args.candidate_count
            )
            if 0 not in indices:
                indices[-1] = 0
            candidate_tvt = candidate_tvt[indices]
        sample = build_global_curve_bank(
            md=data["md"],
            observed_gr=data["gr"],
            candidate_tvt=candidate_tvt,
            typewell_tvt=data["typewell_tvt"],
            typewell_gr=data["typewell_gr"],
            true_tvt=data["truth"],
            max_points=2048,
        )
        batch = _move(collate_global_curve_banks([sample]), device)
        with torch.inference_mode():
            output = model(batch)
        score = output["score"][0].float().cpu().numpy()
        selection_score = output["selection_score"][0].float().cpu().numpy()
        probability = output["probability"][0].float().cpu().numpy()
        error = sample["candidate_error_ft"].numpy()
        raw_selected = int(np.argmax(score))
        selected = int(np.argmax(selection_score))
        oracle = int(np.argmin(error))
        rank = np.empty(len(error), dtype=int)
        rank[np.argsort(-score)] = np.arange(len(error)) + 1
        top64 = np.argsort(-score)[: min(64, len(score))]
        rows.append({
            "well": well,
            "n_candidates": len(error),
            "raw_selected_rmse": float(error[raw_selected]),
            "selection_selected_rmse": float(error[selected]),
            "prior_rmse": float(error[0]),
            "oracle_rmse": float(error[oracle]),
            "oracle_rank": int(rank[oracle]),
            "top64_rmse_mean": float(error[top64].mean()),
            "top64_rmse_std": float(error[top64].std()),
            "confidence": float(output["confidence"][0].cpu()),
            "selected_probability": float(probability[selected]),
            "checkpoint_epoch": checkpoint.get("epoch"),
        })
        curve_rows.append(pd.DataFrame({
            "well": well,
            "curve": np.arange(len(error)),
            "tvt_rmse": error,
            "score": score,
            "selection_score": selection_score,
            "probability": probability,
            "rank": rank,
            "is_raw_selected": np.arange(len(error)) == raw_selected,
            "is_selected": np.arange(len(error)) == selected,
            "is_oracle": np.arange(len(error)) == oracle,
        }))
        print(
            f"{well}: raw={error[raw_selected]:.2f}ft "
            f"selection={error[selected]:.2f}ft oracle={error[oracle]:.2f}ft "
            f"oracle_rank={rank[oracle]} confidence={float(output['confidence'][0].cpu()):.3f}",
            flush=True,
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "per_well.csv", index=False)
    pd.concat(curve_rows, ignore_index=True).to_csv(
        args.out_dir / "per_curve.csv", index=False
    )
    summary = pd.DataFrame([{
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(frame),
        "pooled_prior_rmse": float(np.sqrt(np.average(frame.prior_rmse ** 2, weights=frame.n_candidates))),
        "pooled_raw_selected_rmse": float(np.sqrt(np.average(frame.raw_selected_rmse ** 2, weights=frame.n_candidates))),
        "pooled_selection_selected_rmse": float(np.sqrt(np.average(frame.selection_selected_rmse ** 2, weights=frame.n_candidates))),
        "pooled_oracle_rmse": float(np.sqrt(np.average(frame.oracle_rmse ** 2, weights=frame.n_candidates))),
        "mean_oracle_rank": float(frame.oracle_rank.mean()),
        "mean_top64_rmse": float(frame.top64_rmse_mean.mean()),
        "mean_top64_std": float(frame.top64_rmse_std.mean()),
        "mean_confidence": float(frame.confidence.mean()),
    }])
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
