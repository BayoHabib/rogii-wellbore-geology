#!/usr/bin/env python3
"""Audit whether deterministic GR costs retain physically correct local TVT rates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    load_denoiser,
    make_dataset,
    move_batch,
)
from models.canonical_signal_data import split_real_well_fold  # noqa: E402
from models.contextual_typewell_candidates import (  # noqa: E402
    ContextualCandidateConfig,
    chunked_patch_rerank,
    horizontal_physical_patches,
    scalar_topk_candidates,
    warped_typewell_patches,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--coarse-k", type=int, default=128)
    parser.add_argument("--context-k", type=int, default=96)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--patch-radius-ft", type=float, default=200.0)
    parser.add_argument("--patch-step-ft", type=float, default=25.0)
    parser.add_argument("--patch-derivative-weight", type=float, default=0.25)
    parser.add_argument("--candidate-tolerance-ft", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def masked_mean(values: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    weights = valid.to(values.dtype)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


@torch.inference_mode()
def audit_batch(denoiser, batch, config, offsets, rates, args):
    denoised = denoiser(
        batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
    )["predicted_gr"]
    coarse = scalar_topk_candidates(denoised, batch["t_gr"], batch["tvt_grid"], args.coarse_k)
    reranked = chunked_patch_rerank(
        denoised,
        batch["md"],
        batch["t_gr"],
        batch["tvt_grid"],
        coarse,
        rates,
        offsets,
        keep_k=args.context_k,
        candidate_chunk_size=args.candidate_chunk_size,
        derivative_weight=args.patch_derivative_weight,
    )

    candidate_distance = (reranked["candidate_tvt"] - batch["true_tvt"][:, :, None]).abs()
    nearest_distance, nearest_index = candidate_distance.min(dim=-1)
    center = torch.gather(reranked["candidate_tvt"], 2, nearest_index[..., None])

    warped_gr, warped_valid = warped_typewell_patches(
        batch["t_gr"], batch["tvt_grid"], center, rates, offsets
    )
    warped_gr = warped_gr[:, :, 0]
    warped_valid = warped_valid[:, :, 0]
    horizontal_gr, horizontal_valid = horizontal_physical_patches(
        denoised[:, None, :], batch["md"], offsets
    )
    horizontal_gr = horizontal_gr[:, :, 0]

    valid = warped_valid & horizontal_valid[:, :, None, :]
    value_cost = masked_mean(
        (warped_gr - horizontal_gr[:, :, None, :]).abs(), valid, dim=-1
    )
    warped_delta = warped_gr[..., 1:] - warped_gr[..., :-1]
    horizontal_delta = horizontal_gr[..., 1:] - horizontal_gr[..., :-1]
    delta_valid = valid[..., 1:] & valid[..., :-1]
    derivative_cost = masked_mean(
        (warped_delta - horizontal_delta[:, :, None, :]).abs(), delta_valid, dim=-1
    )
    gr_cost = value_cost + args.patch_derivative_weight * derivative_cost
    rate_valid = valid.sum(dim=-1) >= 5
    gr_cost = gr_cost.masked_fill(~rate_valid, float("inf"))

    true_patch, true_valid = horizontal_physical_patches(
        batch["true_tvt"][:, None, :], batch["md"], offsets
    )
    true_patch = true_patch[:, :, 0]
    trajectory_query = center[..., None] + rates[None, None, :, None] * offsets[None, None, None, :]
    path_valid = valid & true_valid[:, :, None, :]
    path_mae = masked_mean(
        (trajectory_query - true_patch[:, :, None, :]).abs(), path_valid, dim=-1
    )
    path_mae = path_mae.masked_fill(path_valid.sum(dim=-1) < 5, float("inf"))

    order = gr_cost.argsort(dim=-1)
    oracle_rate = path_mae.argmin(dim=-1)
    oracle_rank = (order == oracle_rate[..., None]).to(torch.int64).argmax(dim=-1) + 1
    auditable = (
        batch["future_mask"].bool()
        & torch.isfinite(path_mae).any(dim=-1)
        & torch.isfinite(gr_cost).any(dim=-1)
    )
    eligible = auditable & (nearest_distance <= args.candidate_tolerance_ft)

    result = {
        "auditable": auditable,
        "eligible": eligible,
        "candidate_distance": nearest_distance,
        "oracle_rank": oracle_rank,
        "oracle_path_mae": path_mae.min(dim=-1).values,
    }
    for top_k in (1, 3, 5):
        selected = order[..., :top_k]
        selected_path = torch.gather(path_mae, 2, selected)
        result[f"top{top_k}_path_mae"] = selected_path.min(dim=-1).values
    return result


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    if args.max_validation_wells:
        validation_paths = validation_paths[: args.max_validation_wells]
    dataset_args = argparse.Namespace(**vars(args))
    dataset_args.repeats = 1
    dataset_args.real_augmented_probability = 0.0
    dataset_args.real_tool_probability = 0.0
    dataset_args.geological_probability = 0.0
    dataset_args.tool_probability = 0.0
    dataset = make_dataset(dataset_args, validation_paths, False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    denoiser = load_denoiser(args.denoiser_checkpoint, device)
    patch_count = int(round(2.0 * args.patch_radius_ft / args.patch_step_ft)) + 1
    offsets = torch.linspace(
        -args.patch_radius_ft, args.patch_radius_ft, patch_count, device=device
    )
    config = ContextualCandidateConfig(coarse_top_k=args.coarse_k)
    rates = torch.tensor(config.rate_bank, device=device)

    collected: dict[str, list[np.ndarray]] = {}
    well_ids: list[str] = []
    for raw in loader:
        batch = move_batch(raw, device)
        output = audit_batch(denoiser, batch, config, offsets, rates, args)
        for key, value in output.items():
            collected.setdefault(key, []).append(value.cpu().numpy())
        well_ids.extend(batch["well_id"])

    arrays = {key: np.concatenate(parts, axis=0) for key, parts in collected.items()}
    eligible = arrays["eligible"].astype(bool)
    metrics: dict[str, float | int] = {
        "validation_wells": len(well_ids),
        "eligible_positions": int(eligible.sum()),
        "candidate_coverage_5ft": float(eligible.sum() / max(arrays["auditable"].sum(), 1)),
        "oracle_path_mae_median_ft": float(np.median(arrays["oracle_path_mae"][eligible])),
    }
    for top_k in (1, 3, 5):
        path = arrays[f"top{top_k}_path_mae"][eligible]
        metrics[f"oracle_rate_recall_top{top_k}"] = float(np.mean(arrays["oracle_rank"][eligible] <= top_k))
        metrics[f"top{top_k}_path_mae_median_ft"] = float(np.median(path))
        metrics[f"top{top_k}_path_recall_2ft"] = float(np.mean(path <= 2.0))
        metrics[f"top{top_k}_path_recall_5ft"] = float(np.mean(path <= 5.0))

    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "rate_audit_arrays.npz",
        well_id=np.asarray(well_ids),
        **arrays,
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
