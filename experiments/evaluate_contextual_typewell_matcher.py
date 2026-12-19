#!/usr/bin/env python3
"""Evaluate a contextual matcher checkpoint over the complete held-out fold."""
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
    matcher_forward,
    move_batch,
    prepare_matcher_inputs,
)
from models.canonical_signal_data import split_real_well_fold  # noqa: E402
from models.contextual_typewell_candidates import ContextualCandidateConfig  # noqa: E402
from models.contextual_typewell_matcher import (  # noqa: E402
    ContextualTypewellMatcher,
    ContextualTypewellMatcherConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--matcher-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--context-k", type=int, default=96)
    parser.add_argument("--rates-per-candidate", type=int, default=3)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--patch-derivative-weight", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=321)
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
    np.random.seed(args.seed)

    checkpoint = torch.load(args.matcher_checkpoint, map_location="cpu", weights_only=False)
    model = ContextualTypewellMatcher(
        ContextualTypewellMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    denoiser = load_denoiser(args.denoiser_checkpoint, device)
    candidate_values = dict(checkpoint["candidate_config"])
    candidate_values["md_offsets_ft"] = tuple(candidate_values["md_offsets_ft"])
    candidate_values["rate_bank"] = tuple(candidate_values["rate_bank"])
    candidate_config = ContextualCandidateConfig(**candidate_values)
    args.coarse_k = candidate_config.coarse_top_k

    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    args.repeats = 1
    args.real_augmented_probability = 0.0
    args.real_tool_probability = 0.0
    args.geological_probability = 0.0
    args.tool_probability = 0.0
    dataset = make_dataset(args, validation_paths, False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    top_ks = (1, 5, 20, 32, 64, 96)
    tolerances = (2.0, 5.0)
    counts = {(k, tolerance): 0 for k in top_ks for tolerance in tolerances}
    denominators = 0
    first_rank = {tolerance: [] for tolerance in tolerances}
    per_well: list[dict[str, float | str]] = []
    with torch.inference_mode():
        for raw in loader:
            batch = move_batch(raw, device)
            prepared = prepare_matcher_inputs(denoiser, batch, candidate_config, args)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = matcher_forward(model, prepared)
            order = output["logits"].float().argsort(dim=-1, descending=True)
            ordered_tvt = torch.gather(prepared["candidate_tvt"], 2, order)
            distance = (ordered_tvt - batch["true_tvt"][:, :, None]).abs()
            future = batch["future_mask"].bool()
            denominators += int(future.sum().cpu())
            for tolerance in tolerances:
                positive = distance <= tolerance
                rank = torch.where(
                    positive.any(dim=-1),
                    positive.float().argmax(dim=-1) + 1,
                    torch.full_like(positive[..., 0], args.context_k + 1, dtype=torch.long),
                )
                first_rank[tolerance].append(rank[future].cpu().numpy())
                for top_k in top_ks:
                    retained = min(top_k, distance.shape[-1])
                    counts[(top_k, tolerance)] += int(
                        ((distance[..., :retained].min(dim=-1).values <= tolerance) & future).sum().cpu()
                    )
            for index, well_id in enumerate(batch["well_id"]):
                row: dict[str, float | str] = {"well_id": well_id}
                mask = future[index]
                for top_k in top_ks:
                    retained = min(top_k, distance.shape[-1])
                    for tolerance in tolerances:
                        hit = distance[index, :, :retained].min(dim=-1).values <= tolerance
                        row[f"recall_top{top_k}_{int(tolerance)}ft"] = float(hit[mask].float().mean().cpu())
                per_well.append(row)

    metrics: dict[str, float | int] = {
        "validation_wells": len(dataset.cases),
        "future_positions": denominators,
        "checkpoint_epoch": int(checkpoint["epoch"]),
    }
    for (top_k, tolerance), count in counts.items():
        metrics[f"recall_top{top_k}_{int(tolerance)}ft"] = count / max(denominators, 1)
    for tolerance, parts in first_rank.items():
        ranks = np.concatenate(parts)
        metrics[f"first_positive_rank_{int(tolerance)}ft_median"] = float(np.median(ranks))
        metrics[f"first_positive_rank_{int(tolerance)}ft_q90"] = float(np.quantile(ranks, 0.90))
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.out_dir / "per_well.json").write_text(json.dumps(per_well, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
