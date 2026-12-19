#!/usr/bin/env python3
"""Measure recall retained by chunked physical-patch candidate reranking."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluate_canonical_denoiser_readout import readout_metrics  # noqa: E402
from models.canonical_signal_data import split_real_well_fold  # noqa: E402
from models.canonical_signal_denoiser import (  # noqa: E402
    CanonicalSignalDenoiser,
    CanonicalSignalDenoiserConfig,
)
from models.contextual_typewell_candidates import (  # noqa: E402
    ContextualCandidateConfig,
    chunked_patch_rerank,
    scalar_topk_candidates,
)
from models.contextual_typewell_data import ContextualMatcherRealWellDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--coarse-k", type=int, default=128)
    parser.add_argument("--keep-k", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--derivative-weight", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    numeric = [key for key in rows[0] if key != "well_id"]
    return {
        key: {
            "median": float(np.median([row[key] for row in rows])),
            "mean": float(np.mean([row[key] for row in rows])),
        }
        for key in numeric
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    dataset = ContextualMatcherRealWellDataset(
        validation_paths,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=1,
        generate_synthetic_variants=False,
        seed=7711,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config_values = dict(checkpoint["model_config"])
    config_values["channels"] = tuple(config_values["channels"])
    model = CanonicalSignalDenoiser(CanonicalSignalDenoiserConfig(**config_values)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    candidate_config = ContextualCandidateConfig(coarse_top_k=args.coarse_k)
    offsets = torch.tensor(candidate_config.md_offsets_ft, device=device)
    rates = torch.tensor(candidate_config.rate_bank, device=device)
    rows: list[dict[str, object]] = []
    for raw in loader:
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in raw.items()
        }
        output = model(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )
        batch_rows = [{"well_id": well_id} for well_id in batch["well_id"]]
        rows.extend(batch_rows)
        for family, signal in (
            ("predicted", output["predicted_gr"]),
            ("clear", batch["clean_gr"]),
        ):
            coarse = scalar_topk_candidates(
                signal, batch["t_gr"], batch["tvt_grid"], args.coarse_k
            )
            reranked = chunked_patch_rerank(
                signal,
                batch["md"],
                batch["t_gr"],
                batch["tvt_grid"],
                coarse,
                rates,
                offsets,
                keep_k=max(args.keep_k),
                candidate_chunk_size=args.candidate_chunk_size,
                derivative_weight=args.derivative_weight,
            )
            coarse_np = coarse["candidate_tvt"].cpu().numpy()
            reranked_np = reranked["candidate_tvt"].cpu().numpy()
            true_np = batch["true_tvt"].cpu().numpy()
            future_np = batch["future_mask"].cpu().numpy() > 0.5
            for index, well_id in enumerate(batch["well_id"]):
                row = batch_rows[index]
                coarse_metrics = readout_metrics(
                    coarse_np[index], true_np[index], future_np[index], [args.coarse_k]
                )
                for key, value in coarse_metrics.items():
                    row[f"{family}_coarse_{key}"] = value
                for keep_k in args.keep_k:
                    metrics = readout_metrics(
                        reranked_np[index, :, :keep_k],
                        true_np[index],
                        future_np[index],
                        [keep_k],
                    )
                    for key, value in metrics.items():
                        row[f"{family}_rerank{keep_k}_{key}"] = value

    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "coarse_k": args.coarse_k,
        "keep_k": args.keep_k,
        "candidate_chunk_size": args.candidate_chunk_size,
        "metrics": summarize(rows),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
