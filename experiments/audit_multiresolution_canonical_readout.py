#!/usr/bin/env python3
"""Measure canonical Typewell-readout fidelity for a trained matcher."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_multiresolution_typewell_matcher import (  # noqa: E402
    amp_context,
    amp_dtype,
    build_base,
    build_loader,
    build_patches,
    model_forward,
)
from models.canonical_signal_data import (  # noqa: E402
    split_real_well_typewell_grouped_fold,
)
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
    lowpass_signal,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    training = argparse.Namespace(**checkpoint["training_args"])
    training.npz_root = args.npz_root
    training.batch_size = args.batch_size
    training.num_workers = args.num_workers
    training.prefetch_factor = getattr(training, "prefetch_factor", 4)
    training.repeats = 1
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    dtype = amp_dtype(args.amp) if device.type == "cuda" else None
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_typewell_grouped_fold(
        paths, training.fold, training.n_folds, training.split_seed
    )
    base = build_base(validation_paths, training, False)
    dataset = build_patches(base, training, False)
    loader = build_loader(dataset, training, device, False)
    model = MultiResolutionTypewellMatcher(
        MultiResolutionMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    squared = {
        "raw": 0.0,
        "observed": 0.0,
        "lowpass_9": 0.0,
        "lowpass_17": 0.0,
    }
    absolute = 0.0
    count = 0
    for cpu_batch in loader:
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in cpu_batch.items()
        }
        with amp_context(device, dtype):
            output = model_forward(model, batch, compute_texture=False)
        region = batch["supervision_region"].bool() & ~batch["canonical_mask"].bool()
        prediction = output["typewell_projected_readout"].float()
        target = batch["typewell_projected_gr"].float()
        residual = prediction - target
        observed_residual = batch["h_gr"].float() - target
        squared["raw"] += float(residual[region].square().sum().cpu())
        squared["observed"] += float(
            observed_residual[region].square().sum().cpu()
        )
        absolute += float(residual[region].abs().sum().cpu())
        for window in (9, 17):
            filtered = lowpass_signal(prediction, window) - lowpass_signal(target, window)
            squared[f"lowpass_{window}"] += float(filtered[region].square().sum().cpu())
        count += int(region.sum().cpu())

    readout_rmse = math.sqrt(squared["raw"] / max(count, 1))
    observed_rmse = math.sqrt(squared["observed"] / max(count, 1))
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_wells": len(validation_paths),
        "hidden_points": count,
        "canonical_readout_rmse": readout_rmse,
        "canonical_readout_mae": absolute / max(count, 1),
        "observed_to_canonical_rmse": observed_rmse,
        "relative_rmse_reduction": 1.0 - readout_rmse / max(observed_rmse, 1.0e-12),
        "canonical_readout_rmse_lowpass_9": math.sqrt(
            squared["lowpass_9"] / max(count, 1)
        ),
        "canonical_readout_rmse_lowpass_17": math.sqrt(
            squared["lowpass_17"] / max(count, 1)
        ),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
