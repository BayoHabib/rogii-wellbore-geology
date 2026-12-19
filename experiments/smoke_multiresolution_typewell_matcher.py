#!/usr/bin/env python3
"""Real-data forward/backward smoke for the multi-resolution matcher."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import CanonicalSignalRealWellDataset  # noqa: E402
from models.masked_canonical_patch_data import (  # noqa: E402
    MaskedCanonicalPatchDataset,
    collate_canonical_patches,
)
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionLossConfig,
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
    multiresolution_matching_objective,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/multiresolution_matcher_smoke"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1931)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(args.seed)
    paths = sorted(args.npz_root.glob("*.npz"))[: max(args.batch_size, 4)]
    base = CanonicalSignalRealWellDataset(
        paths=paths,
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=1,
        generate_synthetic_variants=False,
        md_step_ft=1.0,
        tvt_step_ft=0.5,
        seed=args.seed,
    )
    patches = MaskedCanonicalPatchDataset(
        base,
        patch_length=257,
        core_length=129,
        anchor_length=129,
        patch_width_ft=256.0,
        core_width_ft=128.0,
        anchor_width_ft=128.0,
        training=False,
        seed=args.seed,
    )
    batch = collate_canonical_patches(
        [patches[index] for index in range(min(args.batch_size, len(patches)))]
    )
    batch = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    config = MultiResolutionMatcherConfig(
        feature_dim=16,
        correlation_groups=4,
        volume_channels=12,
        attention_heads=4,
        attention_layers=1,
    )
    model = MultiResolutionTypewellMatcher(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4)
    optimizer.zero_grad(set_to_none=True)
    output = model(
        batch["h_gr"],
        batch["t_gr"],
        batch["known_canonical_gr"],
        batch["canonical_mask"],
        batch["anchor_h_gr"],
        batch["anchor_clean_gr"],
        batch["anchor_mask"],
        typewell_mask=batch["typewell_mask"],
    )
    loss, parts = multiresolution_matching_objective(
        output,
        batch["h_gr"],
        batch["typewell_projected_gr"],
        batch["canonical_mask"],
        batch["supervision_region"],
        batch["true_tvt"],
        batch["tvt_grid"],
        MultiResolutionLossConfig(),
    )
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite smoke loss")
    loss.backward()
    finite_gradients = 0
    gradient_norm = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                raise RuntimeError("non-finite model gradient")
            finite_gradients += 1
            gradient_norm += float(parameter.grad.float().square().sum().cpu())
    if finite_gradients == 0:
        raise RuntimeError("no gradients reached the model")
    optimizer.step()
    payload = {
        "device": str(device),
        "batch_size": int(batch["h_gr"].shape[0]),
        "md_points": int(batch["h_gr"].shape[-1]),
        "typewell_points": int(batch["t_gr"].shape[-1]),
        "md_step_ft": float(torch.median(torch.diff(batch["md"][0])).cpu()),
        "loss": float(loss.detach().cpu()),
        "loss_parts": {
            key: float(value.detach().cpu())
            for key, value in parts.items()
            if key != "hidden_count"
        },
        "finite_gradient_tensors": finite_gradients,
        "gradient_l2": float(np.sqrt(gradient_norm)),
        "probability_shape": list(output["probabilities"].shape),
        "horizontal_reconstruction_shape": list(
            output["horizontal_reconstruction"].shape
        ),
        "typewell_readout_shape": list(
            output["typewell_projected_readout"].shape
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
