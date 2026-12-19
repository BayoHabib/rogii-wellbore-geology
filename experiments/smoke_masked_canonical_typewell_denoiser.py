#!/usr/bin/env python3
"""Real-data CUDA/CPU smoke and fixed-batch overfit for the masked denoiser."""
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

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    CanonicalMaskSamplingConfig,
    MaskedCanonicalPatchDataset,
)
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalLossConfig,
    MaskedCanonicalTypewellDenoiser,
    masked_canonical_objective,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/masked_canonical_denoiser_smoke")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--feature-dim", type=int, default=16)
    parser.add_argument("--correlation-groups", type=int, default=4)
    parser.add_argument("--volume-channels", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def move(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def forward(model, batch):
    return model(
        batch["h_gr"],
        batch["t_gr"],
        batch["known_canonical_gr"],
        batch["canonical_mask"],
        batch["anchor_h_gr"],
        batch["anchor_clean_gr"],
        batch["anchor_mask"],
    )


def objective(output, batch, config):
    return masked_canonical_objective(
        output,
        batch["clean_gr"],
        batch["canonical_mask"],
        batch["supervision_region"],
        config,
        batch["true_tvt"],
        batch["tvt_grid"],
    )


def recall(output, batch, top_k: int, tolerance: float) -> float:
    indices = output["probabilities"].topk(top_k, dim=-1).indices
    candidates = torch.gather(
        batch["tvt_grid"][:, None, :].expand(-1, indices.shape[1], -1), -1, indices
    )
    distance = (candidates - batch["true_tvt"][:, :, None]).abs().min(dim=-1).values
    selected = batch["supervision_region"].bool() & (~batch["canonical_mask"].bool())
    return float(((distance <= tolerance) & selected).sum() / selected.sum().clamp_min(1))


def save_debug(path: Path, batch, before, after) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = min(2, batch["h_gr"].shape[0])
    figure, axes = plt.subplots(rows, 1, figsize=(16, 3.5 * rows), squeeze=False)
    for row in range(rows):
        md = batch["md"][row].detach().cpu().numpy()
        axes[row, 0].plot(md, batch["h_gr"][row].detach().cpu(), color="0.7", lw=0.7, label="GR_h")
        axes[row, 0].plot(md, batch["clean_gr"][row].detach().cpu(), color="black", lw=1.1, label="GR_clean")
        axes[row, 0].plot(md, before[row].detach().cpu(), color="tab:orange", lw=0.8, label="initial")
        axes[row, 0].plot(md, after[row].detach().cpu(), color="tab:blue", lw=0.9, label="apres micro-overfit")
        hidden = (batch["canonical_mask"][row] < 0.5).detach().cpu().numpy()
        core = batch["supervision_region"][row].bool().detach().cpu().numpy()
        axes[row, 0].fill_between(md, -4, 4, where=hidden & core, color="tab:red", alpha=0.06, label="coeur masque supervise")
        axes[row, 0].fill_between(md, -4, 4, where=~core, color="0.5", alpha=0.025, label="halo contexte")
        axes[row, 0].set_title(f"{batch['well_id'][row]} | masque {batch['mask_mode'][row]}")
        axes[row, 0].legend(fontsize=8, ncol=4)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, _ = split_real_well_fold(paths, args.fold, 5)
    base = CanonicalSignalRealWellDataset(
        train_paths[: max(args.batch_size, 4)],
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=1,
        generate_synthetic_variants=False,
        seed=719,
    )
    dataset = MaskedCanonicalPatchDataset(
        base,
        patch_length=128,
        core_length=64,
        anchor_length=32,
        training=True,
        mask_config=CanonicalMaskSamplingConfig(),
        seed=719,
    )
    raw = next(iter(DataLoader(dataset, batch_size=args.batch_size, shuffle=False)))
    batch = move(raw, device)
    model = MaskedCanonicalTypewellDenoiser(
        MaskedCanonicalDenoiserConfig(
            feature_dim=args.feature_dim,
            correlation_groups=args.correlation_groups,
            volume_channels=args.volume_channels,
            dropout=0.0,
        )
    ).to(device)
    loss_config = MaskedCanonicalLossConfig(support_weight=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    with torch.inference_mode():
        initial_output = forward(model, batch)
        initial_loss, initial_parts = objective(initial_output, batch, loss_config)
        before = initial_output["predicted_gr"].clone()
        initial_recall = recall(initial_output, batch, 64, 5.0)

    losses = []
    model.train()
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        output = forward(model, batch)
        loss, _ = objective(output, batch, loss_config)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    model.eval()
    with torch.inference_mode():
        final_output = forward(model, batch)
        final_loss, final_parts = objective(final_output, batch, loss_config)
        final_recall = recall(final_output, batch, 64, 5.0)

    metrics = {
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "feature_dim": args.feature_dim,
        "correlation_groups": args.correlation_groups,
        "volume_channels": args.volume_channels,
        "batch_size": args.batch_size,
        "patch_length": 128,
        "typewell_length": 384,
        "steps": args.steps,
        "initial_loss": float(initial_loss.cpu()),
        "final_loss": float(final_loss.cpu()),
        "initial_hidden_rmse": float(initial_parts["hidden_rmse"].cpu()),
        "final_hidden_rmse": float(final_parts["hidden_rmse"].cpu()),
        "initial_recall64_5ft": initial_recall,
        "final_recall64_5ft": final_recall,
        "peak_cuda_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / 2**20)
            if device.type == "cuda" else 0.0
        ),
        "loss_curve": losses,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_debug(args.out_dir / "micro_overfit.png", batch, before, final_output["predicted_gr"])
    print(json.dumps({key: value for key, value in metrics.items() if key != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
