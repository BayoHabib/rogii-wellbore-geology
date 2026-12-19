#!/usr/bin/env python3
"""Train the multi-resolution Typewell matcher with isolated optimization phases."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_typewell_grouped_fold,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    MaskedCanonicalPatchDataset,
    collate_canonical_patches,
)
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionLossConfig,
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
    multiresolution_matching_objective,
    multiresolution_texture_objective,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--md-step-ft", type=float, default=1.0)
    parser.add_argument("--tvt-step-ft", type=float, default=0.5)
    parser.add_argument("--patch-width-ft", type=float, default=256.0)
    parser.add_argument("--core-width-ft", type=float, default=128.0)
    parser.add_argument("--patch-samples", type=int, default=257)
    parser.add_argument("--core-samples", type=int, default=129)
    parser.add_argument("--anchor-samples", type=int, default=129)
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--correlation-groups", type=int, default=8)
    parser.add_argument("--volume-channels", type=int, default=24)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--attention-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--texture-epochs", type=int, default=10)
    parser.add_argument("--matching-epochs", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--lr-common", type=float, default=3.0e-4)
    parser.add_argument("--lr-texture", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=1931)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-cases", type=int, default=3)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--epoch-offset", type=int, default=0)
    return parser.parse_args()


def amp_dtype(name: str) -> torch.dtype | None:
    return {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def amp_context(device: torch.device, dtype: torch.dtype | None):
    return nullcontext() if dtype is None else torch.autocast(device.type, dtype=dtype)


def move(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def build_base(paths: list[Path], args: argparse.Namespace, training: bool):
    return CanonicalSignalRealWellDataset(
        paths=paths,
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=args.repeats if training else 1,
        generate_synthetic_variants=training,
        seed=args.seed + (0 if training else 100003),
        real_augmented_probability=0.50,
        real_tool_probability=0.0,
        geological_probability=0.70,
        tool_probability=0.70,
        trajectory_warp_probability=0.60,
        missing_probability=0.35,
        md_step_ft=args.md_step_ft,
        tvt_step_ft=args.tvt_step_ft,
    )


def build_patches(base, args: argparse.Namespace, training: bool):
    return MaskedCanonicalPatchDataset(
        base,
        patch_length=args.patch_samples,
        core_length=args.core_samples,
        anchor_length=args.anchor_samples,
        patch_width_ft=args.patch_width_ft,
        core_width_ft=args.core_width_ft,
        anchor_width_ft=args.core_width_ft,
        training=training,
        allow_synthetic_canonical_context=False,
        seed=args.seed + (0 if training else 200003),
    )


def build_loader(dataset, args: argparse.Namespace, device: torch.device, training: bool):
    workers = max(int(args.num_workers), 0)
    kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=training,
        collate_fn=collate_canonical_patches,
    )
    if workers:
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(**kwargs)


def model_forward(
    model: MultiResolutionTypewellMatcher,
    batch: dict[str, object],
    *,
    compute_texture: bool = True,
):
    return model(
        batch["h_gr"],
        batch["t_gr"],
        batch["known_canonical_gr"],
        batch["canonical_mask"],
        batch["anchor_h_gr"],
        batch["anchor_clean_gr"],
        batch["anchor_mask"],
        horizontal_xy=batch.get("h_xy"),
        typewell_mask=batch["typewell_mask"],
        compute_texture=compute_texture,
    )


def phase_for_epoch(epoch: int, args: argparse.Namespace) -> str:
    if epoch <= args.texture_epochs:
        return "texture"
    if epoch <= args.texture_epochs + args.matching_epochs:
        return "matching"
    return "joint"


def loss_for_phase(phase: str) -> MultiResolutionLossConfig:
    base = MultiResolutionLossConfig()
    if phase == "texture":
        return replace(
            base,
            position_weight=0.0,
            coarse_readout_weight=0.0,
            horizontal_reconstruction_weight=1.0,
            texture_weight=1.0,
            orthogonality_weight=0.0,
        )
    if phase == "matching":
        return replace(
            base,
            horizontal_reconstruction_weight=0.0,
            texture_weight=0.0,
            texture_derivative_weight=0.0,
            orthogonality_weight=0.0,
        )
    return base


def split_parameters(model: MultiResolutionTypewellMatcher):
    texture_modules = (model.texture_encoder, model.horizontal_head, model.texture_head)
    texture = [parameter for module in texture_modules for parameter in module.parameters()]
    texture_ids = {id(parameter) for parameter in texture}
    common = [parameter for parameter in model.parameters() if id(parameter) not in texture_ids]
    if not common or not texture or texture_ids.intersection(map(id, common)):
        raise RuntimeError("invalid common/texture parameter partition")
    return common, texture


def cosine_lr(initial: float, epoch: int, total: int, minimum: float) -> float:
    progress = min(max((epoch - 1) / max(total - 1, 1), 0.0), 1.0)
    return minimum + 0.5 * (initial - minimum) * (1.0 + math.cos(math.pi * progress))


def objective(model, batch, loss_config, phase):
    if phase == "texture":
        output = model.forward_texture(batch["h_gr"])
        loss, parts = multiresolution_texture_objective(
            output,
            batch["h_gr"],
            batch["supervision_region"],
            loss_config,
        )
        return loss, parts, output
    output = model_forward(model, batch, compute_texture=phase == "joint")
    loss, parts = multiresolution_matching_objective(
        output,
        batch["h_gr"],
        batch["typewell_projected_gr"],
        batch["canonical_mask"],
        batch["supervision_region"],
        batch["true_tvt"],
        batch["tvt_grid"],
        loss_config,
    )
    return loss, parts, output


def train_epoch(model, loader, optimizers, phase, loss_config, device, dtype, args):
    model.train()
    totals: dict[str, float] = {}
    batches = 0
    active = (
        [optimizers["texture"]] if phase == "texture"
        else [optimizers["common"]] if phase == "matching"
        else [optimizers["common"], optimizers["texture"]]
    )
    for raw in loader:
        batch = move(raw, device)
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        with amp_context(device, dtype):
            loss, parts, _ = objective(model, batch, loss_config, phase)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for optimizer in active:
            optimizer.step()
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach().cpu())
        for key, value in parts.items():
            if key != "hidden_count":
                totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
        batches += 1
    return {key: value / max(batches, 1) for key, value in totals.items()}


@torch.inference_mode()
def evaluate(model, loader, device, dtype):
    model.eval()
    counts = 0
    squared_map = squared_horizontal = squared_canonical = 0.0
    recall64_5 = 0
    for raw in loader:
        batch = move(raw, device)
        with amp_context(device, dtype):
            output = model_forward(model, batch)
        region = batch["supervision_region"].bool() & ~batch["canonical_mask"].bool()
        top = output["probabilities"].float().topk(
            min(64, output["probabilities"].shape[-1]), dim=-1
        ).indices
        grid = batch["tvt_grid"][:, None].expand(-1, top.shape[1], -1)
        candidates = torch.gather(grid, 2, top)
        distance = (candidates - batch["true_tvt"][:, :, None]).abs().min(dim=-1).values
        recall64_5 += int(((distance <= 5.0) & region).sum().cpu())
        map_index = output["probabilities"].argmax(dim=-1)
        map_tvt = torch.gather(batch["tvt_grid"], 1, map_index)
        squared_map += float(((map_tvt - batch["true_tvt"])[region].square().sum()).cpu())
        squared_horizontal += float(
            ((output["horizontal_reconstruction"] - batch["h_gr"])[region].square().sum()).cpu()
        )
        squared_canonical += float(
            (
                (
                    output["typewell_projected_readout"]
                    - batch["typewell_projected_gr"]
                )[region]
                .square()
                .sum()
            ).cpu()
        )
        counts += int(region.sum().cpu())
    return {
        "map_rmse_ft": math.sqrt(squared_map / max(counts, 1)),
        "recall64_5ft": recall64_5 / max(counts, 1),
        "horizontal_rmse": math.sqrt(squared_horizontal / max(counts, 1)),
        "canonical_readout_rmse": math.sqrt(
            squared_canonical / max(counts, 1)
        ),
        "count": counts,
    }


@torch.inference_mode()
def save_debug_figure(model, dataset, epoch, out_dir, device, dtype, case_count):
    if case_count <= 0 or len(dataset) == 0:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = min(int(case_count), len(dataset))
    batch = move(
        collate_canonical_patches([dataset[index] for index in range(count)]),
        device,
    )
    model.eval()
    with amp_context(device, dtype):
        output = model_forward(model, batch)
    figure, axes = plt.subplots(count, 3, figsize=(16, 4 * count), squeeze=False)
    for row in range(count):
        md = batch["md"][row].float().cpu().numpy()
        tvt_grid = batch["tvt_grid"][row].float().cpu().numpy()
        horizontal = batch["h_gr"][row].float().cpu().numpy()
        projected = batch["typewell_projected_gr"][row].float().cpu().numpy()
        reconstructed = output["horizontal_reconstruction"][row].float().cpu().numpy()
        axes[row, 0].plot(md, horizontal, label="GR_h", linewidth=1.0)
        axes[row, 0].plot(md, projected, label="GR_TW_proj", linewidth=1.0)
        axes[row, 0].plot(md, reconstructed, label="GR_h_recon", linewidth=1.0)
        axes[row, 0].legend(loc="best", fontsize=8)
        axes[row, 0].set_xlabel("MD (ft)")
        axes[row, 0].set_title(str(batch["well_id"][row]))

        target_texture = output["horizontal_highpass"][row].float().cpu().numpy()
        predicted_texture = output["texture_reconstruction"][row].float().cpu().numpy()
        axes[row, 1].plot(md, target_texture, label="texture GR_h", linewidth=1.0)
        axes[row, 1].plot(md, predicted_texture, label="texture pred", linewidth=1.0)
        axes[row, 1].legend(loc="best", fontsize=8)
        axes[row, 1].set_xlabel("MD (ft)")

        probability = output["probabilities"][row].float().cpu().numpy()
        axes[row, 2].imshow(
            probability.T,
            aspect="auto",
            origin="lower",
            extent=(md[0], md[-1], tvt_grid[0], tvt_grid[-1]),
            interpolation="nearest",
        )
        truth = batch["true_tvt"][row].float().cpu().numpy()
        map_index = output["probabilities"][row].argmax(dim=-1)
        map_tvt = batch["tvt_grid"][row].gather(0, map_index).float().cpu().numpy()
        axes[row, 2].plot(md, truth, color="white", linewidth=1.2, label="TVT true")
        axes[row, 2].plot(md, map_tvt, color="red", linewidth=0.9, label="MAP")
        axes[row, 2].legend(loc="best", fontsize=8)
        axes[row, 2].set_xlabel("MD (ft)")
        axes[row, 2].set_ylabel("TVT (ft)")
    figure.tight_layout()
    debug_dir = out_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(debug_dir / f"epoch_{epoch:03d}.png", dpi=140)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    dtype = amp_dtype(args.amp) if device.type == "cuda" else None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_real_well_typewell_grouped_fold(
        paths, args.fold, args.n_folds, args.split_seed
    )
    if args.max_train_wells:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells:
        validation_paths = validation_paths[: args.max_validation_wells]
    train_base = build_base(train_paths, args, True)
    validation_base = build_base(validation_paths, args, False)
    train_dataset = build_patches(train_base, args, True)
    validation_dataset = build_patches(validation_base, args, False)
    train_loader = build_loader(train_dataset, args, device, True)
    validation_loader = build_loader(validation_dataset, args, device, False)
    model_config = MultiResolutionMatcherConfig(
        feature_dim=args.feature_dim,
        correlation_groups=args.correlation_groups,
        volume_channels=args.volume_channels,
        dropout=args.dropout,
        attention_heads=args.attention_heads,
        attention_layers=args.attention_layers,
    )
    model = MultiResolutionTypewellMatcher(model_config).to(device)
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print(
            f"initialized from {args.init_checkpoint} epoch={checkpoint.get('epoch', '?')}",
            flush=True,
        )
    common, texture = split_parameters(model)
    optimizers = {
        "common": torch.optim.AdamW(common, lr=args.lr_common, weight_decay=args.weight_decay),
        "texture": torch.optim.AdamW(texture, lr=args.lr_texture, weight_decay=args.weight_decay),
    }
    best_recall = -1.0
    print(
        f"Multi-resolution matcher | train={len(train_base.cases)} val={len(validation_base.cases)} "
        f"patches={len(train_dataset)} batch={args.batch_size} device={device}", flush=True
    )
    for epoch in range(1, args.epochs + 1):
        global_epoch = args.epoch_offset + epoch
        started = time.perf_counter()
        train_dataset.set_epoch(epoch)
        phase = phase_for_epoch(epoch, args)
        loss_config = loss_for_phase(phase)
        for name, initial in (("common", args.lr_common), ("texture", args.lr_texture)):
            lr = cosine_lr(initial, epoch, args.epochs, args.min_lr)
            for group in optimizers[name].param_groups:
                group["lr"] = lr
        train_metrics = train_epoch(
            model, train_loader, optimizers, phase, loss_config, device, dtype, args
        )
        validation = evaluate(model, validation_loader, device, dtype)
        record = {
            "epoch": global_epoch,
            "phase": phase,
            "seconds": time.perf_counter() - started,
            "train": train_metrics,
            "validation": validation,
        }
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        payload = {
            "epoch": global_epoch,
            "state_dict": model.state_dict(),
            "optimizer_states": {
                name: optimizer.state_dict() for name, optimizer in optimizers.items()
            },
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
            "training_args": vars(args),
            "validation": validation,
        }
        torch.save(payload, args.out_dir / "last.pt")
        if phase != "texture" and validation["recall64_5ft"] > best_recall:
            best_recall = validation["recall64_5ft"]
            torch.save(payload, args.out_dir / "best_recall.pt")
        if args.debug_every > 0 and (
            epoch == 1
            or global_epoch % args.debug_every == 0
            or epoch == args.epochs
        ):
            save_debug_figure(
                model,
                validation_dataset,
                global_epoch,
                args.out_dir,
                device,
                dtype,
                args.debug_cases,
            )
        print(
            f"epoch {global_epoch:03d}/{args.epoch_offset + args.epochs} "
            f"phase={phase:<8} "
            f"loss={train_metrics['loss']:.4f} "
            f"R64@5={validation['recall64_5ft']:.3f} "
            f"MAP={validation['map_rmse_ft']:.2f}ft "
            f"GRh={validation['horizontal_rmse']:.3f} "
            f"GRcanon={validation['canonical_readout_rmse']:.3f} "
            f"time={record['seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
