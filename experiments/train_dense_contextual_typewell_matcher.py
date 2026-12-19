#!/usr/bin/env python3
"""Progressively train the dense contextual Typewell matcher."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
import pathlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    FrozenPhysicalDenoiser,
    make_dataset,
    move_batch,
)
from models.canonical_signal_data import split_real_well_typewell_grouped_fold  # noqa: E402
from models.dense_contextual_typewell_matcher import (  # noqa: E402
    DenseContextualLossConfig,
    DenseContextualMatcherConfig,
    DenseContextualTypewellMatcher,
    dense_contextual_objective,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--real-augmented-probability", type=float, default=0.50)
    parser.add_argument("--real-tool-probability", type=float, default=0.0)
    parser.add_argument("--geological-probability", type=float, default=0.70)
    parser.add_argument("--tool-probability", type=float, default=0.70)
    parser.add_argument("--signal-hidden", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--correlation-groups", type=int, default=8)
    parser.add_argument("--interaction-channels", type=int, default=6)
    parser.add_argument("--context-channels", type=int, default=32)
    parser.add_argument("--context-blocks", type=int, default=6)
    parser.add_argument("--transition-hidden", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--context-residual-limit", type=float, default=0.0)
    parser.add_argument("--position-sigma-start-ft", type=float, default=5.0)
    parser.add_argument("--position-sigma-end-ft", type=float, default=2.0)
    parser.add_argument("--recall-start-ft", type=float, default=10.0)
    parser.add_argument("--recall-end-ft", type=float, default=5.0)
    parser.add_argument("--alias-exclusion-ft", type=float, default=10.0)
    parser.add_argument("--alias-gr-tolerance", type=float, default=0.12)
    parser.add_argument("--alias-margin", type=float, default=0.5)
    parser.add_argument("--transition-k", type=int, default=24)
    parser.add_argument("--transition-stride", type=int, default=4)
    parser.add_argument("--position-weight", type=float, default=1.0)
    parser.add_argument("--recall-weight", type=float, default=0.5)
    parser.add_argument("--alias-weight", type=float, default=0.2)
    parser.add_argument("--transition-weight", type=float, default=0.25)
    parser.add_argument("--hard-negative-k", type=int, default=32)
    parser.add_argument("--hard-negative-exclusion-ft", type=float, default=10.0)
    parser.add_argument("--hard-negative-margin", type=float, default=0.5)
    parser.add_argument("--hard-negative-weight", type=float, default=0.0)
    parser.add_argument("--preservation-weight", type=float, default=0.0)
    parser.add_argument("--local-epochs", type=int, default=8)
    parser.add_argument("--context-epochs", type=int, default=8)
    parser.add_argument("--transition-epochs", type=int, default=6)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--local-lr", type=float, default=3.0e-4)
    parser.add_argument("--context-lr", type=float, default=3.0e-4)
    parser.add_argument("--transition-lr", type=float, default=2.0e-4)
    parser.add_argument("--finetune-lr", type=float, default=1.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--debug-every", type=int, default=4)
    parser.add_argument("--debug-cases", type=int, default=4)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--initial-checkpoint", type=Path)
    return parser.parse_args()


def amp_context(device: torch.device):
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def make_loader(dataset, args, training: bool, device: torch.device):
    workers = args.num_workers if args.num_workers >= 0 else min(10, max(1, (os.cpu_count() or 2) // 2))
    kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=training,
    )
    if workers > 0:
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(**kwargs)


def split_parameters(model: DenseContextualTypewellMatcher):
    local_modules = (
        model.horizontal_encoder,
        model.typewell_encoder,
        model.horizontal_correlation,
        model.typewell_correlation,
        model.horizontal_interaction,
        model.typewell_interaction,
        model.volume_projection,
        model.local_head,
    )
    context_modules = (model.context, model.context_head)
    transition_modules = (model.transition,)

    def parameters(modules):
        return [parameter for module in modules for parameter in module.parameters()]

    return {
        "local": (local_modules, parameters(local_modules)),
        "context": (context_modules, parameters(context_modules)),
        "transition": (transition_modules, parameters(transition_modules)),
    }


def phase_for_epoch(epoch: int, args) -> tuple[str, int, int]:
    boundaries = (
        ("local", args.local_epochs),
        ("context", args.context_epochs),
        ("transition", args.transition_epochs),
        ("finetune", args.finetune_epochs),
    )
    offset = 0
    for name, length in boundaries:
        if epoch < offset + length:
            return name, epoch - offset, length
        offset += length
    raise IndexError(epoch)


def configure_phase(model, parameter_groups, phase: str) -> None:
    enabled = {
        "local": {"local"},
        "context": {"context"},
        "transition": {"transition"},
        "finetune": {"local", "context", "transition"},
    }[phase]
    for name, (modules, parameters) in parameter_groups.items():
        active = name in enabled
        for parameter in parameters:
            parameter.requires_grad_(active)
        for module in modules:
            module.train(active)


def phase_lr(phase: str, phase_epoch: int, phase_length: int, args) -> dict[str, float]:
    base = {
        "local": args.local_lr,
        "context": args.context_lr,
        "transition": args.transition_lr,
        "finetune": args.finetune_lr,
    }[phase]
    progress = phase_epoch / max(phase_length - 1, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    active_lr = args.min_lr + (base - args.min_lr) * cosine
    if phase == "finetune":
        return {name: active_lr for name in ("local", "context", "transition")}
    return {name: (active_lr if name == phase else 0.0) for name in ("local", "context", "transition")}


def current_loss_config(epoch: int, total_epochs: int, args) -> DenseContextualLossConfig:
    progress = epoch / max(total_epochs - 1, 1)
    return DenseContextualLossConfig(
        position_sigma_ft=args.position_sigma_start_ft
        + progress * (args.position_sigma_end_ft - args.position_sigma_start_ft),
        recall_tolerance_ft=args.recall_start_ft
        + progress * (args.recall_end_ft - args.recall_start_ft),
        alias_exclusion_ft=args.alias_exclusion_ft,
        alias_gr_tolerance=args.alias_gr_tolerance,
        alias_margin=args.alias_margin,
        transition_k=args.transition_k,
        transition_stride=args.transition_stride,
        position_weight=args.position_weight,
        recall_weight=args.recall_weight,
        alias_weight=args.alias_weight,
        transition_weight=args.transition_weight,
        hard_negative_k=args.hard_negative_k,
        hard_negative_exclusion_ft=args.hard_negative_exclusion_ft,
        hard_negative_margin=args.hard_negative_margin,
        hard_negative_weight=args.hard_negative_weight,
        preservation_weight=args.preservation_weight,
    )


@torch.no_grad()
def denoiser_output(denoiser, batch, device):
    output = denoiser.reconstruct(batch, device, return_probabilities=True)
    return output["predicted_gr"].float(), output["probabilities"].float()


def model_forward(model, batch, denoised, probability, contextualize: bool):
    return model(
        batch["h_gr"], denoised, batch["t_gr"], probability,
        batch["md"], batch["tvt_grid"], batch["trajectory_xy"],
        batch["visible_mask"], contextualize=contextualize,
    )


def recall_metrics(logits, tvt_grid, target_tvt, future):
    order = logits.float().argsort(dim=-1, descending=True)
    candidates = torch.gather(
        tvt_grid[:, None, :].expand(-1, logits.shape[1], -1), 2, order
    )
    result = {}
    for top_k in (1, 5, 20, 64):
        for tolerance in (2.0, 5.0):
            hit = (
                (candidates[..., :top_k] - target_tvt[..., None]).abs().amin(dim=-1)
                <= tolerance
            )
            result[f"r{top_k}_{int(tolerance)}"] = int((hit & future).sum().cpu())
    map_tvt = candidates[..., 0]
    result["map_squared_error"] = float(
        ((map_tvt - target_tvt).square() * future).sum().cpu()
    )
    result["count"] = int(future.sum().cpu())
    return result


@torch.inference_mode()
def evaluate(model, denoiser, loader, device, loss_config, include_transition):
    model.eval()
    totals = {"loss": 0.0, "mass": 0.0, "batches": 0}
    metric_totals = {f"r{k}_{t}": 0 for k in (1, 5, 20, 64) for t in (2, 5)}
    metric_totals.update({"map_squared_error": 0.0, "count": 0})
    local_metric_totals = {key: 0 for key in metric_totals}
    for raw in loader:
        batch = move_batch(raw, device)
        denoised, probability = denoiser_output(denoiser, batch, device)
        with amp_context(device):
            output = model_forward(model, batch, denoised, probability, contextualize=True)
            loss, parts = dense_contextual_objective(
                model, output["contextual_logits"], batch["t_gr"], batch["tvt_grid"],
                batch["true_tvt"], batch["md"], batch["trajectory_xy"],
                batch["future_mask"], loss_config, include_transition=include_transition,
                reference_logits=output["local_logits"],
            )
        totals["loss"] += float(loss.cpu())
        totals["mass"] += float(parts["positive_mass"].cpu())
        totals["batches"] += 1
        metrics = recall_metrics(
            output["contextual_logits"], batch["tvt_grid"],
            batch["true_tvt"], batch["future_mask"].bool(),
        )
        for key, value in metrics.items():
            metric_totals[key] += value
        local_metrics = recall_metrics(
            output["local_logits"], batch["tvt_grid"],
            batch["true_tvt"], batch["future_mask"].bool(),
        )
        for key, value in local_metrics.items():
            local_metric_totals[key] += value
    count = max(metric_totals["count"], 1)
    result = {
        "loss": totals["loss"] / max(totals["batches"], 1),
        "positive_mass": totals["mass"] / max(totals["batches"], 1),
        "map_rmse_ft": math.sqrt(metric_totals["map_squared_error"] / count),
    }
    result.update(
        {key: value / count for key, value in metric_totals.items() if key.startswith("r")}
    )
    result["local_map_rmse_ft"] = math.sqrt(
        local_metric_totals["map_squared_error"] / max(local_metric_totals["count"], 1)
    )
    result.update(
        {
            f"local_{key}": value / max(local_metric_totals["count"], 1)
            for key, value in local_metric_totals.items()
            if key.startswith("r")
        }
    )
    return result


@torch.inference_mode()
def save_debug(model, denoiser, loader, device, out_dir: Path, epoch: int, count: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batch = move_batch(next(iter(loader)), device)
    denoised, probability = denoiser_output(denoiser, batch, device)
    with amp_context(device):
        output = model_forward(model, batch, denoised, probability, contextualize=True)
    logits = output["contextual_logits"].float()
    order = logits.argsort(dim=-1, descending=True)
    candidates = torch.gather(
        batch["tvt_grid"][:, None, :].expand_as(logits), 2, order
    ).cpu().numpy()
    probability_np = torch.softmax(logits, dim=-1).cpu().numpy()
    rows = min(count, len(batch["well_id"]))
    figure, axes = plt.subplots(rows, 2, figsize=(18, max(4, 3.5 * rows)), squeeze=False)
    for index in range(rows):
        md = batch["md"][index].cpu().numpy()
        tvt = batch["tvt_grid"][index].cpu().numpy()
        true = batch["true_tvt"][index].cpu().numpy()
        axes[index, 0].imshow(
            -np.log10(np.maximum(probability_np[index], 1.0e-8)).T,
            origin="lower", aspect="auto", extent=[md[0], md[-1], tvt[0], tvt[-1]],
            cmap="gray_r", vmin=0, vmax=5,
        )
        axes[index, 0].plot(md, true, color="#16a34a", lw=1.2)
        for rank in range(20):
            axes[index, 1].scatter(md, candidates[index, :, rank], s=2, alpha=0.15)
        axes[index, 1].plot(md, true, color="black", lw=1.2)
        axes[index, 0].set_title(f"{batch['well_id'][index]} | joint matrix e{epoch}")
        axes[index, 1].set_title("Top-20 contextual")
    figure.tight_layout()
    destination = out_dir / "debug" / f"validation_epoch_{epoch:03d}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_real_well_typewell_grouped_fold(
        paths, args.fold, args.n_folds, args.split_seed
    )
    if args.max_train_wells:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells:
        validation_paths = validation_paths[: args.max_validation_wells]
    train_dataset = make_dataset(args, train_paths, True)
    validation_dataset = make_dataset(args, validation_paths, False)
    train_loader = make_loader(train_dataset, args, True, device)
    validation_loader = make_loader(validation_dataset, args, False, device)
    denoiser = FrozenPhysicalDenoiser(args.denoiser_checkpoint, device)
    denoiser_args = denoiser.training_args
    expected = (args.fold, args.n_folds, "typewell-exact", args.split_seed, args.n_md, args.n_tvt)
    actual = (
        int(denoiser_args["fold"]), int(denoiser_args["n_folds"]),
        str(denoiser_args.get("split_mode", "well")),
        int(denoiser_args.get("split_seed", denoiser_args["seed"])),
        int(denoiser_args["n_md"]), int(denoiser_args["n_tvt"]),
    )
    if expected != actual:
        raise ValueError(f"denoiser split/grid mismatch: expected={expected}, checkpoint={actual}")

    model_config = DenseContextualMatcherConfig(
        signal_hidden=args.signal_hidden,
        embedding_dim=args.embedding_dim,
        correlation_groups=args.correlation_groups,
        interaction_channels=args.interaction_channels,
        context_channels=args.context_channels,
        context_blocks=args.context_blocks,
        transition_hidden=args.transition_hidden,
        dropout=args.dropout,
        context_residual_limit=args.context_residual_limit,
    )
    model = DenseContextualTypewellMatcher(model_config).to(device)
    if args.initial_checkpoint is not None:
        initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(initial["state_dict"])
        print(
            f"initialized={args.initial_checkpoint} epoch={initial.get('epoch')} "
            f"phase={initial.get('phase')}",
            flush=True,
        )
    parameter_groups = split_parameters(model)
    optimizers = {
        "local": torch.optim.AdamW(
            parameter_groups["local"][1], lr=args.local_lr, weight_decay=args.weight_decay
        ),
        "context": torch.optim.AdamW(
            parameter_groups["context"][1], lr=args.context_lr, weight_decay=args.weight_decay
        ),
        "transition": torch.optim.AdamW(
            parameter_groups["transition"][1], lr=args.transition_lr, weight_decay=args.weight_decay
        ),
    }
    total_epochs = args.local_epochs + args.context_epochs + args.transition_epochs + args.finetune_epochs
    (args.out_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf-8"
    )
    print(
        f"device={device} train={len(train_dataset.cases)} val={len(validation_dataset.cases)} "
        f"batch={args.batch_size} epochs={total_epochs} denoiser=frozen:e{denoiser.checkpoint_epoch}",
        flush=True,
    )
    best_recall = -1.0
    for epoch in range(total_epochs):
        phase, phase_epoch, phase_length = phase_for_epoch(epoch, args)
        configure_phase(model, parameter_groups, phase)
        learning_rates = phase_lr(phase, phase_epoch, phase_length, args)
        for name, optimizer in optimizers.items():
            for group in optimizer.param_groups:
                group["lr"] = learning_rates[name]
        train_dataset.set_epoch(epoch)
        loss_config = current_loss_config(epoch, total_epochs, args)
        contextualize = phase != "local"
        include_transition = phase in {"transition", "finetune"}
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        running = {"loss": 0.0, "mass": 0.0, "batches": 0, "examples": 0}
        for raw in train_loader:
            batch = move_batch(raw, device)
            denoised, probability = denoiser_output(denoiser, batch, device)
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            with amp_context(device):
                output = model_forward(model, batch, denoised, probability, contextualize)
                selected_logits = (
                    output["local_logits"] if phase == "local" else output["contextual_logits"]
                )
                loss, parts = dense_contextual_objective(
                    model, selected_logits, batch["t_gr"], batch["tvt_grid"],
                    batch["true_tvt"], batch["md"], batch["trajectory_xy"],
                    batch["future_mask"], loss_config, include_transition=include_transition,
                    reference_logits=(output["local_logits"] if phase != "local" else None),
                )
            loss.backward()
            active = ("local", "context", "transition") if phase == "finetune" else (phase,)
            active_parameters = [
                parameter for name in active for parameter in parameter_groups[name][1]
                if parameter.grad is not None
            ]
            torch.nn.utils.clip_grad_norm_(active_parameters, args.grad_clip)
            for name in active:
                optimizers[name].step()
            running["loss"] += float(loss.detach().cpu())
            running["mass"] += float(parts["positive_mass"].cpu())
            running["batches"] += 1
            running["examples"] += int(batch["h_gr"].shape[0])
        validation_config = DenseContextualLossConfig(
            **{
                **asdict(loss_config),
                "position_sigma_ft": args.position_sigma_end_ft,
                "recall_tolerance_ft": args.recall_end_ft,
            }
        )
        metrics = evaluate(
            model, denoiser, validation_loader, device, validation_config,
            include_transition=include_transition,
        )
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        print(
            f"[epoch {epoch + 1:03d}/{total_epochs}] phase={phase} "
            f"train={running['loss']/max(running['batches'],1):.4f} val={metrics['loss']:.4f} "
            f"mass={metrics['positive_mass']:.4f} R20@2={metrics['r20_2']:.4f} "
            f"R20@5={metrics['r20_5']:.4f} R64@5={metrics['r64_5']:.4f} "
            f"local_R20@5={metrics['local_r20_5']:.4f} "
            f"MAP_RMSE={metrics['map_rmse_ft']:.2f} sigma={loss_config.position_sigma_ft:.2f} "
            f"lr={max(learning_rates.values()):.2e} time={elapsed:.1f}s "
            f"examples_s={running['examples']/max(elapsed,1e-6):.1f} peak_gib={peak:.2f}",
            flush=True,
        )
        checkpoint = {
            "state_dict": model.state_dict(),
            "model_config": asdict(model_config),
            "epoch": epoch + 1,
            "phase": phase,
            "metrics": metrics,
            "training_args": vars(args),
        }
        torch.save(checkpoint, args.out_dir / "last_model.pt")
        if metrics["r20_5"] > best_recall:
            best_recall = metrics["r20_5"]
            torch.save(checkpoint, args.out_dir / "best_model.pt")
        if epoch == 0 or (epoch + 1) % args.debug_every == 0:
            save_debug(
                model, denoiser, validation_loader, device, args.out_dir,
                epoch + 1, args.debug_cases,
            )


if __name__ == "__main__":
    main()
