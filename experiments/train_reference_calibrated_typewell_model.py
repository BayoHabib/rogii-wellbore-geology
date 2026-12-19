#!/usr/bin/env python3
"""Staged synthetic training for the reference-calibrated Typewell matcher."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_synthetic_gr_typewell_denoising_alignment import (  # noqa: E402
    DenoisingAlignmentDataset,
    load_typewell_pool_from_csv,
    load_typewell_pool_from_npz,
)
from models.reference_calibrated_typewell_model import (  # noqa: E402
    ReferenceCalibratedTypewellConfig,
    ReferenceCalibratedTypewellModel,
)
from models.reference_calibrated_typewell_training import (  # noqa: E402
    ReferenceCalibratedLossConfig,
    TrainingPhase,
    build_phase_optimizer,
    compute_phase_losses,
    forward_training_phase,
)
from models.synthetic_typewell_scenarios import load_scenario_bank  # noqa: E402
from experiments.reference_calibrated_debug import save_debug_figures  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw/rogii-wellbore-geology-prediction")
    parser.add_argument("--npz-root", type=Path, default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--scenario-bank", type=Path, default=ROOT / "data/scenarios/typewell_pretrain_scenarios_v5.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/reference_calibrated_typewell")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--max-typewells", type=int, default=0)
    parser.add_argument("--typewell-validation-fraction", type=float, default=0.20)
    parser.add_argument("--train-cases", type=int, default=4096)
    parser.add_argument("--val-cases", type=int, default=512)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--resample-train-each-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--render-step-ft", type=float, default=1.0)
    parser.add_argument("--window-length-ft", type=float, default=768.0)
    parser.add_argument("--calibration-epochs", type=int, default=20)
    parser.add_argument("--denoiser-epochs", type=int, default=60)
    parser.add_argument("--matcher-epochs", type=int, default=100)
    parser.add_argument("--joint-epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-fraction", type=float, default=0.08)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=["auto", "off", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--denoiser-channels", default="32,64,128,256")
    parser.add_argument("--degradation-dim", type=int, default=64)
    parser.add_argument("--degradation-local-channels", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--embedding-hidden", type=int, default=64)
    parser.add_argument("--appearance-kernel-size", type=int, default=9)
    parser.add_argument("--transition-radius", type=int, default=8)
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-cases", type=int, default=6)
    parser.add_argument("--debug-pool-cases", type=int, default=32)
    parser.add_argument("--noise-min", type=float, default=0.03)
    parser.add_argument("--noise-max", type=float, default=0.30)
    parser.add_argument("--drift-max", type=float, default=0.50)
    parser.add_argument("--gap-prob", type=float, default=0.25)
    parser.add_argument("--event-prob", type=float, default=0.50)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == "off" or device.type != "cuda":
        return None
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def split_typewell_pool(
    curves: list[np.ndarray],
    validation_fraction: float,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(curves) < 2:
        raise ValueError("at least two Typewells are required for a disjoint split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("typewell validation fraction must be in (0, 1)")
    order = np.random.default_rng(seed).permutation(len(curves))
    validation_size = max(1, min(len(curves) - 1, int(round(validation_fraction * len(curves)))))
    validation_indices = order[:validation_size]
    training_indices = order[validation_size:]
    return (
        [curves[int(index)] for index in training_indices],
        [curves[int(index)] for index in validation_indices],
    )


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        name: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for name, value in batch.items()
    }


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_fraction: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max((step + 1) / warmup_steps, min_lr_ratio)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def run_epoch(
    model: ReferenceCalibratedTypewellModel,
    loader: DataLoader,
    phase: TrainingPhase,
    loss_config: ReferenceCalibratedLossConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    grad_clip: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    examples = 0
    for cpu_batch in loader:
        batch = move_batch(cpu_batch, device)
        batch_size = int(batch["h_gr"].shape[0])
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                output = forward_training_phase(model, batch, phase)
                losses = compute_phase_losses(output, batch, phase, loss_config)
            if training:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [parameter for parameter in model.parameters() if parameter.requires_grad], grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()

        metrics = {name: float(value.detach()) for name, value in losses.items()}
        if "denoised_gr" in output:
            metrics["denoise_rmse"] = float(
                torch.sqrt(torch.mean((output["denoised_gr"] - batch["clean_gr"].unsqueeze(1)).square())).detach()
            )
        if "expected_position" in output:
            future = 1.0 - batch["visible_mask"]
            squared = (output["expected_position"] - batch["path"]).square()
            metrics["position_rmse"] = float(
                torch.sqrt((squared * future).sum() / future.sum().clamp_min(1.0)).detach()
            )
        reconstruction_key = (
            "calibration_reconstruction" if "calibration_reconstruction" in output else "reconstructed_observation"
        )
        if reconstruction_key in output:
            metrics["forward_rmse"] = float(
                torch.sqrt(torch.mean((output[reconstruction_key] - batch["h_gr"].unsqueeze(1)).square())).detach()
            )
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + batch_size * value
        examples += batch_size
    return {name: value / max(examples, 1) for name, value in totals.items()}


LOSS_METRICS = (
    "total",
    "forward",
    "denoising",
    "derivative",
    "multiscale",
    "identity",
    "position",
    "coherence",
    "transition",
    "denoise_rmse",
    "position_rmse",
    "forward_rmse",
)
METRIC_COLUMNS = (
    "phase",
    "phase_epoch",
    "global_epoch",
    "seconds",
    "lr",
    *(f"train_{name}" for name in LOSS_METRICS),
    *(f"validation_{name}" for name in LOSS_METRICS),
)


def append_metrics(path: Path, row: dict[str, object]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(args.amp, device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if args.npz_root is not None:
        typewell_pool = load_typewell_pool_from_npz(args.npz_root, args.split, args.n_tvt, args.max_typewells)
    else:
        typewell_pool = load_typewell_pool_from_csv(args.data_root, args.split, args.n_tvt, args.max_typewells)
    train_typewells, validation_typewells = split_typewell_pool(
        typewell_pool, args.typewell_validation_fraction, args.seed
    )
    if not args.scenario_bank.exists():
        raise FileNotFoundError(f"scenario bank not found: {args.scenario_bank}")
    scenario_bank = load_scenario_bank(args.scenario_bank)

    dataset_options = dict(
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        drift_max=args.drift_max,
        gap_prob=args.gap_prob,
        event_prob=args.event_prob,
        build_matching_image=False,
        scenario_bank=scenario_bank,
        render_step_ft=args.render_step_ft,
        window_length_ft=args.window_length_ft,
    )
    train_dataset = DenoisingAlignmentDataset(
        n_cases=args.train_cases,
        seed=args.seed,
        typewell_pool=train_typewells,
        resample_each_epoch=args.resample_train_each_epoch,
        scenario_split="train",
        **dataset_options,
    )
    validation_dataset = DenoisingAlignmentDataset(
        n_cases=args.val_cases,
        seed=args.seed + 424242,
        typewell_pool=validation_typewells,
        resample_each_epoch=False,
        scenario_split="validation",
        **dataset_options,
    )
    workers = args.num_workers
    if workers < 0:
        workers = min(12, max(1, (os.cpu_count() or 2) // 2))
    persistent = workers > 0 and not args.resample_train_each_epoch
    loader_options: dict[str, object] = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": persistent,
    }
    if workers > 0:
        loader_options["prefetch_factor"] = max(1, args.prefetch_factor)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, **loader_options)

    model_config = ReferenceCalibratedTypewellConfig(
        denoiser_channels=tuple(int(value) for value in args.denoiser_channels.split(",")),
        degradation_dim=args.degradation_dim,
        degradation_local_channels=args.degradation_local_channels,
        embedding_dim=args.embedding_dim,
        embedding_hidden=args.embedding_hidden,
        appearance_kernel_size=args.appearance_kernel_size,
    )
    model = ReferenceCalibratedTypewellModel(model_config).to(device)
    if args.init_from is not None:
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint.get("model", checkpoint))
    loss_config = ReferenceCalibratedLossConfig(transition_radius=args.transition_radius)
    with (args.out_dir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "arguments": vars(args),
                "model": asdict(model_config),
                "loss": asdict(loss_config),
                "typewell_train_count": len(train_typewells),
                "typewell_validation_count": len(validation_typewells),
                "typewell_overlap": 0,
            },
            stream,
            indent=2,
            default=str,
        )

    phases = [
        (TrainingPhase.CALIBRATION, args.calibration_epochs),
        (TrainingPhase.DENOISER, args.denoiser_epochs),
        (TrainingPhase.MATCHER, args.matcher_epochs),
        (TrainingPhase.JOINT, args.joint_epochs),
    ]
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    global_epoch = 0
    print(
        f"device={device} amp={amp_dtype} parameters={sum(p.numel() for p in model.parameters()):,} "
        f"train={len(train_dataset)} validation={len(validation_dataset)} batch={args.batch_size}",
        flush=True,
    )
    for phase, epochs in phases:
        if epochs <= 0:
            continue
        optimizer = build_phase_optimizer(model, phase, args.lr, args.weight_decay)
        scheduler = make_scheduler(
            optimizer, epochs * len(train_loader), args.warmup_fraction, args.min_lr_ratio
        )
        best_validation = math.inf
        for phase_epoch in range(1, epochs + 1):
            global_epoch += 1
            train_dataset.epoch = global_epoch
            started = time.perf_counter()
            train_metrics = run_epoch(
                model, train_loader, phase, loss_config, device, amp_dtype,
                optimizer, scheduler, scaler, args.grad_clip,
            )
            validation_metrics = run_epoch(
                model, validation_loader, phase, loss_config, device, amp_dtype,
                None, None, scaler, args.grad_clip,
            )
            elapsed = time.perf_counter() - started
            row: dict[str, object] = {
                "phase": phase.value,
                "phase_epoch": phase_epoch,
                "global_epoch": global_epoch,
                "seconds": round(elapsed, 3),
                "lr": optimizer.param_groups[0]["lr"],
            }
            row.update({f"train_{name}": value for name, value in train_metrics.items()})
            row.update({f"validation_{name}": value for name, value in validation_metrics.items()})
            append_metrics(args.out_dir / "metrics.csv", row)
            print(
                f"[{phase.value} {phase_epoch:03d}/{epochs:03d}] "
                f"train={train_metrics['total']:.5f} validation={validation_metrics['total']:.5f} "
                f"position_rmse={validation_metrics.get('position_rmse', float('nan')):.3f} "
                f"denoise_rmse={validation_metrics.get('denoise_rmse', float('nan')):.3f} "
                f"seconds={elapsed:.1f}",
                flush=True,
            )
            state = {
                "model": model.state_dict(),
                "model_config": asdict(model_config),
                "loss_config": asdict(loss_config),
                "phase": phase.value,
                "phase_epoch": phase_epoch,
                "global_epoch": global_epoch,
                "validation": validation_metrics,
            }
            torch.save(state, args.out_dir / "last.pt")
            selection_name = {
                TrainingPhase.CALIBRATION: "forward_rmse",
                TrainingPhase.DENOISER: "denoise_rmse",
                TrainingPhase.MATCHER: "position_rmse",
                TrainingPhase.JOINT: "position_rmse",
            }[phase]
            selection_value = validation_metrics[selection_name]
            if selection_value < best_validation:
                best_validation = selection_value
                state["selection_metric"] = selection_name
                state["selection_value"] = selection_value
                torch.save(state, args.out_dir / f"best_{phase.value}.pt")
            if args.debug_every > 0 and (phase_epoch % args.debug_every == 0 or phase_epoch == epochs):
                figures = save_debug_figures(
                    model,
                    validation_loader,
                    device,
                    amp_dtype,
                    args.out_dir,
                    f"{phase.value}_epoch_{phase_epoch:03d}",
                    max_pool_cases=args.debug_pool_cases,
                    selected_cases=args.debug_cases,
                )
                print(f"debug_figures={len(figures)} directory={figures[0].parent if figures else 'none'}", flush=True)


if __name__ == "__main__":
    main()
