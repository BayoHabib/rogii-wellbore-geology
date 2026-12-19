#!/usr/bin/env python3
"""Train GR_h -> Typewell(TVT_true) as an explicit 1D denoising problem."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
)
from models.canonical_signal_denoiser import (  # noqa: E402
    CanonicalSignalDenoiser,
    CanonicalSignalDenoiserConfig,
    CanonicalSignalLossConfig,
    canonical_signal_objective,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/canonical_signal_denoiser_v1")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--real-repeats", type=int, default=8)
    parser.add_argument("--real-augmented-probability", type=float, default=0.50)
    parser.add_argument("--real-tool-probability", type=float, default=0.0)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--geological-probability", type=float, default=0.70)
    parser.add_argument("--layer-gain-std", type=float, default=0.10)
    parser.add_argument("--layer-offset-std", type=float, default=0.15)
    parser.add_argument("--tool-probability", type=float, default=0.70)
    parser.add_argument("--tool-blur-max", type=float, default=3.0)
    parser.add_argument("--tool-noise-max", type=float, default=0.18)
    parser.add_argument("--tool-drift-max", type=float, default=0.12)
    parser.add_argument("--tool-gap-probability", type=float, default=0.25)
    parser.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--degradation-dim", type=int, default=64)
    parser.add_argument("--degradation-local-channels", type=int, default=16)
    parser.add_argument("--signal-weight", type=float, default=1.0)
    parser.add_argument("--uncertainty-weight", type=float, default=0.05)
    parser.add_argument("--derivative-weight", type=float, default=0.25)
    parser.add_argument("--multiscale-weight", type=float, default=0.25)
    parser.add_argument("--identity-weight", type=float, default=0.10)
    parser.add_argument("--shape-weight", type=float, default=0.0)
    parser.add_argument("--amplitude-weight", type=float, default=0.0)
    parser.add_argument("--anchor-dropout-probability", type=float, default=0.0)
    parser.add_argument("--balanced-sampling", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--uncertainty-calibration-epochs", type=int, default=0)
    parser.add_argument("--uncertainty-lr", type=float, default=1.0e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--identity-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=["auto", "off", "fp16", "bf16"], default="auto")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="max-autotune")
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-cases", type=int, default=6)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def make_dataset(args: argparse.Namespace, paths: list[Path], training: bool):
    return CanonicalSignalRealWellDataset(
        paths=paths,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=args.real_repeats if training else 1,
        generate_synthetic_variants=training,
        seed=args.seed + (0 if training else 424242),
        real_augmented_probability=args.real_augmented_probability,
        real_tool_probability=args.real_tool_probability,
        geological_probability=args.geological_probability,
        layer_gain_std=args.layer_gain_std,
        layer_offset_std=args.layer_offset_std,
        tool_probability=args.tool_probability,
        tool_blur_max=args.tool_blur_max,
        tool_noise_max=args.tool_noise_max,
        tool_drift_max=args.tool_drift_max,
        tool_gap_probability=args.tool_gap_probability,
    )


def make_balanced_sampler(dataset, seed: int) -> WeightedRandomSampler:
    features = []
    for case in dataset.cases:
        target = np.asarray(case["oracle_gr"], dtype=np.float64)
        future = np.asarray(case["future_mask"], dtype=bool)
        selected = target[future] if int(future.sum()) >= 8 else target
        features.append((float(np.std(selected)), float(np.mean(np.abs(np.diff(selected))))))
    values = np.asarray(features, dtype=np.float64)
    bins = []
    for column in range(values.shape[1]):
        edges = np.unique(np.quantile(values[:, column], (0.25, 0.50, 0.75)))
        bins.append(np.digitize(values[:, column], edges, right=False))
    group = bins[0] * 4 + bins[1]
    counts = np.bincount(group, minlength=16).clip(1)
    case_weights = 1.0 / counts[group]
    case_weights /= np.mean(case_weights)
    case_weights = np.clip(case_weights, 0.5, 3.0)
    weights = torch.as_tensor(np.tile(case_weights, dataset.repeats), dtype=torch.double)
    generator = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True, generator=generator)


def make_loader(
    dataset, batch_size: int, workers: int, prefetch: int, shuffle: bool, pin: bool,
    sampler=None,
):
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=pin,
        persistent_workers=workers > 0,
        drop_last=shuffle,
    )
    if workers > 0:
        kwargs["prefetch_factor"] = prefetch
    return DataLoader(**kwargs)


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def amp_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def forward_objective(
    model: torch.nn.Module,
    batch: dict[str, object],
    loss_config: CanonicalSignalLossConfig,
    identity_batch_size: int,
    anchor_dropout_probability: float = 0.0,
):
    if batch["h_gr"].is_cuda and hasattr(torch, "compiler"):
        torch.compiler.cudagraph_mark_step_begin()
    visible_mask = batch["visible_mask"]
    visible_position = batch["visible_position"]
    if anchor_dropout_probability > 0.0:
        keep = (
            torch.rand(visible_mask.shape[0], 1, device=visible_mask.device)
            >= float(anchor_dropout_probability)
        ).to(visible_mask.dtype)
        visible_mask = visible_mask * keep
        visible_position = visible_position * keep
    identity_count = min(int(identity_batch_size), batch["clean_gr"].shape[0])
    if identity_count > 0:
        batch_size = batch["h_gr"].shape[0]
        combined = model(
            torch.cat([batch["h_gr"], batch["clean_gr"][:identity_count]], dim=0),
            torch.cat([batch["t_gr"], batch["t_gr"][:identity_count]], dim=0),
            torch.cat([visible_position, visible_position[:identity_count]], dim=0),
            torch.cat([visible_mask, visible_mask[:identity_count]], dim=0),
        )
        output = {key: value[:batch_size] for key, value in combined.items()}
        identity_output = {
            "predicted_gr": combined["predicted_gr"][batch_size:],
            "log_variance": combined["log_variance"][batch_size:],
        }
    else:
        output = model(batch["h_gr"], batch["t_gr"], visible_position, visible_mask)
        identity_output = None
    loss, parts = canonical_signal_objective(
        output,
        batch["clean_gr"],
        loss_config,
        identity_output=identity_output,
    )
    return loss, parts, output


@torch.inference_mode()
def evaluate(model, loader, device, amp_dtype, loss_config):
    model.eval()
    loss_sum = 0.0
    batches = 0
    model_sq = baseline_sq = 0.0
    model_future_sq = baseline_future_sq = 0.0
    count = future_count = 0
    correlation_sum = amplitude_ratio_sum = amplitude_mae_sum = 0.0
    shape_count = 0
    for raw in loader:
        batch = move_batch(raw, device)
        with amp_context(device, amp_dtype):
            loss, _, output = forward_objective(model, batch, loss_config, 0)
        prediction = output["predicted_gr"].float()
        target = batch["clean_gr"].float()
        observed = batch["h_gr"].float()
        future = (1.0 - batch["visible_mask"].float()).clamp(0.0, 1.0)
        model_error = (prediction - target).square()
        baseline_error = (observed - target).square()
        loss_sum += float(loss.cpu())
        model_sq += float(model_error.sum().cpu())
        baseline_sq += float(baseline_error.sum().cpu())
        model_future_sq += float((model_error * future).sum().cpu())
        baseline_future_sq += float((baseline_error * future).sum().cpu())
        per_case_count = future.sum(1).clamp_min(1.0)
        prediction_mean = (prediction * future).sum(1) / per_case_count
        target_mean = (target * future).sum(1) / per_case_count
        prediction_centered = (prediction - prediction_mean[:, None]) * future
        target_centered = (target - target_mean[:, None]) * future
        prediction_var = prediction_centered.square().sum(1) / per_case_count
        target_var = target_centered.square().sum(1) / per_case_count
        covariance = (prediction_centered * target_centered).sum(1) / per_case_count
        valid = target_var > 1.0e-6
        correlations = covariance / (prediction_var * target_var).clamp_min(1.0e-8).sqrt()
        amplitude_ratios = prediction_var.clamp_min(1.0e-8).sqrt() / target_var.clamp_min(1.0e-8).sqrt()
        correlation_sum += float((correlations * valid).sum().cpu())
        amplitude_ratio_sum += float((amplitude_ratios * valid).sum().cpu())
        amplitude_mae_sum += float(
            ((prediction_var.sqrt() - target_var.sqrt()).abs() * valid).sum().cpu()
        )
        shape_count += int(valid.sum().cpu())
        count += target.numel()
        future_count += int(future.sum().cpu())
        batches += 1
    return {
        "loss": loss_sum / max(batches, 1),
        "rmse": math.sqrt(model_sq / max(count, 1)),
        "baseline_rmse": math.sqrt(baseline_sq / max(count, 1)),
        "future_rmse": math.sqrt(model_future_sq / max(future_count, 1)),
        "baseline_future_rmse": math.sqrt(baseline_future_sq / max(future_count, 1)),
        "shape_correlation_mean": correlation_sum / max(shape_count, 1),
        "amplitude_ratio_mean": amplitude_ratio_sum / max(shape_count, 1),
        "amplitude_std_mae": amplitude_mae_sum / max(shape_count, 1),
    }


@torch.inference_mode()
def save_debug(model, loader, device, amp_dtype, destination: Path, epoch: int, max_cases: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    batch = move_batch(next(iter(loader)), device)
    with amp_context(device, amp_dtype):
        output = model(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )
    observed = batch["h_gr"].float().cpu().numpy()
    target = batch["clean_gr"].float().cpu().numpy()
    prediction = output["predicted_gr"].float().cpu().numpy()
    sigma = torch.exp(0.5 * output["log_variance"].float()).cpu().numpy()
    visible = batch["visible_mask"].float().cpu().numpy() > 0.5
    source_ids = batch.get("source_id")
    source_ids = (
        source_ids.cpu().numpy()
        if torch.is_tensor(source_ids)
        else np.zeros(len(observed), dtype=np.int64)
    )
    source_names = ("GR_h reel", "augmentation GR_h", "augmentation GR_syn")
    rows = min(max_cases, len(observed))
    figure, axes = plt.subplots(rows, 2, figsize=(18, max(3.0 * rows, 4.0)), squeeze=False)
    for row in range(rows):
        md = np.arange(observed.shape[1])
        anchor = max(int(visible[row].sum()) - 1, 0)
        future = md > anchor
        rmse = np.sqrt(np.mean((prediction[row, future] - target[row, future]) ** 2))
        baseline = np.sqrt(np.mean((observed[row, future] - target[row, future]) ** 2))
        axes[row, 0].plot(md, observed[row], color="0.65", lw=0.7, label="GR_h entree")
        axes[row, 0].plot(md, target[row], color="black", lw=1.3, label="GR_syn clair")
        axes[row, 0].plot(md, prediction[row], color="#d1495b", lw=1.0, label="GR_syn predit")
        axes[row, 0].fill_between(
            md,
            prediction[row] - sigma[row],
            prediction[row] + sigma[row],
            color="#d1495b",
            alpha=0.12,
        )
        axes[row, 0].axvline(anchor, color="#2878b5", ls="--", lw=0.8)
        source = source_names[int(source_ids[row])] if 0 <= int(source_ids[row]) < 3 else "inconnu"
        axes[row, 0].set_title(
            f"{batch['well_id'][row]} | {source} | RMSE futur {baseline:.3f} -> {rmse:.3f}"
        )
        axes[row, 0].set_ylabel("GR robuste")
        axes[row, 0].legend(fontsize=7, ncol=3)
        axes[row, 1].plot(md, observed[row] - target[row], color="0.65", lw=0.7, label="entree-cible")
        axes[row, 1].plot(md, prediction[row] - target[row], color="#d1495b", lw=0.9, label="prediction-cible")
        axes[row, 1].axhline(0.0, color="black", lw=0.5)
        axes[row, 1].axvline(anchor, color="#2878b5", ls="--", lw=0.8)
        axes[row, 1].set_title("Residus GR")
        axes[row, 1].legend(fontsize=7)
        if row == rows - 1:
            axes[row, 0].set_xlabel("MD bin")
            axes[row, 1].set_xlabel("MD bin")
    figure.suptitle(f"Canonical signal denoiser | validation fixe | epoch {epoch}")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def save_checkpoint(path, model, optimizer, scheduler, epoch, metrics, model_config, loss_config):
    torch.save(
        {
            "state_dict": unwrap(model).state_dict(),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if args.amp == "off" or device.type != "cuda":
        amp_dtype = None
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16 if args.amp in ("auto", "bf16") else torch.float16
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    if args.max_train_wells:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells:
        validation_paths = validation_paths[: args.max_validation_wells]
    train_dataset = make_dataset(args, train_paths, True)
    validation_dataset = make_dataset(args, validation_paths, False)
    if not train_dataset.cases or not validation_dataset.cases:
        raise RuntimeError("OOF split contains no usable wells")
    workers = args.num_workers if args.num_workers >= 0 else min(12, max(1, (os.cpu_count() or 2) // 2))
    train_sampler = make_balanced_sampler(train_dataset, args.seed) if args.balanced_sampling else None
    train_loader = make_loader(
        train_dataset, args.batch_size, workers, args.prefetch_factor, True,
        device.type == "cuda", sampler=train_sampler,
    )
    validation_loader = make_loader(validation_dataset, args.batch_size, workers, args.prefetch_factor, False, device.type == "cuda")

    model_config = CanonicalSignalDenoiserConfig(
        channels=tuple(args.channels),
        degradation_dim=args.degradation_dim,
        degradation_local_channels=args.degradation_local_channels,
    )
    loss_config = CanonicalSignalLossConfig(
        signal_weight=args.signal_weight,
        uncertainty_weight=args.uncertainty_weight,
        derivative_weight=args.derivative_weight,
        multiscale_weight=args.multiscale_weight,
        identity_weight=args.identity_weight,
        shape_weight=args.shape_weight,
        amplitude_weight=args.amplitude_weight,
    )
    model = CanonicalSignalDenoiser(model_config).to(device)
    if args.init_checkpoint is not None:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        state_dict = initial["state_dict"] if "state_dict" in initial else initial
        model.load_state_dict(state_dict)
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)
    signal_parameters = [
        parameter
        for name, parameter in unwrap(model).named_parameters()
        if "signal_denoiser.log_variance_head" not in name
    ]
    optimizer = torch.optim.AdamW(signal_parameters, lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return max((epoch + 1) / max(args.warmup_epochs, 1), args.min_lr / args.lr)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return args.min_lr / args.lr + (1.0 - args.min_lr / args.lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    best = float("inf")
    print(
        f"device={device} train_wells={len(train_dataset.cases)} val_wells={len(validation_dataset.cases)} "
        f"train_examples={len(train_dataset)} batch={args.batch_size} target=Typewell(TVT_true) "
        f"real_aug_p={args.real_augmented_probability:.2f} real_tool_p={args.real_tool_probability:.2f} "
        f"balanced={args.balanced_sampling} anchor_dropout={args.anchor_dropout_probability:.2f} "
        f"shape_w={args.shape_weight:.3f} amplitude_w={args.amplitude_weight:.3f}",
        flush=True,
    )
    if args.init_checkpoint is not None:
        print(f"init_checkpoint={args.init_checkpoint}", flush=True)
    for epoch in range(args.epochs):
        started = time.perf_counter()
        train_dataset.set_epoch(epoch)
        model.train()
        running = 0.0
        batches = 0
        for raw in train_loader:
            batch = move_batch(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, amp_dtype):
                loss, _, _ = forward_objective(
                    model, batch, loss_config, args.identity_batch_size,
                    anchor_dropout_probability=args.anchor_dropout_probability,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())
            batches += 1
        metrics = evaluate(model, validation_loader, device, amp_dtype, loss_config)
        scheduler.step()
        elapsed = time.perf_counter() - started
        print(
            f"[epoch {epoch + 1:03d}/{args.epochs}] train={running / max(batches, 1):.5f} "
            f"val={metrics['loss']:.5f} GR_RMSE={metrics['future_rmse']:.5f} "
            f"corr={metrics['shape_correlation_mean']:.4f} amp_mae={metrics['amplitude_std_mae']:.4f} "
            f"baseline={metrics['baseline_future_rmse']:.5f} lr={optimizer.param_groups[0]['lr']:.2e} "
            f"time={elapsed:.1f}s",
            flush=True,
        )
        save_checkpoint(args.out_dir / "last_model.pt", model, optimizer, scheduler, epoch + 1, metrics, model_config, loss_config)
        if metrics["future_rmse"] < best:
            best = metrics["future_rmse"]
            save_checkpoint(args.out_dir / "best_model.pt", model, optimizer, scheduler, epoch + 1, metrics, model_config, loss_config)
        if epoch == 0 or (epoch + 1) % args.debug_every == 0:
            save_debug(
                model,
                train_loader,
                device,
                amp_dtype,
                args.out_dir / "debug" / f"train_sources_epoch_{epoch + 1:03d}.png",
                epoch + 1,
                args.debug_cases,
            )
            save_debug(
                model,
                validation_loader,
                device,
                amp_dtype,
                args.out_dir / "debug" / f"validation_epoch_{epoch + 1:03d}.png",
                epoch + 1,
                args.debug_cases,
            )

    if args.uncertainty_calibration_epochs > 0:
        best_checkpoint = torch.load(args.out_dir / "best_model.pt", map_location="cpu", weights_only=False)
        unwrap(model).load_state_dict(best_checkpoint["state_dict"])
        for parameter in unwrap(model).parameters():
            parameter.requires_grad_(False)
        variance_parameters = list(unwrap(model).signal_denoiser.log_variance_head.parameters())
        for parameter in variance_parameters:
            parameter.requires_grad_(True)
        uncertainty_optimizer = torch.optim.AdamW(
            variance_parameters, lr=args.uncertainty_lr, weight_decay=0.0
        )
        uncertainty_config = CanonicalSignalLossConfig(
            signal_weight=0.0,
            uncertainty_weight=1.0,
            derivative_weight=0.0,
            multiscale_weight=0.0,
            identity_weight=0.0,
            shape_weight=0.0,
            amplitude_weight=0.0,
        )
        best_calibration = float("inf")
        print(
            f"[uncertainty] reload_signal_epoch={best_checkpoint['epoch']} "
            f"epochs={args.uncertainty_calibration_epochs} lr={args.uncertainty_lr:.2e}",
            flush=True,
        )
        for calibration_epoch in range(args.uncertainty_calibration_epochs):
            train_dataset.set_epoch(args.epochs + calibration_epoch)
            model.train()
            running = 0.0
            batches = 0
            for raw in train_loader:
                batch = move_batch(raw, device)
                uncertainty_optimizer.zero_grad(set_to_none=True)
                with amp_context(device, amp_dtype):
                    loss, _, _ = forward_objective(
                        model, batch, uncertainty_config, 0,
                        anchor_dropout_probability=0.0,
                    )
                scaler.scale(loss).backward()
                scaler.step(uncertainty_optimizer)
                scaler.update()
                running += float(loss.detach().cpu())
                batches += 1
            metrics = evaluate(model, validation_loader, device, amp_dtype, uncertainty_config)
            calibration_loss = float(metrics["loss"])
            print(
                f"[uncertainty {calibration_epoch + 1:03d}/{args.uncertainty_calibration_epochs}] "
                f"train={running / max(batches, 1):.5f} val={calibration_loss:.5f} "
                f"GR_RMSE={metrics['future_rmse']:.5f}",
                flush=True,
            )
            save_checkpoint(
                args.out_dir / "last_calibrated_model.pt", model, uncertainty_optimizer,
                None, calibration_epoch + 1, metrics, model_config, uncertainty_config,
            )
            if calibration_loss < best_calibration:
                best_calibration = calibration_loss
                save_checkpoint(
                    args.out_dir / "best_calibrated_model.pt", model, uncertainty_optimizer,
                    None, calibration_epoch + 1, metrics, model_config, uncertainty_config,
                )
        save_debug(
            model,
            validation_loader,
            device,
            amp_dtype,
            args.out_dir / "debug" / "validation_uncertainty_calibrated.png",
            int(best_checkpoint["epoch"]),
            args.debug_cases,
        )


if __name__ == "__main__":
    main()
