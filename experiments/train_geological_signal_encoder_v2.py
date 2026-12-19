#!/usr/bin/env python3
"""Train the candidate-conditioned geological encoder with hybrid CPU/GPU input."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geological_encoder_debug import save_geological_encoder_debug  # noqa: E402
from experiments.train_geological_signal_encoder import (  # noqa: E402
    learning_rate_factor,
    load_grouped_typewells,
)
from models.geological_encoder_hybrid_data import (  # noqa: E402
    CpuGeologicalBatchStream,
    build_cached_geological_batches,
    build_geological_batch_loader,
)
from models.geological_encoder_pretraining import GpuGeologicalEncoderBatcher  # noqa: E402
from models.geological_encoder_pretraining_v2 import (  # noqa: E402
    CandidateConditionedGeologicalPretrainer,
    GeologicalEncoderV2LossConfig,
    geological_encoder_v2_loss,
)
from models.geological_encoder_pretraining_v3 import (  # noqa: E402
    GeologicalEncoderV3LossConfig,
    SparseIdentityGeologicalPretrainer,
    geological_encoder_v3_loss,
)
from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.synthetic_typewell_scenarios import FAMILY_NAMES, load_scenario_bank  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typewell-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--scenario-bank",
        type=Path,
        default=Path("data/scenarios/typewell_pretrain_scenarios_v5.npz"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/geological_encoder_v2"))
    parser.add_argument("--architecture", choices=("v2", "v3"), default="v2")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--steps-per-epoch", type=int, default=256)
    parser.add_argument("--validation-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--window-points", type=int, default=256)
    parser.add_argument("--window-length-ft", type=float, default=256.0)
    parser.add_argument("--max-typewells", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--offset-ft", nargs="+", type=float, default=(-8.0, -4.0, 4.0, 8.0))
    parser.add_argument("--train-offset-count", type=int, default=2)
    parser.add_argument("--hard-family-fraction", type=float, default=0.0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--debug-every", type=int, default=1)
    parser.add_argument("--debug-examples", type=int, default=4)
    return parser.parse_args()


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: value.to(device, non_blocking=True)
        for name, value in batch.items()
    }


def slice_batch(batch: dict[str, torch.Tensor], count: int) -> dict[str, torch.Tensor]:
    batch_size = int(batch["horizontal"].shape[0])
    return {
        name: value[:count]
        if value.ndim > 0 and value.shape[0] == batch_size
        else value
        for name, value in batch.items()
    }


def run_phase(
    model,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    loss_config: GeologicalEncoderV2LossConfig,
    *,
    device: torch.device,
    steps: int,
    train: bool,
    amp_dtype: torch.dtype | None,
    grad_clip: float,
    loss_function=geological_encoder_v2_loss,
    encoder_frozen: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    model.train(train)
    if encoder_frozen:
        model.encoder.eval()
    iterator = iter(loader)
    totals: dict[str, torch.Tensor] = {}
    samples = 0
    data_wait_seconds = 0.0
    transfer_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    forward_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    backward_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    phase_started = time.perf_counter()
    for _ in range(int(steps)):
        data_started = time.perf_counter()
        cpu_batch = next(iterator)
        data_wait_seconds += time.perf_counter() - data_started
        if device.type == "cuda":
            transfer_start = torch.cuda.Event(enable_timing=True)
            transfer_end = torch.cuda.Event(enable_timing=True)
            forward_start = torch.cuda.Event(enable_timing=True)
            forward_end = torch.cuda.Event(enable_timing=True)
            transfer_start.record()
        batch = move_batch(cpu_batch, device)
        if device.type == "cuda":
            transfer_end.record()
            forward_start.record()
        with torch.set_grad_enabled(train):
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                output = model(batch)
                loss, metrics = loss_function(batch, output, loss_config)
            if device.type == "cuda":
                forward_end.record()
                forward_events.append((forward_start, forward_end))
            if train:
                if device.type == "cuda":
                    backward_start = torch.cuda.Event(enable_timing=True)
                    backward_end = torch.cuda.Event(enable_timing=True)
                    backward_start.record()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if device.type == "cuda":
                    backward_end.record()
                    backward_events.append((backward_start, backward_end))
        if device.type == "cuda":
            transfer_events.append((transfer_start, transfer_end))
        batch_size = int(batch["horizontal"].shape[0])
        for name, value in metrics.items():
            totals.setdefault(name, torch.zeros((), device=device, dtype=torch.float32))
            totals[name] += value.to(torch.float32) * batch_size
        samples += batch_size
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - phase_started
    transfer_seconds = (
        sum(start.elapsed_time(end) for start, end in transfer_events) / 1000.0
        if transfer_events else 0.0
    )
    forward_seconds = (
        sum(start.elapsed_time(end) for start, end in forward_events) / 1000.0
        if forward_events else elapsed - data_wait_seconds
    )
    backward_seconds = (
        sum(start.elapsed_time(end) for start, end in backward_events) / 1000.0
        if backward_events else 0.0
    )
    metrics = {name: float(value / max(samples, 1)) for name, value in totals.items()}
    timing = {
        "wall_seconds": elapsed,
        "data_wait_seconds": data_wait_seconds,
        "h2d_seconds": transfer_seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "gpu_compute_seconds": forward_seconds + backward_seconds,
        "examples_per_second": samples / max(elapsed, 1.0e-8),
    }
    return metrics, timing


def checkpoint_payload(model, optimizer, epoch, args, encoder_config, loss_config, validation):
    return {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "encoder": model.encoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "encoder_config": asdict(encoder_config),
        "loss_config": asdict(loss_config),
        "run_config": vars(args),
        "validation": validation,
    }


def hard_family_sampling_probabilities(fraction: float) -> tuple[float, ...] | None:
    fraction = float(fraction)
    if fraction <= 0.0:
        return None
    if not 0.0 < fraction < 1.0:
        raise ValueError("--hard-family-fraction must be in ]0, 1[")
    hard = {"stable", "plateau", "boundary", "layer_exit_return"}
    hard_count = sum(name in hard for name in FAMILY_NAMES)
    other_count = len(FAMILY_NAMES) - hard_count
    return tuple(
        fraction / hard_count if name in hard else (1.0 - fraction) / other_count
        for name in FAMILY_NAMES
    )


def main() -> None:
    args = parse_args()
    if args.train_offset_count < 1:
        raise ValueError("--train-offset-count must be at least one for conditional matching")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_typewells, validation_typewells, inventory = load_grouped_typewells(
        args.typewell_dir, args.validation_fraction, args.max_typewells, args.seed
    )
    bank = load_scenario_bank(args.scenario_bank)
    family_sampling = hard_family_sampling_probabilities(args.hard_family_fraction)
    train_stream = CpuGeologicalBatchStream(
        train_typewells,
        bank,
        batch_size=args.batch_size,
        window_points=args.window_points,
        window_length_ft=args.window_length_ft,
        offset_ft=tuple(args.offset_ft),
        offset_count=args.train_offset_count,
        seed=args.seed,
        family_sampling_probabilities=family_sampling,
    )
    validation_batches = build_cached_geological_batches(
        validation_typewells,
        bank,
        batches=args.validation_steps,
        batch_size=args.batch_size,
        window_points=args.window_points,
        window_length_ft=args.window_length_ft,
        offset_ft=tuple(args.offset_ft),
        offset_count=len(args.offset_ft),
        seed=args.seed + 99_991,
        pin_memory=device.type == "cuda",
    )
    train_loader = build_geological_batch_loader(
        train_stream,
        workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=device.type == "cuda",
    )
    debug_renderer = GpuGeologicalEncoderBatcher(
        validation_typewells,
        bank,
        args.window_points,
        args.window_length_ft,
        "cpu",
        args.seed + 199_981,
        offset_ft=tuple(args.offset_ft),
    )
    debug_batch = move_batch(
        debug_renderer.sample_encoder_batch(
            max(1, args.debug_examples), offset_count=len(args.offset_ft)
        ),
        device,
    )
    encoder_config = GeologicalSignalEncoderConfig(
        sample_spacing_ft=args.window_length_ft / max(args.window_points - 1, 1)
    )
    if args.architecture == "v3":
        loss_config = GeologicalEncoderV3LossConfig()
        loss_function = geological_encoder_v3_loss
        model = SparseIdentityGeologicalPretrainer(
            GeologicalSignalEncoder(encoder_config)
        ).to(device)
    else:
        loss_config = GeologicalEncoderV2LossConfig()
        loss_function = geological_encoder_v2_loss
        model = CandidateConditionedGeologicalPretrainer(
            GeologicalSignalEncoder(encoder_config)
        ).to(device)
    if args.init_checkpoint is not None:
        initialization = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=False
        )
        model.encoder.load_state_dict(initialization["encoder"])
        source_temperature = initialization.get("model", {}).get("log_temperature")
        if source_temperature is not None:
            model.log_temperature.data.copy_(source_temperature.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * args.steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_factor(step, total_steps, warmup_steps),
    )
    amp_dtype = (
        None
        if args.amp == "off"
        else torch.bfloat16
        if args.amp == "bf16"
        else torch.float16
    )
    configuration = {
        "arguments": vars(args),
        "inventory": inventory,
        "encoder_config": asdict(encoder_config),
        "loss_config": asdict(loss_config),
    }
    (args.out_dir / "run_config.json").write_text(
        json.dumps(configuration, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"device={device} train_curves={len(train_typewells)} "
        f"validation_curves={len(validation_typewells)} workers={args.num_workers} "
        f"batch={args.batch_size} train_offsets={args.train_offset_count} "
        f"architecture={args.architecture} hard_fraction={args.hard_family_fraction:.2f} "
        f"parameters={sum(parameter.numel() for parameter in model.parameters())}",
        flush=True,
    )
    best_loss = float("inf")
    best_ranking = -float("inf")
    best_operational = -float("inf")
    for epoch in range(1, args.epochs + 1):
        train_stream.set_epoch(epoch)
        encoder_frozen = epoch <= args.freeze_encoder_epochs
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(not encoder_frozen)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics, train_timing = run_phase(
            model,
            train_loader,
            optimizer,
            scheduler,
            loss_config,
            device=device,
            steps=args.steps_per_epoch,
            train=True,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
            loss_function=loss_function,
            encoder_frozen=encoder_frozen,
        )
        with torch.no_grad():
            validation_metrics, validation_timing = run_phase(
                model,
                validation_batches,
                optimizer,
                None,
                loss_config,
                device=device,
                steps=args.validation_steps,
                train=False,
                amp_dtype=amp_dtype,
                grad_clip=args.grad_clip,
                loss_function=loss_function,
                encoder_frozen=encoder_frozen,
            )
        debug_metrics = None
        debug_seconds = 0.0
        if args.debug_every > 0 and (epoch == 1 or epoch % args.debug_every == 0):
            debug_started = time.perf_counter()
            debug_metrics = save_geological_encoder_debug(
                model,
                slice_batch(debug_batch, args.debug_examples),
                args.out_dir / "debug",
                epoch,
                1.0,
                args.debug_examples,
            )
            debug_seconds = time.perf_counter() - debug_started
        checkpoint_started = time.perf_counter()
        payload = checkpoint_payload(
            model, optimizer, epoch, args, encoder_config, loss_config, validation_metrics
        )
        torch.save(payload, args.out_dir / "last.pt")
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            torch.save(payload, args.out_dir / "best_loss.pt")
        if validation_metrics["segment_accuracy"] > best_ranking:
            best_ranking = validation_metrics["segment_accuracy"]
            torch.save(payload, args.out_dir / "best_ranking.pt")
        operational_score = (
            validation_metrics["segment_accuracy"]
            + validation_metrics["local_accuracy"]
        )
        if operational_score > best_operational:
            best_operational = operational_score
            torch.save(payload, args.out_dir / "best_operational.pt")
        checkpoint_seconds = time.perf_counter() - checkpoint_started
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": validation_metrics,
            "timing": {
                "train": train_timing,
                "validation": validation_timing,
                "debug_seconds": debug_seconds,
                "checkpoint_seconds": checkpoint_seconds,
            },
            "peak_cuda_memory_mb": (
                float(torch.cuda.max_memory_allocated(device) / 1024**2)
                if device.type == "cuda" else None
            ),
            "debug": debug_metrics,
        }
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        extra_metrics = (
            f"degraded={validation_metrics['degraded_fraction']:.3f} "
            f"identity={validation_metrics['identity_fraction']:.3f} "
            f"soft={validation_metrics['soft_fraction']:.3f} "
            f"sparse={validation_metrics['sparse_fraction']:.3f} "
            f"support={validation_metrics['sparse_support']:.2f} "
            if args.architecture == "v3" else ""
        )
        print(
            f"epoch={epoch:03d} train={train_metrics['loss']:.4f} "
            f"val={validation_metrics['loss']:.4f} "
            f"segment_acc={validation_metrics['segment_accuracy']:.3f} "
            f"local_acc={validation_metrics['local_accuracy']:.3f} "
            f"recon={validation_metrics['reconstruction_rmse']:.3f} "
            + extra_metrics
            +
            f"throughput={train_timing['examples_per_second']:.1f}/s "
            f"data_wait={train_timing['data_wait_seconds']:.1f}s "
            f"gpu={train_timing['gpu_compute_seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
