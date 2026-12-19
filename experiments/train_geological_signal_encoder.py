#!/usr/bin/env python3
"""Pre-train the dual-domain geological GR encoder on synthetic Typewell views."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geological_encoder_pretraining import (  # noqa: E402
    GeologicalEncoderLossConfig,
    GeologicalEncoderPretrainer,
    GpuGeologicalEncoderBatcher,
    geological_encoder_loss,
)
from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.synthetic_typewell_scenarios import load_scenario_bank  # noqa: E402
from experiments.geological_encoder_debug import save_geological_encoder_debug  # noqa: E402


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int32)

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[value] != value:
            parent = int(self.parent[value])
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[right] = left

    def labels(self) -> np.ndarray:
        roots = np.asarray([self.find(index) for index in range(len(self.parent))])
        return np.unique(roots, return_inverse=True)[1]


def _finite_unique_curve(tvt: np.ndarray, gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(tvt) & np.isfinite(gr)
    tvt = np.asarray(tvt[valid], dtype=np.float64)
    gr = np.asarray(gr[valid], dtype=np.float64)
    order = np.argsort(tvt, kind="stable")
    tvt, gr = tvt[order], gr[order]
    tvt, index = np.unique(tvt, return_index=True)
    return tvt, gr[index]


def typewell_family_labels(
    tvt_curves: list[np.ndarray],
    gr_curves: list[np.ndarray],
    *,
    grid_step_ft: float = 1.0,
    minimum_overlap_ft: float = 384.0,
    minimum_correlation: float = 0.99,
) -> np.ndarray:
    lower = math.floor(min(float(curve[0]) for curve in tvt_curves) / grid_step_ft) * grid_step_ft
    upper = math.ceil(max(float(curve[-1]) for curve in tvt_curves) / grid_step_ft) * grid_step_ft
    grid = np.arange(lower, upper + 0.5 * grid_step_ft, grid_step_ft)
    values = np.zeros((len(tvt_curves), len(grid)), dtype=np.float64)
    valid = np.zeros_like(values)
    for index, (tvt, gr) in enumerate(zip(tvt_curves, gr_curves)):
        inside = (grid >= tvt[0]) & (grid <= tvt[-1])
        values[index, inside] = np.interp(grid[inside], tvt, gr)
        valid[index, inside] = 1.0
    overlap = valid @ valid.T
    sum_left = values @ valid.T
    sum_right = sum_left.T
    square_left = (values * values) @ valid.T
    square_right = square_left.T
    product = values @ values.T
    denominator = np.maximum(overlap, 1.0)
    covariance = product - sum_left * sum_right / denominator
    variance_left = square_left - sum_left * sum_left / denominator
    variance_right = square_right - sum_right * sum_right / denominator
    correlation = covariance / np.sqrt(np.maximum(variance_left * variance_right, 1.0e-8))
    related = (
        (overlap * grid_step_ft >= minimum_overlap_ft)
        & (correlation >= minimum_correlation)
    )
    union = _UnionFind(len(tvt_curves))
    left, right = np.nonzero(np.triu(related, k=1))
    for left_index, right_index in zip(left, right):
        union.union(int(left_index), int(right_index))
    return union.labels()


def load_grouped_typewells(
    directory: Path,
    validation_fraction: float,
    limit: int | None,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, int]]:
    tvt_curves: list[np.ndarray] = []
    gr_curves: list[np.ndarray] = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            tvt, gr = _finite_unique_curve(archive["t_TVT"], archive["t_GR"])
        if len(gr) < 32:
            continue
        tvt_curves.append(tvt)
        gr_curves.append(gr.astype(np.float32))
    labels = typewell_family_labels(tvt_curves, gr_curves)
    families = np.unique(labels)
    rng = np.random.default_rng(seed)
    families = families[rng.permutation(len(families))]
    validation_family_count = max(1, int(round(len(families) * validation_fraction)))
    validation_family_count = min(validation_family_count, len(families) - 1)
    validation_families = set(families[-validation_family_count:].tolist())
    train = [gr for gr, label in zip(gr_curves, labels) if int(label) not in validation_families]
    validation = [gr for gr, label in zip(gr_curves, labels) if int(label) in validation_families]
    rng.shuffle(train)
    rng.shuffle(validation)
    if limit is not None:
        validation_limit = max(1, int(round(int(limit) * validation_fraction)))
        train_limit = max(1, int(limit) - validation_limit)
        train = train[:train_limit]
        validation = validation[:validation_limit]
    if not train or not validation:
        raise RuntimeError("family-grouped train and validation sets must both be non-empty")
    return train, validation, {
        "files": len(tvt_curves),
        "families": len(families),
        "train_families": len(families) - validation_family_count,
        "validation_families": validation_family_count,
        "train_curves": len(train),
        "validation_curves": len(validation),
    }


def offset_factor(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if epoch <= warmup_epochs:
        return 0.0
    return min(1.0, (epoch - warmup_epochs) / max(ramp_epochs, 1))


def learning_rate_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max((step + 1) / max(warmup_steps, 1), 1.0e-3)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def run_phase(
    model: GeologicalEncoderPretrainer,
    batcher: GpuGeologicalEncoderBatcher,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None,
    loss_config: GeologicalEncoderLossConfig,
    *,
    batch_size: int,
    steps: int,
    train: bool,
    amp_dtype: torch.dtype | None,
    current_offset_factor: float,
) -> dict[str, float]:
    model.train(train)
    totals: dict[str, torch.Tensor] = {}
    samples = 0
    for _ in range(int(steps)):
        batch = batcher.sample_encoder_batch(batch_size)
        with torch.set_grad_enabled(train):
            with torch.autocast(
                device_type=batcher.device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                output = model(batch)
                loss, metrics = geological_encoder_loss(
                    batch, output, loss_config, offset_factor=current_offset_factor
                )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        for name, value in metrics.items():
            if name not in totals:
                totals[name] = torch.zeros((), device=batcher.device, dtype=torch.float32)
            totals[name] += value.to(torch.float32) * batch_size
        samples += batch_size
    return {name: float(value / max(samples, 1)) for name, value in totals.items()}


def checkpoint_payload(
    model: GeologicalEncoderPretrainer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
    encoder_config: GeologicalSignalEncoderConfig,
    loss_config: GeologicalEncoderLossConfig,
    validation: dict[str, float],
) -> dict[str, object]:
    return {
        "epoch": epoch,
        "encoder": model.encoder.state_dict(),
        "readout": model.readout.state_dict(),
        "optimizer": optimizer.state_dict(),
        "encoder_config": asdict(encoder_config),
        "loss_config": asdict(loss_config),
        "run_config": vars(args),
        "validation": validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typewell-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--scenario-bank", type=Path, default=Path("data/scenarios/typewell_pretrain_scenarios_v5.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/geological_signal_encoder_pretrain"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps-per-epoch", type=int, default=256)
    parser.add_argument("--validation-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--window-points", type=int, default=256)
    parser.add_argument("--window-length-ft", type=float, default=256.0)
    parser.add_argument("--max-typewells", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--offset-ft", nargs="+", type=float, default=(-8.0, -4.0, 4.0, 8.0))
    parser.add_argument("--offset-warmup-epochs", type=int, default=8)
    parser.add_argument("--offset-ramp-epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--warmup-epochs", type=float, default=2.0)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--debug-every", type=int, default=1)
    parser.add_argument("--debug-examples", type=int, default=4)
    args = parser.parse_args()

    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation-fraction must be between zero and one")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    if device.type != "cuda":
        raise RuntimeError("the current vectorized pretrainer requires CUDA")
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_typewells, validation_typewells, inventory = load_grouped_typewells(
        args.typewell_dir,
        args.validation_fraction,
        args.max_typewells,
        args.seed,
    )
    bank = load_scenario_bank(args.scenario_bank)
    train_batcher = GpuGeologicalEncoderBatcher(
        train_typewells,
        bank,
        args.window_points,
        args.window_length_ft,
        device,
        args.seed,
        offset_ft=tuple(args.offset_ft),
    )
    validation_batcher = GpuGeologicalEncoderBatcher(
        validation_typewells,
        bank,
        args.window_points,
        args.window_length_ft,
        device,
        args.seed + 99991,
        offset_ft=tuple(args.offset_ft),
    )
    fixed_validation_state = validation_batcher.generator.get_state()
    debug_batch = validation_batcher.sample_encoder_batch(max(1, args.debug_examples))
    validation_batcher.generator.set_state(fixed_validation_state)

    encoder_config = GeologicalSignalEncoderConfig(
        sample_spacing_ft=args.window_length_ft / max(args.window_points - 1, 1)
    )
    loss_config = GeologicalEncoderLossConfig()
    model = GeologicalEncoderPretrainer(GeologicalSignalEncoder(encoder_config)).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.learning_rate},
            {"params": model.readout.parameters(), "lr": 2.0 * args.learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * args.steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_factor(step, total_steps, warmup_steps),
    )
    amp_dtype = None if args.amp == "off" else torch.bfloat16 if args.amp == "bf16" else torch.float16
    best_loss = float("inf")
    best_order = -float("inf")
    run_configuration = {
        "arguments": vars(args),
        "inventory": inventory,
        "train_typewells": len(train_typewells),
        "validation_typewells": len(validation_typewells),
        "encoder_config": asdict(encoder_config),
        "loss_config": asdict(loss_config),
    }
    with (args.out_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_configuration, handle, indent=2, default=str)
    print(
        f"device={device} files={inventory['files']} families={inventory['families']} "
        f"train_families={inventory['train_families']} validation_families={inventory['validation_families']} "
        f"train_curves={len(train_typewells)} validation_curves={len(validation_typewells)} "
        f"parameters={sum(p.numel() for p in model.parameters())}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        factor = offset_factor(epoch, args.offset_warmup_epochs, args.offset_ramp_epochs)
        torch.cuda.reset_peak_memory_stats(device)
        train_started = time.perf_counter()
        train_metrics = run_phase(
            model,
            train_batcher,
            optimizer,
            scheduler,
            loss_config,
            batch_size=args.batch_size,
            steps=args.steps_per_epoch,
            train=True,
            amp_dtype=amp_dtype,
            current_offset_factor=factor,
        )
        torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - train_started
        validation_batcher.generator.set_state(fixed_validation_state)
        validation_started = time.perf_counter()
        with torch.no_grad():
            validation_metrics = run_phase(
                model,
                validation_batcher,
                optimizer,
                None,
                loss_config,
                batch_size=args.batch_size,
                steps=args.validation_steps,
                train=False,
                amp_dtype=amp_dtype,
                current_offset_factor=factor,
            )
        torch.cuda.synchronize(device)
        validation_seconds = time.perf_counter() - validation_started
        record = {
            "epoch": epoch,
            "offset_factor": factor,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": validation_metrics,
            "timing": {
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
            },
            "peak_cuda_memory_mb": float(
                torch.cuda.max_memory_allocated(device) / (1024.0**2)
            ),
        }
        debug_metrics = None
        if args.debug_every > 0 and (epoch == 1 or epoch % args.debug_every == 0):
            debug_metrics = save_geological_encoder_debug(
                model,
                debug_batch,
                args.out_dir / "debug",
                epoch,
                factor,
                args.debug_examples,
            )
            record["debug"] = debug_metrics
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"epoch={epoch:03d} phase_offset={factor:.2f} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={validation_metrics['loss']:.4f} "
            f"val_order={validation_metrics['offset_accuracy']:.4f} "
            f"val_recon_rmse={validation_metrics['reconstruction_rmse']:.4f} "
            f"time={train_seconds:.1f}+{validation_seconds:.1f}s "
            + (
                f"debug_order={debug_metrics['offset_order_rate']:.3f} "
                f"debug_rank={debug_metrics['effective_rank']:.1f} "
                f"debug_warnings={','.join(debug_metrics['warnings']) if debug_metrics['warnings'] else 'none'}"
                if debug_metrics is not None
                else ""
            )
            + f" peak_vram={record['peak_cuda_memory_mb']:.0f}MiB",
            flush=True,
        )
        payload = checkpoint_payload(
            model, optimizer, epoch, args, encoder_config, loss_config, validation_metrics
        )
        torch.save(payload, args.out_dir / "last.pt")
        if factor >= 1.0 and validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            torch.save(payload, args.out_dir / "best_loss.pt")
        if validation_metrics["offset_accuracy"] > best_order:
            best_order = validation_metrics["offset_accuracy"]
            torch.save(payload, args.out_dir / "best_order.pt")
if __name__ == "__main__":
    main()
