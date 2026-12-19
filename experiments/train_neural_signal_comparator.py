#!/usr/bin/env python3
"""Pre-train the general signal comparator on dynamic Typewell scenarios."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.neural_signal_comparator import (
    GpuSyntheticSignalPairBatcher,
    NeuralSignalComparator,
    SignalComparatorConfig,
    SyntheticSignalPairDataset,
    pairwise_ranking_loss,
)
from models.synthetic_typewell_scenarios import load_scenario_bank


def shifted_pair(pair: torch.Tensor, amount: int) -> torch.Tensor:
    """Shift only the signal channel and keep the validity mask aligned."""
    shifted = pair.clone()
    signal = torch.roll(pair[:, 0], shifts=int(amount), dims=-1)
    if amount > 0:
        signal[:, :amount] = pair[:, 0, :1]
    elif amount < 0:
        signal[:, amount:] = pair[:, 0, -1:]
    shifted[:, 0] = signal
    return shifted


def identity_shift_loss(
    model: NeuralSignalComparator,
    x: torch.Tensor,
    *,
    shifts: tuple[int, ...],
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    identity_score = model(x, x)["score"]
    losses = []
    margins = []
    for shift in shifts:
        if shift == 0:
            continue
        shifted = shifted_pair(x, int(shift))
        shifted_score = model(x, shifted)["score"]
        losses.append(pairwise_ranking_loss(identity_score, shifted_score, margin=float(margin)))
        margins.append(identity_score.detach() - shifted_score.detach())
    if not losses:
        zero = torch.zeros((), device=x.device, dtype=x.dtype)
        return zero, zero
    return torch.stack(losses).mean(), torch.cat(margins).mean()


def load_typewells(directory: Path, limit: int | None, seed: int) -> list[np.ndarray]:
    paths = sorted(directory.glob("*.npz"))
    rng = np.random.default_rng(seed)
    if limit is not None:
        paths = [paths[i] for i in rng.choice(len(paths), min(limit, len(paths)), replace=False)]
    result = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            values = np.asarray(archive["t_GR"], dtype=np.float32)
        if len(values) >= 32 and np.isfinite(values).all():
            result.append(values)
    if not result:
        raise RuntimeError(f"no usable Typewell found in {directory}")
    return result


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    train: bool,
    identity_shift_weight: float,
    identity_shift_margin: float,
    identity_shifts: tuple[int, ...],
) -> dict[str, float]:
    model.train(train)
    total_loss = total_gap = total_identity_margin = total = 0.0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        positive = batch["y_positive"].to(device, non_blocking=True)
        negative = batch["y_negative"].to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            positive_score = model(x, positive)["score"]
            negative_score = model(x, negative)["score"]
            loss = pairwise_ranking_loss(positive_score, negative_score)
            identity_margin = torch.zeros((), device=device)
            if float(identity_shift_weight) > 0.0:
                shift_loss, identity_margin = identity_shift_loss(
                    model,
                    x,
                    shifts=identity_shifts,
                    margin=float(identity_shift_margin),
                )
                loss = loss + float(identity_shift_weight) * shift_loss
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        count = x.shape[0]
        total_loss += float(loss.detach()) * count
        total_gap += float((positive_score.detach() - negative_score.detach()).mean()) * count
        total_identity_margin += float(identity_margin.detach()) * count
        total += count
    return {
        "loss": total_loss / max(total, 1),
        "score_gap": total_gap / max(total, 1),
        "identity_shift_margin": total_identity_margin / max(total, 1),
    }


def run_epoch_gpu(
    model,
    batcher: GpuSyntheticSignalPairBatcher,
    optimizer,
    batch_size: int,
    steps: int,
    train: bool,
    amp_dtype: torch.dtype | None,
    identity_shift_weight: float,
    identity_shift_margin: float,
    identity_shifts: tuple[int, ...],
) -> dict[str, float]:
    model.train(train)
    metric_dtype = torch.float32
    total_loss = torch.zeros((), device=batcher.device, dtype=metric_dtype)
    total_gap = torch.zeros_like(total_loss)
    total_identity_margin = torch.zeros_like(total_loss)
    total = 0
    for _ in range(int(steps)):
        batch = batcher.sample(int(batch_size))
        x = batch["x"]
        positive = batch["y_positive"]
        negative = batch["y_negative"]
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                positive_score = model(x, positive)["score"]
                negative_score = model(x, negative)["score"]
                loss = pairwise_ranking_loss(positive_score, negative_score)
                identity_margin = torch.zeros((), device=x.device)
                if float(identity_shift_weight) > 0.0:
                    shift_loss, identity_margin = identity_shift_loss(
                        model,
                        x,
                        shifts=identity_shifts,
                        margin=float(identity_shift_margin),
                    )
                    loss = loss + float(identity_shift_weight) * shift_loss
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        count = x.shape[0]
        total_loss += loss.detach().to(metric_dtype) * count
        total_gap += (positive_score.detach() - negative_score.detach()).mean().to(metric_dtype) * count
        total_identity_margin += identity_margin.detach().to(metric_dtype) * count
        total += count
    return {
        "loss": float(total_loss / max(total, 1)),
        "score_gap": float(total_gap / max(total, 1)),
        "identity_shift_margin": float(total_identity_margin / max(total, 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--typewell-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--scenario-bank", type=Path, default=Path("data/scenarios/typewell_pretrain_scenarios_v5.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/neural_signal_comparator_pretrain"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--window-points", type=int, default=256)
    parser.add_argument("--window-length-ft", type=float, default=256.0)
    parser.add_argument("--max-typewells", type=int, default=128)
    parser.add_argument("--generator-backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="off")
    parser.add_argument("--identity-shift-weight", type=float, default=0.0)
    parser.add_argument("--identity-shift-margin", type=float, default=0.2)
    parser.add_argument("--identity-shifts", nargs="*", type=int, default=(-4, 4))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank = load_scenario_bank(args.scenario_bank)
    typewells = load_typewells(args.typewell_dir, args.max_typewells, args.seed)
    if len(typewells) < 2:
        raise RuntimeError("at least two Typewells are required for a grouped validation split")
    split = max(1, int(round(0.8 * len(typewells))))
    split = min(split, len(typewells) - 1)
    train_loader = val_loader = None
    train_batcher = val_batcher = None
    if args.generator_backend == "gpu":
        if device.type != "cuda":
            raise RuntimeError("--generator-backend gpu requires a CUDA device")
        train_batcher = GpuSyntheticSignalPairBatcher(
            typewells[:split], bank, args.window_points, args.window_length_ft, device, args.seed
        )
        val_batcher = GpuSyntheticSignalPairBatcher(
            typewells[split:], bank, args.window_points, args.window_length_ft, device, args.seed + 99991
        )
    else:
        train_ds = SyntheticSignalPairDataset(typewells[:split], bank, args.steps_per_epoch * args.batch_size, args.window_points, args.window_length_ft, args.seed)
        val_ds = SyntheticSignalPairDataset(typewells[split:], bank, max(args.batch_size, args.steps_per_epoch // 4 * args.batch_size), args.window_points, args.window_length_ft, args.seed + 99991)
        loader_kwargs = dict(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
    model = NeuralSignalComparator(SignalComparatorConfig()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    amp_dtype = None
    if args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_started = time.perf_counter()
        if args.generator_backend == "gpu":
            assert train_batcher is not None and val_batcher is not None
            train_metrics = run_epoch_gpu(
                model,
                train_batcher,
                optimizer,
                args.batch_size,
                args.steps_per_epoch,
                True,
                amp_dtype,
                float(args.identity_shift_weight),
                float(args.identity_shift_margin),
                tuple(int(value) for value in args.identity_shifts),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - train_started
            val_started = time.perf_counter()
            with torch.no_grad():
                val_steps = max(1, args.steps_per_epoch // 4)
                val_metrics = run_epoch_gpu(
                    model,
                    val_batcher,
                    optimizer,
                    args.batch_size,
                    val_steps,
                    False,
                    amp_dtype,
                    float(args.identity_shift_weight),
                    float(args.identity_shift_margin),
                    tuple(int(value) for value in args.identity_shifts),
                )
        else:
            assert train_loader is not None and val_loader is not None
            train_metrics = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                True,
                float(args.identity_shift_weight),
                float(args.identity_shift_margin),
                tuple(int(value) for value in args.identity_shifts),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - train_started
            val_started = time.perf_counter()
            with torch.no_grad():
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    optimizer,
                    device,
                    False,
                    float(args.identity_shift_weight),
                    float(args.identity_shift_margin),
                    tuple(int(value) for value in args.identity_shifts),
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_seconds = time.perf_counter() - val_started
        record = {
            "epoch": epoch,
            "device": str(device),
            "train": train_metrics,
            "val": val_metrics,
            "timing": {
                "train_seconds": train_seconds,
                "validation_seconds": val_seconds,
                "checkpoint_seconds": 0.0,
            },
        }
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            checkpoint_started = time.perf_counter()
            torch.save({"model": model.state_dict(), "config": vars(args), "val": val_metrics}, args.out_dir / "best_signal_comparator.pt")
            record["timing"]["checkpoint_seconds"] = time.perf_counter() - checkpoint_started
        with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
