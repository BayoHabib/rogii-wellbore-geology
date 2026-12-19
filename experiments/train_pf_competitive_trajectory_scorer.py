#!/usr/bin/env python3
"""Fine-tune the geological encoder on real competing PF trajectory banks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geological_signal_encoder import GeologicalSignalEncoder, GeologicalSignalEncoderConfig  # noqa: E402
from models.pf_competitive_bank_data import CachedPFCompetitiveDataset  # noqa: E402
from models.pf_competitive_trajectory_scorer import (  # noqa: E402
    PFCompetitiveLossConfig,
    PFCompetitiveTrajectoryScorer,
    PFSignalMatcherConfig,
    PFSignalMatcherLossConfig,
    PFSignalSetMatcher,
    pf_competitive_loss,
    pf_signal_matcher_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--architecture", choices=("legacy", "signal_set_v2"), default="signal_set_v2"
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-wells-per-worker", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=3.0e-4)
    parser.add_argument("--encoder-lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("none", "fp16", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--target-tau-ft", type=float, default=2.0)
    parser.add_argument("--hard-negative-gap-ft", type=float, default=5.0)
    parser.add_argument("--hard-negative-topk", type=int, default=8)
    return parser.parse_args()


def move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(
            device=device,
            dtype=torch.float32 if value.is_floating_point() else value.dtype,
            non_blocking=True,
        )
        for key, value in batch.items()
    }


def run_epoch(
    model, loader, optimizer, device, amp_dtype, loss_function, loss_config, train: bool
):
    model.train(train)
    totals: dict[str, float] = {}
    samples = 0
    for cpu_batch in loader:
        batch = move(cpu_batch, device)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model(batch)
            loss, metrics = loss_function(batch, output, loss_config)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        count = int(batch["horizontal"].shape[0])
        samples += count
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * count
    return {key: value / max(samples, 1) for key, value in totals.items()}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    encoder_config = GeologicalSignalEncoderConfig(**checkpoint["encoder_config"])
    encoder = GeologicalSignalEncoder(encoder_config)
    encoder.load_state_dict(checkpoint["encoder"])
    if args.architecture == "signal_set_v2":
        matcher_config = PFSignalMatcherConfig()
        model = PFSignalSetMatcher(encoder, matcher_config).to(device)
        loss_config = PFSignalMatcherLossConfig(
            target_tau_ft=args.target_tau_ft,
            hard_negative_gap_ft=args.hard_negative_gap_ft,
            hard_negative_topk=args.hard_negative_topk,
        )
        loss_function = pf_signal_matcher_loss
    else:
        matcher_config = None
        model = PFCompetitiveTrajectoryScorer(encoder).to(device)
        loss_config = PFCompetitiveLossConfig()
        loss_function = pf_competitive_loss
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_parameters, "lr": args.head_lr},
            {"params": encoder_parameters, "lr": args.encoder_lr},
        ], weight_decay=args.weight_decay,
    )
    train_data = CachedPFCompetitiveDataset(
        args.cache / "manifest.json", "train", shuffle_candidates=True,
        cache_wells=args.cache_wells_per_worker,
    )
    validation_data = CachedPFCompetitiveDataset(
        args.cache / "manifest.json", "validation", shuffle_candidates=False,
        cache_wells=args.cache_wells_per_worker,
    )
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_data, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, drop_last=False, **loader_options)
    amp_dtype = None if args.amp == "none" else torch.float16 if args.amp == "fp16" else torch.bfloat16
    best = float("inf")
    metrics_path = args.out_dir / "metrics.jsonl"
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_encoder_epochs
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(not frozen)
        train_metrics = run_epoch(
            model, train_loader, optimizer, device, amp_dtype,
            loss_function, loss_config, True,
        )
        validation_metrics = run_epoch(
            model, validation_loader, None, device, amp_dtype,
            loss_function, loss_config, False,
        )
        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "encoder": model.encoder.state_dict(),
            "encoder_config": asdict(encoder_config),
            "loss_config": asdict(loss_config),
            "architecture": args.architecture,
            "matcher_config": asdict(matcher_config) if matcher_config is not None else None,
            "arguments": vars(args),
            "validation": validation_metrics,
        }
        torch.save(payload, args.out_dir / "last.pt")
        if validation_metrics["selected_rmse_ft"] < best:
            best = validation_metrics["selected_rmse_ft"]
            torch.save(payload, args.out_dir / "best.pt")
        row = {"epoch": epoch, "encoder_frozen": frozen, "train": train_metrics, "validation": validation_metrics}
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(
            f"epoch={epoch:03d} train={train_metrics['loss']:.4f} val={validation_metrics['loss']:.4f} "
            f"top1={validation_metrics['top1_accuracy']:.3f} "
            f"anchor={validation_metrics.get('anchor_accuracy', float('nan')):.3f} "
            f"selected={validation_metrics['selected_rmse_ft']:.2f}ft "
            f"pf={validation_metrics['physical_rmse_ft']:.2f}ft "
            f"anchor_rmse={validation_metrics.get('anchor_rmse_ft', float('nan')):.2f}ft "
            f"beats_pf={validation_metrics['beats_physical_rate']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
