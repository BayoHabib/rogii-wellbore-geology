#!/usr/bin/env python3
"""Train the causal PF observation model on native-MD particle segments."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.causal_stratigraphic_observer import (  # noqa: E402
    CausalStratigraphicObserver,
    CausalStratigraphicObserverConfig,
)
from models.raw_pf_sequential_data import RawPFSequentialSegmentDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patch-points", type=int, default=96)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--train-repeats", type=int, default=4)
    parser.add_argument("--validation-repeats", type=int, default=1)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--point-weight", type=float, default=0.70)
    parser.add_argument("--target-sigma-ft", type=float, default=1.5)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def _device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else ("cpu" if value == "auto" else value))


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _loss_and_metrics(output: dict[str, torch.Tensor], error_ft: torch.Tensor, *, sigma_ft: float,
                      temperature: float, point_weight: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    energy = output["local_energy"].float()
    target_point = torch.softmax(-0.5 * (error_ft.float() / sigma_ft).square(), dim=1)
    log_probability = F.log_softmax(-energy / temperature, dim=1)
    point_loss = -(target_point * log_probability).sum(dim=1).mean()
    segment_energy = energy.mean(dim=-1)
    segment_error = error_ft.float().square().mean(dim=-1).sqrt()
    target_segment = torch.softmax(-0.5 * (segment_error / sigma_ft).square(), dim=1)
    segment_loss = -(target_segment * F.log_softmax(-segment_energy / temperature, dim=1)).sum(dim=1).mean()
    loss = point_weight * point_loss + (1.0 - point_weight) * segment_loss
    selected = segment_energy.argmin(dim=1)
    oracle = segment_error.argmin(dim=1)
    selected_error = segment_error.gather(1, selected[:, None]).squeeze(1)
    return loss, {
        "point_loss": point_loss.detach(), "segment_loss": segment_loss.detach(),
        "top1": (selected == oracle).float().mean().detach(),
        "selected_rmse_ft": selected_error.square().mean().sqrt().detach(),
        "oracle_rmse_ft": segment_error.min(dim=1).values.square().mean().sqrt().detach(),
    }


def _run_epoch(model: CausalStratigraphicObserver, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
               device: torch.device, args: argparse.Namespace) -> tuple[dict[str, float], dict[str, torch.Tensor] | None]:
    training = optimizer is not None
    model.train(training)
    totals = {key: 0.0 for key in ("loss", "point_loss", "segment_loss", "top1", "selected_rmse_ft", "oracle_rmse_ft")}
    count = 0
    debug = None
    for batch_cpu in loader:
        batch = _move(batch_cpu, device)
        with torch.set_grad_enabled(training):
            output = model(batch["horizontal"], batch["candidate_reads"], batch["candidate_tvt"])
            loss, metrics = _loss_and_metrics(output, batch["candidate_error_ft"], sigma_ft=args.target_sigma_ft,
                                               temperature=args.temperature, point_weight=args.point_weight)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        batch_count = batch["horizontal"].shape[0]
        totals["loss"] += float(loss.detach()) * batch_count
        for key, value in metrics.items():
            totals[key] += float(value) * batch_count
        count += batch_count
        if debug is None:
            debug = {key: value.detach().cpu() for key, value in batch.items()}
            debug["energy"] = output["local_energy"].detach().cpu()
            debug["return_evidence"] = output["return_evidence"].detach().cpu()
    return {key: value / max(count, 1) for key, value in totals.items()}, debug


def _debug_figure(batch: dict[str, torch.Tensor], path: Path) -> None:
    h, reads, error, energy = (batch["horizontal"][0].numpy(), batch["candidate_reads"][0].numpy(),
                               batch["candidate_error_ft"][0].numpy(), batch["energy"][0].numpy())
    segment_error = np.sqrt(np.mean(np.square(error), axis=1))
    selected, oracle = int(energy.mean(axis=1).argmin()), int(segment_error.argmin())
    axis = np.arange(len(h))
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.0), constrained_layout=True)
    axes[0].plot(axis, h, color="#2563eb", lw=1.2, label="GR_h native")
    axes[0].plot(axis, reads[oracle], color="#16a34a", lw=1.0, label="PF oracle")
    axes[0].plot(axis, reads[selected], color="#dc2626", lw=1.0, label="observer choice")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Native PF particle reads")
    axes[1].scatter(segment_error, energy.mean(axis=1), s=20, alpha=0.7)
    axes[1].scatter(segment_error[oracle], energy.mean(axis=1)[oracle], color="#16a34a", s=55)
    axes[1].scatter(segment_error[selected], energy.mean(axis=1)[selected], color="#dc2626", s=55)
    axes[1].set_xlabel("particle TVT RMSE (ft)")
    axes[1].set_ylabel("causal emission energy")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = _device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_set = RawPFSequentialSegmentDataset(args.cache / "manifest.json", "train", patch_points=args.patch_points,
                                               candidates=args.candidates, repeats=args.train_repeats, seed=args.seed)
    validation_set = RawPFSequentialSegmentDataset(args.cache / "manifest.json", "validation", patch_points=args.patch_points,
                                                    candidates=args.candidates, repeats=args.validation_repeats, seed=args.seed + 991)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}
    if args.workers > 0:
        loader_args["persistent_workers"] = True
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_args)
    model = CausalStratigraphicObserver(CausalStratigraphicObserverConfig(args.channels, args.blocks, args.dropout)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_set.set_epoch(epoch); validation_set.set_epoch(epoch)
        train, _ = _run_epoch(model, train_loader, optimizer, device, args)
        with torch.inference_mode():
            validation, debug = _run_epoch(model, validation_loader, None, device, args)
        scheduler.step()
        line = (f"epoch {epoch:03d}/{args.epochs} lr={optimizer.param_groups[0]['lr']:.2e} | "
                f"train loss={train['loss']:.4f} top1={train['top1']:.3f} rmse={train['selected_rmse_ft']:.2f} | "
                f"val loss={validation['loss']:.4f} top1={validation['top1']:.3f} "
                f"rmse={validation['selected_rmse_ft']:.2f} oracle={validation['oracle_rmse_ft']:.2f}")
        print(line, flush=True)
        with (args.out_dir / "run.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        if validation["selected_rmse_ft"] < best:
            best = validation["selected_rmse_ft"]
            torch.save({"model": model.state_dict(), "config": vars(args), "epoch": epoch, "validation": validation}, args.out_dir / "best.pt")
            if debug is not None:
                _debug_figure(debug, args.out_dir / "best_debug.png")
    print(f"best validation selected RMSE={best:.3f} ft", flush=True)


if __name__ == "__main__":
    main()
