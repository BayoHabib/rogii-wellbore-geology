#!/usr/bin/env python3
"""Train a direct-read GR/Typewell observation energy on real PF aliases."""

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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stratigraphic_energy_data import StratigraphicEnergyPatchDataset  # noqa: E402
from models.stratigraphic_observation_energy import (  # noqa: E402
    StratigraphicObservationEnergy,
    StratigraphicObservationEnergyConfig,
    stratigraphic_energy_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patch-ft", type=float, default=96.0)
    parser.add_argument("--points", type=int, default=128)
    parser.add_argument("--negatives", type=int, default=31)
    parser.add_argument("--train-repeats", type=int, default=8)
    parser.add_argument("--validation-repeats", type=int, default=2)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--direct-auxiliary-weight", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _run_epoch(
    model: StratigraphicObservationEnergy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    margin: float,
    direct_auxiliary_weight: float,
) -> tuple[dict[str, float], dict[str, torch.Tensor] | None]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "true_top1": 0.0, "oracle_top1": 0.0, "oracle_rmse_sq": 0.0, "count": 0.0}
    debug = None
    for batch_cpu in loader:
        batch = _move(batch_cpu, device)
        with torch.set_grad_enabled(training):
            output = model(batch["horizontal"], batch["candidate_reads"], batch["mask"])
            loss, metrics = stratigraphic_energy_loss(
                output,
                candidate_error_ft=batch["candidate_error_ft"],
                margin=margin,
                direct_auxiliary_weight=direct_auxiliary_weight,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        energies = output["energy"].detach()
        # Candidate zero is the direct true read.  The operational metric
        # excludes it and evaluates the selected PF curve only.
        selected_pf = energies[:, 1:].argmin(dim=1) + 1
        oracle_pf = batch["candidate_error_ft"][:, 1:].argmin(dim=1) + 1
        selected_error = batch["candidate_error_ft"].gather(1, selected_pf[:, None]).squeeze(1)
        count = float(energies.shape[0])
        totals["loss"] += float(loss.detach()) * count
        totals["true_top1"] += float(metrics["top1"]) * count
        totals["oracle_top1"] += float((selected_pf == oracle_pf).float().mean()) * count
        totals["oracle_rmse_sq"] += float(selected_error.square().sum())
        totals["count"] += count
        if debug is None:
            debug = {key: value.detach().cpu() for key, value in batch.items()}
            debug["energy"] = energies.cpu()
            debug["local_energy"] = output["local_energy"].detach().cpu()
    denominator = max(totals.pop("count"), 1.0)
    return {
        "loss": totals["loss"] / denominator,
        "true_top1": totals["true_top1"] / denominator,
        "pf_oracle_top1": totals["oracle_top1"] / denominator,
        "pf_selected_rmse_ft": float(np.sqrt(totals["oracle_rmse_sq"] / denominator)),
    }, debug


def _debug_figure(batch: dict[str, torch.Tensor], out_path: Path) -> None:
    horizontal = batch["horizontal"][0].numpy()
    reads = batch["candidate_reads"][0].numpy()
    energy = batch["energy"][0].numpy()
    error = batch["candidate_error_ft"][0].numpy()
    selected = int(np.argmin(energy[1:]) + 1)
    oracle = int(np.argmin(error[1:]) + 1)
    axis = np.arange(len(horizontal))
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.3), constrained_layout=True)
    axes[0].plot(axis, horizontal, color="#2563eb", lw=1.0, label="GR_h")
    axes[0].plot(axis, reads[0], color="black", lw=1.0, label="true direct read")
    axes[0].plot(axis, reads[oracle], color="#16a34a", lw=0.9, label="PF oracle")
    axes[0].plot(axis, reads[selected], color="#dc2626", lw=0.9, label="energy PF choice")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Direct Typewell reads")
    axes[1].scatter(error[1:], energy[1:], s=24, alpha=0.75)
    axes[1].scatter([error[oracle]], [energy[oracle]], color="#16a34a", s=60, label="PF oracle")
    axes[1].scatter([error[selected]], [energy[selected]], color="#dc2626", s=60, label="energy choice")
    axes[1].set_xlabel("candidate TVT RMSE (ft)")
    axes[1].set_ylabel("learned observation energy")
    axes[1].legend(fontsize=8)
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = _device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_set = StratigraphicEnergyPatchDataset(
        args.cache / "manifest.json", "train", patch_ft=args.patch_ft, points=args.points,
        negatives=args.negatives, repeats=args.train_repeats, seed=args.seed,
    )
    validation_set = StratigraphicEnergyPatchDataset(
        args.cache / "manifest.json", "validation", patch_ft=args.patch_ft, points=args.points,
        negatives=args.negatives, repeats=args.validation_repeats, seed=args.seed + 99991,
    )
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_kwargs)
    model = StratigraphicObservationEnergy(
        StratigraphicObservationEnergyConfig(args.channels, args.blocks, args.dropout)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_set.set_epoch(epoch)
        validation_set.set_epoch(epoch)
        train, _ = _run_epoch(
            model, train_loader, optimizer, device, args.margin, args.direct_auxiliary_weight
        )
        with torch.inference_mode():
            validation, debug = _run_epoch(
                model, validation_loader, None, device, args.margin, args.direct_auxiliary_weight
            )
        scheduler.step()
        report = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train": train, "validation": validation}
        print(
            f"epoch {epoch:03d}/{args.epochs} | lr={report['lr']:.2e} | "
            f"train loss={train['loss']:.4f} true@1={train['true_top1']:.3f} "
            f"pf@1={train['pf_oracle_top1']:.3f} pf_rmse={train['pf_selected_rmse_ft']:.3f} | "
            f"val loss={validation['loss']:.4f} true@1={validation['true_top1']:.3f} "
            f"pf@1={validation['pf_oracle_top1']:.3f} pf_rmse={validation['pf_selected_rmse_ft']:.3f}",
            flush=True,
        )
        (args.out_dir / "run.jsonl").open("a", encoding="utf-8").write(json.dumps(report) + "\n")
        if validation["pf_selected_rmse_ft"] < best:
            best = validation["pf_selected_rmse_ft"]
            torch.save({"model": model.state_dict(), "config": vars(args), "epoch": epoch, "validation": validation}, args.out_dir / "best.pt")
            if debug is not None:
                _debug_figure(debug, args.out_dir / "best_debug.png")
    print(json.dumps({"best_validation_pf_selected_rmse_ft": best}), flush=True)


if __name__ == "__main__":
    main()
