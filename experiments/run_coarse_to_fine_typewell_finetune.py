#!/usr/bin/env python3
"""Train the physical coarse-to-fine Typewell matcher on one real OOF fold."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_anisotropic_unet_alignment import AnisotropicUNetAligner
from experiments.run_real_typewell_reconstruction_finetune import (
    RealFineTuneDataset,
    numeric_to_device,
    split_fold,
)
from models.coarse_to_fine_typewell_matcher import (
    CoarseToFineConfig,
    CoarseToFineLossConfig,
    CoarseToFineTypewellMatcher,
    coarse_to_fine_objective,
    interpolate_typewell,
)
from models.typewell_matching_image import build_matching_image_torch


def load_backbone(backbone: torch.nn.Module, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict):
        raise ValueError(f"unsupported checkpoint payload in {checkpoint}")
    state = {key.removeprefix("_orig_mod."): value for key, value in payload.items()}
    backbone.load_state_dict(state, strict=True)


def physical_grid(batch: dict[str, object], n_tvt: int, device: torch.device) -> torch.Tensor:
    unit = torch.linspace(0.0, 1.0, n_tvt, device=device)
    return batch["tvt_min"][:, None].float() + (
        batch["tvt_max"] - batch["tvt_min"]
    )[:, None].float() * unit[None]


def phase_config(base: CoarseToFineLossConfig, epoch: int, coarse_epochs: int, fine_epochs: int) -> tuple[str, CoarseToFineLossConfig]:
    if epoch <= coarse_epochs:
        return "coarse", replace(
            base,
            fine_weight=0.0,
            confidence_weight=0.0,
            joint_weight=0.0,
            readout_weight=0.0,
        )
    if epoch <= coarse_epochs + fine_epochs:
        return "fine", replace(base, joint_weight=0.0, readout_weight=0.0)
    return "joint", base


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float, lr_floor: float):
    warmup = max(1, int(total_steps * warmup_fraction))

    def multiplier(step: int) -> float:
        if step < warmup:
            return max((step + 1) / warmup, 1.0e-3)
        progress = min(1.0, (step - warmup) / max(total_steps - warmup, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return lr_floor + (1.0 - lr_floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    squared_error = 0.0
    oracle_squared_error = 0.0
    recall = {1.0: 0, 2.0: 0, 5.0: 0}
    count = 0
    per_well: list[float] = []
    for raw_batch in loader:
        batch = numeric_to_device(raw_batch, device)
        grid = physical_grid(batch, batch["t_gr"].shape[-1], device)
        image = build_matching_image_torch(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )
        if device.type == "cuda":
            image = image.contiguous(memory_format=torch.channels_last)
        known_tvt = torch.where(batch["visible_mask"] > 0.5, batch["true_tvt"], 0.0)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model(image, grid, batch["visible_mask"], known_tvt)
        future = batch["visible_mask"] < 0.5
        error = output["predicted_tvt"] - batch["true_tvt"]
        candidate_error = (output["refined_tvt"] - batch["true_tvt"][..., None]).abs()
        candidate_error = candidate_error.masked_fill(~output["candidate_valid"], torch.inf)
        oracle = candidate_error.amin(dim=-1)
        squared_error += float(error[future].square().sum().cpu())
        oracle_squared_error += float(oracle[future].square().sum().cpu())
        for tolerance in recall:
            recall[tolerance] += int((oracle[future] <= tolerance).sum().cpu())
        count += int(future.sum().cpu())
        for row in range(error.shape[0]):
            mask = future[row]
            per_well.append(float(torch.sqrt(error[row][mask].square().mean()).cpu()))
    metrics = {
        "pooled_rmse_ft": math.sqrt(squared_error / max(count, 1)),
        "median_well_rmse_ft": float(np.median(per_well)),
        "oracle_topk_rmse_ft": math.sqrt(oracle_squared_error / max(count, 1)),
        "eval_positions": count,
    }
    metrics.update({f"recall_topk_{int(tolerance)}ft": value / max(count, 1) for tolerance, value in recall.items()})
    return metrics


@torch.inference_mode()
def save_debug_figure(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    destination: Path,
    epoch: int,
    max_wells: int,
) -> None:
    """Render fixed validation paths, candidate clouds and signal readouts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    raw_batch = next(iter(loader))
    batch = numeric_to_device(raw_batch, device)
    n_tvt = batch["t_gr"].shape[-1]
    grid = physical_grid(batch, n_tvt, device)
    image = build_matching_image_torch(
        batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
    )
    if device.type == "cuda":
        image = image.contiguous(memory_format=torch.channels_last)
    known_tvt = torch.where(batch["visible_mask"] > 0.5, batch["true_tvt"], 0.0)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        output = model(image, grid, batch["visible_mask"], known_tvt)
    candidate_gr = interpolate_typewell(
        batch["t_gr"].float(), grid.float(), output["refined_tvt"].float()
    )
    reconstructed = (output["joint_probabilities"].float() * candidate_gr).sum(dim=-1)
    rows = min(int(max_wells), batch["h_gr"].shape[0])
    figure, axes = plt.subplots(rows, 2, figsize=(15, max(3.2 * rows, 4.0)), squeeze=False)
    for row in range(rows):
        md = np.arange(batch["h_gr"].shape[-1])
        true_tvt = batch["true_tvt"][row].float().cpu().numpy()
        predicted = output["predicted_tvt"][row].float().cpu().numpy()
        candidates = output["refined_tvt"][row].float().cpu().numpy()
        probabilities = output["joint_probabilities"][row].float().cpu().numpy()
        visible = batch["visible_mask"][row].float().cpu().numpy() > 0.5
        anchor = max(int(visible.sum()) - 1, 0)
        path_axis, signal_axis = axes[row]
        for candidate in range(candidates.shape[-1]):
            path_axis.scatter(
                md,
                candidates[:, candidate],
                s=2.0 + 24.0 * probabilities[:, candidate],
                c=probabilities[:, candidate],
                cmap="Greys",
                vmin=0.0,
                vmax=max(float(probabilities.max()), 1.0e-3),
                alpha=0.35,
                linewidths=0,
            )
        path_axis.plot(md, true_tvt, color="black", linewidth=1.8, label="TVT vrai")
        path_axis.plot(md, predicted, color="#d1495b", linewidth=1.5, label="TVT predit")
        path_axis.axvline(anchor, color="#2878b5", linestyle="--", linewidth=1.0, label="ancre")
        path_axis.invert_yaxis()
        path_axis.set_ylabel("TVT (ft)")
        path_axis.set_title(f"{raw_batch['well_id'][row]} | trajectoire et candidats")
        path_axis.legend(loc="best", fontsize=8)

        signal_axis.plot(md, batch["h_gr"][row].float().cpu(), color="#2878b5", linewidth=1.0, label="GR_h")
        signal_axis.plot(md, batch["clean_gr"][row].float().cpu(), color="black", linewidth=1.2, label="Typewell@TVT vrai")
        signal_axis.plot(md, reconstructed[row].float().cpu(), color="#d1495b", linewidth=1.1, label="Typewell@TVT predit")
        signal_axis.axvline(anchor, color="#2878b5", linestyle="--", linewidth=1.0)
        signal_axis.set_ylabel("GR normalise")
        signal_axis.set_title("Lecture du Typewell")
        signal_axis.legend(loc="best", fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Index MD re-echantillonne")
    figure.suptitle(f"Coarse-to-fine Typewell matcher | epoch {epoch}", fontsize=15)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--init-from", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--coarse-epochs", type=int, default=3)
    parser.add_argument("--fine-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--base", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--nms-radius-ft", type=float, default=5.0)
    parser.add_argument("--local-radius-bins", type=int, default=2)
    parser.add_argument("--decoder-dim", type=int, default=192)
    parser.add_argument("--decoder-layers", type=int, default=7)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--lr-floor", type=float, default=0.05)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-wells", type=int, default=4)
    parser.add_argument("--coarse-sigma-ft", type=float, default=3.5)
    parser.add_argument("--coarse-radius-ft", type=float, default=10.5)
    parser.add_argument("--fine-support-ft", type=float, default=8.0)
    parser.add_argument("--geological-probability", type=float, default=0.7)
    parser.add_argument("--layer-gain-std", type=float, default=0.10)
    parser.add_argument("--layer-offset-std", type=float, default=0.15)
    parser.add_argument("--tool-probability", type=float, default=0.7)
    parser.add_argument("--tool-blur-max", type=float, default=3.0)
    parser.add_argument("--tool-noise-max", type=float, default=0.18)
    parser.add_argument("--tool-drift-max", type=float, default=0.12)
    parser.add_argument("--tool-gap-probability", type=float, default=0.25)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="max-autotune",
    )
    parser.add_argument("--compile-dynamic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.coarse_epochs + args.fine_epochs >= args.epochs:
        raise ValueError("epochs must leave at least one joint-decoder epoch")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_dtype = None if args.amp == "off" or device.type != "cuda" else (
        torch.bfloat16 if args.amp == "bf16" else torch.float16
    )

    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_train_wells:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells:
        validation_paths = validation_paths[: args.max_validation_wells]
    dataset_kwargs = dict(
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        seed=args.seed,
        geological_probability=args.geological_probability,
        layer_gain_std=args.layer_gain_std,
        layer_offset_std=args.layer_offset_std,
        tool_probability=args.tool_probability,
        tool_blur_max=args.tool_blur_max,
        tool_noise_max=args.tool_noise_max,
        tool_drift_max=args.tool_drift_max,
        tool_gap_probability=args.tool_gap_probability,
    )
    train_dataset = RealFineTuneDataset(train_paths, repeats=args.repeats, augment=True, **dataset_kwargs)
    validation_dataset = RealFineTuneDataset(validation_paths, repeats=1, augment=False, **dataset_kwargs)
    loader_kwargs: dict[str, object] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs)
    validation_loader = DataLoader(validation_dataset, shuffle=False, drop_last=False, **loader_kwargs)

    backbone = AnisotropicUNetAligner(in_ch=16, base=args.base, dropout=args.dropout)
    load_backbone(backbone, args.init_from)
    if device.type == "cuda":
        backbone = backbone.to(memory_format=torch.channels_last)
    model = CoarseToFineTypewellMatcher(
        backbone,
        CoarseToFineConfig(
            feature_channels=args.base,
            top_k=args.top_k,
            nms_radius_ft=args.nms_radius_ft,
            local_radius_bins=args.local_radius_bins,
            decoder_dim=args.decoder_dim,
            decoder_layers=args.decoder_layers,
            dropout=args.dropout,
        ),
    ).to(device)
    train_model = (
        torch.compile(model, mode=args.compile_mode, dynamic=args.compile_dynamic)
        if args.compile
        else model
    )
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / max(args.accumulation_steps, 1))
    scheduler = make_scheduler(
        optimizer, args.epochs * updates_per_epoch, args.warmup_fraction, args.lr_floor
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    base_loss = CoarseToFineLossConfig(
        coarse_sigma_ft=args.coarse_sigma_ft,
        coarse_radius_ft=args.coarse_radius_ft,
        fine_support_ft=args.fine_support_ft,
    )
    serializable = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    serializable.update(
        device=str(device),
        train_wells=len(train_dataset.cases),
        validation_wells=len(validation_dataset.cases),
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        complexity="dense coarse O(BNM), compact fine/joint O(BNKR + BNK^2D + BNL D^2)",
    )
    (args.out_dir / "config.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    progress_path = args.out_dir / "progress.log"
    best_rmse = math.inf
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_dataset.set_epoch(epoch)
        phase, loss_config = phase_config(base_loss, epoch, args.coarse_epochs, args.fine_epochs)
        train_model.train()
        totals: dict[str, float] = {}
        seen = 0
        started = time.perf_counter()
        for step, raw_batch in enumerate(train_loader, start=1):
            batch = numeric_to_device(raw_batch, device)
            grid = physical_grid(batch, args.n_tvt, device)
            image = build_matching_image_torch(
                batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
            )
            if device.type == "cuda":
                image = image.contiguous(memory_format=torch.channels_last)
            known_tvt = torch.where(batch["visible_mask"] > 0.5, batch["true_tvt"], 0.0)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                output = train_model(image, grid, batch["visible_mask"], known_tvt)
                loss, parts = coarse_to_fine_objective(
                    output,
                    batch["true_tvt"],
                    grid,
                    batch["t_gr"],
                    batch["clean_gr"],
                    batch["visible_mask"],
                    loss_config,
                )
                scaled_loss = loss / max(args.accumulation_steps, 1)
            scaler.scale(scaled_loss).backward()
            update = step % args.accumulation_steps == 0 or step == len(train_loader)
            if update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.clip_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            batch_size = batch["h_gr"].shape[0]
            seen += batch_size
            totals["loss"] = totals.get("loss", 0.0) + float(loss.detach().cpu()) * batch_size
            for name, value in parts.items():
                if value.ndim == 0:
                    totals[name] = totals.get(name, 0.0) + float(value.detach().cpu()) * batch_size

        metrics = evaluate(train_model, validation_loader, device, amp_dtype)
        elapsed = time.perf_counter() - started
        peak_memory_gb = (
            torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        )
        is_best = metrics["pooled_rmse_ft"] < best_rmse
        best_rmse = min(best_rmse, metrics["pooled_rmse_ft"])
        line = (
            f"epoch {epoch:03d}/{args.epochs:03d} | phase {phase:6s} | "
            f"loss {totals['loss']/max(seen,1):.5f} | pooled {metrics['pooled_rmse_ft']:.3f} ft | "
            f"oracle@{args.top_k} {metrics['oracle_topk_rmse_ft']:.3f} ft | "
            f"R@{args.top_k}/2ft {metrics['recall_topk_2ft']:.3f} | "
            f"C/F/J {totals.get('coarse_loss',0.0)/max(seen,1):.3f}/"
            f"{totals.get('fine_loss',0.0)/max(seen,1):.3f}/"
            f"{totals.get('joint_nll',0.0)/max(seen,1):.3f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e} | {seen/max(elapsed,1e-6):.1f} samples/s | "
            f"peak {peak_memory_gb:.2f} GB"
            + (" | BEST" if is_best else "")
        )
        print(line, flush=True)
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        if args.debug_every > 0 and (
            epoch == 1 or epoch % args.debug_every == 0 or epoch == args.epochs
        ):
            save_debug_figure(
                train_model,
                validation_loader,
                device,
                amp_dtype,
                args.out_dir / "debug" / f"epoch_{epoch:03d}.png",
                epoch,
                args.debug_wells,
            )
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "phase": phase,
            "metrics": metrics,
            "config": serializable,
        }
        torch.save(checkpoint, args.out_dir / "last_checkpoint.pt")
        if is_best:
            torch.save(checkpoint, args.out_dir / "best_checkpoint.pt")
            (args.out_dir / "best_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
