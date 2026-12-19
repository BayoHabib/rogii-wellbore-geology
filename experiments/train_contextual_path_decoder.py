#!/usr/bin/env python3
"""Train phase 1 of the joint TVT path decoder over a frozen local matcher."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    load_denoiser,
    make_dataset,
    matcher_forward,
    move_batch,
    prepare_matcher_inputs,
)
from models.canonical_signal_data import split_real_well_fold  # noqa: E402
from models.contextual_path_decoder import (  # noqa: E402
    ContextualPathDecoder,
    ContextualPathDecoderConfig,
    ContextualPathLossConfig,
    contextual_path_objective,
)
from models.contextual_typewell_candidates import ContextualCandidateConfig  # noqa: E402
from models.contextual_typewell_matcher import (  # noqa: E402
    ContextualTypewellMatcher,
    ContextualTypewellMatcherConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--matcher-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--decoder-checkpoint", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--real-augmented-probability", type=float, default=0.50)
    parser.add_argument("--real-tool-probability", type=float, default=0.0)
    parser.add_argument("--geological-probability", type=float, default=0.70)
    parser.add_argument("--tool-probability", type=float, default=0.70)
    parser.add_argument("--context-k", type=int, default=96)
    parser.add_argument("--decoder-k", type=int, default=64)
    parser.add_argument("--rates-per-candidate", type=int, default=3)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--patch-derivative-weight", type=float, default=0.25)
    parser.add_argument("--token-dim", type=int, default=96)
    parser.add_argument("--set-slots", type=int, default=4)
    parser.add_argument("--temporal-dim", type=int, default=128)
    parser.add_argument("--temporal-layers", type=int, default=4)
    parser.add_argument("--temporal-heads", type=int, default=8)
    parser.add_argument("--temporal-ff-dim", type=int, default=256)
    parser.add_argument("--decoder-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--max-refinement-ft", type=float, default=5.0)
    parser.add_argument("--physical-candidate-attention", action="store_true")
    parser.add_argument("--physical-path-transition", action="store_true")
    parser.add_argument("--transition-residual-scale-ft", type=float, default=5.0)
    parser.add_argument("--transition-slope-scale", type=float, default=0.02)
    parser.add_argument("--transition-hard-residual-ft", type=float, default=0.0)
    parser.add_argument("--tolerance-ft", type=float, default=5.0)
    parser.add_argument("--point-weight", type=float, default=0.02)
    parser.add_argument("--fine-weight", type=float, default=0.25)
    parser.add_argument("--transition-weight", type=float, default=0.05)
    parser.add_argument("--transition-huber-delta-ft", type=float, default=2.0)
    parser.add_argument("--corner-weight", type=float, default=0.05)
    parser.add_argument("--corner-slope-scale", type=float, default=0.02)
    parser.add_argument("--scheduled-start-epoch", type=int, default=1)
    parser.add_argument("--teacher-forcing-end", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--debug-every", type=int, default=2)
    parser.add_argument("--debug-cases", type=int, default=4)
    parser.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16")
    parser.add_argument("--seed", type=int, default=711)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def make_loader(dataset, args, training: bool, device: torch.device) -> DataLoader:
    workers = args.num_workers if args.num_workers >= 0 else min(10, max(1, (os.cpu_count() or 2) // 2))
    values = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=training,
    )
    if workers > 0:
        values["prefetch_factor"] = args.prefetch_factor
    return DataLoader(**values)


def load_matcher(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ContextualTypewellMatcher(
        ContextualTypewellMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    values = dict(checkpoint["candidate_config"])
    values["md_offsets_ft"] = tuple(values["md_offsets_ft"])
    values["rate_bank"] = tuple(values["rate_bank"])
    return model, ContextualCandidateConfig(**values), checkpoint


def gather_candidate_rank(values: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    if values.ndim == 3:
        return torch.gather(values, 2, rank)
    suffix = values.shape[3:]
    index = rank.reshape(*rank.shape, *((1,) * len(suffix))).expand(*rank.shape, *suffix)
    return torch.gather(values, 2, index)


@torch.no_grad()
def prepare_decoder_inputs(denoiser, matcher, batch, candidate_config, args, amp_dtype):
    prepared = prepare_matcher_inputs(denoiser, batch, candidate_config, args)
    context = (
        torch.autocast(device_type=batch["h_gr"].device.type, dtype=amp_dtype)
        if amp_dtype is not None else nullcontext()
    )
    with context:
        output = matcher_forward(matcher, prepared)
    count = min(args.decoder_k, output["logits"].shape[-1])
    rank = output["logits"].float().topk(count, dim=-1).indices
    candidate_tvt = gather_candidate_rank(prepared["candidate_tvt"], rank)
    candidate_valid = gather_candidate_rank(output["valid_candidate"], rank)
    local_logits = gather_candidate_rank(output["logits"].float(), rank)
    typewell_embedding = gather_candidate_rank(output["typewell_embedding"], rank)
    rate_logits = gather_candidate_rank(output["rate_logits"].float(), rank)
    candidate_rates = gather_candidate_rank(prepared["candidate_rate"], rank)
    target_distance = (candidate_tvt - batch["true_tvt"][:, :, None]).abs()
    teacher_index = target_distance.masked_fill(~candidate_valid, float("inf")).argmin(dim=-1)
    return {
        "horizontal_embedding": output["horizontal_embedding"].detach(),
        "typewell_embedding": typewell_embedding.detach(),
        "rate_logits": rate_logits.detach(),
        "local_logits": local_logits.detach(),
        "candidate_tvt": candidate_tvt.detach(),
        "candidate_rates": candidate_rates.detach(),
        "candidate_valid": candidate_valid.detach(),
        "md": batch["md"],
        "trajectory_xy": batch["trajectory_xy"],
        "teacher_index": teacher_index,
    }


def decoder_forward(model, inputs, visible_mask=None, teacher_probability=1.0):
    if teacher_probability >= 1.0 or visible_mask is None:
        return model(**inputs)
    return model.scheduled_forward(
        inputs["horizontal_embedding"], inputs["typewell_embedding"], inputs["rate_logits"],
        inputs["local_logits"], inputs["candidate_tvt"], inputs["candidate_rates"],
        inputs["candidate_valid"], inputs["md"], inputs["teacher_index"],
        visible_mask, teacher_probability, inputs["trajectory_xy"],
    )


@torch.inference_mode()
def evaluate(model, denoiser, matcher, loader, candidate_config, loss_config, device, amp_dtype, args):
    model.eval()
    totals = {"loss": 0.0, "coverage": 0.0, "mass": 0.0}
    discrete_squared = refined_squared = 0.0
    future_count = batches = 0
    recall = {2.0: 0, 5.0: 0}
    slope_squared = slope_count = 0.0
    predicted_plateau = true_plateau = transition_count = 0
    incompatible_transition = 0
    true_corner = predicted_corner = matched_true_corner = matched_predicted_corner = 0
    absolute_errors = []
    for raw in loader:
        batch = move_batch(raw, device)
        inputs = prepare_decoder_inputs(denoiser, matcher, batch, candidate_config, args, amp_dtype)
        context = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        with context:
            output = decoder_forward(model, inputs)
            loss, parts = contextual_path_objective(
                output,
                inputs["candidate_tvt"],
                batch["true_tvt"],
                batch["future_mask"],
                inputs["candidate_valid"],
                loss_config,
            )
        beam = model.beam_search(
            inputs["horizontal_embedding"], inputs["typewell_embedding"], inputs["rate_logits"],
            inputs["local_logits"], inputs["candidate_tvt"], inputs["candidate_rates"],
            inputs["candidate_valid"], inputs["md"], inputs["teacher_index"],
            batch["visible_mask"].bool(), beam_width=args.beam_width,
            trajectory_xy=inputs["trajectory_xy"],
        )
        future = batch["future_mask"].bool()
        discrete_error = beam["path_tvt"] - batch["true_tvt"]
        refined_error = beam["refined_tvt"] - batch["true_tvt"]
        absolute_errors.append(discrete_error[future].abs().float().cpu())
        discrete_squared += float(discrete_error[future].float().square().sum().cpu())
        refined_squared += float(refined_error[future].float().square().sum().cpu())
        future_count += int(future.sum().cpu())
        for tolerance in recall:
            recall[tolerance] += int(((discrete_error.abs() <= tolerance) & future).sum().cpu())
        delta_md = (inputs["md"][:, 1:] - inputs["md"][:, :-1]).float().clamp_min(1.0e-4)
        predicted_slope = (beam["path_tvt"][:, 1:].float() - beam["path_tvt"][:, :-1].float()) / delta_md
        true_slope = (batch["true_tvt"][:, 1:].float() - batch["true_tvt"][:, :-1].float()) / delta_md
        transition_mask = future[:, 1:] & future[:, :-1]
        slope_squared += float(((predicted_slope - true_slope).square() * transition_mask).sum().cpu())
        slope_count += int(transition_mask.sum().cpu())
        predicted_plateau += int(((predicted_slope.abs() < 0.002) & transition_mask).sum().cpu())
        true_plateau += int(((true_slope.abs() < 0.002) & transition_mask).sum().cpu())
        transition_count += int(transition_mask.sum().cpu())

        rate_index = beam["path_index"][..., None, None].expand(
            -1, -1, 1, inputs["candidate_rates"].shape[-1]
        )
        selected_rates = torch.gather(
            inputs["candidate_rates"], 2, rate_index
        ).squeeze(2)
        predicted_from_rate = (
            beam["path_tvt"][:, :-1, None].float()
            + selected_rates[:, :-1].float() * delta_md[:, :, None]
        )
        rate_residual = (
            beam["path_tvt"][:, 1:, None].float() - predicted_from_rate
        ).abs().amin(dim=-1)
        incompatible_transition += int(((rate_residual > 5.0) & transition_mask).sum().cpu())

        predicted_change = (predicted_slope[:, 1:] - predicted_slope[:, :-1]).abs()
        true_change = (true_slope[:, 1:] - true_slope[:, :-1]).abs()
        corner_mask = transition_mask[:, 1:] & transition_mask[:, :-1]
        predicted_corner_mask = (predicted_change > 0.02) & corner_mask
        true_corner_mask = (true_change > 0.02) & corner_mask
        predicted_near = F.max_pool1d(
            predicted_corner_mask.float()[:, None], kernel_size=5, stride=1, padding=2
        )[:, 0].bool()
        true_near = F.max_pool1d(
            true_corner_mask.float()[:, None], kernel_size=5, stride=1, padding=2
        )[:, 0].bool()
        true_corner += int(true_corner_mask.sum().cpu())
        predicted_corner += int(predicted_corner_mask.sum().cpu())
        matched_true_corner += int((true_corner_mask & predicted_near).sum().cpu())
        matched_predicted_corner += int((predicted_corner_mask & true_near).sum().cpu())
        totals["loss"] += float(loss.cpu())
        totals["coverage"] += float(parts["positive_coverage"].cpu())
        totals["mass"] += float(parts["positive_mass"].cpu())
        batches += 1
    errors = torch.cat(absolute_errors) if absolute_errors else torch.zeros(1)
    return {
        "loss": totals["loss"] / max(batches, 1),
        "positive_coverage": totals["coverage"] / max(batches, 1),
        "positive_mass": totals["mass"] / max(batches, 1),
        "beam_rmse_ft": math.sqrt(discrete_squared / max(future_count, 1)),
        "refined_beam_rmse_ft": math.sqrt(refined_squared / max(future_count, 1)),
        "beam_recall_2ft": recall[2.0] / max(future_count, 1),
        "beam_recall_5ft": recall[5.0] / max(future_count, 1),
        "error_p50_ft": float(torch.quantile(errors, 0.50)),
        "error_p90_ft": float(torch.quantile(errors, 0.90)),
        "error_p95_ft": float(torch.quantile(errors, 0.95)),
        "error_p99_ft": float(torch.quantile(errors, 0.99)),
        "slope_rmse": math.sqrt(slope_squared / max(slope_count, 1)),
        "predicted_plateau_rate": predicted_plateau / max(transition_count, 1),
        "true_plateau_rate": true_plateau / max(transition_count, 1),
        "rate_incompatible_transition_rate": incompatible_transition / max(transition_count, 1),
        "corner_recall_2steps": matched_true_corner / max(true_corner, 1),
        "corner_precision_2steps": matched_predicted_corner / max(predicted_corner, 1),
    }


@torch.inference_mode()
def save_debug(model, denoiser, matcher, loader, candidate_config, device, amp_dtype, args, epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    batch = move_batch(next(iter(loader)), device)
    inputs = prepare_decoder_inputs(denoiser, matcher, batch, candidate_config, args, amp_dtype)
    beam = model.beam_search(
        inputs["horizontal_embedding"], inputs["typewell_embedding"], inputs["rate_logits"],
        inputs["local_logits"], inputs["candidate_tvt"], inputs["candidate_rates"],
        inputs["candidate_valid"], inputs["md"], inputs["teacher_index"],
        batch["visible_mask"].bool(), beam_width=args.beam_width,
        trajectory_xy=inputs["trajectory_xy"],
    )
    rows = min(args.debug_cases, len(batch["well_id"]))
    figure, axes = plt.subplots(rows, 1, figsize=(16, max(3.2 * rows, 4.0)), squeeze=False)
    for index in range(rows):
        axis = axes[index, 0]
        axis.plot(batch["md"][index].cpu(), batch["true_tvt"][index].cpu(), color="black", lw=1.5, label="TVT vrai")
        axis.plot(batch["md"][index].cpu(), beam["path_tvt"][index].cpu(), color="tab:blue", lw=1.0, label="branche jointe")
        axis.plot(batch["md"][index].cpu(), beam["refined_tvt"][index].cpu(), color="tab:red", lw=0.9, alpha=0.8, label="raffinee")
        if "corner_probability" in beam:
            corner_axis = axis.twinx()
            corner_axis.plot(
                batch["md"][index].cpu(), beam["corner_probability"][index].cpu(),
                color="tab:green", lw=0.7, alpha=0.55, label="P(coin)",
            )
            corner_axis.set_ylim(0.0, 1.0)
            corner_axis.set_yticks((0.0, 0.5, 1.0))
        axis.set_title(f"{batch['well_id'][index]} | decodeur joint | epoch {epoch}")
        axis.set_ylabel("TVT (ft)")
        axis.legend(loc="best")
    axes[-1, 0].set_xlabel("MD (ft)")
    figure.tight_layout()
    destination = args.out_dir / "debug" / f"validation_epoch_{epoch:03d}.png"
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
    amp_dtype = None if args.amp == "off" or device.type != "cuda" else (
        torch.bfloat16 if args.amp == "bf16" else torch.float16
    )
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
    train_loader = make_loader(train_dataset, args, True, device)
    validation_loader = make_loader(validation_dataset, args, False, device)
    denoiser = load_denoiser(args.denoiser_checkpoint, device)
    matcher, candidate_config, matcher_checkpoint = load_matcher(args.matcher_checkpoint, device)
    args.coarse_k = candidate_config.coarse_top_k
    matcher_dim = matcher.config.embedding_dim
    decoder_checkpoint = None
    if args.decoder_checkpoint is not None:
        decoder_checkpoint = torch.load(args.decoder_checkpoint, map_location="cpu", weights_only=False)
        model_config = ContextualPathDecoderConfig(**decoder_checkpoint["model_config"])
    else:
        model_config = ContextualPathDecoderConfig(
            matcher_embedding_dim=matcher_dim,
            token_dim=args.token_dim,
            set_slots=args.set_slots,
            temporal_dim=args.temporal_dim,
            temporal_layers=args.temporal_layers,
            temporal_heads=args.temporal_heads,
            temporal_ff_dim=args.temporal_ff_dim,
            decoder_hidden_dim=args.decoder_hidden_dim,
            dropout=args.dropout,
            max_refinement_ft=args.max_refinement_ft,
            physical_candidate_attention=args.physical_candidate_attention,
            physical_path_transition=args.physical_path_transition,
            transition_residual_scale_ft=args.transition_residual_scale_ft,
            transition_slope_scale=args.transition_slope_scale,
            transition_hard_residual_ft=args.transition_hard_residual_ft,
        )
    model = ContextualPathDecoder(model_config).to(device)
    if decoder_checkpoint is not None:
        model.load_state_dict(decoder_checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(args.warmup_epochs, 1)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return args.min_lr / args.lr + (1.0 - args.min_lr / args.lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    loss_config = ContextualPathLossConfig(
        tolerance_ft=args.tolerance_ft,
        point_weight=args.point_weight,
        fine_weight=args.fine_weight,
        transition_weight=args.transition_weight,
        transition_huber_delta_ft=args.transition_huber_delta_ft,
        corner_weight=args.corner_weight,
        corner_slope_scale=args.corner_slope_scale,
    )
    if args.evaluate_only:
        metrics = evaluate(
            model, denoiser, matcher, validation_loader, candidate_config,
            loss_config, device, amp_dtype, args,
        )
        print(json.dumps(metrics, indent=2), flush=True)
        save_debug(
            model, denoiser, matcher, validation_loader, candidate_config,
            device, amp_dtype, args, decoder_checkpoint.get("epoch", 0) if decoder_checkpoint else 0,
        )
        return
    best_rmse = float("inf")
    (args.out_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    print(
        f"device={device} train_wells={len(train_dataset.cases)} val_wells={len(validation_dataset.cases)} "
        f"batch={args.batch_size} decoder_k={args.decoder_k} beam={args.beam_width} "
        f"denoiser=frozen matcher=frozen matcher_epoch={matcher_checkpoint['epoch']}",
        flush=True,
    )
    for epoch in range(args.epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_dataset.set_epoch(epoch)
        model.train()
        if epoch < args.scheduled_start_epoch:
            teacher_probability = 1.0
        else:
            scheduled_epochs = max(args.epochs - args.scheduled_start_epoch - 1, 1)
            progress = min(max((epoch - args.scheduled_start_epoch) / scheduled_epochs, 0.0), 1.0)
            teacher_probability = 1.0 + progress * (args.teacher_forcing_end - 1.0)
        running = 0.0
        batches = examples = 0
        for raw in train_loader:
            batch = move_batch(raw, device)
            inputs = prepare_decoder_inputs(denoiser, matcher, batch, candidate_config, args, amp_dtype)
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with context:
                output = decoder_forward(
                    model, inputs, batch["visible_mask"].bool(), teacher_probability
                )
                loss, _ = contextual_path_objective(
                    output,
                    inputs["candidate_tvt"],
                    batch["true_tvt"],
                    batch["future_mask"],
                    inputs["candidate_valid"],
                    loss_config,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())
            batches += 1
            examples += int(batch["h_gr"].shape[0])
        metrics = evaluate(
            model, denoiser, matcher, validation_loader, candidate_config,
            loss_config, device, amp_dtype, args,
        )
        scheduler.step()
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        print(
            f"[epoch {epoch + 1:03d}/{args.epochs}] train={running / max(batches, 1):.5f} "
            f"val={metrics['loss']:.5f} coverage={metrics['positive_coverage']:.4f} "
            f"mass={metrics['positive_mass']:.4f} beam_rmse={metrics['beam_rmse_ft']:.2f} "
            f"refined_rmse={metrics['refined_beam_rmse_ft']:.2f} "
            f"beam_R2={metrics['beam_recall_2ft']:.4f} beam_R5={metrics['beam_recall_5ft']:.4f} "
            f"plateau={metrics['predicted_plateau_rate']:.4f} "
            f"corner_R={metrics['corner_recall_2steps']:.4f} "
            f"incompat={metrics['rate_incompatible_transition_rate']:.4f} "
            f"teacher_p={teacher_probability:.2f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} time={elapsed:.1f}s "
            f"examples_s={examples / max(elapsed, 1.0e-6):.1f} peak_gib={peak:.2f}",
            flush=True,
        )
        checkpoint = {
            "state_dict": model.state_dict(),
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
            "epoch": epoch + 1,
            "metrics": metrics,
            "matcher_checkpoint": str(args.matcher_checkpoint),
        }
        torch.save(checkpoint, args.out_dir / "last_model.pt")
        if metrics["beam_rmse_ft"] < best_rmse:
            best_rmse = metrics["beam_rmse_ft"]
            torch.save(checkpoint, args.out_dir / "best_model.pt")
        if epoch == 0 or (epoch + 1) % args.debug_every == 0:
            save_debug(
                model, denoiser, matcher, validation_loader, candidate_config,
                device, amp_dtype, args, epoch + 1,
            )


if __name__ == "__main__":
    main()
