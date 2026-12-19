#!/usr/bin/env python3
"""Train the local contextual matcher on frozen canonical-denoiser candidates."""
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    split_real_well_fold,
    split_real_well_typewell_grouped_fold,
)
from models.canonical_signal_denoiser import (  # noqa: E402
    CanonicalSignalDenoiser,
    CanonicalSignalDenoiserConfig,
)
from models.contextual_typewell_candidates import (  # noqa: E402
    ContextualCandidateConfig,
    chunked_patch_rerank,
    horizontal_physical_patches,
    scalar_topk_candidates,
    selected_multi_rate_typewell_patches,
)
from models.contextual_typewell_data import ContextualMatcherRealWellDataset  # noqa: E402
from models.contextual_typewell_matcher import (  # noqa: E402
    ContextualMatcherLossConfig,
    ContextualTypewellMatcher,
    ContextualTypewellMatcherConfig,
    contextual_matcher_objective,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    build_physical_anchor,
    normalize_xy_to_anchor,
)
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalTypewellDenoiser,
    physical_overlapping_canonical_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--denoiser-kind",
        choices=["legacy", "masked-physical"],
        default="legacy",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument(
        "--split-mode", choices=["well", "typewell-exact"], default="well"
    )
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--real-augmented-probability", type=float, default=0.50)
    parser.add_argument("--real-tool-probability", type=float, default=0.0)
    parser.add_argument("--geological-probability", type=float, default=0.70)
    parser.add_argument("--tool-probability", type=float, default=0.70)
    parser.add_argument("--coarse-k", type=int, default=128)
    parser.add_argument("--context-k", type=int, default=96)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--rates-per-candidate", type=int, default=3)
    parser.add_argument("--patch-derivative-weight", type=float, default=0.25)
    parser.add_argument("--patch-radius-ft", type=float, default=200.0)
    parser.add_argument("--patch-step-ft", type=float, default=25.0)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--scalar-hidden", type=int, default=32)
    parser.add_argument("--tolerance-start-ft", type=float, default=10.0)
    parser.add_argument("--tolerance-end-ft", type=float, default=5.0)
    parser.add_argument("--hard-margin", type=float, default=0.25)
    parser.add_argument("--hard-weight", type=float, default=0.25)
    parser.add_argument("--hard-warmup-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16")
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-cases", type=int, default=4)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def make_dataset(args: argparse.Namespace, paths: list[Path], training: bool):
    physical_sampling = {}
    if hasattr(args, "md_step_ft") and hasattr(args, "tvt_step_ft"):
        physical_sampling = {
            "md_step_ft": float(args.md_step_ft),
            "tvt_step_ft": float(args.tvt_step_ft),
        }
    return ContextualMatcherRealWellDataset(
        paths,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=args.repeats if training else 1,
        generate_synthetic_variants=training,
        seed=args.seed + (0 if training else 100003),
        real_augmented_probability=args.real_augmented_probability,
        real_tool_probability=args.real_tool_probability,
        geological_probability=args.geological_probability,
        tool_probability=args.tool_probability,
        **physical_sampling,
    )


def make_loader(dataset, args, training: bool, device: torch.device):
    workers = args.num_workers if args.num_workers >= 0 else min(10, max(1, (os.cpu_count() or 2) // 2))
    kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=training,
    )
    if workers > 0:
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(**kwargs)


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def amp_context(device, dtype):
    return nullcontext() if dtype is None else torch.autocast(device_type=device.type, dtype=dtype)


def load_denoiser(path: Path, device: torch.device) -> CanonicalSignalDenoiser:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    values = dict(checkpoint["model_config"])
    values["channels"] = tuple(values["channels"])
    model = CanonicalSignalDenoiser(CanonicalSignalDenoiserConfig(**values)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class FrozenPhysicalDenoiser:
    """Inference-only adapter exposing the physical masked denoiser to the matcher."""

    def __init__(self, path: Path, device: torch.device) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.training_args = checkpoint["training_args"]
        self.checkpoint_epoch = int(checkpoint["epoch"])
        self.model = MaskedCanonicalTypewellDenoiser(
            MaskedCanonicalDenoiserConfig(**checkpoint["model_config"])
        ).to(device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def reconstruct(
        self,
        batch: dict[str, torch.Tensor],
        device: torch.device,
        return_probabilities: bool = False,
    ) -> dict[str, torch.Tensor]:
        cfg = self.training_args
        anchors = [
            build_physical_anchor(
                batch["h_gr"][index],
                batch["clean_gr"][index],
                batch["visible_mask"][index],
                batch["md"][index].float().cpu().numpy(),
                int(cfg["anchor_samples"]),
                float(cfg["anchor_width_ft"]),
            )
            for index in range(batch["h_gr"].shape[0])
        ]
        anchor_observed = torch.stack([value[0] for value in anchors]).to(device)
        anchor_canonical = torch.stack([value[1] for value in anchors]).to(device)
        anchor_mask = torch.stack([value[2] for value in anchors]).to(device)
        horizontal_xy = None
        if self.model.config.use_xy_geometry:
            horizontal_xy = torch.stack(
                [
                    normalize_xy_to_anchor(
                        batch["trajectory_xy"][index].T.float(),
                        batch["visible_mask"][index].float(),
                        float(cfg.get("xy_scale_ft", cfg["patch_width_ft"])),
                    )
                    for index in range(batch["h_gr"].shape[0])
                ]
            ).to(device)
        denoiser_amp = torch.bfloat16 if device.type == "cuda" else None
        with amp_context(device, denoiser_amp):
            output = physical_overlapping_canonical_reconstruction(
                self.model,
                batch["md"],
                batch["h_gr"],
                batch["t_gr"],
                batch["clean_gr"] * batch["visible_mask"],
                batch["visible_mask"],
                anchor_observed,
                anchor_canonical,
                anchor_mask,
                patch_width_ft=float(cfg["patch_width_ft"]),
                core_width_ft=float(cfg["core_width_ft"]),
                stride_ft=float(cfg["inference_stride_ft"]),
                patch_samples=int(cfg["patch_samples"]),
                window_batch_size=int(cfg["validation_window_batch_size"]),
                return_probabilities=return_probabilities,
                horizontal_xy=horizontal_xy,
            )
        return output

    @torch.no_grad()
    def predict(self, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
        return self.reconstruct(batch, device, return_probabilities=False)[
            "predicted_gr"
        ].float()


def load_contextual_denoiser(path: Path, device: torch.device, kind: str):
    if kind == "legacy":
        return load_denoiser(path, device)
    if kind == "masked-physical":
        return FrozenPhysicalDenoiser(path, device)
    raise ValueError(f"unsupported denoiser kind: {kind}")


def predict_denoised_gr(denoiser, batch, device: torch.device) -> torch.Tensor:
    if isinstance(denoiser, FrozenPhysicalDenoiser):
        return denoiser.predict(batch, device)
    return denoiser(
        batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
    )["predicted_gr"].float()


@torch.no_grad()
def prepare_matcher_inputs(denoiser, batch, candidate_config, args):
    denoised = predict_denoised_gr(denoiser, batch, batch["h_gr"].device)
    coarse = scalar_topk_candidates(
        denoised, batch["t_gr"], batch["tvt_grid"], args.coarse_k
    )
    offsets = denoised.new_tensor(candidate_config.md_offsets_ft)
    rates = denoised.new_tensor(candidate_config.rate_bank)
    reranked = chunked_patch_rerank(
        denoised,
        batch["md"],
        batch["t_gr"],
        batch["tvt_grid"],
        coarse,
        rates,
        offsets,
        keep_k=args.context_k,
        candidate_chunk_size=args.candidate_chunk_size,
        derivative_weight=args.patch_derivative_weight,
        rates_per_candidate=args.rates_per_candidate,
    )
    horizontal_channels = torch.stack(
        [batch["h_gr"], denoised, batch["h_gr"] - denoised], dim=1
    )
    horizontal_patch, horizontal_valid = horizontal_physical_patches(
        horizontal_channels, batch["md"], offsets
    )
    typewell_patch, typewell_valid = selected_multi_rate_typewell_patches(
        batch["t_gr"],
        batch["tvt_grid"],
        reranked["candidate_tvt"],
        reranked["candidate_rates"],
        offsets,
    )
    return {
        "horizontal_patch": horizontal_patch,
        "horizontal_valid": horizontal_valid,
        "typewell_patch": typewell_patch,
        "typewell_valid": typewell_valid,
        "candidate_tvt": reranked["candidate_tvt"],
        "scalar_mismatch": reranked["scalar_mismatch"],
        "patch_cost": reranked["candidate_rate_costs"],
        "candidate_rate": reranked["candidate_rates"],
    }


def matcher_forward(model, prepared):
    return model(
        prepared["horizontal_patch"],
        prepared["typewell_patch"],
        prepared["scalar_mismatch"],
        prepared["patch_cost"],
        prepared["candidate_rate"],
        prepared["horizontal_valid"],
        prepared["typewell_valid"],
    )


@torch.inference_mode()
def evaluate(model, denoiser, loader, device, amp_dtype, candidate_config, loss_config, args):
    model.eval()
    totals = {"loss": 0.0, "coverage": 0.0, "mass": 0.0}
    recall_count = {(top_k, tolerance): 0.0 for top_k in (1, 5, 20) for tolerance in (2.0, 5.0)}
    samples = batches = 0
    for raw in loader:
        batch = move_batch(raw, device)
        prepared = prepare_matcher_inputs(denoiser, batch, candidate_config, args)
        with amp_context(device, amp_dtype):
            output = matcher_forward(model, prepared)
            loss, parts = contextual_matcher_objective(
                output,
                prepared["candidate_tvt"],
                batch["true_tvt"],
                batch["future_mask"],
                loss_config,
            )
        totals["loss"] += float(loss.cpu())
        totals["coverage"] += float(parts["positive_coverage"].cpu())
        totals["mass"] += float(parts["positive_mass"].cpu())
        order = output["logits"].float().argsort(dim=-1, descending=True)
        ordered_tvt = torch.gather(prepared["candidate_tvt"], 2, order)
        future = batch["future_mask"].bool()
        for top_k, tolerance in recall_count:
            distance = (
                ordered_tvt[:, :, :top_k] - batch["true_tvt"][:, :, None]
            ).abs().min(dim=-1).values
            recall_count[(top_k, tolerance)] += float(((distance <= tolerance) & future).sum().cpu())
        samples += int(future.sum().cpu())
        batches += 1
    metrics = {
        "loss": totals["loss"] / max(batches, 1),
        "positive_coverage": totals["coverage"] / max(batches, 1),
        "positive_mass": totals["mass"] / max(batches, 1),
    }
    metrics.update(
        {
            f"recall_top{top_k}_{int(tolerance)}ft": value / max(samples, 1)
            for (top_k, tolerance), value in recall_count.items()
        }
    )
    return metrics


@torch.inference_mode()
def save_debug(model, denoiser, loader, device, amp_dtype, candidate_config, args, epoch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    batch = move_batch(next(iter(loader)), device)
    prepared = prepare_matcher_inputs(denoiser, batch, candidate_config, args)
    with amp_context(device, amp_dtype):
        output = matcher_forward(model, prepared)
    order = output["logits"].float().argsort(dim=-1, descending=True)
    ordered = torch.gather(prepared["candidate_tvt"], 2, order).cpu().numpy()
    md = batch["md"].cpu().numpy()
    true = batch["true_tvt"].cpu().numpy()
    future = batch["future_mask"].cpu().numpy() > 0.5
    rows = min(args.debug_cases, len(md))
    figure, axes = plt.subplots(rows, 1, figsize=(16, max(3.0 * rows, 4.0)), squeeze=False)
    for index in range(rows):
        axis = axes[index, 0]
        for rank in range(min(20, ordered.shape[-1])):
            axis.scatter(md[index, future[index]], ordered[index, future[index], rank], s=3, alpha=0.25)
        axis.plot(md[index], true[index], color="black", lw=1.3, label="TVT vrai")
        axis.set_title(f"{batch['well_id'][index]} | matcher top-20 | epoch {epoch}")
        axis.set_ylabel("TVT (ft)")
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
    if args.split_mode == "typewell-exact":
        train_paths, validation_paths = split_real_well_typewell_grouped_fold(
            paths, args.fold, args.n_folds, args.split_seed
        )
    else:
        train_paths, validation_paths = split_real_well_fold(
            paths, args.fold, args.n_folds
        )
    if args.max_train_wells:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells:
        validation_paths = validation_paths[: args.max_validation_wells]
    train_dataset = make_dataset(args, train_paths, True)
    validation_dataset = make_dataset(args, validation_paths, False)
    train_loader = make_loader(train_dataset, args, True, device)
    validation_loader = make_loader(validation_dataset, args, False, device)
    denoiser = load_contextual_denoiser(
        args.denoiser_checkpoint, device, args.denoiser_kind
    )
    if isinstance(denoiser, FrozenPhysicalDenoiser):
        denoiser_args = denoiser.training_args
        expected = {
            "fold": args.fold,
            "n_folds": args.n_folds,
            "split_mode": args.split_mode,
            "split_seed": args.split_seed,
            "n_md": args.n_md,
            "n_tvt": args.n_tvt,
        }
        actual = {
            "fold": int(denoiser_args["fold"]),
            "n_folds": int(denoiser_args["n_folds"]),
            "split_mode": str(denoiser_args.get("split_mode", "well")),
            "split_seed": int(denoiser_args.get("split_seed", denoiser_args["seed"])),
            "n_md": int(denoiser_args["n_md"]),
            "n_tvt": int(denoiser_args["n_tvt"]),
        }
        if expected != actual:
            raise ValueError(
                "matcher split/grid must exactly match the frozen denoiser to avoid leakage: "
                f"expected={expected}, checkpoint={actual}"
            )
    patch_steps = int(round(2.0 * args.patch_radius_ft / args.patch_step_ft))
    if args.patch_radius_ft <= 0.0 or args.patch_step_ft <= 0.0 or patch_steps < 2:
        raise ValueError("patch radius and step must define at least three physical samples")
    patch_offsets = tuple(
        float(value)
        for value in np.linspace(-args.patch_radius_ft, args.patch_radius_ft, patch_steps + 1)
    )
    candidate_config = ContextualCandidateConfig(
        coarse_top_k=args.coarse_k,
        md_offsets_ft=patch_offsets,
    )
    model_config = ContextualTypewellMatcherConfig(
        horizontal_channels=3,
        patch_size=len(candidate_config.md_offsets_ft),
        hidden_channels=args.hidden_channels,
        embedding_dim=args.embedding_dim,
        scalar_hidden=args.scalar_hidden,
    )
    model = ContextualTypewellMatcher(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(args.warmup_epochs, 1)
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs - 1, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return args.min_lr / args.lr + (1.0 - args.min_lr / args.lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    best_recall = -1.0
    print(
        f"device={device} train_wells={len(train_dataset.cases)} val_wells={len(validation_dataset.cases)} "
        f"batch={args.batch_size} coarse_k={args.coarse_k} context_k={args.context_k} "
        f"denoiser={args.denoiser_kind}:frozen split={args.split_mode}",
        flush=True,
    )
    (args.out_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    for epoch in range(args.epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_dataset.set_epoch(epoch)
        model.train()
        tolerance_progress = epoch / max(args.epochs - 1, 1)
        tolerance = args.tolerance_start_ft + tolerance_progress * (
            args.tolerance_end_ft - args.tolerance_start_ft
        )
        loss_config = ContextualMatcherLossConfig(
            tolerance_ft=tolerance,
            hard_margin=args.hard_margin,
            hard_weight=args.hard_weight if epoch >= args.hard_warmup_epochs else 0.0,
        )
        running = 0.0
        batches = 0
        trained_examples = 0
        for raw in train_loader:
            batch = move_batch(raw, device)
            prepared = prepare_matcher_inputs(denoiser, batch, candidate_config, args)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, amp_dtype):
                output = matcher_forward(model, prepared)
                loss, _ = contextual_matcher_objective(
                    output,
                    prepared["candidate_tvt"],
                    batch["true_tvt"],
                    batch["future_mask"],
                    loss_config,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())
            batches += 1
            trained_examples += int(batch["h_gr"].shape[0])
        validation_loss_config = ContextualMatcherLossConfig(
            tolerance_ft=args.tolerance_end_ft,
            hard_margin=args.hard_margin,
            hard_weight=args.hard_weight,
        )
        metrics = evaluate(
            model, denoiser, validation_loader, device, amp_dtype,
            candidate_config, validation_loss_config, args,
        )
        scheduler.step()
        elapsed = time.perf_counter() - started
        peak_gib = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"[epoch {epoch + 1:03d}/{args.epochs}] train={running / max(batches, 1):.5f} "
            f"val={metrics['loss']:.5f} coverage={metrics['positive_coverage']:.4f} "
            f"mass={metrics['positive_mass']:.4f} R20@2={metrics['recall_top20_2ft']:.4f} "
            f"R20@5={metrics['recall_top20_5ft']:.4f} tol={tolerance:.2f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} time={elapsed:.1f}s "
            f"examples_s={trained_examples / max(elapsed, 1.0e-6):.1f} peak_gib={peak_gib:.2f}",
            flush=True,
        )
        checkpoint = {
            "state_dict": model.state_dict(),
            "model_config": asdict(model_config),
            "epoch": epoch + 1,
            "metrics": metrics,
            "candidate_config": asdict(candidate_config),
        }
        torch.save(checkpoint, args.out_dir / "last_model.pt")
        if metrics["recall_top20_5ft"] > best_recall:
            best_recall = metrics["recall_top20_5ft"]
            torch.save(checkpoint, args.out_dir / "best_model.pt")
        if epoch == 0 or (epoch + 1) % args.debug_every == 0:
            save_debug(
                model, denoiser, validation_loader, device, amp_dtype,
                candidate_config, args, epoch + 1,
            )


if __name__ == "__main__":
    main()
