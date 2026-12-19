#!/usr/bin/env python3
"""Long patch training for masked canonical-GR reconstruction."""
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
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
    split_real_well_typewell_grouped_fold,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    CanonicalMaskSamplingConfig,
    MaskedCanonicalPatchDataset,
    build_physical_anchor,
    collate_canonical_patches,
    normalize_xy_to_anchor,
)
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalLossConfig,
    MaskedCanonicalTypewellDenoiser,
    masked_canonical_objective,
    physical_overlapping_canonical_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument(
        "--split-mode",
        choices=("well", "typewell-exact"),
        default="well",
    )
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument(
        "--md-step-ft", type=float, default=1.0,
        help="Physical MD sampling used by full wells and training patches.",
    )
    parser.add_argument(
        "--tvt-step-ft", type=float, default=0.5,
        help="Physical sampling of the Typewell correlation support.",
    )
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--patch-samples", type=int, default=257)
    parser.add_argument("--core-samples", type=int, default=129)
    parser.add_argument("--anchor-samples", type=int, default=129)
    parser.add_argument("--patch-width-ft", type=float, default=256.0)
    parser.add_argument("--core-width-ft", type=float, default=128.0)
    parser.add_argument("--anchor-width-ft", type=float, default=128.0)
    parser.add_argument("--inference-stride-ft", type=float, default=64.0)
    parser.add_argument("--minimum-hidden-width-ft", type=float, default=32.0)
    parser.add_argument("--maximum-hidden-width-ft", type=float, default=128.0)
    parser.add_argument("--suffix-probability", type=float, default=0.55)
    parser.add_argument("--block-probability", type=float, default=0.25)
    parser.add_argument("--multiblock-probability", type=float, default=0.15)
    parser.add_argument("--point-probability", type=float, default=0.05)
    parser.add_argument(
        "--allow-synthetic-canonical-context",
        action="store_true",
        help=(
            "Expose synthetic clean context inside training patches. Disabled by "
            "default so training matches inference: only the truly visible anchor "
            "may contain canonical GR."
        ),
    )
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--correlation-groups", type=int, default=8)
    parser.add_argument("--volume-channels", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--use-xy-geometry", action="store_true")
    parser.add_argument(
        "--xy-scale-ft", type=float, default=1600.0,
        help="Physical scale used for anchor-relative X,Y normalization.",
    )
    parser.add_argument("--readout-weight", type=float, default=1.0)
    parser.add_argument("--visible-weight", type=float, default=0.10)
    parser.add_argument("--derivative-weight", type=float, default=0.20)
    parser.add_argument("--multiscale-weight", type=float, default=0.20)
    parser.add_argument("--mixture-weight", type=float, default=0.25)
    parser.add_argument("--support-weight", type=float, default=0.05)
    parser.add_argument("--support-tolerance-ft", type=float, default=5.0)
    parser.add_argument("--real-augmented-probability", type=float, default=0.50)
    parser.add_argument("--real-tool-probability", type=float, default=0.0)
    parser.add_argument("--geological-probability", type=float, default=0.70)
    parser.add_argument("--tool-probability", type=float, default=0.70)
    parser.add_argument("--trajectory-warp-probability", type=float, default=0.0)
    parser.add_argument("--trajectory-scale-min", type=float, default=0.82)
    parser.add_argument("--trajectory-scale-max", type=float, default=1.18)
    parser.add_argument("--trajectory-translation-fraction", type=float, default=0.08)
    parser.add_argument("--trajectory-residual-fraction", type=float, default=0.05)
    parser.add_argument("--trajectory-residual-knots", type=int, default=8)
    parser.add_argument("--trajectory-transition-fraction", type=float, default=0.08)
    parser.add_argument("--missing-probability", type=float, default=0.0)
    parser.add_argument("--missing-maximum-blocks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--full-eval-every", type=int, default=5)
    parser.add_argument("--debug-wells", type=int, default=6)
    parser.add_argument("--validation-window-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1931)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def amp_dtype(name: str) -> torch.dtype | None:
    return {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def amp_context(device: torch.device, dtype: torch.dtype | None):
    return nullcontext() if dtype is None else torch.autocast(device_type=device.type, dtype=dtype)


def move(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def forward(model, batch):
    return model(
        batch["h_gr"], batch["t_gr"], batch["known_canonical_gr"],
        batch["canonical_mask"], batch["anchor_h_gr"],
        batch["anchor_clean_gr"], batch["anchor_mask"],
        horizontal_xy=batch.get("h_xy"),
        typewell_mask=batch.get("typewell_mask"),
    )


def learning_rate(epoch: int, args: argparse.Namespace) -> float:
    if epoch <= args.warmup_epochs:
        return args.lr * epoch / max(args.warmup_epochs, 1)
    progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return args.min_lr + (args.lr - args.min_lr) * cosine


def make_base(paths, args, training: bool):
    return CanonicalSignalRealWellDataset(
        paths=paths,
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
        trajectory_warp_probability=args.trajectory_warp_probability,
        trajectory_scale_min=args.trajectory_scale_min,
        trajectory_scale_max=args.trajectory_scale_max,
        trajectory_translation_fraction=args.trajectory_translation_fraction,
        trajectory_residual_fraction=args.trajectory_residual_fraction,
        trajectory_residual_knots=args.trajectory_residual_knots,
        trajectory_transition_fraction=args.trajectory_transition_fraction,
        missing_probability=args.missing_probability,
        missing_maximum_blocks=args.missing_maximum_blocks,
        md_step_ft=args.md_step_ft,
        tvt_step_ft=args.tvt_step_ft,
    )


def make_patch_dataset(base, args, training: bool):
    return MaskedCanonicalPatchDataset(
        base,
        patch_length=args.patch_samples,
        core_length=args.core_samples,
        anchor_length=args.anchor_samples,
        patch_width_ft=args.patch_width_ft,
        core_width_ft=args.core_width_ft,
        anchor_width_ft=args.anchor_width_ft,
        xy_scale_ft=args.xy_scale_ft,
        training=training,
        allow_synthetic_canonical_context=(
            training and args.allow_synthetic_canonical_context
        ),
        mask_config=CanonicalMaskSamplingConfig(
            suffix_probability=args.suffix_probability,
            block_probability=args.block_probability,
            multiblock_probability=args.multiblock_probability,
            point_probability=args.point_probability,
            minimum_hidden_width_ft=args.minimum_hidden_width_ft,
            maximum_hidden_width_ft=args.maximum_hidden_width_ft,
        ),
        seed=args.seed + (0 if training else 200003),
    )


def make_loader(dataset, args, device):
    workers = max(0, int(args.num_workers))
    kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=True,
        collate_fn=collate_canonical_patches,
    )
    if workers:
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(**kwargs)


def train_epoch(model, loader, optimizer, device, dtype, loss_config, args):
    model.train()
    totals: dict[str, float] = {}
    batches = 0
    for raw in loader:
        batch = move(raw, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, dtype):
            output = forward(model, batch)
            loss, parts = masked_canonical_objective(
                output, batch["clean_gr"], batch["canonical_mask"],
                batch["supervision_region"], loss_config,
                batch["true_tvt"], batch["tvt_grid"],
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach().cpu())
        for key, value in parts.items():
            if key != "hidden_count":
                totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
        batches += 1
    return {key: value / max(batches, 1) for key, value in totals.items()}


def _future_metrics(predicted, target, future, probabilities, tvt_grid, true_tvt):
    error = predicted[future] - target[future]
    observed_count = max(int(future.sum()), 1)
    rmse_sum = float(error.square().sum().cpu())
    result = {
        "squared_error_sum": rmse_sum,
        "future_count": observed_count,
    }
    for top_k in (20, 32, 64, 128):
        indices = probabilities.topk(
            min(top_k, probabilities.shape[-1]), dim=-1
        ).indices
        candidates = tvt_grid[indices]
        distance = (candidates - true_tvt[:, None]).abs().min(dim=-1).values
        for tolerance in (1, 2, 5):
            result[f"recall{top_k}_{tolerance}_count"] = int(
                ((distance <= float(tolerance)) & future).sum().cpu()
            )
    return result


@torch.inference_mode()
def validate_full_wells(model, validation_base, device, dtype, args, epoch):
    model.eval()
    rows = []
    total_squared = baseline_squared = 0.0
    total_count = 0
    recall_counts = {
        f"recall{top_k}_{tolerance}_count": 0
        for top_k in (20, 32, 64, 128)
        for tolerance in (1, 2, 5)
    }
    records = []
    for index, case in enumerate(validation_base.cases):
        sample = validation_base[index]
        h = sample["h_gr"].to(device)[None]
        target = sample["clean_gr"].to(device)[None]
        typewell = sample["t_gr"].to(device)[None]
        visible = sample["visible_mask"].to(device)[None]
        known = target * visible
        md = torch.tensor(np.asarray(case["md"], np.float32), device=device)[None]
        normalized_xy = normalize_xy_to_anchor(
            sample["h_xy"].float(), sample["visible_mask"].float(), args.xy_scale_ft
        ).to(device)[None]
        anchor = build_physical_anchor(
            sample["h_gr"], sample["clean_gr"], sample["visible_mask"],
            np.asarray(case["md"], np.float32), args.anchor_samples, args.anchor_width_ft,
        )
        with amp_context(device, dtype):
            output = physical_overlapping_canonical_reconstruction(
                model, md, h, typewell, known, visible,
                anchor[0].to(device)[None], anchor[1].to(device)[None], anchor[2].to(device)[None],
                patch_width_ft=args.patch_width_ft,
                core_width_ft=args.core_width_ft,
                stride_ft=args.inference_stride_ft,
                patch_samples=args.patch_samples,
                window_batch_size=args.validation_window_batch_size,
                return_probabilities=True,
                horizontal_xy=normalized_xy if model.config.use_xy_geometry else None,
            )
        predicted = output["predicted_gr"][0].float()
        future = ~sample["visible_mask"].to(device).bool()
        true_tvt = torch.tensor(np.asarray(case["true_tvt"], np.float32), device=device)
        tvt_grid = torch.tensor(np.asarray(case["tvt_grid"], np.float32), device=device)
        metrics = _future_metrics(
            predicted, target[0].float(), future,
            output["probabilities"][0].float(), tvt_grid, true_tvt
        )
        baseline_error = h[0, future].float() - target[0, future].float()
        total_squared += metrics["squared_error_sum"]
        baseline_squared += float(baseline_error.square().sum().cpu())
        total_count += metrics["future_count"]
        for key in recall_counts:
            recall_counts[key] += metrics[key]
        row_rmse = math.sqrt(metrics["squared_error_sum"] / metrics["future_count"])
        rows.append({"well_id": str(case["well_id"]), "rmse": row_rmse})
        records.append((str(case["well_id"]), md[0].cpu().numpy(), h[0].cpu().numpy(), target[0].cpu().numpy(), predicted.cpu().numpy(), future.cpu().numpy(), row_rmse))
    metrics = {
        "future_rmse": math.sqrt(total_squared / max(total_count, 1)),
        "baseline_future_rmse": math.sqrt(baseline_squared / max(total_count, 1)),
        "validation_wells": len(rows),
    }
    for top_k in (20, 32, 64, 128):
        for tolerance in (1, 2, 5):
            count_key = f"recall{top_k}_{tolerance}_count"
            metrics[f"recall{top_k}_{tolerance}ft"] = (
                recall_counts[count_key] / max(total_count, 1)
            )
    save_debug(records, args.out_dir / "figures" / f"epoch_{epoch:03d}.png", args.debug_wells)
    return metrics


def save_debug(records, destination: Path, count: int) -> None:
    if count <= 0 or not records:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort([record[-1] for record in records])
    selected = np.unique(order[np.linspace(0, len(order) - 1, min(count, len(order))).round().astype(int)])
    figure, axes = plt.subplots(len(selected), 1, figsize=(17, 3.2 * len(selected)), squeeze=False)
    for row, selected_index in enumerate(selected):
        well_id, md, observed, target, predicted, future, rmse = records[int(selected_index)]
        axis = axes[row, 0]
        axis.plot(md, observed, color="0.72", lw=0.6, label="GR_h")
        axis.plot(md, target, color="black", lw=1.0, label="GR_clean")
        axis.plot(md, predicted, color="tab:blue", lw=0.8, label="prediction")
        axis.fill_between(md, -6, 6, where=future, color="tab:red", alpha=0.025)
        axis.set_title(f"{well_id} | RMSE futur={rmse:.3f}")
        axis.legend(fontsize=7, ncol=3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def save_checkpoint(path, model, optimizer, epoch, metrics, model_config, loss_config, args):
    torch.save(
        {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
            "training_args": vars(args),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    expected_patch_step = args.patch_width_ft / max(args.patch_samples - 1, 1)
    expected_core_step = args.core_width_ft / max(args.core_samples - 1, 1)
    expected_anchor_step = args.anchor_width_ft / max(args.anchor_samples - 1, 1)
    for name, step in (
        ("patch", expected_patch_step),
        ("core", expected_core_step),
        ("anchor", expected_anchor_step),
    ):
        if not math.isclose(step, args.md_step_ft, rel_tol=0.0, abs_tol=1.0e-6):
            raise ValueError(
                f"{name} grid step {step:.6f} ft does not match "
                f"--md-step-ft={args.md_step_ft:.6f}"
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    dtype = amp_dtype(args.amp) if device.type == "cuda" else None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    paths = sorted(args.npz_root.glob("*.npz"))
    if args.split_mode == "typewell-exact":
        train_paths, validation_paths = split_real_well_typewell_grouped_fold(
            paths, args.fold, args.n_folds, args.split_seed
        )
    else:
        train_paths, validation_paths = split_real_well_fold(
            paths, args.fold, args.n_folds
        )
    if args.max_train_wells > 0:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells > 0:
        validation_paths = validation_paths[: args.max_validation_wells]
    train_base = make_base(train_paths, args, True)
    validation_base = make_base(validation_paths, args, False)
    train_dataset = make_patch_dataset(train_base, args, True)
    train_loader = make_loader(train_dataset, args, device)
    model_config = MaskedCanonicalDenoiserConfig(
        feature_dim=args.feature_dim,
        correlation_groups=args.correlation_groups,
        volume_channels=args.volume_channels,
        dropout=args.dropout,
        use_xy_geometry=args.use_xy_geometry,
    )
    loss_config = MaskedCanonicalLossConfig(
        readout_weight=args.readout_weight,
        visible_weight=args.visible_weight,
        derivative_weight=args.derivative_weight,
        multiscale_weight=args.multiscale_weight,
        mixture_weight=args.mixture_weight,
        support_weight=args.support_weight,
        support_tolerance_ft=args.support_tolerance_ft,
    )
    model = MaskedCanonicalTypewellDenoiser(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    best_rmse = float("inf")
    best_recall = -float("inf")
    log_path = args.out_dir / "metrics.jsonl"
    print(
        f"Run masked denoiser | protocol="
        f"{'masked-context' if args.allow_synthetic_canonical_context else 'conditional-clean'} | "
        f"split={args.split_mode} | "
        f"train={len(train_base.cases)} wells, "
        f"val={len(validation_base.cases)}, patches/epoch={len(train_dataset)}, "
        f"batch={args.batch_size}, device={device}", flush=True
    )
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_dataset.set_epoch(epoch)
        lr = learning_rate(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_metrics = train_epoch(
            model, train_loader, optimizer, device, dtype, loss_config, args
        )
        validation_metrics = None
        if epoch == 1 or epoch % args.full_eval_every == 0 or epoch == args.epochs:
            validation_metrics = validate_full_wells(
                model, validation_base, device, dtype, args, epoch
            )
        elapsed = time.perf_counter() - start
        record = {
            "epoch": epoch,
            "lr": lr,
            "seconds": elapsed,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        message = (
            f"epoch {epoch:03d}/{args.epochs} | {elapsed:6.1f}s | lr {lr:.2e} | "
            f"train loss {train_metrics['loss']:.4f} | RMSE {train_metrics['hidden_rmse']:.4f}"
        )
        if validation_metrics is not None:
            message += (
                f" | val RMSE {validation_metrics['future_rmse']:.4f} "
                f"(GR_h {validation_metrics['baseline_future_rmse']:.4f}) | "
                f"R64@2/5 {validation_metrics['recall64_2ft']:.3f}/"
                f"{validation_metrics['recall64_5ft']:.3f}"
            )
            if validation_metrics["future_rmse"] < best_rmse:
                best_rmse = validation_metrics["future_rmse"]
                save_checkpoint(
                    args.out_dir / "best_rmse_model.pt", model, optimizer, epoch,
                    validation_metrics, model_config, loss_config, args,
                )
            if validation_metrics["recall64_5ft"] > best_recall:
                best_recall = validation_metrics["recall64_5ft"]
                save_checkpoint(
                    args.out_dir / "best_support_model.pt", model, optimizer, epoch,
                    validation_metrics, model_config, loss_config, args,
                )
        save_checkpoint(
            args.out_dir / "last_model.pt", model, optimizer, epoch,
            validation_metrics or train_metrics, model_config, loss_config, args,
        )
        print(message, flush=True)
    print(f"Termine | meilleur RMSE={best_rmse:.4f} | meilleur R64@5={best_recall:.4f}", flush=True)


if __name__ == "__main__":
    main()
