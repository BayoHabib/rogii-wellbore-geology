#!/usr/bin/env python3
"""Train the learned MD-by-TVT volume denoiser on real or rich Typewell pairs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_synthetic_gr_typewell_denoising_alignment import (  # noqa: E402
    DenoisingAlignmentDataset,
    load_typewell_pool_from_csv,
    load_typewell_pool_from_npz,
    resolve_amp_dtype,
)
from experiments.run_real_typewell_reconstruction_finetune import (  # noqa: E402
    RealFineTuneDataset,
    split_fold,
)
from models.learned_matching_volume_denoiser import (  # noqa: E402
    LearnedMatchingVolumeDenoiser,
    LearnedVolumeDenoiserConfig,
    VolumeDenoiserLossConfig,
    volume_denoiser_objective,
)
from models.synthetic_typewell_scenarios import (  # noqa: E402
    FAMILY_NAMES,
    load_scenario_bank,
)
from models.typewell_matching_image import build_matching_image_torch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["real", "rich"], default="real")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data/raw/rogii-wellbore-geology-prediction",
    )
    parser.add_argument("--npz-root", type=Path, default=None)
    parser.add_argument(
        "--real-npz-root", type=Path, default=ROOT / "data/npz/rogii/train"
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-validation-wells", type=int, default=0)
    parser.add_argument("--real-repeats", type=int, default=8)
    parser.add_argument("--geological-probability", type=float, default=0.70)
    parser.add_argument("--layer-gain-std", type=float, default=0.10)
    parser.add_argument("--layer-offset-std", type=float, default=0.15)
    parser.add_argument("--tool-probability", type=float, default=0.70)
    parser.add_argument("--tool-blur-max", type=float, default=3.0)
    parser.add_argument("--tool-noise-max", type=float, default=0.18)
    parser.add_argument("--tool-drift-max", type=float, default=0.12)
    parser.add_argument("--tool-gap-probability", type=float, default=0.25)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--scenario-bank",
        type=Path,
        default=ROOT / "data/scenarios/typewell_pretrain_scenarios_v5.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs/learned_matching_volume_denoiser_v1",
    )
    parser.add_argument("--max-typewells", type=int, default=0)
    parser.add_argument("--typewell-validation-fraction", type=float, default=0.20)
    parser.add_argument("--train-cases", type=int, default=8192)
    parser.add_argument("--val-cases", type=int, default=512)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--identity-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--amp", choices=["auto", "off", "fp16", "bf16"], default="auto")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="max-autotune")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--signal-dim", type=int, default=32)
    parser.add_argument("--correlation-groups", type=int, default=8)
    parser.add_argument("--deterministic-dim", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=5.0e-4)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--md-gradient-weight", type=float, default=0.25)
    parser.add_argument("--tvt-gradient-weight", type=float, default=0.25)
    parser.add_argument("--multiscale-weight", type=float, default=0.20)
    parser.add_argument("--identity-weight", type=float, default=0.10)
    parser.add_argument("--huber-beta", type=float, default=0.25)
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-cases", type=int, default=6)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def split_typewells(
    curves: list[np.ndarray], validation_fraction: float, seed: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(curves) < 2:
        return curves, curves
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(curves))
    count = min(len(curves) - 1, max(1, int(round(len(curves) * validation_fraction))))
    validation_indices = order[:count]
    train_indices = order[count:]
    return [curves[index] for index in train_indices], [curves[index] for index in validation_indices]


def make_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    workers: int,
    prefetch: int,
    training: bool,
    cuda: bool,
) -> DataLoader:
    options: dict[str, object] = {
        "batch_size": int(batch_size),
        "shuffle": bool(training),
        "num_workers": int(workers),
        "pin_memory": bool(cuda),
        "persistent_workers": workers > 0,
        "drop_last": bool(training),
    }
    if workers > 0:
        options["prefetch_factor"] = max(1, int(prefetch))
    return DataLoader(dataset, **options)


def numeric_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    moved = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    if "target_position" in moved:
        moved["path"] = moved["target_position"]
    if "visible_position" not in moved:
        moved["visible_position"] = moved["path"] * moved["visible_mask"]
    return moved


def build_volumes(batch: dict[str, object], channels_last: bool) -> tuple[Tensor, Tensor]:
    noisy = build_matching_image_torch(
        batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
    )
    clean = build_matching_image_torch(
        batch["clean_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
    )
    if channels_last:
        noisy = noisy.contiguous(memory_format=torch.channels_last)
        clean = clean.contiguous(memory_format=torch.channels_last)
    return noisy, clean


def unwrap_model(model: torch.nn.Module) -> LearnedMatchingVolumeDenoiser:
    return getattr(model, "_orig_mod", model)


def scheduler_for(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1.0e-3)
        progress = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def forward_loss(
    model: torch.nn.Module,
    batch: dict[str, object],
    noisy_image: Tensor,
    clean_image: Tensor,
    loss_config: VolumeDenoiserLossConfig,
    identity_batch_size: int,
) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
    output = model(
        batch["h_gr"],
        batch["t_gr"],
        batch["visible_position"],
        batch["visible_mask"],
        noisy_image,
    )
    identity_output = None
    identity_target = None
    identity_count = min(max(int(identity_batch_size), 0), batch["clean_gr"].shape[0])
    if identity_count:
        identity_output = model(
            batch["clean_gr"][:identity_count],
            batch["t_gr"][:identity_count],
            batch["visible_position"][:identity_count],
            batch["visible_mask"][:identity_count],
            clean_image[:identity_count],
        )
        identity_target = clean_image[:identity_count]
    loss, parts = volume_denoiser_objective(
        output,
        clean_image,
        loss_config,
        identity_output=identity_output,
        identity_target_matching_image=identity_target,
    )
    return loss, parts, output


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    channels_last: bool,
    loss_config: VolumeDenoiserLossConfig,
) -> dict[str, object]:
    model.eval()
    sums: dict[str, float] = {}
    batches = 0
    family_squared = np.zeros(len(FAMILY_NAMES), dtype=np.float64)
    family_count = np.zeros(len(FAMILY_NAMES), dtype=np.int64)
    for raw_batch in loader:
        batch = numeric_to_device(raw_batch, device)
        noisy_image, clean_image = build_volumes(batch, channels_last)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            loss, parts, output = forward_loss(
                model, batch, noisy_image, clean_image, loss_config, identity_batch_size=0
            )
        values = {"loss": loss, **parts}
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
        row_squared = (
            output["cleaned_appearance"].float() - clean_image[:, :12].float()
        ).square().mean(dim=(1, 2, 3))
        if "scenario_family" in batch:
            for family_id in range(len(FAMILY_NAMES)):
                mask = batch["scenario_family"] == family_id
                family_squared[family_id] += float(row_squared[mask].sum().cpu())
                family_count[family_id] += int(mask.sum().cpu())
        batches += 1
    metrics: dict[str, object] = {
        key: value / max(batches, 1) for key, value in sums.items()
    }
    metrics["family_rmse"] = {
        name: math.sqrt(family_squared[index] / family_count[index])
        for index, name in enumerate(FAMILY_NAMES)
        if family_count[index] > 0
    }
    return metrics


@torch.inference_mode()
def save_debug(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    channels_last: bool,
    destination: Path,
    epoch: int,
    max_cases: int,
    horizontal_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    batch = numeric_to_device(next(iter(loader)), device)
    noisy_image, clean_image = build_volumes(batch, channels_last)
    with torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
    ):
        output = model(
            batch["h_gr"],
            batch["t_gr"],
            batch["visible_position"],
            batch["visible_mask"],
            noisy_image,
        )
    rows = min(int(max_cases), batch["h_gr"].shape[0])
    figure, axes = plt.subplots(rows, 6, figsize=(24, max(3.0 * rows, 4.0)), squeeze=False)
    path = batch["path"].float().cpu().numpy()
    noisy = noisy_image[:, 0].float().cpu().numpy()
    target = clean_image[:, 0].float().cpu().numpy()
    prediction = output["cleaned_appearance"][:, 0].float().cpu().numpy()
    residual = (
        output["cleaned_appearance"].float() - clean_image[:, :12].float()
    ).abs().mean(dim=1).cpu().numpy()
    learned_correlation = output["learned_correlation"].float().amax(dim=1).cpu().numpy()
    latent_energy = output["latent_volume"].float().square().mean(dim=1).sqrt().cpu().numpy()
    families = (
        batch["scenario_family"].cpu().numpy()
        if "scenario_family" in batch
        else np.full(rows, -1, dtype=np.int64)
    )
    well_ids = batch.get("well_id", [""] * rows)
    for row in range(rows):
        family_id = int(families[row])
        family = (
            FAMILY_NAMES[family_id]
            if 0 <= family_id < len(FAMILY_NAMES)
            else str(well_ids[row])
        )
        panels = (
            (noisy[row], "similarite bruitee"),
            (target[row], "cible propre"),
            (prediction[row], "volume denoise"),
            (residual[row], "erreur moyenne |12 canaux|"),
            (learned_correlation[row], "correlation apprise max"),
            (latent_energy[row], "energie du volume latent"),
        )
        for column, (image, title) in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(image.T, origin="upper", aspect="auto", cmap="viridis")
            axis.plot(np.arange(len(path[row])), path[row], color="white", linewidth=0.8, alpha=0.8)
            axis.set_title(f"{family} | {title}" if column == 0 else title, fontsize=9)
            if column == 0:
                axis.set_ylabel("TVT bin")
            if row == rows - 1:
                axis.set_xlabel("MD bin")
    figure.suptitle(f"Learned matching-volume denoiser | epoch {epoch}")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)

    signal_figure, signal_axes = plt.subplots(
        rows, 3, figsize=(17, max(3.0 * rows, 4.0)), squeeze=False
    )
    horizontal = batch["h_gr"].float().cpu().numpy()
    clean_signal = batch["clean_gr"].float().cpu().numpy()
    typewell = batch["t_gr"].float().cpu().numpy()
    visible = batch["visible_mask"].float().cpu().numpy() > 0.5
    for row in range(rows):
        well = str(well_ids[row]) if str(well_ids[row]) else f"case {row}"
        md = np.arange(horizontal.shape[1])
        anchor = max(int(visible[row].sum()) - 1, 0)
        signal_axes[row, 0].plot(
            md, horizontal[row], color="#2878b5", lw=0.9, label=horizontal_label
        )
        signal_axes[row, 0].plot(md, clean_signal[row], color="black", lw=1.0, label="Typewell@TVT vrai")
        signal_axes[row, 0].axvline(anchor, color="#d1495b", ls="--", lw=0.8)
        signal_axes[row, 0].set_title(f"{well} | signaux MD", fontsize=9)
        signal_axes[row, 0].legend(fontsize=7)
        signal_axes[row, 1].plot(
            horizontal[row] - clean_signal[row], md, color="#7a5195", lw=0.9
        )
        signal_axes[row, 1].axvline(0.0, color="black", lw=0.6)
        signal_axes[row, 1].invert_yaxis()
        signal_axes[row, 1].set_title("residu GR_h - cible", fontsize=9)
        signal_axes[row, 2].plot(
            typewell[row], np.arange(typewell.shape[1]), color="#00876c", lw=0.9
        )
        signal_axes[row, 2].invert_yaxis()
        signal_axes[row, 2].set_title("Typewell complet", fontsize=9)
        if row == rows - 1:
            signal_axes[row, 0].set_xlabel("MD bin")
            signal_axes[row, 1].set_xlabel("residu GR")
            signal_axes[row, 2].set_xlabel("GR")
        signal_axes[row, 0].set_ylabel("GR")
        signal_axes[row, 1].set_ylabel("MD bin")
        signal_axes[row, 2].set_ylabel("TVT bin")
    signal_figure.suptitle(f"Provenance des paires de denoising | epoch {epoch}")
    signal_figure.tight_layout()
    signal_destination = destination.with_name(f"{destination.stem}_signals{destination.suffix}")
    signal_figure.savefig(signal_destination, dpi=150)
    plt.close(signal_figure)


def save_checkpoint(
    destination: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    metrics: dict[str, object],
    model_config: LearnedVolumeDenoiserConfig,
    loss_config: VolumeDenoiserLossConfig,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": int(epoch),
            "metrics": metrics,
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
        },
        destination,
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    amp_dtype = resolve_amp_dtype(args.amp, device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.source == "real":
        paths = sorted(args.real_npz_root.glob("*.npz"))
        train_paths, validation_paths = split_fold(paths, args.fold, args.n_folds)
        if args.max_train_wells > 0:
            train_paths = train_paths[: args.max_train_wells]
        if args.max_validation_wells > 0:
            validation_paths = validation_paths[: args.max_validation_wells]
        real_kwargs = dict(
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
        train_dataset = RealFineTuneDataset(
            train_paths,
            repeats=args.real_repeats,
            augment=True,
            **real_kwargs,
        )
        validation_dataset = RealFineTuneDataset(
            validation_paths,
            repeats=1,
            augment=False,
            **real_kwargs,
        )
        if not train_dataset.cases or not validation_dataset.cases:
            raise RuntimeError("The real OOF split contains no usable well")
        data_source = str(args.real_npz_root)
        train_source_count = len(train_dataset.cases)
        validation_source_count = len(validation_dataset.cases)
        source_unit = "wells"
    else:
        if args.npz_root is None:
            pool = load_typewell_pool_from_csv(
                args.data_root, args.split, args.n_tvt, args.max_typewells
            )
            data_source = str(args.data_root)
        else:
            pool = load_typewell_pool_from_npz(
                args.npz_root, args.split, args.n_tvt, args.max_typewells
            )
            data_source = str(args.npz_root)
        if not pool:
            raise RuntimeError("No real Typewell could be loaded")
        train_typewells, validation_typewells = split_typewells(
            pool, args.typewell_validation_fraction, args.seed
        )
        scenario_bank = load_scenario_bank(args.scenario_bank)
        train_dataset = DenoisingAlignmentDataset(
            args.train_cases,
            args.n_md,
            args.n_tvt,
            args.visible_frac,
            args.seed,
            train_typewells,
            0.08,
            0.35,
            0.55,
            0.35,
            0.65,
            resample_each_epoch=True,
            build_matching_image=False,
            scenario_bank=scenario_bank,
            scenario_split="train",
        )
        validation_dataset = DenoisingAlignmentDataset(
            args.val_cases,
            args.n_md,
            args.n_tvt,
            args.visible_frac,
            args.seed + 424242,
            validation_typewells,
            0.08,
            0.35,
            0.55,
            0.35,
            0.65,
            resample_each_epoch=False,
            build_matching_image=False,
            scenario_bank=scenario_bank,
            scenario_split="validation",
        )
        train_source_count = len(train_typewells)
        validation_source_count = len(validation_typewells)
        source_unit = "typewells"
    workers = int(args.num_workers)
    if workers < 0:
        workers = min(12, max(1, (os.cpu_count() or 2) // 2))
    train_loader = make_loader(
        train_dataset, args.batch_size, workers, args.prefetch_factor, True, device.type == "cuda"
    )
    validation_loader = make_loader(
        validation_dataset, args.batch_size, workers, args.prefetch_factor, False, device.type == "cuda"
    )

    model_config = LearnedVolumeDenoiserConfig(
        signal_dim=args.signal_dim,
        correlation_groups=args.correlation_groups,
        deterministic_dim=args.deterministic_dim,
        base_channels=args.base_channels,
        latent_channels=args.latent_channels,
        dropout=args.dropout,
    )
    loss_config = VolumeDenoiserLossConfig(
        reconstruction_weight=args.reconstruction_weight,
        md_gradient_weight=args.md_gradient_weight,
        tvt_gradient_weight=args.tvt_gradient_weight,
        multiscale_weight=args.multiscale_weight,
        identity_weight=args.identity_weight,
        huber_beta=args.huber_beta,
    )
    model: torch.nn.Module = LearnedMatchingVolumeDenoiser(model_config).to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / max(args.accumulation_steps, 1))
    total_steps = max(1, args.epochs * optimizer_steps_per_epoch)
    warmup_steps = int(round(args.warmup_epochs * optimizer_steps_per_epoch))
    scheduler = scheduler_for(
        optimizer,
        total_steps,
        warmup_steps,
        args.min_lr / max(args.lr, 1.0e-12),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)

    config_payload = {
        **vars(args),
        "data_root": str(args.data_root),
        "npz_root": str(args.npz_root) if args.npz_root is not None else None,
        "real_npz_root": str(args.real_npz_root),
        "scenario_bank": str(args.scenario_bank),
        "out_dir": str(args.out_dir),
        "data_source": data_source,
        "train_source_count": train_source_count,
        "validation_source_count": validation_source_count,
        "source_unit": source_unit,
        "augmentation_source": (
            "typewell_read_at_real_tvt_then_geology_then_single_tool_response"
            if args.source == "real"
            else "rich_scenario_bank"
        ),
        "real_h_gr_used_for_training": False if args.source == "real" else None,
        "real_h_gr_used_for_validation": True if args.source == "real" else None,
        "parameters": parameter_count,
        "resolved_workers": workers,
        "model_config": asdict(model_config),
        "loss_config": asdict(loss_config),
    }
    (args.out_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"[setup] device={device} amp={amp_dtype} parameters={parameter_count:,} "
        f"source={args.source} train_{source_unit}={train_source_count} "
        f"val_{source_unit}={validation_source_count} "
        f"batches={len(train_loader)} workers={workers}",
        flush=True,
    )

    best = math.inf
    metrics_path = args.out_dir / "metrics.jsonl"
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        else:
            train_dataset.epoch = epoch
        model.train()
        sums: dict[str, float] = {}
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        for batch_index, raw_batch in enumerate(train_loader):
            batch = numeric_to_device(raw_batch, device)
            noisy_image, clean_image = build_volumes(batch, args.channels_last and device.type == "cuda")
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                loss, parts, _ = forward_loss(
                    model,
                    batch,
                    noisy_image,
                    clean_image,
                    loss_config,
                    args.identity_batch_size,
                )
            scaler.scale(loss / max(args.accumulation_steps, 1)).backward()
            should_step = (
                (batch_index + 1) % max(args.accumulation_steps, 1) == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            for key, value in {"loss": loss, **parts}.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
        train_metrics = {key: value / max(len(train_loader), 1) for key, value in sums.items()}
        validation_metrics = evaluate(
            model,
            validation_loader,
            device,
            amp_dtype,
            args.channels_last and device.type == "cuda",
            loss_config,
        )
        seconds = time.perf_counter() - started
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": seconds,
            "peak_memory_mb": peak_memory_mb,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        validation_rmse = float(validation_metrics["appearance_rmse"])
        print(
            f"[epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.5f} "
            f"val_loss={float(validation_metrics['loss']):.5f} "
            f"val_rmse={validation_rmse:.5f} "
            f"id={train_metrics['identity_loss']:.5f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} time={seconds:.1f}s "
            f"peak={peak_memory_mb:.0f}MiB",
            flush=True,
        )
        save_checkpoint(
            args.out_dir / "latest.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            validation_metrics,
            model_config,
            loss_config,
        )
        if validation_rmse < best:
            best = validation_rmse
            save_checkpoint(
                args.out_dir / "best_model.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                validation_metrics,
                model_config,
                loss_config,
            )
        if epoch == 1 or epoch % max(1, args.debug_every) == 0 or epoch == args.epochs:
            save_debug(
                model,
                train_loader,
                device,
                amp_dtype,
                args.channels_last and device.type == "cuda",
                args.out_dir / "debug" / f"train_epoch_{epoch:03d}.png",
                epoch,
                args.debug_cases,
                "GR_h genere" if args.source == "real" else "GR_h synthetique riche",
            )
            save_debug(
                model,
                validation_loader,
                device,
                amp_dtype,
                args.channels_last and device.type == "cuda",
                args.out_dir / "debug" / f"validation_epoch_{epoch:03d}.png",
                epoch,
                args.debug_cases,
                "GR_h reel" if args.source == "real" else "GR_h synthetique riche",
            )


if __name__ == "__main__":
    main()
