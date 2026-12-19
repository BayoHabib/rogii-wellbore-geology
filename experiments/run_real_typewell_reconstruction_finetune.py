#!/usr/bin/env python3
"""Fine-tune the synthetic Typewell matcher on real wells with physical augmentation."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluate_typewell_reconstruction_real import make_real_case
from experiments.run_anisotropic_unet_alignment import AnisotropicUNetAligner, smooth1d
from models.probabilistic_typewell_reconstruction import (
    ReconstructionLossConfig,
    physical_soft_position_loss,
    reconstruction_objective,
    supervision_weights,
)
from models.typewell_matching_image import build_matching_image_torch


def split_fold(paths: list[Path], fold: int, n_folds: int) -> tuple[list[Path], list[Path]]:
    ordered = sorted(paths, key=lambda path: path.stem)
    validation = [path for index, path in enumerate(ordered) if index % n_folds == fold]
    training = [path for index, path in enumerate(ordered) if index % n_folds != fold]
    return training, validation


def colored_noise(rng: np.random.Generator, length: int, sigma: float, rho: float) -> np.ndarray:
    innovation = rng.normal(0.0, sigma * math.sqrt(max(1.0 - rho * rho, 1.0e-6)), length)
    result = np.empty(length, dtype=np.float32)
    result[0] = innovation[0]
    for index in range(1, length):
        result[index] = rho * result[index - 1] + innovation[index]
    return result


def gaussian_filter(signal: np.ndarray, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 0.35)
    radius = max(2, int(math.ceil(3.0 * sigma)))
    coordinate = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (coordinate / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(signal, radius, mode="reflect"), kernel, mode="valid").astype(np.float32)


def robust_normalize(signal: np.ndarray) -> np.ndarray:
    y = np.asarray(signal, dtype=np.float32)
    median = float(np.median(y))
    mad = float(np.median(np.abs(y - median)))
    scale = max(1.4826 * mad, float(np.std(y)), 1.0e-6)
    return ((y - median) / scale).astype(np.float32)


def geological_typewell_augmentation(
    typewell_gr: np.ndarray,
    rng: np.random.Generator,
    layer_gain_std: float,
    layer_offset_std: float,
) -> np.ndarray:
    """Perturb log response by smooth zones in TVT without moving markers."""
    typewell = np.asarray(typewell_gr, dtype=np.float32)
    length = len(typewell)
    n_layers = int(rng.integers(2, 7))
    boundaries = np.sort(rng.choice(np.arange(12, length - 12), size=n_layers - 1, replace=False))
    layer_index = np.searchsorted(boundaries, np.arange(length), side="right")
    gain = rng.normal(1.0, layer_gain_std, n_layers)[layer_index]
    offset = rng.normal(0.0, layer_offset_std, n_layers)[layer_index]
    contrast = rng.normal(1.0, 0.5 * layer_gain_std, n_layers)[layer_index]
    transition = rng.uniform(2.0, max(2.01, 0.02 * length))
    gain = smooth1d(gain.astype(np.float32), transition)
    offset = smooth1d(offset.astype(np.float32), transition)
    contrast = smooth1d(contrast.astype(np.float32), transition)
    baseline = smooth1d(typewell, rng.uniform(0.8, 2.5))
    detail = typewell - baseline
    return (gain * (baseline + contrast * detail) + offset).astype(np.float32)


def tool_augmentation(
    h_gr: np.ndarray,
    rng: np.random.Generator,
    blur_max: float,
    noise_max: float,
    drift_max: float,
    gap_probability: float,
) -> np.ndarray:
    y = h_gr.astype(np.float32).copy()
    y = rng.uniform(0.78, 1.28) * y + rng.uniform(-0.35, 0.35)
    if blur_max > 0:
        y = gaussian_filter(y, rng.uniform(0.35, blur_max))
    if drift_max > 0:
        rho = rng.uniform(0.96, 0.998)
        y += colored_noise(rng, len(y), rng.uniform(0.0, drift_max), rho)
    if noise_max > 0:
        rho = rng.uniform(0.0, 0.85)
        y += colored_noise(rng, len(y), rng.uniform(0.0, noise_max), rho)
    if rng.random() < gap_probability:
        width = int(rng.integers(max(3, len(y) // 100), max(5, len(y) // 20)))
        start = int(rng.integers(0, max(1, len(y) - width)))
        keep = np.ones(len(y), dtype=bool)
        keep[start : start + width] = False
        y = np.interp(np.arange(len(y)), np.flatnonzero(keep), y[keep]).astype(np.float32)
    if rng.random() < 0.25:
        for _ in range(int(rng.integers(1, 4))):
            center = int(rng.integers(0, len(y)))
            width = rng.uniform(0.5, 2.5)
            y += rng.uniform(-0.8, 0.8) * np.exp(-0.5 * ((np.arange(len(y)) - center) / width) ** 2)
    return robust_normalize(y)


class RealFineTuneDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        n_md: int,
        n_tvt: int,
        visible_frac: float,
        repeats: int,
        augment: bool,
        seed: int,
        geological_probability: float,
        layer_gain_std: float,
        layer_offset_std: float,
        tool_probability: float,
        tool_blur_max: float,
        tool_noise_max: float,
        tool_drift_max: float,
        tool_gap_probability: float,
    ) -> None:
        self.n_md = int(n_md)
        self.n_tvt = int(n_tvt)
        self.repeats = max(1, int(repeats))
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = mp.Value("i", 0)
        self.geological_probability = float(geological_probability)
        self.layer_gain_std = float(layer_gain_std)
        self.layer_offset_std = float(layer_offset_std)
        self.tool_probability = float(tool_probability)
        self.tool_blur_max = float(tool_blur_max)
        self.tool_noise_max = float(tool_noise_max)
        self.tool_drift_max = float(tool_drift_max)
        self.tool_gap_probability = float(tool_gap_probability)
        self.cases: list[dict[str, object]] = []
        for path in paths:
            try:
                self.cases.append(make_real_case(path, n_md, n_tvt, visible_frac))
            except (ValueError, KeyError):
                continue

    def set_epoch(self, epoch: int) -> None:
        self.epoch.value = int(epoch)

    def __len__(self) -> int:
        return len(self.cases) * self.repeats

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        case = self.cases[index % len(self.cases)]
        true_tvt = np.asarray(case["true_tvt"], dtype=np.float32).copy()
        visible = np.asarray(case["visible_mask"], dtype=np.float32).copy()
        rng = np.random.default_rng(self.seed + 1000003 * index + 1299721 * self.epoch.value)
        tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float32)
        target_position = np.interp(true_tvt, tvt_grid, np.arange(self.n_tvt)).astype(np.float32)
        target_position = np.clip(target_position, 0.0, self.n_tvt - 1)
        t_gr = np.asarray(case["t_gr"], dtype=np.float32)
        clean_gr = np.interp(target_position, np.arange(self.n_tvt), t_gr).astype(np.float32)
        if self.augment:
            synthetic_typewell = t_gr
            if rng.random() < self.geological_probability:
                synthetic_typewell = geological_typewell_augmentation(
                    t_gr,
                    rng,
                    self.layer_gain_std,
                    self.layer_offset_std,
                )
            h_gr = np.interp(
                target_position,
                np.arange(self.n_tvt),
                synthetic_typewell,
            ).astype(np.float32)
            if rng.random() < self.tool_probability:
                h_gr = tool_augmentation(
                    h_gr,
                    rng,
                    self.tool_blur_max,
                    self.tool_noise_max,
                    self.tool_drift_max,
                    self.tool_gap_probability,
                )
            else:
                h_gr = robust_normalize(h_gr)
        else:
            h_gr = np.asarray(case["h_gr"], dtype=np.float32).copy()
        visible_position = np.where(visible > 0.5, target_position, 0.0).astype(np.float32)
        return {
            "h_gr": torch.from_numpy(h_gr),
            "t_gr": torch.from_numpy(t_gr.copy()),
            "target_position": torch.from_numpy(target_position),
            "visible_position": torch.from_numpy(visible_position),
            "visible_mask": torch.from_numpy(visible.astype(np.float32)),
            "clean_gr": torch.from_numpy(clean_gr),
            "true_tvt": torch.from_numpy(true_tvt),
            "tvt_min": torch.tensor(float(tvt_grid[0]), dtype=torch.float32),
            "tvt_max": torch.tensor(float(tvt_grid[-1]), dtype=torch.float32),
            "well_id": str(case["well_id"]),
        }


def numeric_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def load_pretrained(model: torch.nn.Module, checkpoint: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def continuity_loss(probabilities: torch.Tensor, target: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    grid = torch.arange(probabilities.shape[-1], device=probabilities.device, dtype=torch.float32)
    expected = torch.sum(probabilities * grid[None, None], dim=-1)
    pred_d2 = expected[:, 2:] - 2.0 * expected[:, 1:-1] + expected[:, :-2]
    true_d2 = target[:, 2:] - 2.0 * target[:, 1:-1] + target[:, :-2]
    future = (visible[:, 2:] < 0.5).float()
    return torch.sum(torch.nn.functional.smooth_l1_loss(pred_d2, true_d2, reduction="none") * future) / future.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None) -> dict[str, float]:
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    reconstruction_squared_error = 0.0
    count = 0
    well_rmse: list[float] = []
    for raw_batch in loader:
        batch = numeric_to_device(raw_batch, device)
        image = build_matching_image_torch(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )
        if device.type == "cuda":
            image = image.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(image)
        probabilities = torch.softmax(logits.float(), dim=-1)
        grid = torch.arange(logits.shape[-1], device=device, dtype=torch.float32)
        expected = torch.sum(probabilities * grid[None, None], dim=-1)
        scale = (batch["tvt_max"] - batch["tvt_min"])[:, None] / max(logits.shape[-1] - 1, 1)
        pred_tvt = batch["tvt_min"][:, None] + expected * scale
        future = batch["visible_mask"] < 0.5
        error = pred_tvt - batch["true_tvt"]
        reconstructed = torch.bmm(probabilities, batch["t_gr"].float().unsqueeze(-1)).squeeze(-1)
        reconstruction_error = reconstructed - batch["clean_gr"]
        squared_error += float(torch.sum(error[future].square()).cpu())
        absolute_error += float(torch.sum(error[future].abs()).cpu())
        reconstruction_squared_error += float(torch.sum(reconstruction_error[future].square()).cpu())
        count += int(future.sum().cpu())
        for row in range(error.shape[0]):
            mask = future[row]
            well_rmse.append(float(torch.sqrt(torch.mean(error[row][mask].square())).cpu()))
    return {
        "tvt_rmse_ft": math.sqrt(squared_error / max(count, 1)),
        "tvt_mae_ft": absolute_error / max(count, 1),
        "median_well_tvt_rmse_ft": float(np.median(well_rmse)),
        "reconstruction_rmse": math.sqrt(reconstruction_squared_error / max(count, 1)),
        "eval_rows": count,
    }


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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--base", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--position-weight", type=float, default=1.0)
    parser.add_argument("--position-units", choices=["bins", "feet"], default="bins")
    parser.add_argument("--position-sigma-ft", type=float, default=1.5)
    parser.add_argument("--position-radius-ft", type=float, default=4.5)
    parser.add_argument("--readout-weight", type=float, default=0.5)
    parser.add_argument("--mixture-weight", type=float, default=0.5)
    parser.add_argument("--multiscale-weight", type=float, default=0.1)
    parser.add_argument("--continuity-weight", type=float, default=0.01)
    parser.add_argument("--visible-loss-weight", type=float, default=0.1)
    parser.add_argument("--geological-probability", type=float, default=0.7)
    parser.add_argument("--layer-gain-std", type=float, default=0.10)
    parser.add_argument("--layer-offset-std", type=float, default=0.15)
    parser.add_argument("--tool-probability", type=float, default=0.7)
    parser.add_argument("--tool-blur-max", type=float, default=3.0)
    parser.add_argument("--tool-noise-max", type=float, default=0.18)
    parser.add_argument("--tool-drift-max", type=float, default=0.12)
    parser.add_argument("--tool-gap-probability", type=float, default=0.25)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp_dtype = None if args.amp == "off" or device.type != "cuda" else (torch.bfloat16 if args.amp == "bf16" else torch.float16)
    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, val_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_train_wells > 0:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells > 0:
        val_paths = val_paths[: args.max_validation_wells]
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
    val_dataset = RealFineTuneDataset(val_paths, repeats=1, augment=False, **dataset_kwargs)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    model = AnisotropicUNetAligner(in_ch=16, base=args.base, dropout=args.dropout).to(device)
    load_pretrained(model, args.init_from)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    train_model = torch.compile(model, mode="max-autotune") if args.compile else model
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    loss_config = ReconstructionLossConfig(
        position_weight=args.position_weight if args.position_units == "bins" else 0.0,
        readout_weight=args.readout_weight,
        mixture_weight=args.mixture_weight,
        multiscale_weight=args.multiscale_weight,
        visible_weight=args.visible_loss_weight,
    )
    config = {
        **vars(args),
        "device": str(device),
        "train_wells": len(train_dataset.cases),
        "validation_wells": len(val_dataset.cases),
        "train_cases_per_epoch": len(train_dataset),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "augmentation_source": "typewell_read_at_true_tvt",
        "augmentation_order": ["tvt_domain_geology", "single_tool_response"],
        "real_h_gr_used_for_training_augmentation": False,
        "future_tvt_is_input": False,
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    progress_path = args.out_dir / "progress.log"
    jsonl_path = args.out_dir / "training_progress.jsonl"
    progress_path.write_text("", encoding="utf-8")
    jsonl_path.write_text("", encoding="utf-8")

    start_time = time.perf_counter()
    baseline_metrics = evaluate(train_model, val_loader, device, amp_dtype)
    best = baseline_metrics["tvt_rmse_ft"]
    torch.save(model.state_dict(), args.out_dir / "best_model.pt")
    (args.out_dir / "baseline_metrics.json").write_text(
        json.dumps(baseline_metrics, indent=2), encoding="utf-8"
    )
    baseline_line = (
        f"epoch 000/{args.epochs:03d} | pretrained baseline | "
        f"val_tvt_rmse {baseline_metrics['tvt_rmse_ft']:.2f} ft | "
        f"median {baseline_metrics['median_well_tvt_rmse_ft']:.2f} ft | "
        f"recon {baseline_metrics['reconstruction_rmse']:.4f} | BEST"
    )
    progress_path.write_text(baseline_line + "\n", encoding="utf-8")
    print(baseline_line, flush=True)
    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        train_model.train()
        loss_sum = 0.0
        count = 0
        epoch_start = time.perf_counter()
        for raw_batch in train_loader:
            batch = numeric_to_device(raw_batch, device)
            image = build_matching_image_torch(
                batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
            )
            if device.type == "cuda":
                image = image.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = train_model(image)
                reconstruction_loss, _, predictions = reconstruction_objective(
                    logits,
                    batch["t_gr"],
                    batch["clean_gr"],
                    batch["target_position"],
                    batch["visible_mask"],
                    loss_config,
                )
                if args.position_units == "feet":
                    tvt_fraction = torch.linspace(
                        0.0, 1.0, logits.shape[-1], device=device, dtype=torch.float32
                    )[None, :]
                    tvt_grid = batch["tvt_min"][:, None] + tvt_fraction * (
                        batch["tvt_max"] - batch["tvt_min"]
                    )[:, None]
                    physical_position = physical_soft_position_loss(
                        torch.log_softmax(logits.float(), dim=-1),
                        batch["true_tvt"].float(),
                        tvt_grid,
                        supervision_weights(
                            batch["visible_mask"], args.visible_loss_weight
                        ).to(device),
                        sigma_ft=args.position_sigma_ft,
                        radius_ft=args.position_radius_ft,
                    )
                    reconstruction_loss = reconstruction_loss + args.position_weight * physical_position
                continuity = continuity_loss(
                    predictions["probabilities"], batch["target_position"], batch["visible_mask"]
                )
                loss = reconstruction_loss + args.continuity_weight * continuity
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            batch_size = int(batch["h_gr"].shape[0])
            loss_sum += float(loss.detach().cpu()) * batch_size
            count += batch_size
        epoch_seconds = time.perf_counter() - epoch_start
        metrics = evaluate(train_model, val_loader, device, amp_dtype)
        improved = metrics["tvt_rmse_ft"] < best
        if improved:
            best = metrics["tvt_rmse_ft"]
            torch.save(model.state_dict(), args.out_dir / "best_model.pt")
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / max(count, 1),
            **metrics,
            "best_tvt_rmse_ft": best,
            "samples_per_second": count / max(epoch_seconds, 1.0e-9),
            "epoch_seconds": epoch_seconds,
            "improved": improved,
            "elapsed_seconds": time.perf_counter() - start_time,
        }
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        line = (
            f"epoch {epoch:03d}/{args.epochs:03d} | loss {record['train_loss']:.5f} | "
            f"val_tvt_rmse {metrics['tvt_rmse_ft']:.2f} ft | median {metrics['median_well_tvt_rmse_ft']:.2f} ft | "
            f"recon {metrics['reconstruction_rmse']:.4f} | best {best:.2f} ft | "
            f"{record['samples_per_second']:.1f} samples/s" + (" | BEST" if improved else "")
        )
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    summary = {
        **config,
        "baseline_validation_tvt_rmse_ft": baseline_metrics["tvt_rmse_ft"],
        "best_validation_tvt_rmse_ft": best,
        "epochs_completed": args.epochs,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
