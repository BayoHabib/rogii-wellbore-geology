#!/usr/bin/env python3
"""Fine-tune the reference-calibrated matcher on augmented real Typewells."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.reference_calibrated_debug import save_debug_figures  # noqa: E402
from experiments.run_real_typewell_reconstruction_finetune import (  # noqa: E402
    RealFineTuneDataset,
    split_fold,
)
from experiments.train_reference_calibrated_typewell_model import (  # noqa: E402
    append_metrics,
    make_scheduler,
    resolve_amp_dtype,
    resolve_device,
    run_epoch,
)
from models.reference_calibrated_typewell_model import (  # noqa: E402
    ReferenceCalibratedTypewellConfig,
    ReferenceCalibratedTypewellModel,
)
from models.reference_calibrated_typewell_training import (  # noqa: E402
    ReferenceCalibratedLossConfig,
    TrainingPhase,
    build_phase_optimizer,
)


class ReferenceRealFineTuneDataset(RealFineTuneDataset):
    def __getitem__(self, index: int):
        sample = super().__getitem__(index)
        sample["path"] = sample["target_position"]
        return sample


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-fraction", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--geological-probability", type=float, default=0.7)
    parser.add_argument("--layer-gain-std", type=float, default=0.10)
    parser.add_argument("--layer-offset-std", type=float, default=0.15)
    parser.add_argument("--tool-probability", type=float, default=0.7)
    parser.add_argument("--tool-blur-max", type=float, default=3.0)
    parser.add_argument("--tool-noise-max", type=float, default=0.18)
    parser.add_argument("--tool-drift-max", type=float, default=0.12)
    parser.add_argument("--tool-gap-probability", type=float, default=0.25)
    parser.add_argument("--debug-every", type=int, default=5)
    parser.add_argument("--debug-cases", type=int, default=6)
    parser.add_argument("--debug-pool-cases", type=int, default=64)
    parser.add_argument("--amp", choices=["auto", "off", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


@torch.no_grad()
def evaluate_tvt_feet(
    model: ReferenceCalibratedTypewellModel,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    well_rmse: list[float] = []
    for raw_batch in loader:
        batch = {
            name: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for name, value in raw_batch.items()
        }
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model(
                batch["h_gr"].unsqueeze(1),
                batch["t_gr"].unsqueeze(1),
                batch["visible_position"],
                batch["visible_mask"],
            )
        scale = (batch["tvt_max"] - batch["tvt_min"])[:, None] / max(output["position_logits"].shape[-1] - 1, 1)
        predicted_tvt = batch["tvt_min"][:, None] + output["expected_position"].float() * scale
        error = predicted_tvt - batch["true_tvt"]
        future = batch["visible_mask"] < 0.5
        squared_error += float(error[future].square().sum())
        absolute_error += float(error[future].abs().sum())
        count += int(future.sum())
        for index in range(error.shape[0]):
            well_rmse.append(float(torch.sqrt(error[index][future[index]].square().mean())))
    return {
        "tvt_rmse_ft": math.sqrt(squared_error / max(count, 1)),
        "tvt_mae_ft": absolute_error / max(count, 1),
        "median_well_tvt_rmse_ft": float(np.median(well_rmse)),
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(args.amp, device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model_config = ReferenceCalibratedTypewellConfig(**checkpoint["model_config"])
    loss_config = ReferenceCalibratedLossConfig(**checkpoint.get("loss_config", {}))
    model = ReferenceCalibratedTypewellModel(model_config).to(device)
    model.load_state_dict(checkpoint["model"])

    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_train_wells > 0:
        train_paths = train_paths[: args.max_train_wells]
    if args.max_validation_wells > 0:
        validation_paths = validation_paths[: args.max_validation_wells]
    dataset_options = dict(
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
    train_dataset = ReferenceRealFineTuneDataset(
        train_paths, repeats=args.repeats, augment=True, **dataset_options
    )
    validation_dataset = ReferenceRealFineTuneDataset(
        validation_paths, repeats=1, augment=False, **dataset_options
    )
    loader_options: dict[str, object] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_options["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)

    optimizer = build_phase_optimizer(model, TrainingPhase.JOINT, args.lr, args.weight_decay)
    scheduler = make_scheduler(
        optimizer, args.epochs * len(train_loader), args.warmup_fraction, args.min_lr_ratio
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    config = {
        "arguments": vars(args),
        "model": asdict(model_config),
        "loss": asdict(loss_config),
        "train_wells": len(train_dataset.cases),
        "validation_wells": len(validation_dataset.cases),
        "augmentation_source": "real_typewell_sampled_on_true_tvt",
        "real_horizontal_gr_used_for_training": False,
        "real_horizontal_gr_used_for_validation": True,
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    baseline = evaluate_tvt_feet(model, validation_loader, device, amp_dtype)
    best = baseline["tvt_rmse_ft"]
    baseline_state = {
        "model": model.state_dict(),
        "model_config": asdict(model_config),
        "loss_config": asdict(loss_config),
        "epoch": 0,
        "validation": baseline,
    }
    torch.save(baseline_state, args.out_dir / "best.pt")
    (args.out_dir / "baseline_metrics.json").write_text(
        json.dumps(baseline, indent=2), encoding="utf-8"
    )
    print(f"baseline tvt_rmse={best:.3f} ft median={baseline['median_well_tvt_rmse_ft']:.3f} ft", flush=True)
    save_debug_figures(
        model, validation_loader, device, amp_dtype, args.out_dir, "baseline",
        args.debug_pool_cases, args.debug_cases,
    )
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        train_metrics = run_epoch(
            model, train_loader, TrainingPhase.JOINT, loss_config, device, amp_dtype,
            optimizer, scheduler, scaler, args.grad_clip,
        )
        validation_metrics = run_epoch(
            model, validation_loader, TrainingPhase.JOINT, loss_config, device, amp_dtype,
            None, None, scaler, args.grad_clip,
        )
        tvt_metrics = evaluate_tvt_feet(model, validation_loader, device, amp_dtype)
        improved = tvt_metrics["tvt_rmse_ft"] < best
        best = min(best, tvt_metrics["tvt_rmse_ft"])
        row: dict[str, object] = {
            "phase": "real_joint",
            "phase_epoch": epoch,
            "global_epoch": epoch,
            "seconds": time.perf_counter() - started,
            "lr": optimizer.param_groups[0]["lr"],
        }
        row.update({f"train_{name}": value for name, value in train_metrics.items()})
        row.update({f"validation_{name}": value for name, value in validation_metrics.items()})
        append_metrics(args.out_dir / "metrics.csv", row)
        state = {
            "model": model.state_dict(),
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
            "epoch": epoch,
            "validation": {**validation_metrics, **tvt_metrics},
        }
        torch.save(state, args.out_dir / "last.pt")
        if improved:
            torch.save(state, args.out_dir / "best.pt")
        print(
            f"epoch {epoch:03d}/{args.epochs:03d} train={train_metrics['total']:.5f} "
            f"validation={validation_metrics['total']:.5f} tvt_rmse={tvt_metrics['tvt_rmse_ft']:.3f} ft "
            f"median={tvt_metrics['median_well_tvt_rmse_ft']:.3f} ft best={best:.3f} ft"
            + (" BEST" if improved else ""),
            flush=True,
        )
        if args.debug_every > 0 and (epoch % args.debug_every == 0 or epoch == args.epochs):
            save_debug_figures(
                model, validation_loader, device, amp_dtype, args.out_dir,
                f"epoch_{epoch:03d}", args.debug_pool_cases, args.debug_cases,
            )


if __name__ == "__main__":
    main()
