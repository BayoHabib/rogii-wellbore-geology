#!/usr/bin/env python3
"""Supervise the structural local matcher on real ROGII wells.

The previous audit showed that the correct S offset is usually inside the
candidate window, but raw cosine/distance evidence does not select it.  This
script trains only the feature encoder and learned stage matchers to predict the
correct local offset around perturbed structural trajectories.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.train_structural_deformable_registration_real import (  # noqa: E402
    NPZ_DEFAULT,
    StructuralRegistrationDataset,
    TrainConfig as RegistrationTrainConfig,
    collate,
    list_npz_paths,
    to_device,
    write_csv,
)
from models.structural_deformable_registration import (  # noqa: E402
    StructuralDeformableRegistration,
    StructuralRegistrationConfig,
    finite_difference_rate,
)


@dataclass
class MatcherTrainConfig:
    data_root: str = NPZ_DEFAULT
    split: str = "train"
    out_dir: str = "outputs/structural_offset_matcher_real"
    fold: int = 0
    n_folds: int = 5
    max_wells: int = 0
    seed: int = 23
    n_h: int = 512
    n_t: int = 512
    min_visible: int = 40
    min_eval: int = 100
    tail_ft: float = 800.0
    max_visible: int = 256
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    epochs: int = 25
    batch_size: int = 8
    lr: float = 7.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 5.0
    hidden: int = 48
    embedding_dim: int = 24
    stage_hidden: int = 48
    matcher_hidden: int = 64
    dropout: float = 0.05
    num_workers: int = 0
    device: str = "auto"
    log_every: int = 20
    expected_offset_weight: float = 0.10
    entropy_weight: float = 0.005
    perturbation_frac: float = 0.55
    perturbation_control_points: int = 18


def torch_nanmean(values: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(values)
    return torch.where(valid, values, torch.zeros_like(values)).sum() / valid.float().sum().clamp_min(1.0)


def smooth_perturbation(
    batch_size: int,
    length: int,
    radius: float,
    cfg: MatcherTrainConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    n_control = max(2, int(cfg.perturbation_control_points))
    raw = torch.randn(batch_size, 1, n_control, device=device, dtype=dtype)
    smooth = F.interpolate(raw, size=length, mode="linear", align_corners=True).squeeze(1)
    smooth = smooth / smooth.abs().amax(dim=1, keepdim=True).clamp_min(1.0e-6)
    global_shift = torch.empty(batch_size, 1, device=device, dtype=dtype).uniform_(-0.35, 0.35)
    return float(radius) * float(cfg.perturbation_frac) * (0.65 * smooth + global_shift)


def stage_reference_s(
    stage_index: int,
    stage_radius: float,
    geometry_s: torch.Tensor,
    target_s: torch.Tensor,
    cfg: MatcherTrainConfig,
) -> torch.Tensor:
    batch_size, length = target_s.shape
    perturb = smooth_perturbation(
        batch_size,
        length,
        stage_radius,
        cfg,
        target_s.device,
        target_s.dtype,
    )
    if stage_index == 0:
        return geometry_s + perturb
    return target_s + perturb


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype, device=values.device)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def offset_labels(
    target_offset: torch.Tensor,
    valid: torch.Tensor,
    offsets: torch.Tensor,
    target_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    distances = (target_offset[..., None] - offsets[None, None, :]).abs()
    labels = distances.argmin(dim=-1)
    in_radius = target_offset.abs() <= float(offsets.abs().amax())
    chosen_valid = valid.gather(2, labels[..., None]).squeeze(-1)
    label_mask = target_mask.bool() & in_radius & chosen_valid
    snapped = offsets[labels]
    return labels, label_mask, snapped


def stage_logits(
    model: StructuralDeformableRegistration,
    h_features: dict[str, torch.Tensor],
    t_features: dict[str, torch.Tensor],
    horizontal_md: torch.Tensor,
    horizontal_z: torch.Tensor,
    tvt_type: torch.Tensor,
    geometry_s: torch.Tensor,
    current_s: torch.Tensor,
    stage,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    geometry_rate_s = finite_difference_rate(geometry_s, horizontal_md)
    residual_rate_s = finite_difference_rate(current_s - geometry_s, horizontal_md)
    raw_correlation, valid = model._correlation_features(
        h_features,
        t_features,
        tvt_type,
        horizontal_z,
        current_s,
        stage,
    )
    context_features = [
        h_features["context"],
        geometry_rate_s[..., None],
        residual_rate_s[..., None],
        model._normalized_md(horizontal_md)[..., None],
        model._normalized_z(horizontal_z)[..., None],
    ]
    matcher_input = torch.cat([raw_correlation, *context_features], dim=-1).transpose(1, 2).contiguous()
    logits = model.stage_matchers[stage.name](matcher_input)
    offsets = torch.linspace(
        -stage.radius_s,
        stage.radius_s,
        stage.n_offsets,
        device=current_s.device,
        dtype=current_s.dtype,
    )
    return logits, valid, offsets


def matcher_step(
    model: StructuralDeformableRegistration,
    batch: dict,
    cfg: MatcherTrainConfig,
    train: bool,
) -> tuple[torch.Tensor, list[dict[str, float | str]]]:
    horizontal_x = batch["horizontal_x"]
    typewell_x = batch["typewell_x"]
    horizontal_md = batch["horizontal_md"]
    horizontal_z = batch["horizontal_z"]
    tvt_type = batch["tvt_type"]
    geometry_s = batch["geometry_s"]
    target_s = batch["target_tvt"] + horizontal_z
    target_mask = batch["target_mask"].bool()

    h_features = model.encoder.encode_horizontal(horizontal_x)
    t_features = model.encoder.encode_typewell(typewell_x)
    losses = []
    rows = []
    for stage_index, stage in enumerate(model.cfg.stages):
        current_s = stage_reference_s(stage_index, stage.radius_s, geometry_s, target_s, cfg)
        logits, valid, offsets = stage_logits(
            model,
            h_features,
            t_features,
            horizontal_md,
            horizontal_z,
            tvt_type,
            geometry_s,
            current_s,
            stage,
        )
        target_offset = target_s - current_s
        labels, label_mask, snapped = offset_labels(target_offset, valid, offsets, target_mask)
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_labels = labels.reshape(-1)
        flat_mask = label_mask.reshape(-1)
        if not bool(flat_mask.any()):
            continue
        ce = F.cross_entropy(flat_logits, flat_labels, reduction="none").reshape_as(labels)
        prob = torch.softmax(logits, dim=-1)
        expected = (prob * offsets[None, None, :]).sum(dim=-1)
        expected_loss = F.smooth_l1_loss(expected, target_offset, reduction="none", beta=max(stage.radius_s / 10.0, 1.0))
        entropy = -(prob * prob.clamp_min(1.0e-8).log()).sum(dim=-1)
        loss = (
            masked_mean(ce, label_mask)
            + float(cfg.expected_offset_weight) * masked_mean(expected_loss, label_mask)
            - float(cfg.entropy_weight) * masked_mean(entropy, label_mask)
        )
        losses.append(loss)

        pred_idx = logits.argmax(dim=-1)
        pred_offset = offsets[pred_idx]
        active = label_mask & (target_offset.abs() > 1.0)
        direction = torch.sign(pred_offset[active]) == torch.sign(target_offset[active])
        rows.append(
            {
                "stage": stage.name,
                "loss": float(loss.detach().cpu()),
                "ce": float(masked_mean(ce, label_mask).detach().cpu()),
                "inside_radius_frac": float(((target_offset.abs() <= stage.radius_s) & target_mask).float().sum().detach().cpu() / target_mask.float().sum().detach().cpu().clamp_min(1.0)),
                "top1": float(((pred_idx == labels) & label_mask).float().sum().detach().cpu() / label_mask.float().sum().detach().cpu().clamp_min(1.0)),
                "pred_offset_mae": float(masked_mean((pred_offset - target_offset).abs(), label_mask).detach().cpu()),
                "oracle_offset_mae": float(masked_mean((snapped - target_offset).abs(), label_mask).detach().cpu()),
                "direction_accuracy": float(direction.float().mean().detach().cpu()) if bool(active.any()) else float("nan"),
                "valid_points": float(label_mask.float().sum().detach().cpu()),
            }
        )
    total = torch.stack(losses).mean() if losses else horizontal_x.new_zeros(())
    return total, rows


def aggregate_stage_rows(rows: list[dict]) -> list[dict]:
    stages = sorted({r["stage"] for r in rows})
    out = []
    for stage in stages:
        part = [r for r in rows if r["stage"] == stage]
        rec = {"stage": stage}
        for key in part[0]:
            if key == "stage":
                continue
            vals = [float(r[key]) for r in part if np.isfinite(float(r[key]))]
            rec[key] = float(np.mean(vals)) if vals else float("nan")
        out.append(rec)
    return out


@torch.no_grad()
def evaluate(model: StructuralDeformableRegistration, loader: DataLoader, device: torch.device, cfg: MatcherTrainConfig) -> dict:
    model.eval()
    all_stage_rows = []
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        batch = to_device(batch, device)
        loss, rows = matcher_step(model, batch, cfg, train=False)
        total_loss += float(loss.detach().cpu())
        n_batches += 1
        all_stage_rows.extend(rows)
    stage_rows = aggregate_stage_rows(all_stage_rows)
    return {"loss": total_loss / max(n_batches, 1), "stage_rows": stage_rows}


def make_registration_cfg(cfg: MatcherTrainConfig) -> RegistrationTrainConfig:
    return RegistrationTrainConfig(
        data_root=cfg.data_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        fold=cfg.fold,
        n_folds=cfg.n_folds,
        max_wells=cfg.max_wells,
        seed=cfg.seed,
        n_h=cfg.n_h,
        n_t=cfg.n_t,
        min_visible=cfg.min_visible,
        min_eval=cfg.min_eval,
        tail_ft=cfg.tail_ft,
        max_visible=cfg.max_visible,
        blend_ft=cfg.blend_ft,
        blend_power=cfg.blend_power,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        hidden=cfg.hidden,
        embedding_dim=cfg.embedding_dim,
        stage_hidden=cfg.stage_hidden,
        dropout=cfg.dropout,
        num_workers=cfg.num_workers,
        device=cfg.device,
        log_every=cfg.log_every,
    )


def train(cfg: MatcherTrainConfig) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = list_npz_paths(Path(cfg.data_root), cfg.split, cfg.max_wells, cfg.seed)
    val_paths = [p for i, p in enumerate(paths) if i % cfg.n_folds == cfg.fold]
    train_paths = [p for i, p in enumerate(paths) if i % cfg.n_folds != cfg.fold]
    reg_cfg = make_registration_cfg(cfg)
    train_ds = StructuralRegistrationDataset(train_paths, reg_cfg)
    val_ds = StructuralRegistrationDataset(val_paths, reg_cfg)
    if not train_ds or not val_ds:
        raise RuntimeError(f"empty dataset: train={len(train_ds)} val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    model = StructuralDeformableRegistration(
        StructuralRegistrationConfig(
            h_in=3,
            t_in=3,
            hidden=cfg.hidden,
            embedding_dim=cfg.embedding_dim,
            stage_hidden=cfg.stage_hidden,
            dropout=cfg.dropout,
            learned_matcher=True,
            matcher_hidden=cfg.matcher_hidden,
        )
    ).to(device)
    trainable = list(model.encoder.parameters()) + list(model.stage_matchers.parameters())
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    best = {"loss": float("inf"), "epoch": 0}
    history = []
    print(
        f"[struct_matcher] device={device} train={len(train_ds)} val={len(val_ds)} "
        f"trainable={sum(p.numel() for p in trainable)}",
        flush=True,
    )
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        train_rows = []
        total = 0.0
        n_batches = 0
        for step, batch in enumerate(train_loader, 1):
            batch = to_device(batch, device)
            loss, rows = matcher_step(model, batch, cfg, train=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            opt.step()
            total += float(loss.detach().cpu())
            n_batches += 1
            train_rows.extend(rows)
            if step % cfg.log_every == 0:
                print(f"[struct_matcher] ep={epoch:03d} step={step:04d}/{len(train_loader)} loss={total/max(n_batches,1):.4f}", flush=True)
        sched.step()
        train_stage = aggregate_stage_rows(train_rows)
        val = evaluate(model, val_loader, device, cfg)
        rec = {
            "epoch": epoch,
            "train_loss": total / max(n_batches, 1),
            "val_loss": val["loss"],
            "sec": time.time() - t0,
        }
        for row in val["stage_rows"]:
            prefix = f"val_{row['stage']}_"
            rec[prefix + "top1"] = row["top1"]
            rec[prefix + "pred_offset_mae"] = row["pred_offset_mae"]
            rec[prefix + "direction_accuracy"] = row["direction_accuracy"]
        history.append(rec)
        write_csv(out_dir / "history.csv", history)
        write_csv(out_dir / "train_stage_latest.csv", train_stage)
        write_csv(out_dir / "val_stage_latest.csv", val["stage_rows"])
        print(
            f"[struct_matcher] ep={epoch:03d} train={rec['train_loss']:.4f} val={rec['val_loss']:.4f} "
            + " ".join(
                f"{r['stage']}:top1={r['top1']:.3f},mae={r['pred_offset_mae']:.2f},dir={r['direction_accuracy']:.3f}"
                for r in val["stage_rows"]
            )
            + f" sec={rec['sec']:.1f}",
            flush=True,
        )
        if val["loss"] < best["loss"]:
            best = {"loss": val["loss"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "best": best}, out_dir / "best_matcher.pt")
            write_csv(out_dir / "val_stage_best.csv", val["stage_rows"])
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "n_train": len(train_ds), "n_val": len(val_ds)}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    for field, value in asdict(MatcherTrainConfig()).items():
        parser.add_argument("--" + field.replace("_", "-"), type=type(value), default=value)
    cfg = MatcherTrainConfig(**vars(parser.parse_args()))
    train(cfg)


if __name__ == "__main__":
    main()
