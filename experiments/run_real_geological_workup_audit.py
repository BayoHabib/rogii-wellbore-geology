#!/usr/bin/env python3
"""Real-data audit for preliminary geological workup.

This experiment intentionally stops before TVT path decoding. It trains the
feature pyramid to reproduce intermediate geological judgements on real NPZ
wells: local trajectory regime, durable anchor break, Typewell ambiguity, and
geological evidence over Typewell positions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_geological_feature_pyramid_real_npz_audit import (  # noqa: E402
    RealWellStore,
    anchor_metrics,
    append_jsonl,
    gather_targets,
    make_sample,
    mean_rows,
    set_seed,
    split_indices,
    tvt_error_metrics,
)
from models.geological_feature_pyramid import (  # noqa: E402
    GeologicalAuxiliaryHeads,
    GeologicalFeaturePyramid,
    GeologicalWorkupConfig,
    GeologicalWorkupHead,
    PyramidConfig,
    auxiliary_loss,
    local_signed_rate,
    retrieval_metrics,
)


def local_mean_at_points(values: torch.Tensor, indices: torch.Tensor, radius: int) -> torch.Tensor:
    pad = int(radius)
    pooled = F.avg_pool1d(F.pad(values[:, None], (pad, pad), mode="replicate"), kernel_size=2 * pad + 1, stride=1)
    return pooled[:, 0].gather(1, indices)


def durable_break_targets(
    sample: dict[str, torch.Tensor | str],
    threshold_ft: float,
    radius: int,
    min_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    signed_err = sample["true_tvt"] - sample["anchor_tvt"]  # type: ignore[operator]
    assert isinstance(signed_err, torch.Tensor)
    abs_err = signed_err.abs()
    local_abs = local_mean_at_points(abs_err, h_indices, radius=radius)
    above = (abs_err >= float(threshold_ft)).float()
    local_fraction = local_mean_at_points(above, h_indices, radius=radius)
    target = ((local_abs >= float(threshold_ft)) & (local_fraction >= float(min_fraction))).to(signed_err.dtype)
    signed_context = local_mean_at_points(signed_err, h_indices, radius=radius)
    signed_context = (signed_context / max(float(threshold_ft), 1.0)).clamp(-4.0, 4.0)
    return target, signed_context


def regime_targets(
    sample: dict[str, torch.Tensor | str],
    h_indices: torch.Tensor,
    context_radius: int,
    safe_threshold_ft: float,
    drift_threshold_ft: float,
    oscillation_radius: int,
    oscillation_amp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    signed_err = sample["true_tvt"] - sample["anchor_tvt"]  # type: ignore[operator]
    assert isinstance(signed_err, torch.Tensor)
    abs_err = signed_err.abs()
    signed_context = local_mean_at_points(signed_err, h_indices, radius=context_radius)
    abs_context = local_mean_at_points(abs_err, h_indices, radius=context_radius)
    target = torch.zeros_like(signed_context, dtype=torch.long)
    target = torch.where(signed_context >= float(drift_threshold_ft), torch.ones_like(target), target)
    target = torch.where(signed_context <= -float(drift_threshold_ft), torch.full_like(target, 2), target)
    target = torch.where(abs_context < float(safe_threshold_ft), torch.zeros_like(target), target)

    # Oscillation proxy: durable high-amplitude error with repeated sign changes.
    sign = torch.sign(signed_err)
    changes = (sign[:, 1:] * sign[:, :-1] < 0).float()
    changes = F.pad(changes, (1, 0), mode="replicate")
    change_count = local_mean_at_points(changes, h_indices, radius=oscillation_radius) * (2 * oscillation_radius + 1)
    pad = oscillation_radius
    padded = F.pad(signed_err[:, None], (pad, pad), mode="replicate")
    windows = padded.unfold(-1, 2 * pad + 1, 1)[:, 0]
    gather = h_indices[..., None].expand(-1, -1, windows.shape[-1])
    selected = windows.gather(1, gather)
    amplitude = selected.max(dim=-1).values - selected.min(dim=-1).values
    oscillating = (change_count >= 2.0) & (amplitude >= float(oscillation_amp))
    target = torch.where(oscillating, torch.full_like(target, 3), target)
    return target, signed_context


def focal_binary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
    prob = torch.sigmoid(logits)
    pt = torch.where(target >= 0.5, prob, 1.0 - prob)
    modulator = (1.0 - pt).clamp_min(1.0e-4).pow(float(gamma))
    return (modulator * bce).mean()


def typewell_ambiguity_proxy(typewell_gr: torch.Tensor) -> torch.Tensor:
    """Cheap real-data proxy for repeated/ambiguous Typewell motifs.

    It quantizes standardized GR, local gradient, and smoothed GR. Positions
    that fall in commonly repeated primitive bins receive higher ambiguity.
    """
    x = typewell_gr[:, 0]
    x = (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True).clamp_min(1.0e-4)
    grad = F.pad(x[:, 1:] - x[:, :-1], (1, 0))
    smooth = F.avg_pool1d(F.pad(x[:, None], (4, 4), mode="reflect"), kernel_size=9, stride=1)[:, 0]
    feats = torch.stack([x.clamp(-3, 3), grad.clamp(-1, 1) * 3.0, smooth.clamp(-3, 3)], dim=-1)
    q = torch.clamp(((feats + 3.0) / 6.0 * 15.0).round().long(), 0, 15)
    code = q[..., 0] + 16 * q[..., 1] + 256 * q[..., 2]
    targets = []
    for row in code:
        unique, inverse, counts = torch.unique(row, return_inverse=True, return_counts=True)
        del unique
        repeated = counts[inverse].float()
        repeated = torch.log1p(repeated)
        repeated = (repeated - repeated.min()) / (repeated.max() - repeated.min()).clamp_min(1.0e-6)
        targets.append(repeated)
    return torch.stack(targets, dim=0)


def binary_metrics(logits: torch.Tensor, target: torch.Tensor, prefix: str) -> dict[str, float]:
    prob = torch.sigmoid(logits)
    pred = prob >= 0.5
    tgt = target >= 0.5
    tp = (pred & tgt).float().sum()
    fp = (pred & ~tgt).float().sum()
    fn = (~pred & tgt).float().sum()
    return {
        f"{prefix}_accuracy": float((pred == tgt).float().mean()),
        f"{prefix}_precision": float(tp / (tp + fp).clamp_min(1.0)),
        f"{prefix}_recall": float(tp / (tp + fn).clamp_min(1.0)),
        f"{prefix}_target_rate": float(tgt.float().mean()),
        f"{prefix}_prob_mean": float(prob.mean()),
    }


def ambiguity_metrics(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = torch.sigmoid(logits)
    pred_c = pred - pred.mean(dim=-1, keepdim=True)
    target_c = target - target.mean(dim=-1, keepdim=True)
    corr = (pred_c * target_c).mean(dim=-1) / (
        pred_c.square().mean(dim=-1).sqrt() * target_c.square().mean(dim=-1).sqrt()
    ).clamp_min(1.0e-6)
    return {
        "ambiguity_bce": float(F.binary_cross_entropy_with_logits(logits, target)),
        "ambiguity_corr": float(corr.mean()),
        "ambiguity_pred_mean": float(pred.mean()),
        "ambiguity_target_mean": float(target.mean()),
    }


def compute_losses(
    sample: dict[str, torch.Tensor | str],
    pyramid: GeologicalFeaturePyramid,
    heads: GeologicalAuxiliaryHeads,
    workup: GeologicalWorkupHead,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_indices, _, _ = gather_targets(sample)
    break_target, anchor_error = durable_break_targets(
        sample,
        args.break_threshold_ft,
        args.break_radius,
        args.break_min_fraction,
    )
    regime_target, true_rate = regime_targets(
        sample,
        h_indices,
        context_radius=args.regime_context_radius,
        safe_threshold_ft=args.safe_threshold_ft,
        drift_threshold_ft=args.drift_threshold_ft,
        oscillation_radius=args.oscillation_radius,
        oscillation_amp=args.oscillation_amp,
    )
    geometry_rate = local_signed_rate(sample["geometry_index"], h_indices, radius=args.rate_radius)  # type: ignore[arg-type]
    ambiguity_target = typewell_ambiguity_proxy(sample["typewell_gr"])  # type: ignore[arg-type]

    h_features = pyramid(sample["horizontal_gr"], sample["horizontal_aux"], domain="horizontal")  # type: ignore[arg-type]
    t_features = pyramid(sample["typewell_gr"], sample["type_axis"], domain="typewell")  # type: ignore[arg-type]
    out = workup(
        h_features,
        t_features,
        h_indices,
        geometry_rate=geometry_rate,
        anchor_error=anchor_error,
    )
    evidence_loss = F.cross_entropy(out["evidence_logits"].reshape(-1, out["evidence_logits"].shape[-1]), target_indices.reshape(-1))
    flat_regime = regime_target.reshape(-1)
    counts = torch.bincount(flat_regime, minlength=out["regime_logits"].shape[-1]).to(out["regime_logits"].dtype)
    regime_weights = (flat_regime.numel() / counts.clamp_min(1.0)).sqrt()
    regime_weights = regime_weights / regime_weights.mean().clamp_min(1.0e-6)
    regime_weights = regime_weights.clamp(0.25, 8.0)
    regime_loss = F.cross_entropy(
        out["regime_logits"].reshape(-1, out["regime_logits"].shape[-1]),
        flat_regime,
        weight=regime_weights,
    )
    pos = break_target.sum()
    neg = break_target.numel() - pos
    pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 20.0)
    break_loss = focal_binary_loss(out["break_logits"], break_target, pos_weight=pos_weight, gamma=args.break_focal_gamma)
    ambiguity_loss = F.binary_cross_entropy_with_logits(out["typewell_ambiguity_logits"], ambiguity_target)

    h_aux_predictions = heads(h_features)
    t_aux_predictions = heads(t_features)
    h_aux_targets = pyramid.front_end.targets(sample["horizontal_gr"])  # type: ignore[arg-type]
    t_aux_targets = pyramid.front_end.targets(sample["typewell_gr"])  # type: ignore[arg-type]
    h_aux_loss, _ = auxiliary_loss(h_aux_predictions, h_aux_targets)
    t_aux_loss, _ = auxiliary_loss(t_aux_predictions, t_aux_targets)
    aux_loss = h_aux_loss + t_aux_loss

    total = (
        args.evidence_weight * evidence_loss
        + args.regime_weight * regime_loss
        + args.break_weight * break_loss
        + args.ambiguity_weight * ambiguity_loss
        + args.aux_weight * aux_loss
    )
    metrics = {
        "loss": float(total.detach()),
        "evidence_loss": float(evidence_loss.detach()),
        "regime_loss": float(regime_loss.detach()),
        "break_loss": float(break_loss.detach()),
        "ambiguity_loss": float(ambiguity_loss.detach()),
        "aux_loss": float(aux_loss.detach()),
        "regime_context_abs": float(true_rate.abs().mean()),
    }
    return total, metrics


@torch.no_grad()
def evaluate_one(
    sample: dict[str, torch.Tensor | str],
    pyramid: GeologicalFeaturePyramid,
    workup: GeologicalWorkupHead,
    args: argparse.Namespace,
) -> dict[str, float]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_indices, _, _ = gather_targets(sample)
    break_target, anchor_error = durable_break_targets(
        sample,
        args.break_threshold_ft,
        args.break_radius,
        args.break_min_fraction,
    )
    regime_target, _ = regime_targets(
        sample,
        h_indices,
        context_radius=args.regime_context_radius,
        safe_threshold_ft=args.safe_threshold_ft,
        drift_threshold_ft=args.drift_threshold_ft,
        oscillation_radius=args.oscillation_radius,
        oscillation_amp=args.oscillation_amp,
    )
    geometry_rate = local_signed_rate(sample["geometry_index"], h_indices, radius=args.rate_radius)  # type: ignore[arg-type]
    ambiguity_target = typewell_ambiguity_proxy(sample["typewell_gr"])  # type: ignore[arg-type]
    h_features = pyramid(sample["horizontal_gr"], sample["horizontal_aux"], domain="horizontal")  # type: ignore[arg-type]
    t_features = pyramid(sample["typewell_gr"], sample["type_axis"], domain="typewell")  # type: ignore[arg-type]
    out = workup(h_features, t_features, h_indices, geometry_rate=geometry_rate, anchor_error=anchor_error)

    metrics: dict[str, float] = {}
    metrics.update({f"evidence_{k.replace('@', 'at_')}": v for k, v in retrieval_metrics(out["evidence_logits"], target_indices).items()})
    metrics.update(tvt_error_metrics("evidence", out["evidence_logits"], sample))
    metrics.update(anchor_metrics(sample))
    regime_pred = out["regime_logits"].argmax(dim=-1)
    metrics["regime_accuracy"] = float((regime_pred == regime_target).float().mean())
    for cls, name in enumerate(("stable", "drift_up", "drift_down", "oscillating")):
        mask = regime_target == cls
        metrics[f"regime_{name}_target_rate"] = float(mask.float().mean())
        if mask.any():
            metrics[f"regime_{name}_accuracy"] = float((regime_pred[mask] == cls).float().mean())
    metrics.update(binary_metrics(out["break_logits"], break_target, "break"))
    metrics.update(ambiguity_metrics(out["typewell_ambiguity_logits"], ambiguity_target))
    return metrics


@torch.no_grad()
def evaluate(
    store: RealWellStore,
    val_indices: list[int],
    pyramid: GeologicalFeaturePyramid,
    workup: GeologicalWorkupHead,
    device: torch.device,
    args: argparse.Namespace,
    step: int,
) -> dict[str, float]:
    pyramid.eval()
    workup.eval()
    rng = np.random.default_rng(args.seed + 1000 + step)
    rows = []
    for _ in range(args.val_samples):
        sample = make_sample(
            store.get(int(rng.choice(val_indices))),
            args.crop_len,
            args.points,
            rng,
            device=device,
        )
        rows.append(evaluate_one(sample, pyramid, workup, args))
    return mean_rows(rows)


@torch.no_grad()
def write_debug_figure(
    path: Path,
    sample: dict[str, torch.Tensor | str],
    pyramid: GeologicalFeaturePyramid,
    workup: GeologicalWorkupHead,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_indices, _, _ = gather_targets(sample)
    break_target, anchor_error = durable_break_targets(
        sample,
        args.break_threshold_ft,
        args.break_radius,
        args.break_min_fraction,
    )
    regime_target, _ = regime_targets(
        sample,
        h_indices,
        context_radius=args.regime_context_radius,
        safe_threshold_ft=args.safe_threshold_ft,
        drift_threshold_ft=args.drift_threshold_ft,
        oscillation_radius=args.oscillation_radius,
        oscillation_amp=args.oscillation_amp,
    )
    geometry_rate = local_signed_rate(sample["geometry_index"], h_indices, radius=args.rate_radius)  # type: ignore[arg-type]
    ambiguity_target = typewell_ambiguity_proxy(sample["typewell_gr"])  # type: ignore[arg-type]
    h_features = pyramid(sample["horizontal_gr"], sample["horizontal_aux"], domain="horizontal")  # type: ignore[arg-type]
    t_features = pyramid(sample["typewell_gr"], sample["type_axis"], domain="typewell")  # type: ignore[arg-type]
    out = workup(h_features, t_features, h_indices, geometry_rate=geometry_rate, anchor_error=anchor_error)

    evidence_prob = torch.softmax(out["evidence_logits"][0], dim=-1).detach().cpu().numpy()
    x = h_indices[0].detach().cpu().numpy()
    fig, axes = plt.subplots(5, 1, figsize=(13, 14), constrained_layout=True)
    axes[0].plot(sample["horizontal_gr"][0, 0].detach().cpu().numpy(), color="black", linewidth=1)
    axes[0].scatter(x, sample["horizontal_gr"][0, 0, h_indices[0]].detach().cpu().numpy(), s=10, color="tab:red")
    axes[0].set_title(f"Horizontal GR crop - well {sample['well_id']}")

    axes[1].plot(x, anchor_error[0].detach().cpu().numpy(), label="anchor error / threshold", color="tab:orange")
    axes[1].plot(x, torch.sigmoid(out["break_logits"])[0].detach().cpu().numpy(), label="pred break prob", color="tab:red")
    axes[1].scatter(x, break_target[0].detach().cpu().numpy(), s=10, label="break target", color="black")
    axes[1].legend(loc="best")
    axes[1].set_title("Durable anchor-break workup")

    axes[2].plot(x, regime_target[0].detach().cpu().numpy(), label="target", color="black")
    axes[2].plot(x, out["regime_logits"][0].argmax(dim=-1).detach().cpu().numpy(), label="prediction", color="tab:blue", alpha=0.8)
    axes[2].set_yticks([0, 1, 2, 3], ["stable", "up", "down", "osc"])
    axes[2].set_title("Local regime workup")
    axes[2].legend(loc="best")

    axes[3].plot(sample["typewell_gr"][0, 0].detach().cpu().numpy(), color="black", alpha=0.5, label="Typewell GR")
    axes[3].plot(ambiguity_target[0].detach().cpu().numpy(), color="tab:green", label="ambiguity target")
    axes[3].plot(torch.sigmoid(out["typewell_ambiguity_logits"])[0].detach().cpu().numpy(), color="tab:red", label="ambiguity pred")
    axes[3].set_title("Typewell ambiguity workup")
    axes[3].legend(loc="best")

    im = axes[4].imshow(evidence_prob, aspect="auto", origin="lower", cmap="magma")
    axes[4].plot(target_indices[0].detach().cpu().numpy(), np.arange(target_indices.shape[1]), color="cyan", linewidth=1)
    axes[4].set_title("Geological evidence probability over Typewell index")
    axes[4].set_ylabel("sampled horizontal point")
    axes[4].set_xlabel("Typewell index")
    fig.colorbar(im, ax=axes[4], fraction=0.025)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "training_progress.jsonl"
    if progress_path.exists() and not args.append:
        progress_path.unlink()

    store = RealWellStore(Path(args.data_root), max_cache=args.cache_wells)
    train_indices, val_indices = split_indices(
        len(store),
        args.val_fraction,
        args.seed,
        args.max_train_wells,
        args.max_val_wells,
    )
    pyramid_cfg = PyramidConfig(
        hidden=args.hidden,
        scale_dim=args.scale_dim,
        fused_dim=args.fused_dim,
        dilations=tuple(args.dilations),
        dropout=args.dropout,
        temperature=args.temperature,
    )
    pyramid = GeologicalFeaturePyramid(pyramid_cfg).to(device)
    heads = GeologicalAuxiliaryHeads(pyramid_cfg).to(device)
    workup = GeologicalWorkupHead(
        args.fused_dim,
        GeologicalWorkupConfig(
            hidden=args.workup_hidden,
            evidence_dim=args.evidence_dim,
            temperature=args.evidence_temperature,
        ),
    ).to(device)
    params = list(pyramid.parameters()) + list(heads.parameters()) + list(workup.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    config = {
        "args": vars(args),
        "n_train_wells": len(train_indices),
        "n_val_wells": len(val_indices),
        "pyramid": pyramid_cfg.__dict__,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    rng = np.random.default_rng(args.seed + 17)
    best_score = -math.inf
    best_metrics: dict[str, float] = {}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        pyramid.train()
        heads.train()
        workup.train()
        optimizer.zero_grad(set_to_none=True)
        train_rows = []
        for _ in range(args.accum_samples):
            sample = make_sample(store.get(int(rng.choice(train_indices))), args.crop_len, args.points, rng, device=device)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                loss, metrics = compute_losses(sample, pyramid, heads, workup, args)
                loss = loss / args.accum_samples
            scaler.scale(loss).backward()
            train_rows.append(metrics)
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_metrics = evaluate(store, val_indices, pyramid, workup, device, args, step)
            train_metrics = mean_rows(train_rows)
            row = {
                "step": step,
                "elapsed_sec": time.time() - t0,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            append_jsonl(progress_path, row)
            print(
                "[geo_workup] "
                f"step={step:04d}/{args.steps} "
                f"loss={train_metrics.get('loss', float('nan')):.4f} "
                f"anchor_rmse={val_metrics.get('anchor_tvt_rmse', float('nan')):.2f} "
                f"evidence_rmse={val_metrics.get('evidence_tvt_rmse', float('nan')):.2f} "
                f"evidence_r10={val_metrics.get('evidence_recallat_10', float('nan')):.3f} "
                f"reg_acc={val_metrics.get('regime_accuracy', float('nan')):.3f} "
                f"break_rec={val_metrics.get('break_recall', float('nan')):.3f} "
                f"amb_corr={val_metrics.get('ambiguity_corr', float('nan')):.3f}",
                flush=True,
            )
            score = (
                val_metrics.get("evidence_recallat_10", 0.0)
                + 0.5 * val_metrics.get("regime_accuracy", 0.0)
                + 0.5 * val_metrics.get("break_recall", 0.0)
                + 0.5 * max(val_metrics.get("ambiguity_corr", 0.0), 0.0)
            )
            if score > best_score:
                best_score = score
                best_metrics = dict(val_metrics)
                torch.save(
                    {
                        "pyramid": pyramid.state_dict(),
                        "heads": heads.state_dict(),
                        "workup": workup.state_dict(),
                        "config": config,
                        "step": step,
                        "metrics": val_metrics,
                    },
                    out_dir / "best.pt",
                )
        if args.figure_every > 0 and (step == 1 or step % args.figure_every == 0 or step == args.steps):
            fig_rng = np.random.default_rng(args.seed + 2000 + step)
            sample = make_sample(store.get(int(fig_rng.choice(val_indices))), args.crop_len, args.points, fig_rng, device=device)
            write_debug_figure(out_dir / "debug" / f"step_{step:04d}_workup.png", sample, pyramid, workup, args)

    summary = {"best_score": best_score, "best_metrics": best_metrics, "elapsed_sec": time.time() - t0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/real_geological_workup_audit")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=911)
    p.add_argument("--append", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--max-train-wells", type=int, default=512)
    p.add_argument("--max-val-wells", type=int, default=128)
    p.add_argument("--cache-wells", type=int, default=256)
    p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--accum-samples", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-samples", type=int, default=128)
    p.add_argument("--figure-every", type=int, default=250)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--scale-dim", type=int, default=16)
    p.add_argument("--fused-dim", type=int, default=32)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--dropout", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=0.10)
    p.add_argument("--workup-hidden", type=int, default=64)
    p.add_argument("--evidence-dim", type=int, default=32)
    p.add_argument("--evidence-temperature", type=float, default=0.12)
    p.add_argument("--break-threshold-ft", type=float, default=15.0)
    p.add_argument("--break-radius", type=int, default=64)
    p.add_argument("--break-min-fraction", type=float, default=0.35)
    p.add_argument("--break-focal-gamma", type=float, default=1.5)
    p.add_argument("--rate-radius", type=int, default=4)
    p.add_argument("--regime-context-radius", type=int, default=96)
    p.add_argument("--safe-threshold-ft", type=float, default=8.0)
    p.add_argument("--drift-threshold-ft", type=float, default=15.0)
    p.add_argument("--oscillation-radius", type=int, default=48)
    p.add_argument("--oscillation-amp", type=float, default=20.0)
    p.add_argument("--evidence-weight", type=float, default=1.0)
    p.add_argument("--regime-weight", type=float, default=0.60)
    p.add_argument("--break-weight", type=float, default=0.80)
    p.add_argument("--ambiguity-weight", type=float, default=0.20)
    p.add_argument("--aux-weight", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
