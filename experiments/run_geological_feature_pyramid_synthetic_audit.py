#!/usr/bin/env python3
"""Synthetic audit for the geological feature-pyramid reader.

The goal is not to optimize a leaderboard metric.  This script verifies whether
the proposed CNN pyramid learns interpretable geological features before using
it on real wells:

- fixed geological primitives are visible and supervised;
- local / motif / context scales are evaluated separately;
- cross-scale matching is compared to raw pointwise and NCC baselines;
- the top-K decoder is tested as a residual candidate reranker;
- debug figures expose primitives, activations, similarity maps, and paths.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geological_feature_pyramid import (  # noqa: E402
    CrossScaleMatcher,
    DeformationAwareTopKRefiner,
    DeformationConfig,
    GeologicalAuxiliaryHeads,
    GeologicalFeaturePyramid,
    LocalRateConfig,
    LocalRateHead,
    OrderedContextConfig,
    OrderedContextMatcher,
    PyramidConfig,
    SignedRateWindowMatcher,
    SyntheticConfig,
    TopKCrossAttentionDecoder,
    auxiliary_loss,
    candidate_class_targets,
    candidate_coverage,
    local_signed_rate,
    generate_synthetic_batch,
    nearest_type_indices,
    prediction_metrics,
    rate_metrics,
    raw_ncc_logits,
    raw_pointwise_logits,
    retrieval_metrics,
    sample_alignment_positions,
)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def jsonable_metrics(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{k.replace('@', 'at_')}": float(v) for k, v in metrics.items()}


def logits_for_scale(
    h_features: dict[str, torch.Tensor],
    t_features: dict[str, torch.Tensor],
    h_indices: torch.Tensor,
    name: str,
    temperature: float,
) -> torch.Tensor:
    h = h_features[name]
    gather = h_indices[..., None].expand(-1, -1, h.shape[-1])
    h = h.gather(1, gather)
    t = t_features[name]
    h = F.normalize(h, dim=-1)
    t = F.normalize(t, dim=-1)
    return torch.einsum("bpd,bkd->bpk", h, t) / max(float(temperature), 1.0e-6)


def activation_stats(features: dict[str, torch.Tensor], prefix: str) -> dict[str, float]:
    rows: dict[str, float] = {}
    for name in ("local", "motif", "context", "fused"):
        x = features[name].detach()
        rows[f"{prefix}_{name}_abs_mean"] = float(x.abs().mean())
        rows[f"{prefix}_{name}_std"] = float(x.std())
    return rows


def compute_losses(
    batch: dict[str, torch.Tensor],
    pyramid: GeologicalFeaturePyramid,
    heads: GeologicalAuxiliaryHeads,
    matcher: CrossScaleMatcher,
    decoder: TopKCrossAttentionDecoder,
    rate_head: LocalRateHead,
    points: int,
    aux_weight: float,
    decoder_weight: float,
    rate_weight: float,
    rate_radius: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz = batch["horizontal_gr"].shape[0]
    device = batch["horizontal_gr"].device
    h_indices = sample_alignment_positions(
        bsz,
        batch["horizontal_gr"].shape[-1],
        points=points,
        device=device,
    )
    target_indices = nearest_type_indices(batch["path_index"], h_indices)

    h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
    t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")
    coarse_logits = matcher.similarity(h_features, t_features, h_indices=h_indices)
    coarse_loss = F.cross_entropy(coarse_logits.reshape(-1, coarse_logits.shape[-1]), target_indices.reshape(-1))

    decoder_scores, forced_candidates = decoder(
        h_features["fused"],
        t_features["fused"],
        coarse_logits.detach(),
        h_indices,
        target_indices=target_indices,
        force_target=True,
    )
    target_class, present = candidate_class_targets(forced_candidates, target_indices)
    decoder_loss = F.cross_entropy(decoder_scores.reshape(-1, decoder_scores.shape[-1]), target_class.reshape(-1))

    h_aux_predictions = heads(h_features)
    t_aux_predictions = heads(t_features)
    h_aux_targets = pyramid.front_end.targets(batch["horizontal_clean"])
    t_aux_targets = pyramid.front_end.targets(batch["typewell_gr"])
    h_aux_loss, h_aux_parts = auxiliary_loss(h_aux_predictions, h_aux_targets)
    t_aux_loss, t_aux_parts = auxiliary_loss(t_aux_predictions, t_aux_targets)
    aux_total = h_aux_loss + t_aux_loss
    true_rate = local_signed_rate(batch["path_index"], h_indices, radius=rate_radius)
    geometry_rate = local_signed_rate(batch["geometry_index"], h_indices, radius=rate_radius)
    predicted_rate, predicted_sigma, residual_rate = rate_head(h_features["fused"], h_indices, geometry_rate)
    rate_loss = F.smooth_l1_loss(predicted_rate, true_rate)

    total = coarse_loss + decoder_weight * decoder_loss + aux_weight * aux_total + rate_weight * rate_loss
    metrics = {
        "loss": float(total.detach()),
        "coarse_loss": float(coarse_loss.detach()),
        "decoder_loss": float(decoder_loss.detach()),
        "aux_loss": float(aux_total.detach()),
        "rate_loss": float(rate_loss.detach()),
        "rate_residual_abs_mean": float(residual_rate.detach().abs().mean()),
        "rate_sigma_mean": float(predicted_sigma.detach().mean()),
        "forced_target_present": float(present.float().mean()),
    }
    for key, value in h_aux_parts.items():
        metrics[f"h_aux_{key}"] = float(value.detach())
    for key, value in t_aux_parts.items():
        metrics[f"t_aux_{key}"] = float(value.detach())
    return total, metrics


@torch.no_grad()
def evaluate(
    pyramid: GeologicalFeaturePyramid,
    heads: GeologicalAuxiliaryHeads,
    matcher: CrossScaleMatcher,
    decoder: TopKCrossAttentionDecoder,
    ordered_matcher: OrderedContextMatcher,
    deformation_refiner: DeformationAwareTopKRefiner,
    rate_head: LocalRateHead,
    rate_matcher: SignedRateWindowMatcher,
    synth_cfg: SyntheticConfig,
    device: torch.device,
    batches: int,
    points: int,
    aux_weight: float,
    decoder_weight: float,
    deformation_weight: float,
    rate_weight: float,
    rate_radius: int,
) -> dict[str, float]:
    pyramid.eval()
    heads.eval()
    matcher.eval()
    decoder.eval()
    ordered_matcher.eval()
    deformation_refiner.eval()
    rate_head.eval()
    rate_matcher.eval()
    rows: list[dict[str, float]] = []
    for _ in range(int(batches)):
        batch = generate_synthetic_batch(synth_cfg, device=device)
        _, loss_metrics = compute_losses(
            batch,
            pyramid,
            heads,
            matcher,
            decoder,
            rate_head,
            points,
            aux_weight,
            decoder_weight,
            rate_weight,
            rate_radius,
        )
        bsz = batch["horizontal_gr"].shape[0]
        h_indices = sample_alignment_positions(bsz, synth_cfg.horizontal_length, points=points, device=device)
        target_indices = nearest_type_indices(batch["path_index"], h_indices)
        h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
        t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")
        coarse_logits = matcher.similarity(h_features, t_features, h_indices=h_indices)
        ordered_logits = ordered_matcher.similarity(h_features, t_features, h_indices)
        point_logits = raw_pointwise_logits(batch["horizontal_gr"], batch["typewell_gr"], h_indices)
        ncc_logits = raw_ncc_logits(batch["horizontal_gr"], batch["typewell_gr"], h_indices, window=17)
        deformation = deformation_refiner.refine(
            ordered_logits,
            h_features,
            t_features,
            h_indices,
            deformation_weight=deformation_weight,
        )
        true_rate = local_signed_rate(batch["path_index"], h_indices, radius=rate_radius)
        geometry_rate = local_signed_rate(batch["geometry_index"], h_indices, radius=rate_radius)
        predicted_rate, predicted_sigma, residual_rate = rate_head(h_features["fused"], h_indices, geometry_rate)
        rate_volume = rate_matcher.score_volume(h_features, t_features, h_indices)
        rate_free_logits, rate_free_best = rate_matcher.aggregate(rate_volume, mode="logsumexp")
        rate_geom_logits, rate_geom_best = rate_matcher.aggregate(
            rate_volume,
            predicted_rate=geometry_rate,
            predicted_sigma=rate_matcher.cfg.rate_prior_sigma,
            mode="logsumexp",
        )
        rate_pred_logits, rate_pred_best = rate_matcher.aggregate(
            rate_volume,
            predicted_rate=predicted_rate,
            predicted_sigma=predicted_sigma,
            mode="logsumexp",
        )
        rate_oracle_logits, rate_oracle_best = rate_matcher.aggregate(
            rate_volume,
            predicted_rate=true_rate,
            predicted_sigma=rate_matcher.cfg.rate_prior_sigma,
            mode="logsumexp",
        )
        target_rate_from_volume, _ = rate_matcher.rate_at_targets(rate_volume, target_indices)

        natural_scores, natural_candidates = decoder(
            h_features["fused"],
            t_features["fused"],
            coarse_logits,
            h_indices,
            target_indices=None,
            force_target=False,
        )
        natural_target_class, natural_present = candidate_class_targets(natural_candidates, target_indices)
        if natural_present.any():
            natural_loss = F.cross_entropy(natural_scores[natural_present], natural_target_class[natural_present])
        else:
            natural_loss = torch.tensor(float("nan"), device=device)
        reranked_pred = natural_candidates.gather(-1, natural_scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
        reranked_abs_error = (reranked_pred - target_indices).abs().float()

        row = dict(loss_metrics)
        row.update(jsonable_metrics(retrieval_metrics(point_logits, target_indices), "raw_point"))
        row.update(jsonable_metrics(retrieval_metrics(ncc_logits, target_indices), "raw_ncc"))
        row.update(jsonable_metrics(retrieval_metrics(coarse_logits, target_indices), "coarse"))
        row.update(jsonable_metrics(retrieval_metrics(ordered_logits, target_indices), "ordered"))
        row.update(jsonable_metrics(retrieval_metrics(rate_free_logits, target_indices), "rate_free"))
        row.update(jsonable_metrics(retrieval_metrics(rate_geom_logits, target_indices), "rate_geom"))
        row.update(jsonable_metrics(retrieval_metrics(rate_pred_logits, target_indices), "rate_pred"))
        row.update(jsonable_metrics(retrieval_metrics(rate_oracle_logits, target_indices), "rate_oracle"))
        row.update(jsonable_metrics(prediction_metrics(deformation["selected_index"], target_indices), "deform"))
        row.update(jsonable_metrics(rate_metrics(predicted_rate, true_rate), "rate_head"))
        row.update(jsonable_metrics(rate_metrics(geometry_rate, true_rate), "rate_geometry"))
        row.update(jsonable_metrics(rate_metrics(target_rate_from_volume, true_rate), "rate_target_volume"))
        for scale in ("local", "motif", "context"):
            scale_logits = logits_for_scale(h_features, t_features, h_indices, scale, matcher.temperature)
            row.update(jsonable_metrics(retrieval_metrics(scale_logits, target_indices), scale))
        row["deform_candidate_coverage"] = candidate_coverage(deformation["candidate_indices"], target_indices)
        row["rate_head_residual_abs_mean"] = float(residual_rate.abs().mean())
        row["rate_head_sigma_mean"] = float(predicted_sigma.mean())
        true_rate = batch["path_index"].gather(1, h_indices).float()
        if target_indices.shape[1] > 1:
            true_rate = torch.cat([true_rate[:, 1:2] - true_rate[:, :1], true_rate[:, 1:] - true_rate[:, :-1]], dim=1)
            selected_scale = deformation["selected_scale"]
            row["deform_scale_abs_mean"] = float(selected_scale.abs().mean())
            row["deform_scale_sign_agreement"] = float((selected_scale.sign() == true_rate.sign()).float().mean())
        row["topk_target_present"] = float(natural_present.float().mean())
        row["topk_ce_if_present"] = float(natural_loss)
        row["topk_mean_abs_error_bins"] = float(reranked_abs_error.mean())
        row["topk_median_abs_error_bins"] = float(reranked_abs_error.median())
        row.update(activation_stats(h_features, "h"))
        row.update(activation_stats(t_features, "t"))
        rows.append(row)

    out: dict[str, float] = {}
    keys = sorted(set().union(*[r.keys() for r in rows]))
    for key in keys:
        vals = torch.tensor([r[key] for r in rows if key in r and math.isfinite(float(r[key]))], dtype=torch.float32)
        if vals.numel():
            out[key] = float(vals.mean())
    weights = matcher.scale_weights().cpu()
    out["scale_weight_local"] = float(weights[0])
    out["scale_weight_motif"] = float(weights[1])
    out["scale_weight_context"] = float(weights[2])
    return out


def _to_numpy(x: torch.Tensor):
    # Use Python lists instead of Tensor.numpy(); some local Torch builds in
    # this workspace cannot initialize against NumPy 2.x.
    return x.detach().cpu().float().tolist()


@torch.no_grad()
def write_debug_figures(
    out_dir: Path,
    tag: str,
    batch: dict[str, torch.Tensor],
    pyramid: GeologicalFeaturePyramid,
    matcher: CrossScaleMatcher,
    decoder: TopKCrossAttentionDecoder,
    ordered_matcher: OrderedContextMatcher,
    deformation_refiner: DeformationAwareTopKRefiner,
    rate_head: LocalRateHead,
    rate_matcher: SignedRateWindowMatcher,
    points: int,
    deformation_weight: float,
    rate_radius: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pyramid.eval()
    matcher.eval()
    decoder.eval()
    h_features = pyramid(batch["horizontal_gr"], batch["horizontal_geometry"], domain="horizontal")
    t_features = pyramid(batch["typewell_gr"], batch["type_axis"], domain="typewell")
    bsz = batch["horizontal_gr"].shape[0]
    device = batch["horizontal_gr"].device
    h_indices = sample_alignment_positions(bsz, batch["horizontal_gr"].shape[-1], points=points, device=device)
    target_indices = nearest_type_indices(batch["path_index"], h_indices)
    coarse_logits = matcher.similarity(h_features, t_features, h_indices=h_indices)
    ordered_logits = ordered_matcher.similarity(h_features, t_features, h_indices)
    true_rate = local_signed_rate(batch["path_index"], h_indices, radius=rate_radius)
    geometry_rate = local_signed_rate(batch["geometry_index"], h_indices, radius=rate_radius)
    predicted_rate, predicted_sigma, _ = rate_head(h_features["fused"], h_indices, geometry_rate)
    rate_volume = rate_matcher.score_volume(h_features, t_features, h_indices)
    rate_pred_logits, rate_pred_best = rate_matcher.aggregate(
        rate_volume,
        predicted_rate=predicted_rate,
        predicted_sigma=predicted_sigma,
        mode="logsumexp",
    )
    deformation = deformation_refiner.refine(
        ordered_logits,
        h_features,
        t_features,
        h_indices,
        deformation_weight=deformation_weight,
    )
    topk_scores, topk_candidates = decoder(
        h_features["fused"],
        t_features["fused"],
        coarse_logits,
        h_indices,
        target_indices=None,
        force_target=False,
    )
    topk_pred = topk_candidates.gather(-1, topk_scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
    coarse_pred = coarse_logits.argmax(dim=-1)
    ordered_pred = ordered_logits.argmax(dim=-1)
    deform_pred = deformation["selected_index"]
    rate_pred = rate_pred_logits.argmax(dim=-1)

    case = 0
    x_h = _to_numpy(batch["horizontal_gr"][case, 0])
    x_t = _to_numpy(batch["typewell_gr"][case, 0])
    path = _to_numpy(batch["path_index"][case])
    geom = _to_numpy(batch["geometry_index"][case])
    h_idx = _to_numpy(h_indices[case])
    target = _to_numpy(target_indices[case])
    coarse = _to_numpy(coarse_pred[case])
    ordered_pred_np = _to_numpy(ordered_pred[case])
    topk = _to_numpy(topk_pred[case])
    deform = _to_numpy(deform_pred[case])
    rate_pred_np = _to_numpy(rate_pred[case])
    selected_scale = _to_numpy(deformation["selected_scale"][case])

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), constrained_layout=True)
    axes[0].plot(x_t, color="black", lw=1.3)
    axes[0].set_title("Synthetic Typewell GR")
    axes[1].plot(x_h, color="tab:blue", lw=1.3)
    axes[1].set_title("Horizontal GR")
    axes[2].plot(path, label="true path", color="black")
    axes[2].plot(geom, label="imperfect geometry", color="tab:orange", alpha=0.8)
    axes[2].scatter(h_idx, target, label="sampled targets", s=14, color="black")
    axes[2].scatter(h_idx, coarse, label="coarse pred", s=18, color="tab:green")
    axes[2].scatter(h_idx, ordered_pred_np, label="ordered pred", s=18, color="tab:purple")
    axes[2].scatter(h_idx, topk, label="top-k pred", s=18, color="tab:red")
    axes[2].scatter(h_idx, deform, label="deform pred", s=18, color="tab:brown")
    axes[2].scatter(h_idx, rate_pred_np, label="rate pred", s=18, color="tab:pink")
    axes[2].legend(loc="best", ncols=3)
    axes[2].set_title("Known synthetic path and sampled predictions")
    primitives = _to_numpy(t_features["primitives"][case])
    im = axes[3].imshow(primitives, aspect="auto", origin="lower", cmap="coolwarm")
    axes[3].set_title("Fixed Typewell geological primitives")
    axes[3].set_yticks(range(10))
    axes[3].set_yticklabels(["raw", "fine", "med", "broad", "grad_f", "grad_m", "curv_f", "curv_m", "var_m", "var_b"])
    fig.colorbar(im, ax=axes[3], fraction=0.015)
    fig.savefig(out_dir / f"{tag}_case0_primitives_path.png", dpi=150)
    plt.close(fig)

    scale_names = ("local", "motif", "context")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    for ax, name in zip(axes.flat[:3], scale_names):
        logits = logits_for_scale(h_features, t_features, h_indices, name, matcher.temperature)
        im = ax.imshow(_to_numpy(logits[case]), aspect="auto", origin="lower", cmap="magma")
        ax.plot(target, list(range(target_indices.shape[1])), color="cyan", lw=1.2, label="target")
        ax.set_title(f"{name} similarity")
        fig.colorbar(im, ax=ax, fraction=0.025)
    im = axes.flat[3].imshow(_to_numpy(coarse_logits[case]), aspect="auto", origin="lower", cmap="magma")
    axes.flat[3].plot(target, list(range(target_indices.shape[1])), color="cyan", lw=1.2, label="target")
    weights = matcher.scale_weights()
    axes.flat[3].set_title(
        f"combined similarity weights="
        f"({float(weights[0]):.2f}, {float(weights[1]):.2f}, {float(weights[2]):.2f})"
    )
    fig.colorbar(im, ax=axes.flat[3], fraction=0.025)
    im = axes.flat[4].imshow(_to_numpy(ordered_logits[case]), aspect="auto", origin="lower", cmap="magma")
    axes.flat[4].plot(target, list(range(target_indices.shape[1])), color="cyan", lw=1.2, label="target")
    axes.flat[4].set_title("ordered-context similarity")
    fig.colorbar(im, ax=axes.flat[4], fraction=0.025)
    scale_matrix = _to_numpy(deformation["selected_scale"][case])
    axes.flat[5].plot(h_idx, selected_scale, color="tab:brown", lw=1.2)
    axes.flat[5].axhline(0.0, color="black", lw=0.8)
    axes.flat[5].plot(h_idx, _to_numpy(true_rate[case]), color="black", lw=1.2, label="true rate")
    axes.flat[5].plot(h_idx, _to_numpy(geometry_rate[case]), color="tab:orange", lw=1.0, label="geometry rate")
    axes.flat[5].plot(h_idx, _to_numpy(predicted_rate[case]), color="tab:pink", lw=1.0, label="predicted rate")
    axes.flat[5].set_title("selected deformation scale and local rates")
    axes.flat[5].legend(fontsize=8)
    fig.savefig(out_dir / f"{tag}_case0_similarity_by_scale.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for ax, name in zip(axes.flat, ("local", "motif", "context", "fused")):
        act = _to_numpy(h_features[name][case].transpose(0, 1))
        im = ax.imshow(act, aspect="auto", origin="lower", cmap="viridis")
        ax.set_title(f"horizontal {name} activations")
        fig.colorbar(im, ax=ax, fraction=0.025)
    fig.savefig(out_dir / f"{tag}_case0_horizontal_activations.png", dpi=150)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "training_progress.jsonl"
    if progress_path.exists() and not args.append:
        progress_path.unlink()

    synth_cfg = SyntheticConfig(
        type_length=args.type_length,
        horizontal_length=args.horizontal_length,
        batch_size=args.batch_size,
        noise_std=args.noise_std,
        min_margin=args.min_margin,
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
    matcher = CrossScaleMatcher(pyramid_cfg).to(device)
    decoder = TopKCrossAttentionDecoder(
        fused_dim=args.fused_dim,
        num_heads=args.decoder_heads,
        top_k=args.top_k,
    ).to(device)
    ordered_matcher = OrderedContextMatcher(
        OrderedContextConfig(
            radii=tuple(args.ordered_radii),
            feature_levels=tuple(args.ordered_levels),
            temperature=args.ordered_temperature,
            orientation_invariant=not args.ordered_orientation_sensitive,
        )
    ).to(device)
    deformation_refiner = DeformationAwareTopKRefiner(
        DeformationConfig(
            scales=tuple(args.deformation_scales),
            radius=args.deformation_radius,
            top_k=args.deformation_top_k,
            feature_levels=tuple(args.deformation_levels),
        )
    ).to(device)
    rate_cfg = LocalRateConfig(
        rates=tuple(args.rate_bank),
        radius=args.rate_radius,
        feature_levels=tuple(args.rate_levels),
        temperature=args.rate_temperature,
        rate_prior_sigma=args.rate_prior_sigma,
        max_residual_rate=args.max_residual_rate,
        min_predicted_sigma=args.min_predicted_sigma,
        max_predicted_sigma=args.max_predicted_sigma,
    )
    rate_head = LocalRateHead(args.fused_dim, rate_cfg).to(device)
    rate_matcher = SignedRateWindowMatcher(rate_cfg).to(device)
    params = (
        list(pyramid.parameters())
        + list(heads.parameters())
        + list(matcher.parameters())
        + list(decoder.parameters())
        + list(rate_head.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    config = {
        "synthetic": synth_cfg.__dict__,
        "pyramid": pyramid_cfg.__dict__,
        "args": vars(args),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    best_recall = -1.0
    best_summary: dict[str, float] = {}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        pyramid.train()
        heads.train()
        matcher.train()
        decoder.train()
        batch = generate_synthetic_batch(synth_cfg, device=device)
        loss, train_metrics = compute_losses(
            batch,
            pyramid,
            heads,
                matcher,
                decoder,
                rate_head,
                points=args.points,
                aux_weight=args.aux_weight,
                decoder_weight=args.decoder_weight,
                rate_weight=args.rate_weight,
                rate_radius=args.rate_radius,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_metrics = evaluate(
                pyramid,
                heads,
                matcher,
                decoder,
                ordered_matcher,
                deformation_refiner,
                rate_head,
                rate_matcher,
                synth_cfg,
                device=device,
                batches=args.eval_batches,
                points=args.points,
                aux_weight=args.aux_weight,
                decoder_weight=args.decoder_weight,
                deformation_weight=args.deformation_weight,
                rate_weight=args.rate_weight,
                rate_radius=args.rate_radius,
            )
            row = {
                "step": step,
                "elapsed_sec": time.time() - t0,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            append_jsonl(progress_path, row)
            print(
                "[geo_pyramid] "
                f"step={step:04d}/{args.steps} "
                f"loss={train_metrics['loss']:.4f} "
                f"coarse_r1={val_metrics.get('coarse_recallat_1', float('nan')):.3f} "
                f"coarse_r10={val_metrics.get('coarse_recallat_10', float('nan')):.3f} "
                f"ordered_r10={val_metrics.get('ordered_recallat_10', float('nan')):.3f} "
                f"rate_pred_r10={val_metrics.get('rate_pred_recallat_10', float('nan')):.3f} "
                f"rate_oracle_r10={val_metrics.get('rate_oracle_recallat_10', float('nan')):.3f} "
                f"deform_w10={val_metrics.get('deform_within_10_bins', float('nan')):.3f} "
                f"topk_present={val_metrics.get('topk_target_present', float('nan')):.3f} "
                f"topk_mae={val_metrics.get('topk_mean_abs_error_bins', float('nan')):.2f} "
                f"weights=({val_metrics.get('scale_weight_local', 0):.2f},"
                f"{val_metrics.get('scale_weight_motif', 0):.2f},"
                f"{val_metrics.get('scale_weight_context', 0):.2f})",
                flush=True,
            )
            score = val_metrics.get("coarse_recallat_10", 0.0)
            if score > best_recall:
                best_recall = score
                best_summary = dict(val_metrics)
                torch.save(
                    {
                        "pyramid": pyramid.state_dict(),
                        "heads": heads.state_dict(),
                        "matcher": matcher.state_dict(),
                        "decoder": decoder.state_dict(),
                        "rate_head": rate_head.state_dict(),
                        "config": config,
                        "step": step,
                        "metrics": val_metrics,
                    },
                    out_dir / "best.pt",
                )
        if step == 1 or step % args.figure_every == 0 or step == args.steps:
            debug_batch = generate_synthetic_batch(synth_cfg, device=device)
            write_debug_figures(
                out_dir / "debug",
                f"step_{step:04d}",
                debug_batch,
                pyramid,
                matcher,
                decoder,
                ordered_matcher,
                deformation_refiner,
                rate_head,
                rate_matcher,
                args.points,
                args.deformation_weight,
                args.rate_radius,
            )

    summary = {
        "best_coarse_recallat_10": best_recall,
        "best_metrics": best_summary,
        "elapsed_sec": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="outputs/geological_feature_pyramid_synthetic_audit")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--append", action="store_true")
    p.add_argument("--type-length", type=int, default=256)
    p.add_argument("--horizontal-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--noise-std", type=float, default=0.07)
    p.add_argument("--min-margin", type=int, default=20)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--scale-dim", type=int, default=16)
    p.add_argument("--fused-dim", type=int, default=32)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--dropout", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=0.10)
    p.add_argument("--decoder-heads", type=int, default=4)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--points", type=int, default=48)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--figure-every", type=int, default=100)
    p.add_argument("--aux-weight", type=float, default=0.20)
    p.add_argument("--decoder-weight", type=float, default=0.50)
    p.add_argument("--ordered-radii", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--ordered-levels", nargs="+", default=["local", "motif", "context"])
    p.add_argument("--ordered-temperature", type=float, default=0.12)
    p.add_argument("--ordered-orientation-sensitive", action="store_true")
    p.add_argument(
        "--deformation-scales",
        type=float,
        nargs="+",
        default=[-3.0, -2.0, -1.5, -1.0, -0.75, -0.5, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    )
    p.add_argument("--deformation-radius", type=int, default=4)
    p.add_argument("--deformation-top-k", type=int, default=24)
    p.add_argument("--deformation-levels", nargs="+", default=["motif"])
    p.add_argument("--deformation-weight", type=float, default=1.0)
    p.add_argument(
        "--rate-bank",
        type=float,
        nargs="+",
        default=[-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    )
    p.add_argument("--rate-radius", type=int, default=4)
    p.add_argument("--rate-levels", nargs="+", default=["local", "motif", "context"])
    p.add_argument("--rate-temperature", type=float, default=0.12)
    p.add_argument("--rate-prior-sigma", type=float, default=0.85)
    p.add_argument("--max-residual-rate", type=float, default=2.5)
    p.add_argument("--min-predicted-sigma", type=float, default=0.20)
    p.add_argument("--max-predicted-sigma", type=float, default=2.50)
    p.add_argument("--rate-weight", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
