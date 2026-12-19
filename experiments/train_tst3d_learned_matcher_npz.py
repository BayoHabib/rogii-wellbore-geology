#!/usr/bin/env python3
"""Train a learned TST3D-style candidate trajectory matcher on NPZ wells.

The model does not predict a free Typewell similarity matrix.  It receives a
small geological candidate set around the geometry/anchor path and learns to
rank which candidate trajectory best matches the true Typewell reading.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_tst3d_forward_reader_npz import (  # noqa: E402
    evaluate_batch,
    gather_points,
    index_metrics,
    parse_float_tuple,
    tvt_metrics,
    write_debug_figure,
)
from experiments.run_geological_feature_pyramid_real_npz_audit import (  # noqa: E402
    RealWellStore,
    append_jsonl,
    mean_rows,
    set_seed,
    split_indices,
)
from experiments.run_hiformer_typewell_reader_npz import (  # noqa: E402
    build_gpu_well_cache,
    make_cached_same_well_batch,
    make_same_well_batch,
)
from models.tst3d_neural_reader import TST3DLearnedMatcher, TST3DLearnedMatcherConfig  # noqa: E402


def candidate_path_distance(candidate_index: torch.Tensor, target_index: torch.Tensor) -> torch.Tensor:
    # candidate_index: [B,H,P], target_index: [B,P]
    return torch.sqrt((candidate_index - target_index[:, None, :]).square().mean(dim=-1).clamp_min(1.0e-9))


def closest_candidate_index(candidate_index: torch.Tensor, target_index: torch.Tensor) -> torch.Tensor:
    return candidate_path_distance(candidate_index, target_index).argmin(dim=-1)


def soft_candidate_target(
    candidate_index: torch.Tensor,
    target_index: torch.Tensor,
    sigma_bins: float,
    uniform_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    dist = candidate_path_distance(candidate_index, target_index)
    sigma = max(float(sigma_bins), 1.0e-6)
    target = torch.softmax(-0.5 * (dist / sigma).square(), dim=-1)
    floor = min(max(float(uniform_floor), 0.0), 1.0)
    if floor > 0:
        target = (1.0 - floor) * target + floor / target.shape[-1]
    return target, dist


def distribution_cross_entropy(logits: torch.Tensor, target_probability: torch.Tensor) -> torch.Tensor:
    return -(target_probability * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def positive_candidate_mask(distance: torch.Tensor, radius_bins: float) -> torch.Tensor:
    """Return all plausible positives, falling back to the oracle candidate."""
    mask = distance <= float(radius_bins)
    fallback = F.one_hot(distance.argmin(dim=-1), num_classes=distance.shape[-1]).bool()
    return torch.where(mask.any(dim=-1, keepdim=True), mask, fallback)


def negative_candidate_mask(distance: torch.Tensor, positive_mask: torch.Tensor, radius_bins: float) -> torch.Tensor:
    """Return clear negatives, falling back to every non-positive candidate."""
    mask = (distance >= float(radius_bins)) & ~positive_mask
    fallback = ~positive_mask
    return torch.where(mask.any(dim=-1, keepdim=True), mask, fallback)


def masked_logmeanexp(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    neg_inf = torch.finfo(values.dtype).min
    count = mask.sum(dim=-1).clamp_min(1).to(values.dtype)
    return torch.logsumexp(values.masked_fill(~mask, neg_inf), dim=-1) - count.log()


def multi_positive_ranking_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
    margin: float,
    hard_negative_topk: int,
) -> torch.Tensor:
    """Rank any plausible positive above high-scoring hard negatives."""
    positive_score = masked_logmeanexp(logits, positive_mask)
    neg_inf = torch.finfo(logits.dtype).min
    negative_logits = logits.masked_fill(~negative_mask, neg_inf)
    k = min(max(int(hard_negative_topk), 1), logits.shape[-1])
    hard_negative = negative_logits.topk(k=k, dim=-1).values
    finite = hard_negative > neg_inf / 2
    loss = F.softplus(float(margin) + hard_negative - positive_score[:, None])
    return loss.masked_select(finite).mean() if finite.any() else logits.new_zeros(())


def positive_probability_loss(logits: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits, dim=-1)
    mass = (probability * positive_mask.to(probability.dtype)).sum(dim=-1)
    return -mass.clamp_min(1.0e-9).log().mean()


def negative_probability_mass(logits: torch.Tensor, negative_mask: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits, dim=-1)
    return (probability * negative_mask.to(probability.dtype)).sum(dim=-1).mean()


def balanced_loss_candidate_mask(
    logits: torch.Tensor,
    candidate_index: torch.Tensor,
    geometry_index: torch.Tensor,
    distance: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
    hard_negative_count: int,
    anchor_negative_count: int,
) -> torch.Tensor:
    """Select a compact, informative candidate pack for the training loss.

    The full model still scores every candidate.  This mask changes only the
    loss distribution, so plausible positives are not diluted by hundreds of
    uninformative far candidates.
    """
    selected = positive_mask.clone()
    if hard_negative_count > 0:
        neg_inf = torch.finfo(logits.dtype).min
        hard_scores = logits.detach().masked_fill(~negative_mask, neg_inf)
        k = min(int(hard_negative_count), logits.shape[-1])
        hard_idx = hard_scores.topk(k=k, dim=-1).indices
        selected.scatter_(1, hard_idx, True)
    if anchor_negative_count > 0:
        anchor_distance = torch.sqrt(
            (candidate_index - geometry_index[:, None, :]).square().mean(dim=-1).clamp_min(1.0e-9)
        )
        anchor_scores = (-anchor_distance).masked_fill(~negative_mask, torch.finfo(logits.dtype).min)
        k = min(int(anchor_negative_count), logits.shape[-1])
        anchor_idx = anchor_scores.topk(k=k, dim=-1).indices
        selected.scatter_(1, anchor_idx, True)
    return selected


def masked_soft_candidate_target(
    distance: torch.Tensor,
    selected_mask: torch.Tensor,
    sigma_bins: float,
    uniform_floor: float,
) -> torch.Tensor:
    sigma = max(float(sigma_bins), 1.0e-6)
    target = torch.exp(-0.5 * (distance / sigma).square()) * selected_mask.to(distance.dtype)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1.0e-9)
    floor = min(max(float(uniform_floor), 0.0), 1.0)
    if floor > 0:
        uniform = selected_mask.to(distance.dtype)
        uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp_min(1.0)
        target = (1.0 - floor) * target + floor * uniform
    return target


def masked_distribution_cross_entropy(
    logits: torch.Tensor,
    target_probability: torch.Tensor,
    selected_mask: torch.Tensor,
) -> torch.Tensor:
    masked_logits = logits.masked_fill(~selected_mask, torch.finfo(logits.dtype).min)
    return distribution_cross_entropy(masked_logits, target_probability)


def masked_expected_index(
    logits: torch.Tensor,
    candidate_index: torch.Tensor,
    selected_mask: torch.Tensor,
) -> torch.Tensor:
    masked_logits = logits.masked_fill(~selected_mask, torch.finfo(logits.dtype).min)
    probability = torch.softmax(masked_logits, dim=-1)
    return torch.einsum("bh,bhp->bp", probability, candidate_index)


def candidate_preparation_metrics(
    logits: torch.Tensor,
    distance: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
) -> dict[str, float]:
    probability = torch.softmax(logits, dim=-1)
    neg_inf = torch.finfo(logits.dtype).min
    positive_mass = (probability * positive_mask.to(probability.dtype)).sum(dim=-1)
    negative_mass = (probability * negative_mask.to(probability.dtype)).sum(dim=-1)
    return {
        "positive_count": float(positive_mask.float().sum(dim=-1).mean().detach()),
        "negative_count": float(negative_mask.float().sum(dim=-1).mean().detach()),
        "positive_mass": float(positive_mass.mean().detach()),
        "negative_mass": float(negative_mass.mean().detach()),
        "oracle_distance": float(distance.min(dim=-1).values.mean().detach()),
        "positive_logit": float(masked_logmeanexp(logits, positive_mask).mean().detach()),
        "hard_negative_logit": float(logits.masked_fill(~negative_mask, neg_inf).amax(dim=-1).mean().detach()),
    }


def belief_quality_metrics(logits: torch.Tensor, distance: torch.Tensor) -> dict[str, float]:
    probability = torch.softmax(logits, dim=-1)
    return {
        "belief_distance": float((probability * distance).sum(dim=-1).mean().detach()),
        "belief_mass_5": float((probability * (distance <= 5.0)).sum(dim=-1).mean().detach()),
        "belief_mass_10": float((probability * (distance <= 10.0)).sum(dim=-1).mean().detach()),
        "belief_mass_25": float((probability * (distance <= 25.0)).sum(dim=-1).mean().detach()),
    }


def candidate_path(candidate_index: torch.Tensor, candidate_id: torch.Tensor) -> torch.Tensor:
    return candidate_index.gather(1, candidate_id[:, None, None].expand(-1, 1, candidate_index.shape[-1]))[:, 0]


def _gather_crops_1d(values: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return values.gather(0, positions.reshape(-1)).view(positions.shape)


def make_cached_center_batch(
    cache: dict[int, dict[str, torch.Tensor | str]],
    well_index: int,
    centers: torch.Tensor,
    crop_len: int,
    points: int,
    device: torch.device,
) -> dict[str, torch.Tensor | str]:
    """Build a batch from explicit center indices, without random sampling."""
    well = cache[int(well_index)]
    h_gr = well["horizontal_gr"]
    assert isinstance(h_gr, torch.Tensor)
    centers = centers.to(device=device, dtype=torch.long)
    length = int(h_gr.shape[0])
    if length <= crop_len:
        starts = torch.zeros_like(centers)
    else:
        starts = (centers - crop_len // 2).clamp(0, length - crop_len)
    offsets = torch.arange(int(crop_len), device=device, dtype=torch.long)
    positions = (starts[:, None] + offsets[None, :]).clamp(0, length - 1)

    if crop_len > 10:
        local_points = torch.linspace(4, crop_len - 5, int(points), device=device).round().long()
    else:
        local_points = torch.linspace(0, crop_len - 1, int(points), device=device).round().long()
    h_indices = local_points[None, :].expand(int(centers.numel()), -1).contiguous()

    def crop_tensor(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        tensor = well[name]
        assert isinstance(tensor, torch.Tensor)
        out = _gather_crops_1d(tensor, positions)
        return out.to(dtype=dtype) if dtype is not None else out

    typewell_gr = well["typewell_gr"]
    type_axis = well["type_axis"]
    type_tvt = well["type_tvt"]
    assert isinstance(typewell_gr, torch.Tensor)
    assert isinstance(type_axis, torch.Tensor)
    assert isinstance(type_tvt, torch.Tensor)
    return {
        "well_id": str(well["well_id"]),
        "horizontal_gr": crop_tensor("horizontal_gr").unsqueeze(1),
        "horizontal_aux": crop_tensor("horizontal_aux").unsqueeze(1),
        "typewell_gr": typewell_gr[None, None, :],
        "type_axis": type_axis[None, None, :],
        "path_index": crop_tensor("path_index", dtype=torch.long),
        "geometry_index": crop_tensor("geometry_index"),
        "h_indices": h_indices,
        "true_tvt": crop_tensor("true_tvt"),
        "anchor_tvt": crop_tensor("anchor_tvt"),
        "type_tvt": type_tvt[None, :],
    }


class SequentialCenterSampler:
    """Deterministic well-by-well traversal of eval centers."""

    def __init__(
        self,
        gpu_cache: dict[int, dict[str, torch.Tensor | str]],
        well_indices: list[int],
        batch_size: int,
        center_stride: int,
    ) -> None:
        self.gpu_cache = gpu_cache
        self.well_indices = [int(i) for i in well_indices]
        self.batch_size = int(batch_size)
        self.center_stride = max(int(center_stride), 1)
        self.well_pos = 0
        self.center_pos = 0
        self.epoch = 0

    def next(self) -> tuple[int, torch.Tensor, int]:
        while True:
            well_index = self.well_indices[self.well_pos]
            eval_indices = self.gpu_cache[well_index]["eval_indices"]
            assert isinstance(eval_indices, torch.Tensor)
            centers_all = eval_indices[:: self.center_stride]
            if centers_all.numel() == 0:
                centers_all = eval_indices
            if self.center_pos >= centers_all.numel():
                self.center_pos = 0
                self.well_pos += 1
                if self.well_pos >= len(self.well_indices):
                    self.well_pos = 0
                    self.epoch += 1
                continue
            end = min(self.center_pos + self.batch_size, int(centers_all.numel()))
            centers = centers_all[self.center_pos : end]
            self.center_pos = end
            return well_index, centers, self.epoch


def compute_loss(
    model: TST3DLearnedMatcher,
    sample: dict[str, torch.Tensor | str],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    pts = gather_points(sample)
    out = model(pts["horizontal_gr_points"], pts["typewell_gr"], pts["geometry_index_points"])
    logits = out["hypothesis_logits"]
    distance = candidate_path_distance(out["candidate_index"], pts["target_index_points"])
    if args.target_mode == "soft":
        target_probability, distance = soft_candidate_target(
            out["candidate_index"],
            pts["target_index_points"],
            args.soft_target_sigma_bins,
            args.soft_target_floor,
        )
        target_id = distance.argmin(dim=-1)
        ce = distribution_cross_entropy(logits, target_probability)
        target_entropy = -(target_probability * target_probability.clamp_min(1.0e-9).log()).sum(dim=-1).mean()
    else:
        target_id = distance.argmin(dim=-1)
        ce = F.cross_entropy(logits, target_id)
        target_entropy = torch.zeros((), device=logits.device, dtype=logits.dtype)

    positive_mask = positive_candidate_mask(distance, args.positive_radius_bins)
    negative_mask = negative_candidate_mask(distance, positive_mask, args.negative_radius_bins)
    if args.loss_candidate_mode == "balanced":
        selected_mask = balanced_loss_candidate_mask(
            logits,
            out["candidate_index"],
            pts["geometry_index_points"],
            distance,
            positive_mask,
            negative_mask,
            args.loss_hard_negative_count,
            args.loss_anchor_negative_count,
        )
        loss_negative_mask = selected_mask & negative_mask
        if args.target_mode == "soft":
            target_probability = masked_soft_candidate_target(
                distance,
                selected_mask,
                args.soft_target_sigma_bins,
                args.soft_target_floor,
            )
            ce = masked_distribution_cross_entropy(logits, target_probability, selected_mask)
            target_entropy = -(target_probability * target_probability.clamp_min(1.0e-9).log()).sum(dim=-1).mean()
        else:
            ce = F.cross_entropy(logits.masked_fill(~selected_mask, -1.0e4), target_id)
        expected_for_loss = masked_expected_index(logits, out["candidate_index"], selected_mask)
    else:
        selected_mask = torch.ones_like(positive_mask)
        loss_negative_mask = negative_mask
        expected_for_loss = out["expected_index"]
    target_logit = logits.gather(1, target_id[:, None])[:, 0]
    target_mask = F.one_hot(target_id, num_classes=logits.shape[-1]).bool()
    margin_mask = selected_mask & ~target_mask if args.loss_candidate_mode == "balanced" else ~target_mask
    non_target = logits.masked_fill(~margin_mask, -1.0e4).amax(dim=-1)
    margin = F.relu(float(args.margin) + non_target - target_logit).mean()
    ranking = multi_positive_ranking_loss(
        logits,
        positive_mask,
        loss_negative_mask,
        args.contrastive_margin,
        args.hard_negative_topk,
    )
    pos_mass = positive_probability_loss(logits.masked_fill(~selected_mask, -1.0e4), positive_mask)
    far_mass = negative_probability_mass(logits.masked_fill(~selected_mask, -1.0e4), loss_negative_mask)
    scale = max(float(args.index_scale), 1.0)
    reg = F.smooth_l1_loss(expected_for_loss / scale, pts["target_index_points"] / scale)
    entropy = out["hypothesis_entropy"].mean()
    loss = (
        ce
        + args.margin_weight * margin
        + args.ranking_weight * ranking
        + args.positive_mass_weight * pos_mass
        + args.far_mass_weight * far_mass
        + args.index_weight * reg
        - args.entropy_weight * entropy
    )

    pred_id = logits.argmax(dim=-1)
    oracle = candidate_path(out["candidate_index"], target_id)
    return loss, {
        "loss": float(loss.detach()),
        "ce": float(ce.detach()),
        "margin": float(margin.detach()),
        "ranking": float(ranking.detach()),
        "positive_mass_loss": float(pos_mass.detach()),
        "far_mass_loss": float(far_mass.detach()),
        "index_loss": float(reg.detach()),
        "entropy": float(entropy.detach()),
        "target_entropy": float(target_entropy.detach()),
        "candidate_acc": float((pred_id == target_id).float().mean()),
        "loss_candidate_count": float(selected_mask.float().sum(dim=-1).mean().detach()),
        "oracle_index_rmse": float(torch.sqrt((oracle - pts["target_index_points"]).square().mean()).detach()),
        **belief_quality_metrics(logits, distance),
        **candidate_preparation_metrics(logits, distance, positive_mask, negative_mask),
    }


@torch.no_grad()
def evaluate(
    model: TST3DLearnedMatcher,
    store: RealWellStore,
    val_indices: list[int],
    gpu_cache: dict[int, dict[str, torch.Tensor | str]] | None,
    args: argparse.Namespace,
    device: torch.device,
    step: int,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(args.seed + 1000 + step)
    rows = []
    remaining = int(args.val_samples)
    while remaining > 0:
        bsz = min(int(args.eval_batch_size), remaining)
        well_index = int(rng.choice(val_indices))
        if gpu_cache is not None:
            sample = make_cached_same_well_batch(gpu_cache, well_index, bsz, args.crop_len, args.points, device=device)
        else:
            sample = make_same_well_batch(store, well_index, bsz, args.crop_len, args.points, rng, device=device)
        pts = gather_points(sample)
        out = model(pts["horizontal_gr_points"], pts["typewell_gr"], pts["geometry_index_points"])
        distance = candidate_path_distance(out["candidate_index"], pts["target_index_points"])
        target_id = distance.argmin(dim=-1)
        pred_id = out["hypothesis_logits"].argmax(dim=-1)
        oracle = candidate_path(out["candidate_index"], target_id)
        row = evaluate_batch(model, sample)
        row.update(index_metrics("oracle", oracle, pts["target_index_points"]))
        row.update(tvt_metrics("oracle", oracle, sample))
        row["candidate_acc"] = float((pred_id == target_id).float().mean())
        row.update(belief_quality_metrics(out["hypothesis_logits"], distance))
        rows.append(row)
        remaining -= bsz
    return mean_rows(rows)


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
    gpu_cache = None
    if args.gpu_data_cache:
        t0 = time.time()
        gpu_cache = build_gpu_well_cache(store, sorted(set(train_indices + val_indices)), device=device)
        print(f"[tst3d_learned] gpu_data_cache wells={len(gpu_cache)} sec={time.time() - t0:.1f}", flush=True)
    if args.sampling_mode == "sequential" and gpu_cache is None:
        raise ValueError("--sampling-mode sequential requires --gpu-data-cache.")

    cfg = TST3DLearnedMatcherConfig(
        offsets=parse_float_tuple(args.offsets),
        residual_rates=parse_float_tuple(args.residual_rates),
        candidate_reference_mode=args.candidate_reference_mode,
        global_start_fractions=parse_float_tuple(args.global_start_fractions),
        global_end_fractions=parse_float_tuple(args.global_end_fractions),
        trajectory_family=args.trajectory_family,
        curvatures=parse_float_tuple(args.curvatures),
        break_positions=parse_float_tuple(args.break_positions),
        post_rate_deltas=parse_float_tuple(args.post_rate_deltas),
        rupture_jumps=parse_float_tuple(args.rupture_jumps),
        spline_knot_values=parse_float_tuple(args.spline_knot_values),
        oscillation_amplitudes=parse_float_tuple(args.oscillation_amplitudes),
        oscillation_frequencies=parse_float_tuple(args.oscillation_frequencies),
        oscillation_phases=parse_float_tuple(args.oscillation_phases),
        evidence_temperature=args.evidence_temperature,
        geometry_prior_sigma_bins=args.geometry_prior_sigma_bins,
        normalize_gr=not args.no_normalize_gr,
        score_mode="primitive",
        primitive_weights=parse_float_tuple(args.primitive_weights),
        scorer_hidden=args.scorer_hidden,
        scorer_dropout=args.scorer_dropout,
        residual_norm_bins=args.residual_norm_bins,
        fixed_score_weight=args.fixed_score_weight,
        matcher_kind=args.matcher_kind,
    )
    model = TST3DLearnedMatcher(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    (out_dir / "config.json").write_text(
        json.dumps(
            {"args": vars(args), "model": cfg.__dict__, "n_train": len(train_indices), "n_val": len(val_indices)},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(args.seed + 17)
    sequential_sampler = (
        SequentialCenterSampler(
            gpu_cache,
            train_indices,
            args.train_batch_size,
            args.center_stride,
        )
        if args.sampling_mode == "sequential" and gpu_cache is not None
        else None
    )
    best = math.inf
    best_metrics: dict[str, float] = {}
    start = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_rows = []
        train_epoch = -1
        for _ in range(args.accum_samples):
            if sequential_sampler is not None:
                well_index, centers, train_epoch = sequential_sampler.next()
                sample = make_cached_center_batch(
                    gpu_cache,
                    well_index,
                    centers,
                    args.crop_len,
                    args.points,
                    device=device,
                )
            elif gpu_cache is not None:
                well_index = int(rng.choice(train_indices))
                sample = make_cached_same_well_batch(
                    gpu_cache,
                    well_index,
                    args.train_batch_size,
                    args.crop_len,
                    args.points,
                    device=device,
                )
            else:
                sample = make_same_well_batch(
                    store,
                    well_index,
                    args.train_batch_size,
                    args.crop_len,
                    args.points,
                    rng,
                    device=device,
                )
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                loss, row = compute_loss(model, sample, args)
                loss = loss / args.accum_samples
            scaler.scale(loss).backward()
            train_rows.append(row)
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            train_row = mean_rows(train_rows)
            val = evaluate(model, store, val_indices, gpu_cache, args, device, step)
            row = {
                "step": step,
                "train_scan_epoch": train_epoch,
                "elapsed_sec": time.time() - start,
                **{f"train_{k}": v for k, v in train_row.items()},
                **{f"val_{k}": v for k, v in val.items()},
            }
            append_jsonl(progress_path, row)
            print(
                "[tst3d_learned] "
                f"step={step:04d}/{args.steps} "
                f"loss={train_row.get('loss', float('nan')):.4f} "
                f"acc={val.get('candidate_acc', float('nan')):.3f} "
                f"anchor={val.get('anchor_tvt_rmse', float('nan')):.2f} "
                f"oracle={val.get('oracle_tvt_rmse', float('nan')):.2f} "
                f"expected={val.get('expected_tvt_rmse', float('nan')):.2f} "
                f"best={val.get('best_tvt_rmse', float('nan')):.2f} "
                f"ent={val.get('hypothesis_entropy_fraction', float('nan')):.3f} "
                f"p10={val.get('belief_mass_10', float('nan')):.3f} "
                f"pmass={train_row.get('positive_mass', float('nan')):.3f} "
                f"pack={train_row.get('loss_candidate_count', float('nan')):.1f}",
                flush=True,
            )
            score = val.get("expected_tvt_rmse", math.inf)
            if score < best:
                best = score
                best_metrics = dict(val)
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step, "metrics": val}, out_dir / "best.pt")

        if args.figure_every > 0 and (step == 1 or step % args.figure_every == 0 or step == args.steps):
            fig_rng = np.random.default_rng(args.seed + 2000 + step)
            fig_well = int(fig_rng.choice(val_indices))
            if gpu_cache is not None:
                sample = make_cached_same_well_batch(gpu_cache, fig_well, 1, args.crop_len, args.points, device=device)
            else:
                sample = make_same_well_batch(store, fig_well, 1, args.crop_len, args.points, fig_rng, device=device)
            write_debug_figure(out_dir / "debug" / f"step_{step:04d}_reader.png", model, sample)

    summary = {"best_expected_tvt_rmse": best, "best_metrics": best_metrics, "elapsed_sec": time.time() - start}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/tst3d_learned_matcher_npz")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1207)
    p.add_argument("--append", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--max-train-wells", type=int, default=512)
    p.add_argument("--max-val-wells", type=int, default=128)
    p.add_argument("--cache-wells", type=int, default=256)
    p.add_argument("--gpu-data-cache", action="store_true")
    p.add_argument("--sampling-mode", choices=["random", "sequential"], default="random")
    p.add_argument("--center-stride", type=int, default=1)
    p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--accum-samples", type=int, default=1)
    p.add_argument("--train-batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-samples", type=int, default=512)
    p.add_argument("--figure-every", type=int, default=250)
    p.add_argument("--offsets", default="-24,-16,-8,-4,0,4,8,16,24")
    p.add_argument("--residual-rates", default="-0.5,-0.25,0,0.25,0.5")
    p.add_argument("--candidate-reference-mode", choices=["geometry", "global"], default="geometry")
    p.add_argument("--global-start-fractions", default="0.05,0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.95")
    p.add_argument("--global-end-fractions", default="0.05,0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.95")
    p.add_argument("--trajectory-family", choices=["affine", "quadratic", "piecewise", "spline", "oscillatory", "all"], default="affine")
    p.add_argument("--curvatures", default="-0.5,0,0.5")
    p.add_argument("--break-positions", default="-0.5,0,0.5")
    p.add_argument("--post-rate-deltas", default="-0.5,0,0.5")
    p.add_argument("--rupture-jumps", default="0")
    p.add_argument("--spline-knot-values", default="-24,-12,0,12,24")
    p.add_argument("--oscillation-amplitudes", default="0,8,16")
    p.add_argument("--oscillation-frequencies", default="1,2")
    p.add_argument("--oscillation-phases", default="0,1.57079632679")
    p.add_argument("--evidence-temperature", type=float, default=0.16)
    p.add_argument("--geometry-prior-sigma-bins", type=float, default=32.0)
    p.add_argument("--no-normalize-gr", action="store_true")
    p.add_argument("--primitive-weights", default="0.5,0.5,1.0,0.75,1.25,1.25,0.75,0.75,0.35,0.35")
    p.add_argument("--scorer-hidden", type=int, default=64)
    p.add_argument("--scorer-dropout", type=float, default=0.05)
    p.add_argument("--matcher-kind", choices=["local_conv", "geological"], default="local_conv")
    p.add_argument("--residual-norm-bins", type=float, default=32.0)
    p.add_argument("--fixed-score-weight", type=float, default=0.10)
    p.add_argument("--index-scale", type=float, default=32.0)
    p.add_argument("--index-weight", type=float, default=0.25)
    p.add_argument("--target-mode", choices=["hard", "soft"], default="soft")
    p.add_argument("--soft-target-sigma-bins", type=float, default=12.0)
    p.add_argument("--soft-target-floor", type=float, default=0.02)
    p.add_argument("--positive-radius-bins", type=float, default=5.0)
    p.add_argument("--negative-radius-bins", type=float, default=25.0)
    p.add_argument("--loss-candidate-mode", choices=["all", "balanced"], default="all")
    p.add_argument("--loss-hard-negative-count", type=int, default=32)
    p.add_argument("--loss-anchor-negative-count", type=int, default=16)
    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--margin-weight", type=float, default=0.20)
    p.add_argument("--contrastive-margin", type=float, default=1.0)
    p.add_argument("--hard-negative-topk", type=int, default=8)
    p.add_argument("--ranking-weight", type=float, default=0.0)
    p.add_argument("--positive-mass-weight", type=float, default=0.0)
    p.add_argument("--far-mass-weight", type=float, default=0.0)
    p.add_argument("--entropy-weight", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
