#!/usr/bin/env python3
"""First real-NPZ audit for the geological feature-pyramid reader.

This is deliberately a small supervised probe, not a final training recipe.
It asks a narrow question: after the synthetic block validation, can the same
geological pyramid learn to read the real Typewell axis well enough to beat the
filled anchor/visible-TV T baseline on held-out wells?
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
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

from models.geological_feature_pyramid import (  # noqa: E402
    CrossScaleMatcher,
    GeologicalAuxiliaryHeads,
    GeologicalFeaturePyramid,
    LocalRateConfig,
    LocalRateHead,
    OrderedContextConfig,
    OrderedContextMatcher,
    PyramidConfig,
    SignedRateWindowMatcher,
    TopKCrossAttentionDecoder,
    auxiliary_loss,
    candidate_class_targets,
    local_signed_rate,
    rate_metrics,
    raw_ncc_logits,
    raw_pointwise_logits,
    retrieval_metrics,
)


@dataclass
class PreparedWell:
    well_id: str
    h_gr: np.ndarray
    h_tvt: np.ndarray
    h_tvt_input: np.ndarray
    h_tvt_input_filled: np.ndarray
    h_geometry_index: np.ndarray
    t_gr: np.ndarray
    t_tvt: np.ndarray
    target_index: np.ndarray
    eval_mask: np.ndarray


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite_interp(values: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    idx = np.arange(x.shape[0], dtype=np.float32)
    mask = np.isfinite(x)
    if mask.sum() == 0:
        return np.full_like(x, fallback, dtype=np.float32)
    if mask.sum() == 1:
        return np.full_like(x, float(x[mask][0]), dtype=np.float32)
    return np.interp(idx, idx[mask], x[mask]).astype(np.float32)


def nearest_monotonic_indices(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    finite_values = np.where(np.isfinite(values), values, np.nanmedian(axis))
    if axis.shape[0] < 2:
        return np.zeros_like(finite_values, dtype=np.int64)
    if np.all(np.diff(axis) >= 0):
        right = np.searchsorted(axis, finite_values, side="left").clip(0, axis.shape[0] - 1)
        left = np.maximum(right - 1, 0)
        choose_left = np.abs(finite_values - axis[left]) <= np.abs(finite_values - axis[right])
        return np.where(choose_left, left, right).astype(np.int64)
    return np.abs(axis[None, :] - finite_values[:, None]).argmin(axis=1).astype(np.int64)


def resolve_npz_path(data_root: Path, row: dict[str, Any]) -> Path:
    path = Path(row["path"].replace("\\", "/"))
    if path.is_absolute():
        return path
    candidate = ROOT / path
    if candidate.exists():
        return candidate
    candidate = data_root / "train" / path.name
    if candidate.exists():
        return candidate
    return data_root / path.name


class RealWellStore:
    def __init__(self, data_root: Path, max_cache: int = 256) -> None:
        self.data_root = data_root
        index_path = data_root / "train_index.json"
        self.rows = json.loads(index_path.read_text(encoding="utf-8"))
        self.paths = [resolve_npz_path(data_root, row) for row in self.rows]
        self.cache: dict[int, PreparedWell] = {}
        self.max_cache = int(max_cache)

    def __len__(self) -> int:
        return len(self.paths)

    def get(self, i: int) -> PreparedWell:
        i = int(i)
        if i in self.cache:
            return self.cache[i]
        path = self.paths[i]
        z = np.load(path, allow_pickle=True)
        well_id = str(z["well_id"])
        h_gr = finite_interp(z["h_GR"], fallback=float(np.nanmedian(z["h_GR"])))
        t_gr = finite_interp(z["t_GR"], fallback=float(np.nanmedian(z["t_GR"])))
        h_tvt = np.asarray(z["h_TVT"], dtype=np.float32)
        h_tvt_input = np.asarray(z["h_TVT_input"], dtype=np.float32)
        t_tvt = np.asarray(z["t_TVT"], dtype=np.float32)
        h_tvt_input_filled = finite_interp(h_tvt_input, fallback=float(np.nanmedian(t_tvt)))
        target_index = nearest_monotonic_indices(t_tvt, h_tvt)
        geometry_index = nearest_monotonic_indices(t_tvt, h_tvt_input_filled)
        eval_mask = np.asarray(z["h_eval_mask"], dtype=bool) & np.isfinite(h_tvt)
        well = PreparedWell(
            well_id=well_id,
            h_gr=h_gr,
            h_tvt=h_tvt,
            h_tvt_input=h_tvt_input,
            h_tvt_input_filled=h_tvt_input_filled,
            h_geometry_index=geometry_index.astype(np.float32),
            t_gr=t_gr,
            t_tvt=t_tvt,
            target_index=target_index.astype(np.int64),
            eval_mask=eval_mask,
        )
        if len(self.cache) >= self.max_cache:
            self.cache.pop(next(iter(self.cache)))
        self.cache[i] = well
        return well


def split_indices(n: int, val_fraction: float, seed: int, max_train: int | None, max_val: int | None) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    n_val = max(1, int(round(n * val_fraction)))
    val = sorted(indices[:n_val])
    train = sorted(indices[n_val:])
    if max_train is not None:
        train = train[: int(max_train)]
    if max_val is not None:
        val = val[: int(max_val)]
    return train, val


def choose_crop_start(length: int, center: int, crop_len: int) -> int:
    if length <= crop_len:
        return 0
    return int(np.clip(center - crop_len // 2, 0, length - crop_len))


def choose_points(well: PreparedWell, start: int, crop_len: int, points: int, rng: np.random.Generator) -> np.ndarray:
    end = min(start + crop_len, well.h_gr.shape[0])
    local = np.flatnonzero(well.eval_mask[start:end])
    if local.shape[0] == 0:
        local = np.arange(end - start)
    if local.shape[0] >= points:
        chosen = np.sort(rng.choice(local, size=points, replace=False))
    else:
        extra = rng.choice(local, size=points - local.shape[0], replace=True)
        chosen = np.sort(np.concatenate([local, extra]))
    return chosen.astype(np.int64)


def make_sample(
    well: PreparedWell,
    crop_len: int,
    points: int,
    rng: np.random.Generator,
    device: torch.device,
    center_on_eval: bool = True,
) -> dict[str, torch.Tensor | str]:
    valid_global = np.flatnonzero(well.eval_mask)
    if valid_global.shape[0] == 0:
        center = well.h_gr.shape[0] // 2
    elif center_on_eval:
        center = int(rng.choice(valid_global))
    else:
        center = well.h_gr.shape[0] // 2
    start = choose_crop_start(well.h_gr.shape[0], center, crop_len)
    end = min(start + crop_len, well.h_gr.shape[0])
    h_gr = well.h_gr[start:end]
    h_target = well.target_index[start:end]
    h_geom = well.h_geometry_index[start:end]
    h_true_tvt = well.h_tvt[start:end]
    h_anchor_tvt = well.h_tvt_input_filled[start:end]

    h_indices = choose_points(well, start, crop_len, points, rng)
    h_len = h_gr.shape[0]
    if h_len < 8:
        raise ValueError(f"Horizontal crop too short for well {well.well_id}: {h_len}")

    lt = well.t_gr.shape[0]
    h_aux = np.clip(h_geom / max(lt - 1, 1), 0.0, 1.0).astype(np.float32)
    t_axis = np.linspace(0.0, 1.0, lt, dtype=np.float32)

    def t1(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x.astype(np.float32))[None, None].to(device)

    return {
        "well_id": well.well_id,
        "crop_start": torch.tensor(start, device=device),
        "horizontal_gr": t1(h_gr),
        "horizontal_aux": t1(h_aux),
        "typewell_gr": t1(well.t_gr),
        "type_axis": t1(t_axis),
        "path_index": torch.from_numpy(h_target.astype(np.int64))[None].to(device),
        "geometry_index": torch.from_numpy(h_geom.astype(np.float32))[None].to(device),
        "h_indices": torch.from_numpy(h_indices)[None].to(device),
        "true_tvt": torch.from_numpy(h_true_tvt.astype(np.float32))[None].to(device),
        "anchor_tvt": torch.from_numpy(h_anchor_tvt.astype(np.float32))[None].to(device),
        "type_tvt": torch.from_numpy(well.t_tvt.astype(np.float32))[None].to(device),
    }


def gather_targets(sample: dict[str, torch.Tensor | str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target = sample["path_index"].gather(1, h_indices).long()  # type: ignore[union-attr]
    true_tvt = sample["true_tvt"].gather(1, h_indices)  # type: ignore[union-attr]
    anchor_tvt = sample["anchor_tvt"].gather(1, h_indices)  # type: ignore[union-attr]
    return target, true_tvt, anchor_tvt


def tvt_from_logits(logits: torch.Tensor, type_tvt: torch.Tensor) -> torch.Tensor:
    pred = logits.argmax(dim=-1)
    return type_tvt.gather(1, pred)


def tvt_error_metrics(prefix: str, logits: torch.Tensor, sample: dict[str, torch.Tensor | str]) -> dict[str, float]:
    _, true_tvt, _ = gather_targets(sample)
    type_tvt = sample["type_tvt"]
    assert isinstance(type_tvt, torch.Tensor)
    pred_tvt = tvt_from_logits(logits, type_tvt)
    err = pred_tvt - true_tvt
    return {
        f"{prefix}_tvt_rmse": float(torch.sqrt(torch.mean(err.square()))),
        f"{prefix}_tvt_mae": float(err.abs().mean()),
        f"{prefix}_tvt_median_abs": float(err.abs().median()),
    }


def anchor_metrics(sample: dict[str, torch.Tensor | str]) -> dict[str, float]:
    _, true_tvt, anchor_tvt = gather_targets(sample)
    err = anchor_tvt - true_tvt
    return {
        "anchor_tvt_rmse": float(torch.sqrt(torch.mean(err.square()))),
        "anchor_tvt_mae": float(err.abs().mean()),
        "anchor_tvt_median_abs": float(err.abs().median()),
    }


def compute_losses(
    sample: dict[str, torch.Tensor | str],
    pyramid: GeologicalFeaturePyramid,
    heads: GeologicalAuxiliaryHeads,
    matcher: CrossScaleMatcher,
    decoder: TopKCrossAttentionDecoder,
    rate_head: LocalRateHead,
    aux_weight: float,
    decoder_weight: float,
    rate_weight: float,
    rate_radius: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_indices, _, _ = gather_targets(sample)

    h_features = pyramid(sample["horizontal_gr"], sample["horizontal_aux"], domain="horizontal")  # type: ignore[arg-type]
    t_features = pyramid(sample["typewell_gr"], sample["type_axis"], domain="typewell")  # type: ignore[arg-type]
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
    h_aux_targets = pyramid.front_end.targets(sample["horizontal_gr"])  # type: ignore[arg-type]
    t_aux_targets = pyramid.front_end.targets(sample["typewell_gr"])  # type: ignore[arg-type]
    h_aux_loss, _ = auxiliary_loss(h_aux_predictions, h_aux_targets)
    t_aux_loss, _ = auxiliary_loss(t_aux_predictions, t_aux_targets)
    aux_total = h_aux_loss + t_aux_loss

    true_rate = local_signed_rate(sample["path_index"], h_indices, radius=rate_radius)  # type: ignore[arg-type]
    geometry_rate = local_signed_rate(sample["geometry_index"], h_indices, radius=rate_radius)  # type: ignore[arg-type]
    predicted_rate, predicted_sigma, residual_rate = rate_head(h_features["fused"], h_indices, geometry_rate)
    rate_loss = F.smooth_l1_loss(predicted_rate, true_rate)

    total = coarse_loss + decoder_weight * decoder_loss + aux_weight * aux_total + rate_weight * rate_loss
    return total, {
        "loss": float(total.detach()),
        "coarse_loss": float(coarse_loss.detach()),
        "decoder_loss": float(decoder_loss.detach()),
        "aux_loss": float(aux_total.detach()),
        "rate_loss": float(rate_loss.detach()),
        "topk_target_present": float(present.float().mean()),
        "pred_rate_abs": float(predicted_rate.detach().abs().mean()),
        "rate_sigma": float(predicted_sigma.detach().mean()),
        "rate_residual_abs": float(residual_rate.detach().abs().mean()),
    }


def prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{k.replace('@', 'at_')}": float(v) for k, v in metrics.items()}


@torch.no_grad()
def evaluate_one(
    sample: dict[str, torch.Tensor | str],
    pyramid: GeologicalFeaturePyramid,
    matcher: CrossScaleMatcher,
    ordered_matcher: OrderedContextMatcher,
    rate_head: LocalRateHead,
    rate_matcher: SignedRateWindowMatcher,
    rate_radius: int,
    include_raw: bool,
) -> dict[str, float]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_indices, _, _ = gather_targets(sample)
    h_features = pyramid(sample["horizontal_gr"], sample["horizontal_aux"], domain="horizontal")  # type: ignore[arg-type]
    t_features = pyramid(sample["typewell_gr"], sample["type_axis"], domain="typewell")  # type: ignore[arg-type]

    coarse_logits = matcher.similarity(h_features, t_features, h_indices=h_indices)
    ordered_logits = ordered_matcher.similarity(h_features, t_features, h_indices)
    true_rate = local_signed_rate(sample["path_index"], h_indices, radius=rate_radius)  # type: ignore[arg-type]
    geometry_rate = local_signed_rate(sample["geometry_index"], h_indices, radius=rate_radius)  # type: ignore[arg-type]
    predicted_rate, predicted_sigma, _ = rate_head(h_features["fused"], h_indices, geometry_rate)
    rate_volume = rate_matcher.score_volume(h_features, t_features, h_indices)
    rate_free_logits, _ = rate_matcher.aggregate(rate_volume, mode="logsumexp")
    rate_geom_logits, _ = rate_matcher.aggregate(
        rate_volume,
        predicted_rate=geometry_rate,
        predicted_sigma=rate_matcher.cfg.rate_prior_sigma,
        mode="logsumexp",
    )
    rate_pred_logits, _ = rate_matcher.aggregate(
        rate_volume,
        predicted_rate=predicted_rate,
        predicted_sigma=predicted_sigma,
        mode="logsumexp",
    )
    rate_oracle_logits, _ = rate_matcher.aggregate(
        rate_volume,
        predicted_rate=true_rate,
        predicted_sigma=rate_matcher.cfg.rate_prior_sigma,
        mode="logsumexp",
    )

    row: dict[str, float] = {}
    row.update(prefix_metrics("coarse", retrieval_metrics(coarse_logits, target_indices)))
    row.update(prefix_metrics("ordered", retrieval_metrics(ordered_logits, target_indices)))
    row.update(prefix_metrics("rate_free", retrieval_metrics(rate_free_logits, target_indices)))
    row.update(prefix_metrics("rate_geom", retrieval_metrics(rate_geom_logits, target_indices)))
    row.update(prefix_metrics("rate_pred", retrieval_metrics(rate_pred_logits, target_indices)))
    row.update(prefix_metrics("rate_oracle", retrieval_metrics(rate_oracle_logits, target_indices)))
    row.update(prefix_metrics("rate_head", rate_metrics(predicted_rate, true_rate)))
    row.update(tvt_error_metrics("coarse", coarse_logits, sample))
    row.update(tvt_error_metrics("ordered", ordered_logits, sample))
    row.update(tvt_error_metrics("rate_pred", rate_pred_logits, sample))
    row.update(tvt_error_metrics("rate_geom", rate_geom_logits, sample))
    row.update(tvt_error_metrics("rate_oracle", rate_oracle_logits, sample))
    row.update(anchor_metrics(sample))
    if include_raw:
        point_logits = raw_pointwise_logits(sample["horizontal_gr"], sample["typewell_gr"], h_indices)  # type: ignore[arg-type]
        ncc_logits = raw_ncc_logits(sample["horizontal_gr"], sample["typewell_gr"], h_indices, window=17)  # type: ignore[arg-type]
        row.update(prefix_metrics("raw_point", retrieval_metrics(point_logits, target_indices)))
        row.update(prefix_metrics("raw_ncc", retrieval_metrics(ncc_logits, target_indices)))
        row.update(tvt_error_metrics("raw_point", point_logits, sample))
        row.update(tvt_error_metrics("raw_ncc", ncc_logits, sample))
    return row


def mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(set().union(*(row.keys() for row in rows)))
    return {key: float(np.mean([row[key] for row in rows if key in row])) for key in keys}


@torch.no_grad()
def evaluate(
    store: RealWellStore,
    val_indices: list[int],
    pyramid: GeologicalFeaturePyramid,
    matcher: CrossScaleMatcher,
    ordered_matcher: OrderedContextMatcher,
    rate_head: LocalRateHead,
    rate_matcher: SignedRateWindowMatcher,
    device: torch.device,
    crop_len: int,
    points: int,
    val_samples: int,
    seed: int,
    rate_radius: int,
    include_raw: bool,
) -> dict[str, float]:
    pyramid.eval()
    matcher.eval()
    ordered_matcher.eval()
    rate_head.eval()
    rate_matcher.eval()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for _ in range(val_samples):
        idx = int(rng.choice(val_indices))
        sample = make_sample(store.get(idx), crop_len, points, rng, device=device)
        rows.append(
            evaluate_one(
                sample,
                pyramid,
                matcher,
                ordered_matcher,
                rate_head,
                rate_matcher,
                rate_radius=rate_radius,
                include_raw=include_raw,
            )
        )
    return mean_rows(rows)


@torch.no_grad()
def write_debug_figure(
    path: Path,
    sample: dict[str, torch.Tensor | str],
    pyramid: GeologicalFeaturePyramid,
    matcher: CrossScaleMatcher,
    ordered_matcher: OrderedContextMatcher,
    rate_head: LocalRateHead,
    rate_matcher: SignedRateWindowMatcher,
    rate_radius: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_indices, true_tvt, anchor_tvt = gather_targets(sample)
    h_features = pyramid(sample["horizontal_gr"], sample["horizontal_aux"], domain="horizontal")  # type: ignore[arg-type]
    t_features = pyramid(sample["typewell_gr"], sample["type_axis"], domain="typewell")  # type: ignore[arg-type]
    coarse_logits = matcher.similarity(h_features, t_features, h_indices=h_indices)
    ordered_logits = ordered_matcher.similarity(h_features, t_features, h_indices)
    geometry_rate = local_signed_rate(sample["geometry_index"], h_indices, radius=rate_radius)  # type: ignore[arg-type]
    predicted_rate, predicted_sigma, _ = rate_head(h_features["fused"], h_indices, geometry_rate)
    rate_volume = rate_matcher.score_volume(h_features, t_features, h_indices)
    rate_pred_logits, _ = rate_matcher.aggregate(rate_volume, predicted_rate, predicted_sigma, mode="logsumexp")

    type_tvt = sample["type_tvt"]
    assert isinstance(type_tvt, torch.Tensor)
    x = h_indices[0].detach().cpu().numpy()
    true = true_tvt[0].detach().cpu().numpy()
    anchor = anchor_tvt[0].detach().cpu().numpy()
    coarse = tvt_from_logits(coarse_logits, type_tvt)[0].detach().cpu().numpy()
    ordered = tvt_from_logits(ordered_logits, type_tvt)[0].detach().cpu().numpy()
    rate_pred = tvt_from_logits(rate_pred_logits, type_tvt)[0].detach().cpu().numpy()
    prob = torch.softmax(rate_pred_logits[0], dim=-1).detach().cpu().numpy()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    axes[0].plot(sample["horizontal_gr"][0, 0].detach().cpu().numpy(), color="black", linewidth=1)
    axes[0].scatter(x, sample["horizontal_gr"][0, 0, h_indices[0]].detach().cpu().numpy(), s=10, color="tab:red")
    axes[0].set_title(f"Horizontal GR crop - well {sample['well_id']}")

    axes[1].plot(x, true, label="true TVT", color="black", linewidth=2)
    axes[1].plot(x, anchor, label="filled anchor/input", color="tab:gray", alpha=0.8)
    axes[1].plot(x, coarse, label="coarse", color="tab:blue", alpha=0.75)
    axes[1].plot(x, ordered, label="ordered", color="tab:orange", alpha=0.75)
    axes[1].plot(x, rate_pred, label="rate_pred", color="tab:green", alpha=0.9)
    axes[1].set_title("Typewell reading decoded to TVT")
    axes[1].legend(loc="best")

    im = axes[2].imshow(prob, aspect="auto", origin="lower", cmap="magma")
    axes[2].plot(target_indices[0].detach().cpu().numpy(), np.arange(target_indices.shape[1]), color="cyan", linewidth=1)
    axes[2].set_title("rate_pred reading probability over Typewell index")
    axes[2].set_ylabel("sampled horizontal point")
    axes[2].set_xlabel("Typewell index")
    fig.colorbar(im, ax=axes[2], fraction=0.025)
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
    matcher = CrossScaleMatcher(pyramid_cfg).to(device)
    decoder = TopKCrossAttentionDecoder(args.fused_dim, num_heads=args.decoder_heads, top_k=args.top_k).to(device)
    ordered_matcher = OrderedContextMatcher(
        OrderedContextConfig(
            radii=tuple(args.ordered_radii),
            feature_levels=tuple(args.ordered_levels),
            temperature=args.ordered_temperature,
            orientation_invariant=not args.ordered_orientation_sensitive,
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
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    config = {
        "args": vars(args),
        "n_train_wells": len(train_indices),
        "n_val_wells": len(val_indices),
        "pyramid": pyramid_cfg.__dict__,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    train_rng = np.random.default_rng(args.seed + 11)
    best_score = math.inf
    best_metrics: dict[str, float] = {}
    t0 = time.time()

    for step in range(1, args.steps + 1):
        pyramid.train()
        heads.train()
        matcher.train()
        decoder.train()
        rate_head.train()
        optimizer.zero_grad(set_to_none=True)
        step_metrics: list[dict[str, float]] = []
        for _ in range(args.accum_samples):
            idx = int(train_rng.choice(train_indices))
            sample = make_sample(store.get(idx), args.crop_len, args.points, train_rng, device=device)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                loss, train_metrics = compute_losses(
                    sample,
                    pyramid,
                    heads,
                    matcher,
                    decoder,
                    rate_head,
                    aux_weight=args.aux_weight,
                    decoder_weight=args.decoder_weight,
                    rate_weight=args.rate_weight,
                    rate_radius=args.rate_radius,
                )
                loss = loss / args.accum_samples
            scaler.scale(loss).backward()
            step_metrics.append(train_metrics)
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_metrics = evaluate(
                store,
                val_indices,
                pyramid,
                matcher,
                ordered_matcher,
                rate_head,
                rate_matcher,
                device=device,
                crop_len=args.crop_len,
                points=args.points,
                val_samples=args.val_samples,
                seed=args.seed + 1000 + step,
                rate_radius=args.rate_radius,
                include_raw=args.include_raw,
            )
            train_row = mean_rows(step_metrics)
            row = {
                "step": step,
                "elapsed_sec": time.time() - t0,
                **{f"train_{k}": v for k, v in train_row.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            append_jsonl(progress_path, row)
            print(
                "[geo_real] "
                f"step={step:04d}/{args.steps} "
                f"loss={train_row.get('loss', float('nan')):.4f} "
                f"anchor_rmse={val_metrics.get('anchor_tvt_rmse', float('nan')):.2f} "
                f"coarse_rmse={val_metrics.get('coarse_tvt_rmse', float('nan')):.2f} "
                f"ordered_rmse={val_metrics.get('ordered_tvt_rmse', float('nan')):.2f} "
                f"rate_pred_rmse={val_metrics.get('rate_pred_tvt_rmse', float('nan')):.2f} "
                f"rate_pred_r10={val_metrics.get('rate_pred_recallat_10', float('nan')):.3f} "
                f"rate_oracle_rmse={val_metrics.get('rate_oracle_tvt_rmse', float('nan')):.2f} "
                f"rate_dir={val_metrics.get('rate_head_direction_accuracy', float('nan')):.3f}",
                flush=True,
            )
            score = val_metrics.get("rate_pred_tvt_rmse", math.inf)
            if score < best_score:
                best_score = score
                best_metrics = dict(val_metrics)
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
        if args.figure_every > 0 and (step == 1 or step % args.figure_every == 0 or step == args.steps):
            fig_rng = np.random.default_rng(args.seed + 2000 + step)
            sample = make_sample(store.get(int(fig_rng.choice(val_indices))), args.crop_len, args.points, fig_rng, device=device)
            write_debug_figure(
                out_dir / "debug" / f"step_{step:04d}_reading.png",
                sample,
                pyramid,
                matcher,
                ordered_matcher,
                rate_head,
                rate_matcher,
                rate_radius=args.rate_radius,
            )

    summary = {
        "best_rate_pred_tvt_rmse": best_score,
        "best_metrics": best_metrics,
        "elapsed_sec": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/geological_feature_pyramid_real_npz_audit")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--append", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--max-train-wells", type=int, default=128)
    p.add_argument("--max-val-wells", type=int, default=64)
    p.add_argument("--cache-wells", type=int, default=256)
    p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--accum-samples", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--val-samples", type=int, default=64)
    p.add_argument("--figure-every", type=int, default=100)
    p.add_argument("--include-raw", action="store_true")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--scale-dim", type=int, default=16)
    p.add_argument("--fused-dim", type=int, default=32)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--dropout", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=0.10)
    p.add_argument("--decoder-heads", type=int, default=4)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--aux-weight", type=float, default=0.10)
    p.add_argument("--decoder-weight", type=float, default=0.50)
    p.add_argument("--ordered-radii", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--ordered-levels", nargs="+", default=["local", "motif", "context"])
    p.add_argument("--ordered-temperature", type=float, default=0.12)
    p.add_argument("--ordered-orientation-sensitive", action="store_true")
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
    p.add_argument("--amp", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
