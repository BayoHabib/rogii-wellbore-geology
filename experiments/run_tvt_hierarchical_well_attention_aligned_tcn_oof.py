#!/usr/bin/env python3
"""Dense TCN attention with progress-aligned inter-well support features.

The model uses absolute inter-well geometry, a learned representation of the
known target prefix, and ordered post-anchor tokens from reference wells.  It
does not use GR, surfaces, nearest-neighbor lookup, a fixed spatial prior, or
an anchor/prediction blend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_hierarchical_well_attention_aligned_tcn_fold0"
    fold: int = 0
    n_folds: int = 5
    seed: int = 0
    context_tokens: int = 64
    support_tokens: int = 128
    event_token_fraction: float = 0.25
    query_stride: int = 8
    hidden: int = 192
    heads: int = 4
    tcn_layers: int = 4
    tcn_kernel_size: int = 5
    top_wells: int = 32
    geometry_chunk_wells: int = 64
    selection_temperature: float = 1.0
    selection_entropy_weight: float = 0.0
    output_scale: float = 80.0
    batch_size: int = 1024
    target_wells_per_step: int = 8
    train_steps: int = 2000
    val_every: int = 250
    quick_val_wells: int = 16
    max_val_wells: int = 0
    lr: float = 2e-4
    weight_decay: float = 1e-4
    dropout: float = 0.05
    sign_weight: float = 2.0
    slope_weight: float = 0.5
    sign_deadzone: float = 5.0
    max_wells: int = 0
    device: str = "auto"


@dataclass
class WellRecord:
    well: str
    anchor_xy: np.ndarray
    anchor_xyz: np.ndarray
    context: np.ndarray
    support: np.ndarray
    support_xyz: np.ndarray
    support_tangent: np.ndarray
    query: np.ndarray
    query_xyz: np.ndarray
    query_tangent: np.ndarray
    query_md: np.ndarray
    target: np.ndarray
    tvt: np.ndarray
    tvt_input: np.ndarray
    visible_md: np.ndarray
    visible_tvt: np.ndarray
    anchor_tvt: float


def rmse(error: np.ndarray) -> float:
    error = np.asarray(error, dtype=float)
    error = error[np.isfinite(error)]
    return float(np.sqrt(np.mean(error * error))) if len(error) else float("nan")


def evenly_spaced_indices(indices: np.ndarray, count: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("Cannot sample an empty index array")
    positions = np.linspace(0, len(indices) - 1, int(count))
    return indices[np.rint(positions).astype(np.int64)]


def full_resolution_slope(tvt: np.ndarray, md: np.ndarray) -> np.ndarray:
    delta_tvt = np.gradient(np.asarray(tvt, dtype=float), edge_order=1)
    delta_md = np.gradient(np.asarray(md, dtype=float), edge_order=1)
    safe_md = np.where(np.abs(delta_md) >= 1e-6, delta_md, np.nan)
    slope = delta_tvt / safe_md * 100.0
    return np.nan_to_num(slope, nan=0.0, posinf=0.0, neginf=0.0)


def representative_support_indices(
    indices: np.ndarray,
    md: np.ndarray,
    slope: np.ndarray,
    count: int,
    event_fraction: float,
) -> np.ndarray:
    """Combine broad MD coverage with local slope-transition and curvature events."""
    indices = np.asarray(indices, dtype=np.int64)
    count = int(count)
    if len(indices) <= count:
        return evenly_spaced_indices(indices, count)

    event_count = min(count - 2, max(0, int(round(count * event_fraction))))
    uniform_count = count - event_count
    uniform = evenly_spaced_indices(indices, uniform_count)
    selected = set(int(index) for index in uniform)

    local_md = md[indices]
    local_slope = slope[indices]
    curvature = np.abs(full_resolution_slope(local_slope, local_md))
    curvature_scale = np.nanpercentile(curvature, 90.0)
    slope_scale = np.nanpercentile(np.abs(local_slope), 90.0)
    score = curvature / max(float(curvature_scale), 1e-6)
    score += 0.25 * np.abs(local_slope) / max(float(slope_scale), 1e-6)
    sign_change = np.zeros(len(indices), dtype=bool)
    sign_change[1:] = np.sign(local_slope[1:]) != np.sign(local_slope[:-1])
    score += 3.0 * sign_change

    span = max(float(local_md[-1] - local_md[0]), 1.0)
    minimum_gap = max(span / (count * 4.0), 2.0)
    for position in np.argsort(score)[::-1]:
        index = int(indices[position])
        if index in selected:
            continue
        if all(abs(float(md[index] - md[other])) >= minimum_gap for other in selected):
            selected.add(index)
        if len(selected) >= count:
            break

    if len(selected) < count:
        for index in evenly_spaced_indices(indices, min(len(indices), count * 4)):
            selected.add(int(index))
            if len(selected) >= count:
                break
    if len(selected) < count:
        for index in indices:
            selected.add(int(index))
            if len(selected) >= count:
                break
    return np.asarray(sorted(selected), dtype=np.int64)


def trajectory_tangent(x: np.ndarray, y: np.ndarray, z: np.ndarray, md: np.ndarray) -> np.ndarray:
    coordinates = np.column_stack([x, y, z])
    derivative = np.gradient(coordinates, axis=0, edge_order=1)
    direction = np.sign(np.gradient(md, edge_order=1))[:, None]
    derivative = derivative * np.where(direction == 0.0, 1.0, direction)
    norm = np.linalg.norm(derivative, axis=1, keepdims=True)
    return (derivative / np.maximum(norm, 1e-8)).astype(np.float32)


def typewell_group(path: Path) -> str:
    well = path.name.split("__", 1)[0]
    typewell = path.with_name(f"{well}__typewell.csv")
    if not typewell.exists():
        return f"well:{well}"
    digest = hashlib.sha1()
    with typewell.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return f"typewell:{digest.hexdigest()}"


def assign_grouped_folds(paths: list[Path], n_folds: int, seed: int) -> dict[str, int]:
    groups: dict[str, list[str]] = {}
    for path in paths:
        well = path.name.split("__", 1)[0]
        groups.setdefault(typewell_group(path), []).append(well)
    rng = np.random.default_rng(seed)
    grouped = list(groups.values())
    rng.shuffle(grouped)
    grouped.sort(key=len, reverse=True)
    loads = np.zeros(n_folds, dtype=int)
    result: dict[str, int] = {}
    for wells in grouped:
        fold = int(np.argmin(loads))
        for well in wells:
            result[well] = fold
        loads[fold] += len(wells)
    return result


def load_well(path: Path, cfg: Config) -> WellRecord | None:
    columns = ["MD", "X", "Y", "Z", "TVT", "TVT_input"]
    frame = pd.read_csv(path, usecols=columns).sort_values("MD").reset_index(drop=True)
    values = {column: frame[column].to_numpy(float) for column in columns}
    finite = np.logical_and.reduce([np.isfinite(values[c]) for c in ["MD", "X", "Y", "Z", "TVT"]])
    visible = np.isfinite(values["TVT_input"]) & finite
    if visible.sum() < 8:
        return None
    anchor_index = int(np.flatnonzero(visible)[-1])
    future = np.flatnonzero(finite & (np.arange(len(frame)) > anchor_index))
    if len(future) < 8:
        return None

    xa = float(values["X"][anchor_index])
    ya = float(values["Y"][anchor_index])
    za = float(values["Z"][anchor_index])
    mda = float(values["MD"][anchor_index])
    tvta = float(values["TVT_input"][anchor_index])
    u = values["X"] - xa
    v = values["Y"] - ya
    zrel = values["Z"] - za
    mdrel = values["MD"] - mda
    delta = values["TVT"] - tvta

    known_indices = evenly_spaced_indices(np.flatnonzero(visible), cfg.context_tokens)
    context = np.column_stack(
        [
            u[known_indices] / 5000.0,
            v[known_indices] / 5000.0,
            zrel[known_indices] / 500.0,
            mdrel[known_indices] / 5000.0,
            (values["TVT_input"][known_indices] - tvta) / 100.0,
        ]
    ).astype(np.float32)

    full_slope = full_resolution_slope(values["TVT"], values["MD"])
    support_candidates = np.flatnonzero(finite & (np.arange(len(frame)) >= anchor_index))
    support_indices = representative_support_indices(
        support_candidates,
        values["MD"],
        full_slope,
        cfg.support_tokens,
        cfg.event_token_fraction,
    )
    support_md = values["MD"][support_indices]
    slope = full_slope[support_indices]
    progress = (support_md - mda) / max(float(support_md[-1] - mda), 1.0)
    support = np.column_stack(
        [
            u[support_indices] / 5000.0,
            v[support_indices] / 5000.0,
            zrel[support_indices] / 500.0,
            mdrel[support_indices] / 5000.0,
            delta[support_indices] / 100.0,
            np.clip(slope, -5.0, 5.0),
            progress,
        ]
    ).astype(np.float32)

    query_indices = future[:: max(1, cfg.query_stride)]
    query_progress = mdrel[query_indices] / max(float(mdrel[future[-1]]), 1.0)
    tangents = trajectory_tangent(values["X"], values["Y"], values["Z"], values["MD"])
    query = np.column_stack(
        [
            u[query_indices] / 5000.0,
            v[query_indices] / 5000.0,
            np.log1p(np.sqrt(u[query_indices] ** 2 + v[query_indices] ** 2)) / 9.0,
            zrel[query_indices] / 500.0,
            mdrel[query_indices] / 5000.0,
            query_progress,
        ]
    ).astype(np.float32)
    well = path.name.split("__", 1)[0]
    return WellRecord(
        well=well,
        anchor_xy=np.array([xa, ya], dtype=np.float32),
        anchor_xyz=np.array([xa, ya, za], dtype=np.float32),
        context=context,
        support=support,
        support_xyz=np.column_stack(
            [values["X"][support_indices], values["Y"][support_indices], values["Z"][support_indices]]
        ).astype(np.float32),
        support_tangent=tangents[support_indices],
        query=query,
        query_xyz=np.column_stack(
            [values["X"][query_indices], values["Y"][query_indices], values["Z"][query_indices]]
        ).astype(np.float32),
        query_tangent=tangents[query_indices],
        query_md=values["MD"][query_indices].astype(np.float32),
        target=delta[query_indices].astype(np.float32),
        tvt=values["TVT"][query_indices].astype(np.float32),
        tvt_input=values["TVT_input"][query_indices].astype(np.float32),
        visible_md=values["MD"][visible].astype(np.float32),
        visible_tvt=values["TVT_input"][visible].astype(np.float32),
        anchor_tvt=tvta,
    )


def load_dataset(cfg: Config) -> tuple[list[WellRecord], dict[str, int]]:
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    if cfg.max_wells:
        rng = np.random.default_rng(cfg.seed)
        selected = np.sort(rng.choice(len(paths), size=min(cfg.max_wells, len(paths)), replace=False))
        paths = [paths[int(i)] for i in selected]
    folds = assign_grouped_folds(paths, cfg.n_folds, cfg.seed)
    records: list[WellRecord] = []
    for index, path in enumerate(paths, 1):
        record = load_well(path, cfg)
        if record is not None:
            records.append(record)
        if index % 100 == 0:
            print(f"[hier-attn] loaded {index}/{len(paths)} wells", flush=True)
    return records, folds


class AttentionPool(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attn(query, tokens, tokens, need_weights=False)
        return self.norm(pooled.squeeze(1))


class ResidualTCNBlock(nn.Module):
    def __init__(self, hidden: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("tcn_kernel_size must be odd")
        padding = dilation * (kernel_size - 1) // 2
        self.depthwise = nn.Conv1d(
            hidden,
            hidden,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=hidden,
        )
        self.channel_mix = nn.Conv1d(hidden, hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        features = self.depthwise(tokens.transpose(1, 2))
        features = nn.functional.glu(self.channel_mix(features), dim=1).transpose(1, 2)
        return self.norm(tokens + self.dropout(features))


class HierarchicalWellAttention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        h = cfg.hidden
        self.cfg = cfg
        self.context_encoder = nn.Sequential(nn.Linear(5, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.context_tcn = nn.ModuleList(
            [ResidualTCNBlock(h, cfg.tcn_kernel_size, 2**layer, cfg.dropout) for layer in range(cfg.tcn_layers)]
        )
        self.context_pool = AttentionPool(h, cfg.heads, cfg.dropout)
        self.support_encoder = nn.Sequential(nn.Linear(7, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.support_tcn = nn.ModuleList(
            [ResidualTCNBlock(h, cfg.tcn_kernel_size, 2**layer, cfg.dropout) for layer in range(cfg.tcn_layers)]
        )
        self.support_pool = AttentionPool(h, cfg.heads, cfg.dropout)
        self.query_encoder = nn.Sequential(nn.Linear(6, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h))
        self.log_lengthscales = nn.Parameter(torch.log(torch.tensor([500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0])))
        pair_dim = 5 + len(self.log_lengthscales)
        self.target_selector = nn.Linear(h, h, bias=False)
        self.support_selector = nn.Linear(h, h, bias=False)
        self.query_selector = nn.Linear(h, h, bias=False)
        self.dynamic_support_selector = nn.Linear(h, h, bias=False)
        self.log_selector_scale = nn.Parameter(torch.tensor(np.log(5.0), dtype=torch.float32))
        self.log_dynamic_selector_scale = nn.Parameter(torch.tensor(np.log(5.0), dtype=torch.float32))
        self.spatial_mix_logits = nn.Parameter(torch.zeros(len(self.log_lengthscales)))
        self.log_spatial_strength = nn.Parameter(torch.tensor(np.log(2.0), dtype=torch.float32))
        self.log_curve_spatial_strength = nn.Parameter(torch.tensor(np.log(2.0), dtype=torch.float32))
        self.pair_score = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, h),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, 1),
        )
        nn.init.zeros_(self.pair_score[-1].weight)
        nn.init.zeros_(self.pair_score[-1].bias)
        fused_dim = h * 4
        self.fusion = nn.Sequential(nn.LayerNorm(fused_dim), nn.Linear(fused_dim, h), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(h, h), nn.GELU())
        self.regression_head = nn.Linear(h, 1)
        self.sign_head = nn.Linear(h, 3)

    def pair_features(self, target_anchor: torch.Tensor, support_anchors: torch.Tensor) -> torch.Tensor:
        delta = support_anchors - target_anchor[None, :]
        dx = delta[:, 0]
        dy = delta[:, 1]
        radius = torch.sqrt(dx * dx + dy * dy + 1e-6)
        scales = self.log_lengthscales.exp().clamp(100.0, 50000.0)
        rbf = torch.exp(-0.5 * (radius[:, None] / scales[None, :]) ** 2)
        return torch.cat(
            [
                (dx / 10000.0)[:, None],
                (dy / 10000.0)[:, None],
                (torch.log1p(radius) / 10.0)[:, None],
                torch.sin(torch.atan2(dy, dx + 1e-6))[:, None],
                torch.cos(torch.atan2(dy, dx + 1e-6))[:, None],
                rbf,
            ],
            dim=-1,
        )

    def encode_support_bank(self, support_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.support_encoder(support_tokens)
        for block in self.support_tcn:
            encoded = block(encoded)
        return encoded, self.support_pool(encoded)

    def encode_target(self, context_tokens: torch.Tensor) -> torch.Tensor:
        encoded = self.context_encoder(context_tokens.unsqueeze(0))
        for block in self.context_tcn:
            encoded = block(encoded)
        return self.context_pool(encoded).squeeze(0)

    def score_wells(
        self,
        target_context: torch.Tensor,
        target_anchor: torch.Tensor,
        support_anchors: torch.Tensor,
        support_summary: torch.Tensor,
    ) -> torch.Tensor:
        pair = self.pair_features(target_anchor, support_anchors)
        target_key = nn.functional.normalize(self.target_selector(target_context), dim=-1)
        support_keys = nn.functional.normalize(self.support_selector(support_summary), dim=-1)
        selector_scale = self.log_selector_scale.exp().clamp(1.0, 30.0)
        compatibility = torch.einsum("h,wh->w", target_key, support_keys) * selector_scale
        delta = support_anchors - target_anchor[None, :]
        radius = torch.sqrt(torch.sum(delta * delta, dim=-1) + 1e-6)
        scales = self.log_lengthscales.exp().clamp(100.0, 50000.0)
        log_kernels = -0.5 * (radius[:, None] / scales[None, :]) ** 2
        log_mix = torch.log_softmax(self.spatial_mix_logits, dim=0)
        spatial_score = torch.logsumexp(log_mix[None, :] + log_kernels, dim=1)
        spatial_strength = self.log_spatial_strength.exp().clamp(0.1, 20.0)
        return compatibility + spatial_strength * spatial_score + self.pair_score(pair).squeeze(-1)

    @staticmethod
    def support_absolute_xy(support_anchors: torch.Tensor, support_tokens: torch.Tensor) -> torch.Tensor:
        return support_anchors[:, None, :] + support_tokens[:, :, :2] * 5000.0

    def point_to_support_curves(
        self,
        query_xy: torch.Tensor,
        support_xy: torch.Tensor,
    ) -> torch.Tensor:
        """Distance from each query point to every piecewise-linear support trajectory."""
        distances = []
        chunk_size = max(1, int(self.cfg.geometry_chunk_wells))
        for lo in range(0, len(support_xy), chunk_size):
            curves = support_xy[lo : lo + chunk_size]
            start = curves[:, :-1]
            segment = curves[:, 1:] - start
            relative = query_xy[:, None, None, :] - start[None, :, :, :]
            projection = (relative * segment[None, :, :, :]).sum(dim=-1)
            projection = projection / segment.square().sum(dim=-1).clamp_min(1e-6)[None, :, :]
            projection = projection.clamp(0.0, 1.0)
            closest = start[None, :, :, :] + projection[..., None] * segment[None, :, :, :]
            distance_sq = (query_xy[:, None, None, :] - closest).square().sum(dim=-1)
            distances.append(distance_sq.min(dim=-1).values.sqrt())
        return torch.cat(distances, dim=1)

    def score_wells_per_query(
        self,
        query: torch.Tensor,
        query_encoded: torch.Tensor,
        target_context: torch.Tensor,
        target_anchor: torch.Tensor,
        support_anchors: torch.Tensor,
        support_summary: torch.Tensor,
        support_xy: torch.Tensor,
    ) -> torch.Tensor:
        static_scores = self.score_wells(target_context, target_anchor, support_anchors, support_summary)
        query_keys = nn.functional.normalize(self.query_selector(query_encoded), dim=-1)
        support_keys = nn.functional.normalize(self.dynamic_support_selector(support_summary), dim=-1)
        dynamic_scale = self.log_dynamic_selector_scale.exp().clamp(1.0, 30.0)
        compatibility = torch.einsum("qh,wh->qw", query_keys, support_keys) * dynamic_scale

        query_xy = target_anchor[None, :] + query[:, :2] * 5000.0
        curve_distance = self.point_to_support_curves(query_xy, support_xy)
        scales = self.log_lengthscales.exp().clamp(100.0, 50000.0)
        log_kernels = -0.5 * (curve_distance[:, :, None] / scales[None, None, :]) ** 2
        log_mix = torch.log_softmax(self.spatial_mix_logits, dim=0)
        spatial_score = torch.logsumexp(log_mix[None, None, :] + log_kernels, dim=-1)
        spatial_strength = self.log_curve_spatial_strength.exp().clamp(0.1, 20.0)
        return static_scores[None, :] + compatibility + spatial_strength * spatial_score

    def select_wells_per_query(
        self,
        query: torch.Tensor,
        query_encoded: torch.Tensor,
        target_context: torch.Tensor,
        target_anchor: torch.Tensor,
        support_anchors: torch.Tensor,
        support_summary: torch.Tensor,
        support_xy: torch.Tensor,
        excluded_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = self.score_wells_per_query(
            query,
            query_encoded,
            target_context,
            target_anchor,
            support_anchors,
            support_summary,
            support_xy,
        )
        if 0 <= excluded_index < scores.shape[1]:
            scores = scores.clone()
            scores[:, excluded_index] = -torch.inf
        valid_count = scores.shape[1] - int(0 <= excluded_index < scores.shape[1])
        if self.cfg.top_wells and self.cfg.top_wells < valid_count:
            selected_scores, selected_indices = torch.topk(scores, k=self.cfg.top_wells, dim=1)
        else:
            selected_scores = scores
            selected_indices = torch.arange(scores.shape[1], device=scores.device)[None, :].expand(len(scores), -1)
        temperature = max(float(self.cfg.selection_temperature), 0.05)
        weights = torch.softmax(selected_scores / temperature, dim=1)
        dense_weights = torch.zeros_like(scores).scatter(1, selected_indices, weights)
        return selected_indices, weights, dense_weights

    @staticmethod
    def interpolate_support_progress(
        support_encoded: torch.Tensor,
        support_tokens: torch.Tensor,
        query_progress: torch.Tensor,
    ) -> torch.Tensor:
        """Interpolate every encoded support curve at each target progress value."""
        coordinates = support_tokens[:, :, 6].contiguous()
        wells, _, hidden = support_encoded.shape
        requested = query_progress.clamp(0.0, 1.0)[None, :].expand(wells, -1).contiguous()
        upper = torch.searchsorted(coordinates, requested, right=False)
        upper = upper.clamp(1, coordinates.shape[1] - 1)
        lower = upper - 1
        lower_coordinate = torch.gather(coordinates, 1, lower)
        upper_coordinate = torch.gather(coordinates, 1, upper)
        fraction = (requested - lower_coordinate) / (upper_coordinate - lower_coordinate).clamp_min(1e-6)
        lower_feature = torch.gather(support_encoded, 1, lower[:, :, None].expand(-1, -1, hidden))
        upper_feature = torch.gather(support_encoded, 1, upper[:, :, None].expand(-1, -1, hidden))
        aligned = lower_feature + fraction[:, :, None] * (upper_feature - lower_feature)
        return aligned.transpose(0, 1)

    def predict_encoded(
        self,
        query: torch.Tensor,
        context_tokens: torch.Tensor,
        target_anchor: torch.Tensor,
        support_anchors: torch.Tensor,
        support_encoded: torch.Tensor,
        support_summary: torch.Tensor,
        support_tokens: torch.Tensor,
        support_xy: torch.Tensor,
        excluded_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target_context = self.encode_target(context_tokens)
        query_encoded = self.query_encoder(query)
        selected, weights, dense_weights = self.select_wells_per_query(
            query,
            query_encoded,
            target_context,
            target_anchor,
            support_anchors,
            support_summary,
            support_xy,
            excluded_index,
        )
        aligned_all = self.interpolate_support_progress(support_encoded, support_tokens, query[:, 5])
        aligned_selected = torch.gather(
            aligned_all,
            1,
            selected[:, :, None].expand(-1, -1, aligned_all.shape[-1]),
        )
        aligned = torch.sum(weights[:, :, None] * aligned_selected, dim=1)
        interwell = torch.einsum("qw,wh->qh", dense_weights, support_summary)
        fused = self.fusion(
            torch.cat(
                [
                    query_encoded,
                    aligned,
                    target_context[None, :].expand(len(query), -1),
                    interwell,
                ],
                dim=-1,
            )
        )
        prediction = self.regression_head(fused).squeeze(-1) * float(self.cfg.output_scale)
        return prediction, self.sign_head(fused), selected, weights

    def forward(
        self,
        query: torch.Tensor,
        context_tokens: torch.Tensor,
        target_anchor: torch.Tensor,
        support_anchors: torch.Tensor,
        support_tokens: torch.Tensor,
        excluded_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        support_encoded, support_summary = self.encode_support_bank(support_tokens)
        support_xy = self.support_absolute_xy(support_anchors, support_tokens)
        return self.predict_encoded(
            query,
            context_tokens,
            target_anchor,
            support_anchors,
            support_encoded,
            support_summary,
            support_tokens,
            support_xy,
            excluded_index,
        )


def sign_labels(target: torch.Tensor, deadzone: float) -> torch.Tensor:
    labels = torch.ones_like(target, dtype=torch.long)
    labels[target < -deadzone] = 0
    labels[target > deadzone] = 2
    return labels


def evaluate(
    model: HierarchicalWellAttention,
    support_records: list[WellRecord],
    targets: list[WellRecord],
    cfg: Config,
    device: torch.device,
    max_wells: int = 0,
    collect_predictions: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[dict[str, float | str]]]]:
    model.eval()
    support_tokens = torch.from_numpy(np.stack([r.support for r in support_records])).to(device)
    support_anchors = torch.from_numpy(np.stack([r.anchor_xy for r in support_records])).to(device)
    names = [r.well for r in support_records]
    summaries = []
    predictions = []
    selected_by_well: dict[str, list[dict[str, float | str]]] = {}
    chosen_targets = targets[:max_wells] if max_wells else targets
    with torch.no_grad():
        support_encoded, support_summary = model.encode_support_bank(support_tokens)
        support_xy = model.support_absolute_xy(support_anchors, support_tokens)
        for record in chosen_targets:
            query = torch.from_numpy(record.query).to(device)
            context = torch.from_numpy(record.context).to(device)
            anchor = torch.from_numpy(record.anchor_xy).to(device)
            chunks = []
            top_support_chunks = []
            top_weight_chunks = []
            entropy_chunks = []
            support_mass = torch.zeros(len(support_records), device=device)
            support_count = torch.zeros(len(support_records), device=device)
            for lo in range(0, len(query), 2048):
                pred, _, selected, weights = model.predict_encoded(
                    query[lo : lo + 2048],
                    context,
                    anchor,
                    support_anchors,
                    support_encoded,
                    support_summary,
                    support_tokens,
                    support_xy,
                )
                chunks.append(pred.cpu().numpy())
                top_support_chunks.append(selected[:, 0].cpu().numpy())
                top_weight_chunks.append(weights[:, 0].cpu().numpy())
                entropy_chunks.append(
                    (-(weights * weights.clamp_min(1e-12).log()).sum(dim=1) / np.log(max(weights.shape[1], 2))).cpu().numpy()
                )
                support_mass.scatter_add_(0, selected.reshape(-1), weights.reshape(-1))
                support_count.scatter_add_(0, selected.reshape(-1), torch.ones_like(weights).reshape(-1))
            delta_pred = np.concatenate(chunks)
            top_support_indices = np.concatenate(top_support_chunks)
            top_support_weights = np.concatenate(top_weight_chunks)
            attention_entropy = np.concatenate(entropy_chunks)
            tvt_pred = record.anchor_tvt + delta_pred
            error = tvt_pred - record.tvt
            hold_error = record.anchor_tvt - record.tvt
            active = np.abs(record.target) >= cfg.sign_deadzone
            sign_accuracy = float((np.sign(delta_pred[active]) == np.sign(record.target[active])).mean()) if active.any() else float("nan")
            summaries.append(
                {
                    "well": record.well,
                    "n_eval": len(record.target),
                    "rmse_hold": rmse(hold_error),
                    "rmse_pred": rmse(error),
                    "gain": rmse(hold_error) - rmse(error),
                    "sign_accuracy": sign_accuracy,
                    "support_switch_rate": float(np.mean(top_support_indices[1:] != top_support_indices[:-1])) if len(top_support_indices) > 1 else 0.0,
                    "attention_entropy": float(np.mean(attention_entropy)),
                }
            )
            active_supports = torch.nonzero(support_mass > 0, as_tuple=False).squeeze(-1)
            ordered = active_supports[torch.argsort(support_mass[active_supports], descending=True)]
            selected_by_well[record.well] = [
                {
                    "well": names[int(index)],
                    "weight": float(support_mass[index] / len(query)),
                    "selection_fraction": float(support_count[index] / len(query)),
                }
                for index in ordered.cpu()
            ]
            if collect_predictions:
                predictions.append(
                    pd.DataFrame(
                        {
                            "well": record.well,
                            "MD": record.query_md,
                            "TVT": record.tvt,
                            "TVT_pred": tvt_pred,
                            "TVT_hold": record.anchor_tvt,
                            "DeltaTVT": record.target,
                            "DeltaTVT_pred": delta_pred,
                            "TopSupport": [names[int(index)] for index in top_support_indices],
                            "TopSupportWeight": top_support_weights,
                            "AttentionEntropy": attention_entropy,
                        }
                    )
                )
    model.train()
    return pd.DataFrame(summaries), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), selected_by_well


def plot_examples(predictions: pd.DataFrame, summary: pd.DataFrame, records: dict[str, WellRecord], out_dir: Path) -> None:
    if summary.empty:
        return
    chosen = pd.concat([summary.nlargest(3, "gain"), summary.nsmallest(3, "gain")]).drop_duplicates("well")
    for row in chosen.itertuples():
        record = records[row.well]
        hidden = predictions[predictions["well"].eq(row.well)].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        axes[0].plot(record.visible_md, record.visible_tvt, color="black", label="TVT known")
        axes[0].plot(hidden["MD"], hidden["TVT"], color="black", label="TVT true hidden")
        axes[0].plot(hidden["MD"], hidden["TVT_pred"], color="#1f77b4", label=f"hier-attn {row.rmse_pred:.1f}")
        axes[0].axhline(record.anchor_tvt, color="gray", linestyle="--", label=f"hold {row.rmse_hold:.1f}")
        axes[0].legend(fontsize=8)
        axes[0].set_title(f"{row.well} gain={row.gain:.2f}, sign={row.sign_accuracy:.2f}")
        axes[1].plot(hidden["MD"], hidden["DeltaTVT"], color="black", label="true delta TVT")
        axes[1].plot(hidden["MD"], hidden["DeltaTVT_pred"], color="#1f77b4", label="predicted delta TVT")
        axes[1].axhline(0.0, color="gray", linewidth=1)
        axes[1].legend(fontsize=8)
        axes[1].set_xlabel("MD")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{row.well}_hierarchical_attention.png", dpi=170)
        plt.close(fig)


def train(cfg: Config) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    records, folds = load_dataset(cfg)
    train_records = [r for r in records if folds[r.well] != cfg.fold]
    val_records = [r for r in records if folds[r.well] == cfg.fold]
    if cfg.max_val_wells:
        val_records = val_records[: cfg.max_val_wells]
    if len(train_records) < 2 or not val_records:
        raise RuntimeError(f"Insufficient split: train={len(train_records)} val={len(val_records)}")
    print(f"[hier-attn] device={device} train_wells={len(train_records)} val_wells={len(val_records)}", flush=True)

    support_bank = torch.from_numpy(np.stack([r.support for r in train_records])).to(device)
    support_anchors = torch.from_numpy(np.stack([r.anchor_xy for r in train_records])).to(device)
    contexts = torch.from_numpy(np.stack([r.context for r in train_records])).to(device)
    model = HierarchicalWellAttention(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed + 9173)
    losses: list[float] = []
    best_val = float("inf")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    for step in range(1, cfg.train_steps + 1):
        target_indices = rng.choice(
            len(train_records),
            size=min(cfg.target_wells_per_step, len(train_records)),
            replace=False,
        )
        optimizer.zero_grad(set_to_none=True)
        support_encoded, support_summary = model.encode_support_bank(support_bank)
        target_losses = []
        regression_losses = []
        classification_losses = []
        slope_losses = []
        entropy_losses = []
        support_xy = model.support_absolute_xy(support_anchors, support_bank)
        for target_index_raw in target_indices:
            target_index = int(target_index_raw)
            record = train_records[target_index]
            count = min(cfg.batch_size, len(record.query))
            ids = np.sort(rng.choice(len(record.query), size=count, replace=False))
            query = torch.from_numpy(record.query[ids]).to(device)
            query_md = torch.from_numpy(record.query_md[ids]).to(device)
            target = torch.from_numpy(record.target[ids]).to(device)
            pred, sign_logits, _, selection_weights = model.predict_encoded(
                query,
                contexts[target_index],
                support_anchors[target_index],
                support_anchors,
                support_encoded,
                support_summary,
                support_bank,
                support_xy,
                excluded_index=target_index,
            )
            regression_loss = nn.functional.smooth_l1_loss(pred, target, beta=5.0)
            classification_loss = nn.functional.cross_entropy(sign_logits, sign_labels(target, cfg.sign_deadzone))
            if len(pred) > 1:
                delta_md = (query_md[1:] - query_md[:-1]).clamp_min(1.0)
                pred_slope = (pred[1:] - pred[:-1]) / delta_md * 100.0
                true_slope = (target[1:] - target[:-1]) / delta_md * 100.0
                slope_loss = nn.functional.smooth_l1_loss(pred_slope, true_slope, beta=0.5)
            else:
                slope_loss = pred.new_zeros(())
            entropy = -(selection_weights * selection_weights.clamp_min(1e-12).log()).sum(dim=1).mean()
            entropy = entropy / np.log(max(selection_weights.shape[1], 2))
            target_loss = (
                regression_loss
                + cfg.sign_weight * classification_loss
                + cfg.slope_weight * slope_loss
                + cfg.selection_entropy_weight * entropy
            )
            target_losses.append(target_loss)
            regression_losses.append(regression_loss.detach())
            classification_losses.append(classification_loss.detach())
            slope_losses.append(slope_loss.detach())
            entropy_losses.append(entropy.detach())
        loss = torch.stack(target_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 50 == 0:
            regression_value = float(torch.stack(regression_losses).mean().cpu())
            classification_value = float(torch.stack(classification_losses).mean().cpu())
            slope_value = float(torch.stack(slope_losses).mean().cpu())
            entropy_value = float(torch.stack(entropy_losses).mean().cpu())
            print(
                f"[hier-attn] step={step}/{cfg.train_steps} loss={np.mean(losses[-50:]):.4f} "
                f"reg={regression_value:.4f} sign={classification_value:.4f} "
                f"slope={slope_value:.4f} entropy={entropy_value:.4f}",
                flush=True,
            )
        if cfg.val_every and step % cfg.val_every == 0:
            quick, _, _ = evaluate(model, train_records, val_records, cfg, device, max_wells=cfg.quick_val_wells)
            val_rmse = float(quick["rmse_pred"].mean())
            val_sign = float(quick["sign_accuracy"].mean())
            print(f"[hier-attn] quick-val step={step} rmse={val_rmse:.4f} sign={val_sign:.4f}", flush=True)
            if val_rmse < best_val:
                best_val = val_rmse
                torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": step, "quick_val_rmse": best_val}, out_dir / "best_model.pt")

    final_path = out_dir / "final_model.pt"
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": cfg.train_steps}, final_path)
    best_path = out_dir / "best_model.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[hier-attn] evaluating best checkpoint step={checkpoint['step']}", flush=True)

    summary, predictions, selected = evaluate(model, train_records, val_records, cfg, device, collect_predictions=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "selected_support_wells.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    plot_examples(predictions, summary, {r.well: r for r in val_records}, out_dir)
    report = [
        f"# Hierarchical spatial well attention fold {cfg.fold}",
        "",
        f"wells={len(summary)}",
        f"hold_mean={summary['rmse_hold'].mean():.3f} pred_mean={summary['rmse_pred'].mean():.3f}",
        f"hold_median={summary['rmse_hold'].median():.3f} pred_median={summary['rmse_pred'].median():.3f}",
        f"win_rate={float((summary['gain'] > 0).mean()):.3f}",
        f"sign_accuracy_mean={summary['sign_accuracy'].mean():.3f}",
        "",
        summary.nlargest(10, "gain").round(3).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print(f"[hier-attn] wrote {out_dir}", flush=True)


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        name = f"--{field.name.replace('_', '-')}"
        default = field.default
        if isinstance(default, int):
            parser.add_argument(name, type=int, default=default)
        elif isinstance(default, float):
            parser.add_argument(name, type=float, default=default)
        else:
            parser.add_argument(name, default=default)
    return Config(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
