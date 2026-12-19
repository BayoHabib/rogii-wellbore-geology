'''Signal-space clustering and medoid selection for a trajectory shortlist.'''

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class SignalClusterConfig:
    smooth_scales_ft: tuple[float, ...] = (4.0, 16.0, 32.0)
    segment_ft: float = 64.0
    stride_ft: float = 32.0
    transition_lag_ft: float = 8.0
    affine_ridge: float = 0.05
    feature_clip: float = 6.0
    path_knots: int = 32
    path_scale_ft: float = 20.0
    path_weight: float = 0.0
    knn: int = 8
    radius_factor: float = 1.5
    cluster_neural_weight: float = 0.25
    support_weight: float = 0.10
    compactness_weight: float = 0.15
    individual_neural_weight: float = 0.15
    medoid_weight: float = 0.20


@dataclass
class SignalClusterSelection:
    selected_index: int
    labels: Tensor
    distance: Tensor
    quality: Tensor
    cluster_scores: Tensor
    selected_cluster: int


def _rows_for_ft(md: Tensor, width_ft: float, minimum: int = 1) -> int:
    if md.numel() < 2:
        return minimum
    step = torch.median(torch.diff(md).abs()).clamp_min(1.0e-6)
    return max(minimum, int(round(float(width_ft) / float(step.item()))))


def _physical_boxcar(values: Tensor, md: Tensor, width_ft: float) -> Tensor:
    if width_ft <= 0.0 or values.shape[-1] < 3:
        return values
    kernel = _rows_for_ft(md, width_ft)
    kernel = max(1, kernel | 1)
    maximum = values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1
    kernel = min(kernel, max(maximum, 1))
    if kernel <= 1:
        return values
    flat = values.reshape(-1, 1, values.shape[-1])
    filtered = F.avg_pool1d(
        F.pad(flat, (kernel // 2, kernel // 2), mode='replicate'),
        kernel,
        stride=1,
    )
    return filtered.reshape(values.shape)


def _robust_standardize(values: Tensor, clip: float) -> Tensor:
    median = values.median(dim=0).values
    mad = (values - median).abs().median(dim=0).values
    scale = (1.4826 * mad).clamp_min(0.10)
    return ((values - median) / scale).clamp(-float(clip), float(clip))


def _candidate_standardize(values: Tensor) -> Tensor:
    median = values.median()
    mad = (values - median).abs().median()
    return ((values - median) / (1.4826 * mad).clamp_min(0.10)).clamp(-6.0, 6.0)


def _segment_statistics(
    observed: Tensor,
    projected: Tensor,
    valid: Tensor,
    segment_rows: int,
    stride_rows: int,
    affine_ridge: float,
) -> tuple[Tensor, Tensor, Tensor]:
    length = observed.numel()
    window = min(max(int(segment_rows), 8), length)
    stride = min(max(int(stride_rows), 1), window)
    if length < window:
        window = length
    observed_windows = observed.unfold(0, window, stride)
    projected_windows = projected.unfold(1, window, stride)
    valid_windows = valid.unfold(1, window, stride)
    weight = valid_windows.to(projected.dtype)
    denominator = weight.sum(dim=-1).clamp_min(4.0)

    observed_mean = (observed_windows[None] * weight).sum(dim=-1) / denominator
    projected_mean = (projected_windows * weight).sum(dim=-1) / denominator
    observed_centered = (observed_windows[None] - observed_mean[..., None]) * weight
    projected_centered = (projected_windows - projected_mean[..., None]) * weight
    covariance = (observed_centered * projected_centered).sum(dim=-1)
    observed_energy = observed_centered.square().sum(dim=-1)
    projected_energy = projected_centered.square().sum(dim=-1)
    ncc = covariance / (observed_energy * projected_energy).sqrt().clamp_min(1.0e-6)

    slope = covariance / (projected_energy + float(affine_ridge) * denominator)
    slope = slope.clamp(0.5, 2.0)
    offset = observed_mean - slope * projected_mean
    affine_residual = observed_windows[None] - (
        slope[..., None] * projected_windows + offset[..., None]
    )
    affine_rmse = (
        (affine_residual.square() * weight).sum(dim=-1) / denominator
    ).sqrt()
    raw_rmse = (
        ((observed_windows[None] - projected_windows).square() * weight).sum(dim=-1)
        / denominator
    ).sqrt()
    supported = denominator >= max(4.0, 0.75 * window)
    ncc = ncc.masked_fill(~supported, 0.0)
    affine_rmse = affine_rmse.masked_fill(~supported, affine_rmse.detach().median())
    raw_rmse = raw_rmse.masked_fill(~supported, raw_rmse.detach().median())
    return ncc, affine_rmse, raw_rmse


def build_signal_matching_features(
    observed: Tensor,
    projected: Tensor,
    valid: Tensor,
    md: Tensor,
    candidate_tvt: Tensor,
    config: SignalClusterConfig,
) -> dict[str, Tensor]:
    '''Build candidate signatures and truth-free individual quality scores.'''
    if projected.ndim != 2 or valid.shape != projected.shape:
        raise ValueError('projected and valid must have shape [K,L]')
    if observed.ndim != 1 or observed.numel() != projected.shape[1]:
        raise ValueError('observed must have shape [L]')
    segment_rows = _rows_for_ft(md, config.segment_ft, minimum=8)
    stride_rows = _rows_for_ft(md, config.stride_ft, minimum=1)
    ncc_groups: list[Tensor] = []
    affine_groups: list[Tensor] = []
    raw_groups: list[Tensor] = []
    for scale in config.smooth_scales_ft:
        observed_smooth = _physical_boxcar(observed, md, float(scale))
        projected_smooth = _physical_boxcar(projected, md, float(scale))
        ncc, affine_rmse, raw_rmse = _segment_statistics(
            observed_smooth,
            projected_smooth,
            valid,
            segment_rows,
            stride_rows,
            config.affine_ridge,
        )
        ncc_groups.append(ncc)
        affine_groups.append(affine_rmse)
        raw_groups.append(raw_rmse)

    lag = min(_rows_for_ft(md, config.transition_lag_ft), max(observed.numel() // 4, 1))
    observed_delta = observed[lag:] - observed[:-lag]
    projected_delta = projected[:, lag:] - projected[:, :-lag]
    transition_valid = valid[:, lag:] & valid[:, :-lag]
    transition_md = md[lag:]
    transition_ncc, _, _ = _segment_statistics(
        observed_delta,
        projected_delta,
        transition_valid,
        _rows_for_ft(transition_md, config.segment_ft, minimum=8),
        _rows_for_ft(transition_md, config.stride_ft, minimum=1),
        config.affine_ridge,
    )

    ncc_primary = ncc_groups[0]
    affine_primary = affine_groups[0]
    ncc_all = torch.cat(ncc_groups, dim=1)
    affine_all = torch.cat(affine_groups, dim=1)
    raw_all = torch.cat(raw_groups, dim=1)
    quality_ncc = _candidate_standardize(ncc_primary.mean(dim=1))
    quality_ncc_rmse = quality_ncc - 0.5 * _candidate_standardize(
        affine_primary.mean(dim=1)
    )
    quality_multiscale = (
        _candidate_standardize(ncc_all.mean(dim=1))
        - 0.5 * _candidate_standardize(affine_all.mean(dim=1))
        - 0.15 * _candidate_standardize(raw_all.mean(dim=1))
        + 0.25 * _candidate_standardize(transition_ncc.mean(dim=1))
    )

    ncc_features = _robust_standardize(ncc_primary, config.feature_clip)
    ncc_rmse_features = _robust_standardize(
        torch.cat([ncc_primary, affine_primary], dim=1), config.feature_clip
    )
    multiscale_features = _robust_standardize(
        torch.cat([ncc_all, affine_all, raw_all, transition_ncc], dim=1),
        config.feature_clip,
    )
    knots = min(max(int(config.path_knots), 4), candidate_tvt.shape[1])
    knot_index = torch.linspace(
        0, candidate_tvt.shape[1] - 1, knots, device=candidate_tvt.device
    ).round().long()
    path = candidate_tvt[:, knot_index]
    path = path - path.median(dim=0).values
    path_features = path / max(float(config.path_scale_ft), 1.0e-3)
    return {
        'ncc_features': ncc_features,
        'ncc_rmse_features': ncc_rmse_features,
        'multiscale_features': multiscale_features,
        'path_features': path_features,
        'quality_ncc': quality_ncc,
        'quality_ncc_rmse': quality_ncc_rmse,
        'quality_multiscale': quality_multiscale,
    }


def _connected_components(adjacency: Tensor) -> Tensor:
    adjacency_cpu = adjacency.detach().to('cpu')
    count = adjacency_cpu.shape[0]
    labels = torch.full((count,), -1, dtype=torch.long)
    component = 0
    for root in range(count):
        if labels[root] >= 0:
            continue
        labels[root] = component
        stack = [root]
        while stack:
            node = stack.pop()
            neighbors = torch.nonzero(adjacency_cpu[node], as_tuple=False).flatten().tolist()
            for neighbor in neighbors:
                if labels[neighbor] < 0:
                    labels[neighbor] = component
                    stack.append(neighbor)
        component += 1
    return labels.to(adjacency.device)


def mutual_knn_components(features: Tensor, knn: int, radius_factor: float) -> tuple[Tensor, Tensor]:
    if features.ndim != 2 or features.shape[0] < 1:
        raise ValueError('features must have shape [K,D]')
    count = features.shape[0]
    distance = torch.cdist(features, features) / max(features.shape[1] ** 0.5, 1.0)
    if count == 1:
        return torch.zeros(1, dtype=torch.long, device=features.device), distance
    masked = distance + torch.eye(count, device=features.device, dtype=distance.dtype) * 1.0e4
    k = min(max(int(knn), 1), count - 1)
    nearest_distance, nearest = masked.topk(k, dim=1, largest=False)
    directed = torch.zeros(count, count, dtype=torch.bool, device=features.device)
    directed.scatter_(1, nearest, True)
    radius = nearest_distance[:, -1].median() * max(float(radius_factor), 0.1)
    adjacency = directed & directed.T & (distance <= radius)
    adjacency.fill_diagonal_(True)
    return _connected_components(adjacency), distance


def select_signal_cluster(
    features: Tensor,
    quality: Tensor,
    neural_score: Tensor,
    config: SignalClusterConfig,
) -> SignalClusterSelection:
    if features.shape[0] != quality.numel() or quality.shape != neural_score.shape:
        raise ValueError('features, quality and neural_score must share K')
    if float(config.path_weight) < 0.0:
        raise ValueError('path_weight must be non-negative')
    labels, distance = mutual_knn_components(features, config.knn, config.radius_factor)
    neural = _candidate_standardize(neural_score)
    cluster_count = int(labels.max().item()) + 1
    cluster_scores = quality.new_full((cluster_count,), -torch.inf)
    candidate_choices: list[int] = []
    for cluster in range(cluster_count):
        members = torch.nonzero(labels == cluster, as_tuple=False).flatten()
        local_distance = distance[members][:, members]
        compactness = local_distance.mean()
        support = torch.log1p(quality.new_tensor(float(members.numel()))) / torch.log1p(
            quality.new_tensor(float(quality.numel()))
        )
        cluster_scores[cluster] = (
            quality[members].median()
            + float(config.cluster_neural_weight) * neural[members].median()
            + float(config.support_weight) * support
            - float(config.compactness_weight) * compactness
        )
        centrality = local_distance.mean(dim=1)
        member_score = (
            quality[members]
            + float(config.individual_neural_weight) * neural[members]
            - float(config.medoid_weight) * centrality
        )
        candidate_choices.append(int(members[member_score.argmax()].item()))
    selected_cluster = int(cluster_scores.argmax().item())
    return SignalClusterSelection(
        selected_index=candidate_choices[selected_cluster],
        labels=labels,
        distance=distance,
        quality=quality,
        cluster_scores=cluster_scores,
        selected_cluster=selected_cluster,
    )


__all__ = [
    'SignalClusterConfig',
    'SignalClusterSelection',
    'build_signal_matching_features',
    'mutual_knn_components',
    'select_signal_cluster',
]
