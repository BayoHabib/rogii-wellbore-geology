"""GPU/CPU particle filter for GR/Typewell TVT tracking.

The GR/Typewell matcher is used as an observation model. At each MD sample,
particles propose TVT values, the typewell is read at those TVT locations, and
the matcher scores all particles as dynamic candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ParticleFilterConfig:
    n_particles: int = 256
    rho: float = 0.95
    sigma_v: float = 0.02
    sigma_x: float = 1.0
    sigma_init_x: float = 20.0
    sigma_init_v: float = 0.02
    roughening_sigma_x: float = 0.5
    roughening_sigma_v: float = 0.005
    ess_threshold: float = 0.5
    temperature: float = 1.0
    window_half_width_tvt: float = 40.0
    standardize_windows: bool = True
    max_candidates_per_forward: int = 0
    estimate: Literal["mean", "median", "map"] = "median"
    store_particles: bool = False
    use_amp: bool = True


@dataclass
class ParticleFilterResult:
    tvt_mean: Tensor
    tvt_median: Tensor
    tvt_map: Tensor
    tvt_estimate: Tensor
    ess: Tensor
    resampled: Tensor
    log_likelihood: Tensor
    final_particles: Tensor
    final_velocity: Tensor
    final_weights: Tensor
    particles: Tensor | None = None
    weights: Tensor | None = None


def resolve_pf_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _as_tensor(value: Tensor | object, *, device: torch.device) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def robust_standardize_windows(windows: Tensor, eps: float = 1e-6) -> Tensor:
    """Robust row-wise standardization over the last axis."""
    median = windows.median(dim=-1, keepdim=True).values
    mad = (windows - median).abs().median(dim=-1, keepdim=True).values
    scale = torch.clamp(1.4826 * mad, min=eps)
    return (windows - median) / scale


def interpolate_typewell_windows_torch(
    centers_tvt: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    offsets_tvt: Tensor,
) -> tuple[Tensor, Tensor]:
    """Read centered typewell windows by linear interpolation.

    Returns:
        windows: [N,W]
        valid: [N,W] true when the interpolation coordinate is inside the
            typewell support.
    """
    if typewell_tvt.ndim != 1 or typewell_gr.ndim != 1:
        raise ValueError("typewell_tvt and typewell_gr must be 1D")
    if typewell_tvt.numel() < 2:
        raise ValueError("typewell axis must contain at least two samples")
    query = centers_tvt[:, None] + offsets_tvt[None, :]
    lo = typewell_tvt[0]
    hi = typewell_tvt[-1]
    valid = (query >= lo) & (query <= hi)
    clipped = query.clamp(min=float(lo), max=float(hi))
    right = torch.searchsorted(typewell_tvt, clipped, right=False).clamp(1, typewell_tvt.numel() - 1)
    left = right - 1
    x0 = typewell_tvt[left]
    x1 = typewell_tvt[right]
    y0 = typewell_gr[left]
    y1 = typewell_gr[right]
    alpha = (clipped - x0) / (x1 - x0).clamp_min(1e-6)
    windows = y0 + alpha * (y1 - y0)
    return windows.to(dtype=torch.float32), valid


def raw_gr_similarity_torch(query: Tensor, candidates: Tensor, valid: Tensor | None = None) -> Tensor:
    """Compute a bounded local GR similarity for candidate scalar features."""
    if query.ndim != 1 or candidates.ndim != 2:
        raise ValueError("query must be [W] and candidates [N,W]")
    q = query[None, :].expand_as(candidates)
    mask = valid.to(dtype=candidates.dtype) if valid is not None else torch.ones_like(candidates)
    denom = mask.sum(dim=1).clamp_min(1.0)
    q_mean = (q * mask).sum(dim=1, keepdim=True) / denom[:, None]
    c_mean = (candidates * mask).sum(dim=1, keepdim=True) / denom[:, None]
    q0 = (q - q_mean) * mask
    c0 = (candidates - c_mean) * mask
    dot = (q0 * c0).sum(dim=1)
    norm = torch.sqrt((q0.square().sum(dim=1) * c0.square().sum(dim=1)).clamp_min(1e-12))
    return (dot / norm).clamp(-1.0, 1.0)


def build_candidate_features_torch(candidate_tvt: Tensor, anchor_tvt: Tensor | float, raw_similarity: Tensor) -> Tensor:
    """Torch equivalent of the 12D dataloader candidate features."""
    candidate_tvt = candidate_tvt.to(dtype=torch.float32)
    raw_similarity = raw_similarity.to(dtype=torch.float32)
    anchor = torch.as_tensor(anchor_tvt, dtype=torch.float32, device=candidate_tvt.device)
    centered = candidate_tvt - candidate_tvt.median()
    mad = centered.abs().median()
    local_scale = torch.clamp(1.4826 * mad, min=1.0)
    rel_anchor = candidate_tvt - anchor

    sim_centered = raw_similarity - raw_similarity.median()
    sim_mad = sim_centered.abs().median()
    sim_scale = torch.clamp(1.4826 * sim_mad, min=1e-3)
    sim_z = sim_centered / sim_scale
    sim_max = raw_similarity.max()
    sim_margin_to_best = raw_similarity - sim_max
    sim_margin_to_median = raw_similarity - raw_similarity.median()

    count = candidate_tvt.numel()
    sim_order = torch.argsort(raw_similarity, descending=True, stable=True)
    sim_rank = torch.empty(count, dtype=torch.float32, device=candidate_tvt.device)
    sim_rank[sim_order] = torch.arange(count, dtype=torch.float32, device=candidate_tvt.device)
    sim_rank_norm = sim_rank / max(float(count - 1), 1.0)

    tvt_order = torch.argsort(candidate_tvt, stable=True)
    tvt_rank = torch.empty(count, dtype=torch.float32, device=candidate_tvt.device)
    tvt_rank[tvt_order] = torch.arange(count, dtype=torch.float32, device=candidate_tvt.device)
    tvt_quantile = tvt_rank / max(float(count - 1), 1.0)

    sorted_tvt = candidate_tvt[tvt_order]
    if count <= 1:
        nearest_gap = torch.zeros_like(candidate_tvt)
    else:
        gaps = sorted_tvt[1:] - sorted_tvt[:-1]
        left_sorted = torch.empty_like(sorted_tvt)
        right_sorted = torch.empty_like(sorted_tvt)
        left_sorted[0] = gaps[0]
        left_sorted[1:] = gaps
        right_sorted[-1] = gaps[-1]
        right_sorted[:-1] = gaps
        left_gap = torch.empty_like(candidate_tvt)
        right_gap = torch.empty_like(candidate_tvt)
        left_gap[tvt_order] = left_sorted
        right_gap[tvt_order] = right_sorted
        nearest_gap = torch.minimum(left_gap.abs(), right_gap.abs())

    best_sim_tvt = candidate_tvt[torch.argmax(raw_similarity)]
    rel_best_sim = candidate_tvt - best_sim_tvt
    features = torch.stack(
        [
            centered / local_scale,
            candidate_tvt / 1000.0,
            rel_anchor / 100.0,
            rel_anchor.abs() / 100.0,
            raw_similarity,
            sim_z,
            sim_margin_to_best,
            sim_margin_to_median,
            1.0 - sim_rank_norm,
            tvt_quantile,
            nearest_gap / local_scale,
            rel_best_sim / 100.0,
        ],
        dim=1,
    )
    return torch.nan_to_num(features, nan=0.0, posinf=20.0, neginf=-20.0)


def systematic_resample(weights: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Vectorized systematic resampling indices."""
    count = weights.numel()
    if count <= 0:
        raise ValueError("weights must be non-empty")
    step = 1.0 / float(count)
    start = torch.rand((), device=weights.device, generator=generator) * step
    positions = start + step * torch.arange(count, device=weights.device, dtype=weights.dtype)
    cdf = torch.cumsum(weights, dim=0)
    cdf[-1] = 1.0
    return torch.searchsorted(cdf, positions, right=False).clamp_max(count - 1)


def weighted_median(values: Tensor, weights: Tensor) -> Tensor:
    order = torch.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = torch.cumsum(w, dim=0)
    idx = torch.searchsorted(cdf, torch.tensor(0.5, device=values.device, dtype=weights.dtype)).clamp_max(
        values.numel() - 1
    )
    return v[idx]


def _score_particles(
    model: nn.Module,
    query_window: Tensor,
    candidate_windows: Tensor,
    candidate_valid: Tensor,
    candidate_tvt: Tensor,
    anchor_tvt: Tensor,
    trajectory: Tensor | None,
    cfg: ParticleFilterConfig,
) -> Tensor:
    raw_similarity = raw_gr_similarity_torch(query_window, candidate_windows, candidate_valid)
    features = build_candidate_features_torch(candidate_tvt, anchor_tvt, raw_similarity)
    query = query_window[None, None, :]
    query_mask = torch.isfinite(query_window)[None, :]
    max_k = int(cfg.max_candidates_per_forward)
    if max_k <= 0 or max_k >= candidate_tvt.numel():
        candidates = candidate_windows[None, :, None, :]
        c_mask = candidate_valid[None, :, :]
        c_features = features[None, :, :]
        traj = trajectory[None, :] if trajectory is not None else None
        out = model(
            query,
            candidates,
            query_mask=query_mask,
            candidate_mask=c_mask,
            candidate_valid=c_mask.any(dim=-1),
            trajectory=traj,
            candidate_features=c_features,
        )
        return out["score_logits"][0]

    chunks: list[Tensor] = []
    for start in range(0, candidate_tvt.numel(), max_k):
        end = min(start + max_k, candidate_tvt.numel())
        c_mask = candidate_valid[start:end][None, :, :]
        traj = trajectory[None, :] if trajectory is not None else None
        out = model(
            query,
            candidate_windows[start:end][None, :, None, :],
            query_mask=query_mask,
            candidate_mask=c_mask,
            candidate_valid=c_mask.any(dim=-1),
            trajectory=traj,
            candidate_features=features[start:end][None, :, :],
        )
        chunks.append(out["score_logits"][0])
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def run_gr_typewell_particle_filter(
    model: nn.Module,
    query_windows: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    md: Tensor | object,
    anchor_tvt: Tensor | object,
    *,
    trajectory: Tensor | object | None = None,
    cfg: ParticleFilterConfig | None = None,
    device: str | torch.device = "auto",
    generator: torch.Generator | None = None,
) -> ParticleFilterResult:
    """Run sequential TVT particle filtering with matcher likelihoods."""
    cfg = cfg or ParticleFilterConfig()
    dev = resolve_pf_device(device)
    model = model.to(dev).eval()
    q = _as_tensor(query_windows, device=dev)
    if q.ndim == 3:
        if q.shape[1] != 1:
            raise ValueError("query_windows with 3 dims must be [L,1,W]")
        q = q[:, 0, :]
    if q.ndim != 2:
        raise ValueError("query_windows must be [L,W] or [L,1,W]")
    tw_tvt = _as_tensor(typewell_tvt, device=dev)
    tw_gr = _as_tensor(typewell_gr, device=dev)
    md_t = _as_tensor(md, device=dev)
    anchor = _as_tensor(anchor_tvt, device=dev)
    if md_t.ndim != 1 or anchor.ndim != 1 or md_t.shape[0] != q.shape[0] or anchor.shape[0] != q.shape[0]:
        raise ValueError("md and anchor_tvt must be [L] and match query_windows")
    traj = _as_tensor(trajectory, device=dev) if trajectory is not None else None
    if traj is not None and (traj.ndim != 2 or traj.shape[0] != q.shape[0]):
        raise ValueError("trajectory must be [L,D]")

    n_steps, width = q.shape
    n_particles = int(cfg.n_particles)
    offsets = torch.linspace(
        -float(cfg.window_half_width_tvt),
        float(cfg.window_half_width_tvt),
        width,
        device=dev,
        dtype=torch.float32,
    )
    particles = anchor[0] + cfg.sigma_init_x * torch.randn(n_particles, device=dev, generator=generator)
    velocity = cfg.sigma_init_v * torch.randn(n_particles, device=dev, generator=generator)
    log_weights = torch.full((n_particles,), -torch.log(torch.tensor(float(n_particles), device=dev)), device=dev)

    tvt_mean = torch.empty(n_steps, device=dev)
    tvt_median = torch.empty(n_steps, device=dev)
    tvt_map = torch.empty(n_steps, device=dev)
    ess = torch.empty(n_steps, device=dev)
    resampled = torch.zeros(n_steps, dtype=torch.bool, device=dev)
    log_likelihood = torch.empty(n_steps, device=dev)
    particle_history = torch.empty((n_steps, n_particles), device=dev) if cfg.store_particles else None
    weight_history = torch.empty((n_steps, n_particles), device=dev) if cfg.store_particles else None

    autocast_enabled = bool(cfg.use_amp and dev.type == "cuda")
    for i in range(n_steps):
        if i > 0:
            dmd = torch.clamp(md_t[i] - md_t[i - 1], min=1e-3)
            velocity = float(cfg.rho) * velocity + cfg.sigma_v * torch.randn_like(velocity)
            particles = particles + velocity * dmd + cfg.sigma_x * torch.randn_like(particles)

        windows, valid = interpolate_typewell_windows_torch(particles, tw_tvt, tw_gr, offsets)
        query = q[i]
        if cfg.standardize_windows:
            query = robust_standardize_windows(query[None, :])[0]
            windows = robust_standardize_windows(windows)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=autocast_enabled):
            scores = _score_particles(
                model,
                query.to(dtype=torch.float32),
                windows.to(dtype=torch.float32),
                valid,
                particles,
                anchor[i],
                traj[i] if traj is not None else None,
                cfg,
            ).to(dtype=torch.float32)
        scores = scores.masked_fill(~valid.any(dim=1), torch.finfo(scores.dtype).min / 4)
        update = scores / max(float(cfg.temperature), 1e-6)
        prev = log_weights
        log_norm = torch.logsumexp(prev + update, dim=0)
        log_weights = prev + update - log_norm
        weights = torch.exp(log_weights)
        log_likelihood[i] = log_norm
        ess[i] = 1.0 / weights.square().sum().clamp_min(1e-12)
        tvt_mean[i] = (weights * particles).sum()
        tvt_median[i] = weighted_median(particles, weights)
        tvt_map[i] = particles[torch.argmax(weights)]
        if particle_history is not None and weight_history is not None:
            particle_history[i] = particles
            weight_history[i] = weights

        if ess[i] < float(cfg.ess_threshold) * n_particles and i < n_steps - 1:
            idx = systematic_resample(weights, generator=generator)
            particles = particles[idx]
            velocity = velocity[idx]
            if cfg.roughening_sigma_x > 0:
                particles = particles + cfg.roughening_sigma_x * torch.randn_like(particles)
            if cfg.roughening_sigma_v > 0:
                velocity = velocity + cfg.roughening_sigma_v * torch.randn_like(velocity)
            log_weights.fill_(-torch.log(torch.tensor(float(n_particles), device=dev)))
            resampled[i] = True

    final_weights = torch.exp(log_weights)
    if cfg.estimate == "mean":
        estimate = tvt_mean
    elif cfg.estimate == "map":
        estimate = tvt_map
    else:
        estimate = tvt_median
    return ParticleFilterResult(
        tvt_mean=tvt_mean.detach().cpu(),
        tvt_median=tvt_median.detach().cpu(),
        tvt_map=tvt_map.detach().cpu(),
        tvt_estimate=estimate.detach().cpu(),
        ess=ess.detach().cpu(),
        resampled=resampled.detach().cpu(),
        log_likelihood=log_likelihood.detach().cpu(),
        final_particles=particles.detach().cpu(),
        final_velocity=velocity.detach().cpu(),
        final_weights=final_weights.detach().cpu(),
        particles=particle_history.detach().cpu() if particle_history is not None else None,
        weights=weight_history.detach().cpu() if weight_history is not None else None,
    )


__all__ = [
    "ParticleFilterConfig",
    "ParticleFilterResult",
    "build_candidate_features_torch",
    "interpolate_typewell_windows_torch",
    "raw_gr_similarity_torch",
    "resolve_pf_device",
    "robust_standardize_windows",
    "run_gr_typewell_particle_filter",
    "systematic_resample",
    "weighted_median",
]
