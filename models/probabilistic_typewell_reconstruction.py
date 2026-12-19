"""Losses for probabilistic typewell reading along a hidden TVT trajectory.

The model predicts ``P(TVT | MD)``.  These operators turn that distribution
into a differentiable typewell reading and supervise only the requested MD
region (normally the future after the visible anchor).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class ReconstructionLossConfig:
    position_weight: float = 0.0
    readout_weight: float = 1.0
    mixture_weight: float = 1.0
    multiscale_weight: float = 0.25
    visible_weight: float = 0.0
    position_sigma_bins: float = 1.5
    position_radius_bins: int = 4
    signal_sigma: float = 0.25
    readout_huber_beta: float = 0.25
    multiscale_windows: tuple[int, ...] = (5, 17, 65)
    mixture_chunk_size: int = 0


def supervision_weights(visible_mask: Tensor, visible_weight: float = 0.0) -> Tensor:
    """Return future-only weights, optionally retaining weak visible supervision."""
    if visible_mask.ndim != 2:
        raise ValueError("visible_mask must have shape [B, N_md]")
    visible = visible_mask.to(dtype=torch.float32).clamp(0.0, 1.0)
    return (1.0 - visible) + float(visible_weight) * visible


def masked_mean(values: Tensor, weights: Tensor) -> Tensor:
    """Weighted mean with a zero-safe denominator."""
    weights = weights.to(device=values.device, dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def distribution_readout(logits: Tensor, typewell_gr: Tensor) -> tuple[Tensor, Tensor]:
    """Read the typewell under a dense row-wise TVT distribution.

    Args:
        logits: ``[B, N_md, N_tvt]`` position logits.
        typewell_gr: ``[B, N_tvt]`` typewell values.
    Returns:
        ``(probabilities, reconstructed_signal)``.
    """
    if logits.ndim != 3 or typewell_gr.ndim != 2:
        raise ValueError("logits must be [B,N_md,N_tvt] and typewell_gr [B,N_tvt]")
    if logits.shape[0] != typewell_gr.shape[0] or logits.shape[-1] != typewell_gr.shape[-1]:
        raise ValueError("logits and typewell_gr dimensions are incompatible")
    probabilities = torch.softmax(logits.float(), dim=-1)
    reconstructed = torch.bmm(probabilities, typewell_gr.float().unsqueeze(-1)).squeeze(-1)
    return probabilities, reconstructed


def sparse_soft_position_loss(
    log_probabilities: Tensor,
    target_position: Tensor,
    weights: Tensor,
    sigma_bins: float,
    radius_bins: int,
) -> Tensor:
    """Local Gaussian cross-entropy without materializing a dense target.

    Complexity is ``O(B * N_md * radius_bins)`` beyond the model log-softmax,
    rather than ``O(B * N_md * N_tvt)`` for a dense Gaussian label.
    """
    if log_probabilities.ndim != 3 or target_position.ndim != 2:
        raise ValueError("invalid position loss shapes")
    radius = int(radius_bins)
    if radius < 0:
        raise ValueError("radius_bins must be non-negative")
    sigma = max(float(sigma_bins), 1.0e-4)
    offsets = torch.arange(-radius, radius + 1, device=log_probabilities.device)
    center = target_position.round().long()
    indices = (center[..., None] + offsets).clamp(0, log_probabilities.shape[-1] - 1)
    distance = indices.to(target_position.dtype) - target_position[..., None]
    target_weights = torch.exp(-0.5 * (distance / sigma).square())

    # Clamping can duplicate bins close to a typewell boundary. Coalesce their
    # mass so boundary examples do not receive a different effective target.
    if radius > 0:
        duplicate = indices[..., 1:] == indices[..., :-1]
        target_weights[..., 1:] = torch.where(duplicate, torch.zeros_like(target_weights[..., 1:]), target_weights[..., 1:])
    target_weights = target_weights / target_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    selected_logp = log_probabilities.gather(-1, indices)
    row_loss = -(target_weights * selected_logp).sum(dim=-1)
    return masked_mean(row_loss, weights)


def physical_soft_position_loss(
    log_probabilities: Tensor,
    target_tvt: Tensor,
    tvt_grid: Tensor,
    weights: Tensor,
    sigma_ft: float,
    radius_ft: float = 0.0,
) -> Tensor:
    """Gaussian position cross-entropy on each well's physical TVT grid."""
    if log_probabilities.ndim != 3 or target_tvt.ndim != 2 or tvt_grid.ndim != 2:
        raise ValueError("expected log probabilities [B,N,M], target TVT [B,N], grid [B,M]")
    if log_probabilities.shape[0] != tvt_grid.shape[0] or log_probabilities.shape[-1] != tvt_grid.shape[-1]:
        raise ValueError("TVT grid is incompatible with position probabilities")
    sigma = max(float(sigma_ft), 1.0e-4)
    distance = tvt_grid[:, None, :].to(target_tvt.dtype) - target_tvt[..., None]
    target_weights = torch.exp(-0.5 * (distance / sigma).square())
    if radius_ft > 0:
        target_weights = target_weights * (distance.abs() <= float(radius_ft)).to(target_weights.dtype)
    # A narrow physical radius can fall between coarse grid points. Always keep
    # the nearest bin so every supervised row defines a valid distribution.
    empty = target_weights.sum(dim=-1, keepdim=True) <= 0
    if torch.any(empty):
        nearest = distance.abs().argmin(dim=-1, keepdim=True)
        fallback = torch.zeros_like(target_weights).scatter_(-1, nearest, 1.0)
        target_weights = torch.where(empty, fallback, target_weights)
    target_weights = target_weights / target_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    row_loss = -(target_weights * log_probabilities).sum(dim=-1)
    return masked_mean(row_loss, weights)


def signal_mixture_nll(
    log_probabilities: Tensor,
    typewell_gr: Tensor,
    clean_signal: Tensor,
    weights: Tensor,
    sigma: float,
    chunk_size: int = 0,
) -> Tensor:
    """Negative log likelihood of clean GR under the TVT mixture.

    ``chunk_size=0`` uses one fully vectorized kernel and is fastest when the
    dense ``[B,N_md,N_tvt]`` likelihood fits in memory. A positive chunk size
    bounds the additional likelihood workspace to ``O(B*N_md*chunk_size)``.
    """
    sigma = max(float(sigma), 1.0e-5)
    normalizer = math.log(sigma * math.sqrt(2.0 * math.pi))
    n_tvt = log_probabilities.shape[-1]

    def component(start: int, end: int) -> Tensor:
        residual = (clean_signal[..., None] - typewell_gr[:, None, start:end]) / sigma
        log_likelihood = -0.5 * residual.square() - normalizer
        return torch.logsumexp(log_probabilities[..., start:end] + log_likelihood, dim=-1)

    chunk = int(chunk_size)
    if chunk <= 0 or chunk >= n_tvt:
        mixture_log_likelihood = component(0, n_tvt)
    else:
        mixture_log_likelihood = component(0, min(chunk, n_tvt))
        for start in range(chunk, n_tvt, chunk):
            block = component(start, min(start + chunk, n_tvt))
            mixture_log_likelihood = torch.logaddexp(mixture_log_likelihood, block)
    return masked_mean(-mixture_log_likelihood, weights)


def multiscale_signal_loss(
    reconstructed: Tensor,
    target: Tensor,
    weights: Tensor,
    windows: tuple[int, ...],
    beta: float,
) -> Tensor:
    """Huber reconstruction loss after several fixed low-pass scales."""
    losses: list[Tensor] = []
    x = reconstructed[:, None]
    y = target[:, None]
    mask = (weights > 0).to(dtype=reconstructed.dtype)[:, None]
    for requested_window in windows:
        window = max(1, int(requested_window))
        if window % 2 == 0:
            window += 1
        window = min(window, reconstructed.shape[-1] if reconstructed.shape[-1] % 2 else reconstructed.shape[-1] - 1)
        if window <= 1:
            continue
        padding = window // 2
        x_scale = F.avg_pool1d(F.pad(x, (padding, padding), mode="replicate"), window, stride=1)[:, 0]
        y_scale = F.avg_pool1d(F.pad(y, (padding, padding), mode="replicate"), window, stride=1)[:, 0]
        # Keep only windows fully contained in the supervised region.
        padded_mask = F.pad(mask, (padding, padding), value=0.0)
        contains_unsupervised = F.max_pool1d(1.0 - padded_mask, window, stride=1)[:, 0]
        scale_weights = (contains_unsupervised == 0).to(reconstructed.dtype)
        elementwise = F.smooth_l1_loss(x_scale, y_scale, beta=float(beta), reduction="none")
        losses.append(masked_mean(elementwise, scale_weights))
    if not losses:
        return reconstructed.new_zeros(())
    return torch.stack(losses).mean()


def reconstruction_objective(
    logits: Tensor,
    typewell_gr: Tensor,
    clean_signal: Tensor,
    target_position: Tensor,
    visible_mask: Tensor,
    config: ReconstructionLossConfig,
) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
    """Compute reconstruction-first training losses and reusable predictions."""
    probabilities, reconstructed = distribution_readout(logits, typewell_gr)
    log_probabilities = torch.log(probabilities.clamp_min(1.0e-12))
    weights = supervision_weights(visible_mask, config.visible_weight).to(logits.device)

    readout_rows = F.smooth_l1_loss(
        reconstructed,
        clean_signal.float(),
        beta=float(config.readout_huber_beta),
        reduction="none",
    )
    readout = masked_mean(readout_rows, weights)
    mixture = signal_mixture_nll(
        log_probabilities,
        typewell_gr.float(),
        clean_signal.float(),
        weights,
        sigma=config.signal_sigma,
        chunk_size=config.mixture_chunk_size,
    )
    multiscale = multiscale_signal_loss(
        reconstructed,
        clean_signal.float(),
        weights,
        windows=config.multiscale_windows,
        beta=config.readout_huber_beta,
    )
    if config.position_weight != 0.0:
        position = sparse_soft_position_loss(
            log_probabilities,
            target_position.float(),
            weights,
            sigma_bins=config.position_sigma_bins,
            radius_bins=config.position_radius_bins,
        )
    else:
        position = logits.new_zeros((), dtype=torch.float32)

    total = (
        float(config.readout_weight) * readout
        + float(config.mixture_weight) * mixture
        + float(config.multiscale_weight) * multiscale
        + float(config.position_weight) * position
    )
    parts = {
        "readout_loss": readout,
        "mixture_nll": mixture,
        "multiscale_loss": multiscale,
        "soft_position_loss": position,
    }
    predictions = {
        "probabilities": probabilities,
        "reconstructed_signal": reconstructed,
        "supervision_weights": weights,
    }
    return total, parts, predictions


__all__ = [
    "ReconstructionLossConfig",
    "distribution_readout",
    "masked_mean",
    "multiscale_signal_loss",
    "reconstruction_objective",
    "signal_mixture_nll",
    "physical_soft_position_loss",
    "sparse_soft_position_loss",
    "supervision_weights",
]
