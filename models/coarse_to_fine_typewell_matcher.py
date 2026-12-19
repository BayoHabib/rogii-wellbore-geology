"""Coarse-to-fine TVT matching with an efficient long-context decoder.

The dense MD-by-TVT backbone is used only for coarse retrieval. Subsequent
stages operate on K candidates per MD, keeping memory linear in MD length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.probabilistic_typewell_reconstruction import masked_mean


@dataclass(frozen=True)
class CoarseToFineConfig:
    feature_channels: int
    top_k: int = 8
    nms_radius_ft: float = 5.0
    nms_oversample: int = 4
    local_radius_bins: int = 2
    fine_hidden: int = 128
    candidate_dim: int = 96
    candidate_heads: int = 4
    candidate_layers: int = 1
    decoder_dim: int = 192
    decoder_layers: int = 7
    decoder_kernel: int = 3
    max_delta_bins: float = 2.0
    initial_sigma_ft: float = 5.0
    min_sigma_ft: float = 0.25
    max_sigma_ft: float = 25.0
    dropout: float = 0.10


@dataclass(frozen=True)
class CoarseToFineLossConfig:
    coarse_weight: float = 1.0
    coarse_readout_weight: float = 0.5
    fine_weight: float = 1.0
    confidence_weight: float = 0.25
    joint_weight: float = 1.0
    readout_weight: float = 0.5
    coarse_sigma_ft: float = 3.5
    coarse_radius_ft: float = 10.5
    fine_huber_beta_ft: float = 1.0
    fine_support_ft: float = 8.0
    visible_weight: float = 0.1


def _validate_grid(tvt_grid: Tensor) -> None:
    if tvt_grid.ndim != 2 or tvt_grid.shape[-1] < 2:
        raise ValueError("tvt_grid must be [B,M] with M >= 2")
    compiler = getattr(torch, "compiler", None)
    compiling = bool(compiler is not None and compiler.is_compiling())
    if not compiling and torch.any(tvt_grid[:, 1:] <= tvt_grid[:, :-1]):
        raise ValueError("tvt_grid must be strictly increasing")


def _nearest_grid_indices(tvt_grid: Tensor, target_tvt: Tensor) -> Tensor:
    """Vectorized nearest-neighbour lookup on a per-well monotonic grid."""
    _validate_grid(tvt_grid)
    if target_tvt.shape[0] != tvt_grid.shape[0]:
        raise ValueError("target_tvt and tvt_grid batch dimensions differ")
    right = torch.searchsorted(tvt_grid.contiguous(), target_tvt.contiguous(), right=False)
    right = right.clamp(1, tvt_grid.shape[-1] - 1)
    left = right - 1
    left_value = tvt_grid.gather(1, left)
    right_value = tvt_grid.gather(1, right)
    choose_right = (target_tvt - left_value).abs() > (right_value - target_tvt).abs()
    return torch.where(choose_right, right, left)


def sparse_physical_position_loss(
    log_probabilities: Tensor,
    target_tvt: Tensor,
    tvt_grid: Tensor,
    weights: Tensor,
    sigma_ft: float,
    radius_ft: float,
    max_radius_bins: int = 64,
) -> Tensor:
    """Physical Gaussian CE using only grid points inside the requested radius.

    Additional memory is ``O(B*N*R)`` instead of ``O(B*N*M)``, where R is the
    maximum number of bins covered by ``radius_ft`` in the current batch.
    """
    if log_probabilities.ndim != 3 or target_tvt.ndim != 2:
        raise ValueError("expected log_probabilities [B,N,M] and target_tvt [B,N]")
    _validate_grid(tvt_grid)
    if log_probabilities.shape[:2] != target_tvt.shape or log_probabilities.shape[::2] != tvt_grid.shape:
        raise ValueError("incompatible physical position loss shapes")
    sigma = max(float(sigma_ft), 1.0e-4)
    radius = max(float(radius_ft), 0.0)
    # A static cap keeps the operation inside a compiled graph. The physical
    # mask below still defines the exact target; this only bounds workspace.
    radius_bins = min(max(0, int(max_radius_bins)), tvt_grid.shape[-1] - 1) if radius > 0 else 0
    center = _nearest_grid_indices(tvt_grid, target_tvt)
    offsets = torch.arange(-radius_bins, radius_bins + 1, device=target_tvt.device)
    indices = (center[..., None] + offsets).clamp(0, tvt_grid.shape[-1] - 1)
    expanded_grid = tvt_grid[:, None, :].expand(-1, target_tvt.shape[1], -1)
    values = expanded_grid.gather(-1, indices)
    distance = values - target_tvt[..., None]
    target_weights = torch.exp(-0.5 * (distance / sigma).square())
    if radius > 0:
        target_weights = target_weights * (distance.abs() <= radius).to(target_weights.dtype)
    duplicate = indices[..., 1:] == indices[..., :-1]
    if target_weights.shape[-1] > 1:
        target_weights[..., 1:] = torch.where(duplicate, 0.0, target_weights[..., 1:])
    empty = target_weights.sum(dim=-1, keepdim=True) <= 0
    fallback = torch.zeros_like(target_weights)
    fallback[..., radius_bins] = 1.0
    target_weights = torch.where(empty, fallback, target_weights)
    target_weights = target_weights / target_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    row_loss = -(target_weights * log_probabilities.gather(-1, indices)).sum(dim=-1)
    return masked_mean(row_loss, weights)


def _gather_grid(tvt_grid: Tensor, indices: Tensor) -> Tensor:
    batch, n_md, count = indices.shape
    return tvt_grid[:, None, :].expand(batch, n_md, -1).gather(-1, indices)


def _physical_topk_nms(
    logits: Tensor,
    tvt_grid: Tensor,
    top_k: int,
    radius_ft: float,
    oversample: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Greedy physical NMS, vectorized over batch and MD and looped only on K."""
    candidate_count = min(logits.shape[-1], max(top_k, top_k * max(1, oversample)))
    pool_scores, pool_indices = torch.topk(logits, k=candidate_count, dim=-1, sorted=True)
    pool_tvt = _gather_grid(tvt_grid, pool_indices)
    available = torch.ones_like(pool_scores, dtype=torch.bool)
    selected_indices: list[Tensor] = []
    selected_scores: list[Tensor] = []
    selected_valid: list[Tensor] = []
    floor = torch.finfo(pool_scores.dtype).min
    for _ in range(top_k):
        masked = pool_scores.masked_fill(~available, floor)
        pool_position = masked.argmax(dim=-1, keepdim=True)
        valid = available.gather(-1, pool_position).squeeze(-1)
        chosen_index = pool_indices.gather(-1, pool_position).squeeze(-1)
        chosen_score = pool_scores.gather(-1, pool_position).squeeze(-1)
        chosen_tvt = pool_tvt.gather(-1, pool_position)
        selected_indices.append(chosen_index)
        selected_scores.append(chosen_score)
        selected_valid.append(valid)
        suppress = (pool_tvt - chosen_tvt).abs() <= float(radius_ft)
        available = available & ~suppress
    return (
        torch.stack(selected_indices, dim=-1),
        torch.stack(selected_scores, dim=-1),
        torch.stack(selected_valid, dim=-1),
    )


def gather_local_candidate_patches(
    feature_map: Tensor,
    logits: Tensor,
    candidate_indices: Tensor,
    radius_bins: int,
) -> Tensor:
    """Gather local TVT bands as ``[B,N,K,W,C+1]`` without MD loops."""
    if feature_map.ndim != 4 or logits.ndim != 3 or candidate_indices.ndim != 3:
        raise ValueError("invalid local patch shapes")
    batch, channels, n_md, n_tvt = feature_map.shape
    if logits.shape != (batch, n_md, n_tvt) or candidate_indices.shape[:2] != (batch, n_md):
        raise ValueError("feature, logit and candidate dimensions differ")
    offsets = torch.arange(-radius_bins, radius_bins + 1, device=feature_map.device)
    local_indices = (candidate_indices[..., None] + offsets).clamp(0, n_tvt - 1)
    flat_features = feature_map.permute(0, 2, 3, 1).reshape(batch * n_md, n_tvt, channels)
    flat_logits = logits.reshape(batch * n_md, n_tvt, 1)
    rows = torch.arange(batch * n_md, device=feature_map.device)[:, None, None]
    flat_indices = local_indices.reshape(batch * n_md, candidate_indices.shape[-1], -1)
    feature_patch = flat_features[rows, flat_indices]
    logit_patch = flat_logits[rows, flat_indices]
    return torch.cat([feature_patch, logit_patch], dim=-1).reshape(
        batch, n_md, candidate_indices.shape[-1], offsets.numel(), channels + 1
    )


class CandidateFineRefiner(nn.Module):
    def __init__(self, cfg: CoarseToFineConfig) -> None:
        super().__init__()
        patch_width = 2 * cfg.local_radius_bins + 1
        input_dim = patch_width * (cfg.feature_channels + 1) + 4
        self.network = nn.Sequential(
            nn.Linear(input_dim, cfg.fine_hidden),
            nn.LayerNorm(cfg.fine_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fine_hidden, cfg.fine_hidden),
            nn.GELU(),
            nn.Linear(cfg.fine_hidden, 3),
        )
        final = self.network[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        initial_scale = max(float(cfg.initial_sigma_ft) - float(cfg.min_sigma_ft), 1.0e-4)
        final.bias.data[1] = math.log(math.expm1(initial_scale))

    def forward(self, patches: Tensor, candidate_features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        flat = patches.flatten(start_dim=-2)
        output = self.network(torch.cat([flat, candidate_features], dim=-1))
        return output[..., 0], output[..., 1], output[..., 2]


class DilatedResidualBlock(nn.Module):
    def __init__(self, width: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel // 2)
        self.norm = nn.GroupNorm(1, width)
        self.conv = nn.Conv1d(width, 2 * width, kernel, padding=padding, dilation=dilation)
        self.project = nn.Conv1d(width, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.conv(self.norm(x)).chunk(2, dim=1)
        return x + self.dropout(self.project(value * torch.sigmoid(gate)))


class JointCandidateDecoder(nn.Module):
    """Local candidate attention followed by a linear-memory bidirectional TCN."""

    def __init__(self, cfg: CoarseToFineConfig) -> None:
        super().__init__()
        self.candidate_input = nn.Sequential(
            nn.Linear(6, cfg.candidate_dim),
            nn.LayerNorm(cfg.candidate_dim),
            nn.GELU(),
        )
        heads = min(cfg.candidate_heads, cfg.candidate_dim)
        while cfg.candidate_dim % heads != 0:
            heads -= 1
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.candidate_dim,
            nhead=heads,
            dim_feedforward=4 * cfg.candidate_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.candidate_context = nn.TransformerEncoder(layer, num_layers=cfg.candidate_layers)
        self.sequence_input = nn.Linear(2 * cfg.candidate_dim, cfg.decoder_dim)
        self.tcn = nn.Sequential(
            *[
                DilatedResidualBlock(
                    cfg.decoder_dim,
                    cfg.decoder_kernel,
                    dilation=2**index,
                    dropout=cfg.dropout,
                )
                for index in range(cfg.decoder_layers)
            ]
        )
        self.score = nn.Sequential(
            nn.Linear(cfg.candidate_dim + cfg.decoder_dim, cfg.candidate_dim),
            nn.GELU(),
            nn.Linear(cfg.candidate_dim, 1),
        )

    def forward(self, features: Tensor, valid: Tensor, base_logits: Tensor) -> Tensor:
        batch, n_md, count, _ = features.shape
        candidate = self.candidate_input(features)
        flat = candidate.reshape(batch * n_md, count, -1)
        flat_valid = valid.reshape(batch * n_md, count)
        contextual = self.candidate_context(flat, src_key_padding_mask=~flat_valid).reshape_as(candidate)
        probabilities = torch.softmax(base_logits.masked_fill(~valid, -1.0e4).float(), dim=-1).to(contextual.dtype)
        mean = (probabilities[..., None] * contextual).sum(dim=2)
        maximum = contextual.masked_fill(~valid[..., None], torch.finfo(contextual.dtype).min).amax(dim=2)
        sequence = self.sequence_input(torch.cat([mean, maximum], dim=-1)).transpose(1, 2)
        sequence = self.tcn(sequence).transpose(1, 2)
        expanded = sequence[:, :, None, :].expand(-1, -1, count, -1)
        correction = self.score(torch.cat([contextual, expanded], dim=-1)).squeeze(-1)
        return (base_logits + correction).masked_fill(~valid, -1.0e4)


class CoarseToFineTypewellMatcher(nn.Module):
    """Wrap a dense aligner exposing ``forward(..., return_activations=True)``."""

    def __init__(self, coarse_backbone: nn.Module, cfg: CoarseToFineConfig) -> None:
        super().__init__()
        if cfg.top_k < 1 or cfg.local_radius_bins < 0:
            raise ValueError("top_k must be positive and local_radius_bins non-negative")
        self.coarse_backbone = coarse_backbone
        self.cfg = cfg
        self.refiner = CandidateFineRefiner(cfg)
        self.decoder = JointCandidateDecoder(cfg)

    def forward(
        self,
        matching_image: Tensor,
        tvt_grid: Tensor,
        visible_mask: Tensor | None = None,
        visible_tvt: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _validate_grid(tvt_grid)
        if self.cfg.top_k > tvt_grid.shape[-1]:
            raise ValueError("top_k cannot exceed the TVT grid width")
        coarse_logits, activations = self.coarse_backbone(matching_image, return_activations=True)
        feature_map = activations["dec1"]
        if feature_map.shape[1] != self.cfg.feature_channels:
            raise ValueError("cfg.feature_channels does not match backbone dec1 channels")
        indices, selected_logits, valid = _physical_topk_nms(
            coarse_logits,
            tvt_grid,
            self.cfg.top_k,
            self.cfg.nms_radius_ft,
            self.cfg.nms_oversample,
        )
        candidate_tvt = _gather_grid(tvt_grid, indices)
        patches = gather_local_candidate_patches(
            feature_map, coarse_logits, indices, self.cfg.local_radius_bins
        )
        grid_span = (tvt_grid[:, -1] - tvt_grid[:, 0]).clamp_min(1.0)[:, None, None]
        grid_center = 0.5 * (tvt_grid[:, -1] + tvt_grid[:, 0])[:, None, None]
        rank = torch.linspace(0.0, 1.0, self.cfg.top_k, device=coarse_logits.device)[None, None, :]
        coarse_probability = torch.softmax(selected_logits.float(), dim=-1).to(selected_logits.dtype)
        candidate_features = torch.stack(
            [
                (candidate_tvt - grid_center) / grid_span,
                selected_logits,
                coarse_probability,
                rank.expand_as(candidate_tvt),
            ],
            dim=-1,
        )
        raw_delta, raw_log_sigma, score_correction = self.refiner(patches, candidate_features)
        spacing = (tvt_grid[:, -1] - tvt_grid[:, 0]) / max(tvt_grid.shape[-1] - 1, 1)
        max_delta = spacing[:, None, None] * float(self.cfg.max_delta_bins)
        delta_tvt = torch.tanh(raw_delta) * max_delta
        refined_tvt = (candidate_tvt + delta_tvt).clamp(
            tvt_grid[:, 0, None, None], tvt_grid[:, -1, None, None]
        )
        sigma = F.softplus(raw_log_sigma) + float(self.cfg.min_sigma_ft)
        sigma = sigma.clamp_max(float(self.cfg.max_sigma_ft))
        base_logits = selected_logits + score_correction
        decoder_features = torch.stack(
            [
                (refined_tvt - grid_center) / grid_span,
                delta_tvt / spacing[:, None, None].clamp_min(1.0e-6),
                base_logits,
                coarse_probability,
                sigma / grid_span,
                rank.expand_as(candidate_tvt),
            ],
            dim=-1,
        )
        joint_logits = self.decoder(decoder_features, valid, base_logits)
        joint_probabilities = torch.softmax(joint_logits.float(), dim=-1)
        predicted_tvt = (joint_probabilities * refined_tvt.float()).sum(dim=-1)
        if visible_mask is not None or visible_tvt is not None:
            if visible_mask is None or visible_tvt is None or visible_mask.shape != predicted_tvt.shape:
                raise ValueError("visible_mask and visible_tvt must both have shape [B,N]")
            predicted_tvt = torch.where(visible_mask > 0.5, visible_tvt.float(), predicted_tvt)
        return {
            "coarse_logits": coarse_logits,
            "candidate_indices": indices,
            "candidate_valid": valid,
            "candidate_tvt": candidate_tvt,
            "coarse_candidate_logits": selected_logits,
            "delta_tvt": delta_tvt,
            "refined_tvt": refined_tvt,
            "candidate_sigma": sigma,
            "candidate_logits": base_logits,
            "joint_logits": joint_logits,
            "joint_probabilities": joint_probabilities,
            "predicted_tvt": predicted_tvt,
        }


def interpolate_typewell(typewell_gr: Tensor, tvt_grid: Tensor, positions: Tensor) -> Tensor:
    """Differentiable linear Typewell readout at arbitrary TVT positions."""
    shape = positions.shape
    flat = positions.reshape(positions.shape[0], -1)
    right = torch.searchsorted(tvt_grid.contiguous(), flat.contiguous(), right=False)
    right = right.clamp(1, tvt_grid.shape[-1] - 1)
    left = right - 1
    x0, x1 = tvt_grid.gather(1, left), tvt_grid.gather(1, right)
    y0, y1 = typewell_gr.gather(1, left), typewell_gr.gather(1, right)
    alpha = ((flat - x0) / (x1 - x0).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    return (y0 + alpha * (y1 - y0)).reshape(shape)


def coarse_to_fine_objective(
    outputs: dict[str, Tensor],
    target_tvt: Tensor,
    tvt_grid: Tensor,
    typewell_gr: Tensor,
    clean_gr: Tensor,
    visible_mask: Tensor,
    config: CoarseToFineLossConfig,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Progressively weightable coarse, fine, joint and signal objectives."""
    weights = (1.0 - visible_mask.float()) + float(config.visible_weight) * visible_mask.float()
    coarse_logp = F.log_softmax(outputs["coarse_logits"].float(), dim=-1)
    coarse = sparse_physical_position_loss(
        coarse_logp,
        target_tvt.float(),
        tvt_grid.float(),
        weights,
        config.coarse_sigma_ft,
        config.coarse_radius_ft,
    )
    coarse_probabilities = torch.softmax(outputs["coarse_logits"].float(), dim=-1)
    coarse_reconstructed = torch.bmm(
        coarse_probabilities, typewell_gr.float().unsqueeze(-1)
    ).squeeze(-1)
    coarse_readout_rows = F.smooth_l1_loss(
        coarse_reconstructed, clean_gr.float(), beta=0.25, reduction="none"
    )
    coarse_readout = masked_mean(coarse_readout_rows, weights)
    candidate_distance = (outputs["candidate_tvt"].float() - target_tvt[..., None]).abs()
    assignment = candidate_distance.argmin(dim=-1)
    assigned_refined = outputs["refined_tvt"].float().gather(-1, assignment[..., None]).squeeze(-1)
    support = (candidate_distance.amin(dim=-1) <= float(config.fine_support_ft)).to(weights.dtype) * weights
    fine_rows = F.smooth_l1_loss(
        assigned_refined,
        target_tvt.float(),
        beta=float(config.fine_huber_beta_ft),
        reduction="none",
    )
    fine = masked_mean(fine_rows, support)
    confidence_rows = F.cross_entropy(
        outputs["candidate_logits"].float().transpose(1, 2), assignment, reduction="none"
    )
    confidence = masked_mean(confidence_rows, support)
    sigma = outputs["candidate_sigma"].float().clamp_min(1.0e-4)
    residual = (target_tvt[..., None] - outputs["refined_tvt"].float()) / sigma
    component_logp = -0.5 * residual.square() - sigma.log() - 0.5 * math.log(2.0 * math.pi)
    joint_logp = F.log_softmax(outputs["joint_logits"].float(), dim=-1)
    joint_rows = -torch.logsumexp(joint_logp + component_logp, dim=-1)
    # The joint decoder selects among supplied candidates; it must not be
    # trained to repair a coarse-retrieval miss that it cannot represent.
    joint = masked_mean(joint_rows, support)
    candidate_gr = interpolate_typewell(typewell_gr.float(), tvt_grid.float(), outputs["refined_tvt"].float())
    reconstructed = (outputs["joint_probabilities"].float() * candidate_gr).sum(dim=-1)
    readout_rows = F.smooth_l1_loss(reconstructed, clean_gr.float(), beta=0.25, reduction="none")
    readout = masked_mean(readout_rows, weights)
    total = (
        float(config.coarse_weight) * coarse
        + float(config.coarse_readout_weight) * coarse_readout
        + float(config.fine_weight) * fine
        + float(config.confidence_weight) * confidence
        + float(config.joint_weight) * joint
        + float(config.readout_weight) * readout
    )
    return total, {
        "coarse_loss": coarse,
        "coarse_readout_loss": coarse_readout,
        "fine_loss": fine,
        "confidence_loss": confidence,
        "joint_nll": joint,
        "readout_loss": readout,
        "reconstructed_signal": reconstructed,
    }


__all__ = [
    "CoarseToFineConfig",
    "CoarseToFineLossConfig",
    "CoarseToFineTypewellMatcher",
    "coarse_to_fine_objective",
    "gather_local_candidate_patches",
    "interpolate_typewell",
    "sparse_physical_position_loss",
]
