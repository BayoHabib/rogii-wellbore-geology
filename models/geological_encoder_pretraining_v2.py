"""Candidate-conditioned objectives for the geological signal encoder v2."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.geological_signal_encoder import GeologicalSignalEncoder


@dataclass(frozen=True)
class GeologicalEncoderV2LossConfig:
    alignment_weight: float = 0.25
    representation_weight: float = 0.25
    covariance_weight: float = 0.05
    segment_ranking_weight: float = 0.75
    local_ranking_weight: float = 0.50
    reconstruction_weight: float = 0.75
    derivative_weight: float = 0.30
    curvature_weight: float = 0.10
    multiscale_weight: float = 0.10
    event_emphasis: float = 2.0
    huber_beta: float = 0.20
    multiscale_windows: tuple[int, ...] = (5, 17, 33)
    level_weights: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weight = mask.to(values.dtype)
    while weight.ndim < values.ndim:
        weight = weight.unsqueeze(1)
    return (values * weight).sum() / weight.expand_as(values).sum().clamp_min(1.0)


def _vicreg_terms(embedding: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    samples = embedding.transpose(1, 2)[mask]
    if samples.shape[0] < 2:
        zero = embedding.new_zeros(())
        return zero, zero
    samples = samples - samples.mean(dim=0, keepdim=True)
    standard_deviation = torch.sqrt(samples.var(dim=0, unbiased=False) + 1.0e-4)
    target = 1.0 / embedding.shape[1] ** 0.5
    variance = F.relu(target - standard_deviation).mean() / target
    covariance = samples.T @ samples / max(samples.shape[0] - 1, 1)
    covariance = covariance - torch.diag_embed(torch.diagonal(covariance))
    return variance, covariance.square().sum() / covariance.shape[0]


def _event_weights(target: Tensor, mask: Tensor, emphasis: float) -> Tensor:
    derivative = F.pad((target[:, 1:] - target[:, :-1]).abs(), (1, 0))
    masked = derivative.masked_fill(~mask, torch.nan)
    scale = torch.nanmedian(masked, dim=-1, keepdim=True).values.clamp_min(0.05)
    strength = (derivative / scale).clamp(0.0, 4.0)
    return (1.0 + float(emphasis) * strength) * mask.to(target.dtype)


class CandidateConditionedGeologicalPretrainer(nn.Module):
    """Match competing Typewell projections and read out their clean signal."""

    def __init__(self, encoder: GeologicalSignalEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.log_temperature = nn.Parameter(torch.tensor(-1.5))

    def forward(self, batch: dict[str, Tensor]) -> dict[str, object]:
        horizontal = self.encoder.encode_horizontal(
            batch["horizontal"], batch["horizontal_mask"]
        )
        positive = self.encoder.encode_typewell(
            batch["canonical"], batch["canonical_mask"]
        )
        negatives = batch["offset_canonical"]
        batch_size, negative_count, channels, length = negatives.shape
        if negative_count < 1:
            raise ValueError("v2 requires at least one competing Typewell projection")
        negative_output = self.encoder.encode_typewell(
            negatives.reshape(batch_size * negative_count, channels, length),
            batch["offset_mask"].reshape(batch_size * negative_count, length),
        )
        negative_final = negative_output["final"].reshape(
            batch_size, negative_count, -1, length
        )
        all_candidate_final = torch.cat(
            [positive["final"][:, None], negative_final], dim=1
        )
        candidate_mask = torch.cat(
            [batch["canonical_mask"][:, None], batch["offset_mask"]], dim=1
        )
        candidate_signal = torch.cat(
            [batch["canonical"][:, None, 0], negatives[:, :, 0]], dim=1
        )
        common_mask = candidate_mask & batch["horizontal_mask"][:, None]
        point_distance = (
            horizontal["final"][:, None] - all_candidate_final
        ).square().sum(dim=2)
        temperature = F.softplus(self.log_temperature) + 0.03
        local_logits = -point_distance / temperature
        local_logits = local_logits.masked_fill(~common_mask, -1.0e4)
        local_probabilities = torch.softmax(local_logits.float(), dim=1)
        reconstruction = (local_probabilities * candidate_signal.float()).sum(dim=1)
        segment_distance = (
            point_distance * common_mask.to(point_distance.dtype)
        ).sum(dim=-1) / common_mask.sum(dim=-1).clamp_min(1)
        segment_logits = -segment_distance / temperature
        return {
            "horizontal": horizontal,
            "positive": positive,
            "canonical": positive,
            "negative": negative_output,
            "candidate_final": negative_final,
            "all_candidate_final": all_candidate_final,
            "candidate_mask": candidate_mask,
            "point_distance": point_distance,
            "segment_distance": segment_distance,
            "local_logits": local_logits,
            "segment_logits": segment_logits,
            "local_probabilities": local_probabilities,
            "reconstruction": reconstruction,
            "temperature": temperature,
        }


def geological_encoder_v2_loss(
    batch: dict[str, Tensor],
    output: dict[str, object],
    config: GeologicalEncoderV2LossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or GeologicalEncoderV2LossConfig()
    horizontal = output["horizontal"]
    positive = output["positive"]
    mask = batch["horizontal_mask"] & batch["canonical_mask"]
    alignment = batch["horizontal"].new_zeros(())
    level_weight_sum = max(sum(cfg.level_weights), 1.0e-6)
    for weight, horizontal_level, positive_level in zip(
        cfg.level_weights, horizontal["levels"], positive["levels"]
    ):
        difference = F.smooth_l1_loss(
            horizontal_level, positive_level, reduction="none"
        )
        alignment += float(weight) * _masked_mean(difference, mask) / level_weight_sum

    variance_h, covariance_h = _vicreg_terms(horizontal["final"], mask)
    variance_t, covariance_t = _vicreg_terms(positive["final"], mask)
    variance = 0.5 * (variance_h + variance_t)
    covariance = 0.5 * (covariance_h + covariance_t)

    target_index = torch.zeros(
        output["segment_logits"].shape[0], device=mask.device, dtype=torch.long
    )
    segment_ranking = F.cross_entropy(output["segment_logits"], target_index)
    local_log_probability = F.log_softmax(output["local_logits"].float(), dim=1)[:, 0]
    target = batch["canonical"][:, 0].float()
    event_weight = _event_weights(target, mask, cfg.event_emphasis)
    local_ranking = -(local_log_probability * event_weight).sum() / event_weight.sum().clamp_min(1.0)

    reconstruction = output["reconstruction"].float()
    reconstruction_rows = F.smooth_l1_loss(
        reconstruction, target, beta=float(cfg.huber_beta), reduction="none"
    )
    reconstruction_loss = (
        reconstruction_rows * event_weight
    ).sum() / event_weight.sum().clamp_min(1.0)
    derivative_mask = mask[:, 1:] & mask[:, :-1]
    derivative_loss = _masked_mean(
        F.smooth_l1_loss(
            reconstruction[:, 1:] - reconstruction[:, :-1],
            target[:, 1:] - target[:, :-1],
            beta=float(cfg.huber_beta),
            reduction="none",
        ),
        derivative_mask,
    )
    curvature_mask = derivative_mask[:, 1:] & derivative_mask[:, :-1]
    reconstruction_d2 = reconstruction[:, 2:] - 2.0 * reconstruction[:, 1:-1] + reconstruction[:, :-2]
    target_d2 = target[:, 2:] - 2.0 * target[:, 1:-1] + target[:, :-2]
    curvature_loss = _masked_mean(
        F.smooth_l1_loss(
            reconstruction_d2,
            target_d2,
            beta=float(cfg.huber_beta),
            reduction="none",
        ),
        curvature_mask,
    )
    multiscale = target.new_zeros(())
    for window in cfg.multiscale_windows:
        kernel = max(1, int(window) | 1)
        padding = kernel // 2
        predicted_scale = F.avg_pool1d(
            F.pad(reconstruction[:, None], (padding, padding), mode="replicate"),
            kernel,
            stride=1,
        )[:, 0]
        target_scale = F.avg_pool1d(
            F.pad(target[:, None], (padding, padding), mode="replicate"),
            kernel,
            stride=1,
        )[:, 0]
        multiscale += _masked_mean((predicted_scale - target_scale).abs(), mask)
    multiscale /= max(len(cfg.multiscale_windows), 1)

    segment_accuracy = (output["segment_logits"].argmax(dim=1) == 0).float().mean()
    local_accuracy = (
        (output["local_logits"].argmax(dim=1) == 0) & mask
    ).float().sum() / mask.sum().clamp_min(1)
    reconstruction_rmse = torch.sqrt(
        _masked_mean((reconstruction - target).square(), mask) + 1.0e-8
    )
    total = (
        cfg.alignment_weight * alignment
        + cfg.representation_weight * variance
        + cfg.covariance_weight * covariance
        + cfg.segment_ranking_weight * segment_ranking
        + cfg.local_ranking_weight * local_ranking
        + cfg.reconstruction_weight * reconstruction_loss
        + cfg.derivative_weight * derivative_loss
        + cfg.curvature_weight * curvature_loss
        + cfg.multiscale_weight * multiscale
    )
    metrics = {
        "loss": total.detach(),
        "alignment": alignment.detach(),
        "variance": variance.detach(),
        "covariance": covariance.detach(),
        "segment_ranking": segment_ranking.detach(),
        "local_ranking": local_ranking.detach(),
        "segment_accuracy": segment_accuracy.detach(),
        "local_accuracy": local_accuracy.detach(),
        "reconstruction_loss": reconstruction_loss.detach(),
        "reconstruction_rmse": reconstruction_rmse.detach(),
        "derivative_loss": derivative_loss.detach(),
        "curvature_loss": curvature_loss.detach(),
        "multiscale_loss": multiscale.detach(),
        "temperature": output["temperature"].detach(),
    }
    return total, metrics


__all__ = [
    "CandidateConditionedGeologicalPretrainer",
    "GeologicalEncoderV2LossConfig",
    "geological_encoder_v2_loss",
]
