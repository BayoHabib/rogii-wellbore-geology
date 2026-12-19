"""Sparse, identity-preserving pretraining for geological signal matching."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.geological_encoder_pretraining_v2 import (
    _event_weights,
    _masked_mean,
    _vicreg_terms,
)
from models.geological_signal_encoder import GeologicalSignalEncoder


@dataclass(frozen=True)
class GeologicalEncoderV3LossConfig:
    alignment_weight: float = 0.20
    representation_weight: float = 0.25
    covariance_weight: float = 0.05
    segment_ranking_weight: float = 0.75
    local_ranking_weight: float = 0.50
    local_margin_weight: float = 0.35
    reconstruction_weight: float = 0.75
    derivative_weight: float = 0.35
    curvature_weight: float = 0.10
    multiscale_weight: float = 0.10
    gate_weight: float = 0.20
    readout_deviation_weight: float = 0.10
    identity_safeguard_weight: float = 0.25
    event_emphasis: float = 2.5
    huber_beta: float = 0.20
    local_margin_per_ft: float = 0.0125
    local_margin_max: float = 0.15
    gate_target_temperature: float = 0.10
    alternative_switch_cost: float = 0.06
    multiscale_windows: tuple[int, ...] = (5, 17, 33)
    level_weights: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)


def sparsemax(logits: Tensor, mask: Tensor, dim: int = 1) -> Tensor:
    """Sparse Euclidean projection onto the probability simplex."""

    values = logits.float().masked_fill(~mask, -1.0e4)
    sorted_values, _ = torch.sort(values, dim=dim, descending=True)
    cumulative = sorted_values.cumsum(dim=dim)
    size = values.shape[dim]
    rank_shape = [1] * values.ndim
    rank_shape[dim] = size
    rank = torch.arange(
        1, size + 1, device=values.device, dtype=values.dtype
    ).reshape(rank_shape)
    support = 1.0 + rank * sorted_values > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    threshold = (
        cumulative.gather(dim, support_size - 1) - 1.0
    ) / support_size.to(values.dtype)
    probability = F.relu(values - threshold) * mask.to(values.dtype)
    return probability / probability.sum(dim=dim, keepdim=True).clamp_min(1.0e-8)


class SparseIdentityGeologicalPretrainer(nn.Module):
    """Select sparse Typewell projections and preserve reliable observations."""

    def __init__(
        self,
        encoder: GeologicalSignalEncoder,
        max_alternative_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        if not 0.0 < float(max_alternative_weight) <= 1.0:
            raise ValueError("max_alternative_weight must be in ]0, 1]")
        self.max_alternative_weight = float(max_alternative_weight)
        self.log_temperature = nn.Parameter(torch.tensor(-1.5))
        gate_channels = encoder.config.embedding_channels + 4
        hidden = max(16, encoder.config.embedding_channels // 2)
        self.readout_gate = nn.Sequential(
            nn.Conv1d(gate_channels, hidden, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, 3, 1),
        )
        nn.init.zeros_(self.readout_gate[-1].weight)
        with torch.no_grad():
            self.readout_gate[-1].bias.copy_(torch.tensor([-1.0, 2.0, -1.0]))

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
            raise ValueError("v3 requires at least one competing Typewell projection")
        negative_output = self.encoder.encode_typewell(
            negatives.reshape(batch_size * negative_count, channels, length),
            batch["offset_mask"].reshape(batch_size * negative_count, length),
        )
        negative_final = negative_output["final"].reshape(
            batch_size, negative_count, -1, length
        )
        candidate_final = torch.cat(
            [positive["final"][:, None], negative_final], dim=1
        )
        candidate_mask = torch.cat(
            [batch["canonical_mask"][:, None], batch["offset_mask"]], dim=1
        )
        candidate_signal = torch.cat(
            [batch["canonical"][:, None, 0], negatives[:, :, 0]], dim=1
        ).float()
        common_mask = candidate_mask & batch["horizontal_mask"][:, None]
        point_distance = (
            horizontal["final"][:, None] - candidate_final
        ).square().sum(dim=2)
        temperature = F.softplus(self.log_temperature) + 0.03
        local_logits = (-point_distance / temperature).masked_fill(~common_mask, -1.0e4)
        soft_probability = torch.softmax(local_logits.float(), dim=1)
        sparse_probability = sparsemax(local_logits, common_mask, dim=1)
        soft_reconstruction = (soft_probability * candidate_signal).sum(dim=1)
        sparse_reconstruction = (sparse_probability * candidate_signal).sum(dim=1)

        sorted_distance = point_distance.masked_fill(~common_mask, 1.0e4).sort(dim=1).values
        distance_margin = (sorted_distance[:, 1] - sorted_distance[:, 0]).clamp(0.0, 4.0)
        entropy = -(
            soft_probability.clamp_min(1.0e-8).log() * soft_probability
        ).sum(dim=1)
        maximum_probability = soft_probability.max(dim=1).values
        gate_features = torch.cat(
            [
                horizontal["final"].float(),
                batch["horizontal"][:, :1].float(),
                maximum_probability[:, None],
                entropy[:, None],
                distance_margin[:, None],
            ],
            dim=1,
        )
        observed = batch["horizontal"][:, 0].float()
        readout_gate_logits = self.readout_gate(gate_features).float()
        raw_readout_weights = torch.softmax(readout_gate_logits, dim=1)
        raw_alternative = raw_readout_weights[:, [0, 2]]
        raw_alternative_mass = raw_alternative.sum(dim=1, keepdim=True)
        bounded_alternative_mass = self.max_alternative_weight * raw_alternative_mass
        alternative_share = raw_alternative / raw_alternative_mass.clamp_min(1.0e-8)
        readout_weights = torch.stack(
            [
                bounded_alternative_mass[:, 0] * alternative_share[:, 0],
                1.0 - bounded_alternative_mass[:, 0],
                bounded_alternative_mass[:, 0] * alternative_share[:, 1],
            ],
            dim=1,
        )
        readout_weights = readout_weights * batch["horizontal_mask"][:, None]
        reconstruction = (
            readout_weights[:, 0] * observed
            + readout_weights[:, 1] * soft_reconstruction
            + readout_weights[:, 2] * sparse_reconstruction
        )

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
            "all_candidate_final": candidate_final,
            "candidate_mask": candidate_mask,
            "point_distance": point_distance,
            "segment_distance": segment_distance,
            "local_logits": local_logits,
            "segment_logits": segment_logits,
            "soft_probabilities": soft_probability,
            "local_probabilities": sparse_probability,
            "soft_reconstruction": soft_reconstruction,
            "sparse_reconstruction": sparse_reconstruction,
            "readout_gate_logits": readout_gate_logits,
            "raw_readout_weights": raw_readout_weights,
            "readout_weights": readout_weights,
            "candidate_gate": readout_weights[:, 1] + readout_weights[:, 2],
            "reconstruction": reconstruction,
            "temperature": temperature,
        }


def geological_encoder_v3_loss(
    batch: dict[str, Tensor],
    output: dict[str, object],
    config: GeologicalEncoderV3LossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or GeologicalEncoderV3LossConfig()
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
    target = batch["canonical"][:, 0].float()
    event_weight = _event_weights(target, mask, cfg.event_emphasis)
    local_log_probability = F.log_softmax(output["local_logits"].float(), dim=1)[:, 0]
    local_ranking = -(
        local_log_probability * event_weight
    ).sum() / event_weight.sum().clamp_min(1.0)

    positive_distance = output["point_distance"][:, 0]
    negative_distance = output["point_distance"][:, 1:]
    negative_mask = output["candidate_mask"][:, 1:] & mask[:, None]
    physical_margin = (
        batch["offset_ft"].abs() * float(cfg.local_margin_per_ft)
    ).clamp_max(float(cfg.local_margin_max))
    local_hinge = F.relu(
        positive_distance[:, None]
        - negative_distance
        + physical_margin[None, :, None]
    )
    local_margin_weight = event_weight[:, None] * negative_mask.to(event_weight.dtype)
    local_margin = (
        local_hinge * local_margin_weight
    ).sum() / local_margin_weight.sum().clamp_min(1.0)

    observed = batch["horizontal"][:, 0].float()
    sparse_reconstruction = output["sparse_reconstruction"].float()
    reconstruction = output["reconstruction"].float()
    readout_weights = output["readout_weights"].float()
    observed_error = (observed - target).abs()
    soft_reconstruction = output["soft_reconstruction"].float()
    expert_error = torch.stack(
        [
            observed_error,
            (soft_reconstruction - target).abs(),
            (sparse_reconstruction - target).abs(),
        ],
        dim=1,
    )
    switch_cost = torch.tensor(
        [cfg.alternative_switch_cost, 0.0, cfg.alternative_switch_cost],
        device=expert_error.device,
        dtype=expert_error.dtype,
    )[None, :, None]
    oracle_gate = torch.softmax(
        -(expert_error.detach() + switch_cost)
        / max(float(cfg.gate_target_temperature), 1.0e-6),
        dim=1,
    )
    gate_loss = (
        -(
            oracle_gate
            * F.log_softmax(output["readout_gate_logits"].float(), dim=1)
        ).sum(dim=1)
        * event_weight
    ).sum() / event_weight.sum().clamp_min(1.0)

    reconstruction_rows = F.smooth_l1_loss(
        reconstruction,
        target,
        beta=float(cfg.huber_beta),
        reduction="none",
    )
    reconstruction_loss = (
        reconstruction_rows * event_weight
    ).sum() / event_weight.sum().clamp_min(1.0)
    identity_safeguard = (
        F.relu((reconstruction - target).abs() - observed_error) * event_weight
    ).sum() / event_weight.sum().clamp_min(1.0)
    readout_deviation = (
        (1.0 - readout_weights[:, 1]) * event_weight
    ).sum() / event_weight.sum().clamp_min(1.0)

    derivative_mask = mask[:, 1:] & mask[:, :-1]
    reconstruction_derivative = reconstruction[:, 1:] - reconstruction[:, :-1]
    target_derivative = target[:, 1:] - target[:, :-1]
    derivative_loss = _masked_mean(
        F.smooth_l1_loss(
            reconstruction_derivative,
            target_derivative,
            beta=float(cfg.huber_beta),
            reduction="none",
        ),
        derivative_mask,
    )
    curvature_mask = derivative_mask[:, 1:] & derivative_mask[:, :-1]
    reconstruction_d2 = (
        reconstruction[:, 2:] - 2.0 * reconstruction[:, 1:-1] + reconstruction[:, :-2]
    )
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
    ).sum() / mask.sum().clamp_min(1)
    reconstruction_rmse = torch.sqrt(
        _masked_mean((reconstruction - target).square(), mask) + 1.0e-8
    )
    input_rmse = torch.sqrt(
        _masked_mean((observed - target).square(), mask) + 1.0e-8
    )
    sparse_support = (
        (output["local_probabilities"] > 1.0e-6).sum(dim=1).to(torch.float32) * mask
    ).sum() / mask.sum().clamp_min(1)
    identity_fraction = (
        readout_weights[:, 0] * mask
    ).sum() / mask.sum().clamp_min(1)
    soft_fraction = (
        readout_weights[:, 1] * mask
    ).sum() / mask.sum().clamp_min(1)
    sparse_fraction = (
        readout_weights[:, 2] * mask
    ).sum() / mask.sum().clamp_min(1)
    degraded_fraction = (
        (
            _masked_per_sample_rmse(reconstruction - target, mask)
            > _masked_per_sample_rmse(observed - target, mask)
        )
        .float()
        .mean()
    )
    gate_accuracy = (
        (readout_weights.argmax(dim=1) == oracle_gate.argmax(dim=1)).to(torch.float32)
        * mask
    ).sum() / mask.sum().clamp_min(1)
    soft_reconstruction_rmse = torch.sqrt(
        _masked_mean((soft_reconstruction - target).square(), mask) + 1.0e-8
    )
    sparse_reconstruction_rmse = torch.sqrt(
        _masked_mean((sparse_reconstruction - target).square(), mask) + 1.0e-8
    )

    total = (
        cfg.alignment_weight * alignment
        + cfg.representation_weight * variance
        + cfg.covariance_weight * covariance
        + cfg.segment_ranking_weight * segment_ranking
        + cfg.local_ranking_weight * local_ranking
        + cfg.local_margin_weight * local_margin
        + cfg.reconstruction_weight * reconstruction_loss
        + cfg.derivative_weight * derivative_loss
        + cfg.curvature_weight * curvature_loss
        + cfg.multiscale_weight * multiscale
        + cfg.gate_weight * gate_loss
        + cfg.readout_deviation_weight * readout_deviation
        + cfg.identity_safeguard_weight * identity_safeguard
    )
    metrics = {
        "loss": total.detach(),
        "alignment": alignment.detach(),
        "variance": variance.detach(),
        "covariance": covariance.detach(),
        "segment_ranking": segment_ranking.detach(),
        "local_ranking": local_ranking.detach(),
        "local_margin": local_margin.detach(),
        "segment_accuracy": segment_accuracy.detach(),
        "local_accuracy": local_accuracy.detach(),
        "reconstruction_loss": reconstruction_loss.detach(),
        "reconstruction_rmse": reconstruction_rmse.detach(),
        "input_rmse": input_rmse.detach(),
        "derivative_loss": derivative_loss.detach(),
        "curvature_loss": curvature_loss.detach(),
        "multiscale_loss": multiscale.detach(),
        "gate_loss": gate_loss.detach(),
        "gate_accuracy": gate_accuracy.detach(),
        "readout_deviation": readout_deviation.detach(),
        "identity_safeguard": identity_safeguard.detach(),
        "identity_fraction": identity_fraction.detach(),
        "soft_fraction": soft_fraction.detach(),
        "sparse_fraction": sparse_fraction.detach(),
        "degraded_fraction": degraded_fraction.detach(),
        "sparse_support": sparse_support.detach(),
        "soft_reconstruction_rmse": soft_reconstruction_rmse.detach(),
        "sparse_reconstruction_rmse": sparse_reconstruction_rmse.detach(),
        "temperature": output["temperature"].detach(),
    }
    return total, metrics


def _masked_per_sample_rmse(values: Tensor, mask: Tensor) -> Tensor:
    return torch.sqrt(
        (values.square() * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        + 1.0e-8
    )


__all__ = [
    "GeologicalEncoderV3LossConfig",
    "SparseIdentityGeologicalPretrainer",
    "geological_encoder_v3_loss",
    "sparsemax",
]
