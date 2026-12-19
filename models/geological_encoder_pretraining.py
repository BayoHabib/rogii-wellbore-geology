"""Synthetic data and objectives for geological signal encoder pretraining."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.geological_signal_encoder import GeologicalSignalEncoder
from models.neural_signal_comparator import (
    GpuSyntheticSignalPairBatcher,
    _colored_noise_torch,
    _linear_interpolate_rows,
    _robust_normalize_torch,
    _smooth_noise,
)


@dataclass(frozen=True)
class GeologicalEncoderLossConfig:
    alignment_weight: float = 1.0
    representation_weight: float = 0.10
    covariance_weight: float = 0.02
    offset_weight: float = 0.50
    reconstruction_weight: float = 0.20
    confidence_weight: float = 0.05
    offset_margin_per_ft: float = 0.015
    offset_margin_max: float = 0.30
    confidence_temperature: float = 0.25
    level_weights: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)


class GpuGeologicalEncoderBatcher(GpuSyntheticSignalPairBatcher):
    """Render aligned canonical/observed views and physical TVT offsets."""

    def __init__(
        self,
        *args,
        offset_ft: tuple[float, ...] = (-8.0, -4.0, 4.0, 8.0),
        family_sampling_probabilities: tuple[float, ...] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not offset_ft or any(float(value) == 0.0 for value in offset_ft):
            raise ValueError("offset_ft must contain non-zero physical offsets")
        self.offset_ft = tuple(float(value) for value in offset_ft)
        self.scenario_sampling_probability: Tensor | None = None
        if family_sampling_probabilities is not None:
            family_probability = torch.as_tensor(
                family_sampling_probabilities,
                device=self.device,
                dtype=torch.float32,
            )
            family_count = int(self.family_id.max().item()) + 1
            if family_probability.shape != (family_count,):
                raise ValueError(
                    "family_sampling_probabilities must contain one value per family"
                )
            if torch.any(family_probability < 0.0) or family_probability.sum() <= 0.0:
                raise ValueError("family sampling probabilities must be non-negative")
            family_probability = family_probability / family_probability.sum()
            counts = torch.bincount(self.family_id, minlength=family_count).clamp_min(1)
            scenario_probability = family_probability[self.family_id] / counts[self.family_id]
            self.scenario_sampling_probability = (
                scenario_probability / scenario_probability.sum()
            )

    def _sample_indices(self, batch_size: int) -> tuple[Tensor, Tensor]:
        if self.scenario_sampling_probability is None:
            return super()._sample_indices(batch_size)
        typewell_index = torch.randint(
            0,
            self.typewells.shape[0],
            (int(batch_size),),
            device=self.device,
            generator=self.generator,
        )
        scenario_index = torch.multinomial(
            self.scenario_sampling_probability,
            int(batch_size),
            replacement=True,
            generator=self.generator,
        )
        return typewell_index, scenario_index

    def sample_encoder_batch(
        self,
        batch_size: int,
        *,
        offset_count: int | None = None,
    ) -> dict[str, Tensor]:
        batch_size = int(batch_size)
        typewell_index, scenario_index = self._sample_indices(batch_size)
        typewell = self.typewells[typewell_index]
        lengths = self.lengths[typewell_index]
        path = self._build_path(scenario_index, lengths)
        clean, latent = self._apply_layer_transform(typewell, lengths, scenario_index, path)
        md_step = self.window_length_ft / max(self.window_points - 1, 1)
        observed = _smooth_noise(
            latent, self.tool_sigma_ft[scenario_index] / max(md_step, 1.0e-6)
        )
        rho = torch.exp(
            -1.0
            / (
                self.noise_correlation_ft[scenario_index] / max(md_step, 1.0e-6)
            ).clamp_min(1.0)
        )
        observed = (
            self.gain[scenario_index, None] * observed
            + self.offset[scenario_index, None]
            + _colored_noise_torch(
                batch_size,
                self.window_points,
                rho,
                self.noise_sigma[scenario_index],
                self.generator,
            )
            + _colored_noise_torch(
                batch_size,
                self.window_points,
                (rho + 0.02).clamp_max(0.999),
                self.drift_sigma[scenario_index],
                self.generator,
            )
        )

        coordinate = torch.arange(self.window_points, device=self.device)[None, :]
        has_gap = (
            torch.rand(batch_size, device=self.device, generator=self.generator)
            < self.gap_probability[scenario_index]
        )
        gap_center = torch.randint(
            0,
            self.window_points,
            (batch_size, 1),
            device=self.device,
            generator=self.generator,
        )
        gap_half_width = torch.randint(
            2,
            max(3, min(17, self.window_points // 8)),
            (batch_size, 1),
            device=self.device,
            generator=self.generator,
        )
        valid = ~(has_gap[:, None] & ((coordinate - gap_center).abs() <= gap_half_width))

        observed = _robust_normalize_torch(observed)
        clean = _robust_normalize_torch(clean)
        observed = observed * valid.to(observed.dtype)
        clean_mask = torch.ones_like(valid)

        tvt_step = self.tvt_span_ft[scenario_index] / (
            lengths.to(torch.float32) - 1.0
        ).clamp_min(1.0)
        offsets = torch.tensor(self.offset_ft, device=self.device, dtype=path.dtype)
        if offset_count is not None:
            count = max(0, min(int(offset_count), len(self.offset_ft)))
            if count < len(self.offset_ft):
                selected = torch.randperm(
                    len(self.offset_ft), device=self.device, generator=self.generator
                )[:count]
                offsets = offsets[selected]
        candidate_path = path[:, None, :] + offsets[None, :, None] / tvt_step[:, None, None]
        maximum = (lengths.to(path.dtype) - 1.0)[:, None, None]
        candidate_valid = (candidate_path >= 0.0) & (candidate_path <= maximum)
        candidate_path = candidate_path.clamp_min(0.0).minimum(maximum)
        candidate_count = int(offsets.numel())
        if candidate_count:
            candidate = _linear_interpolate_rows(
                typewell[:, None, :].expand(-1, candidate_count, -1).reshape(-1, typewell.shape[-1]),
                lengths[:, None].expand(-1, candidate_count).reshape(-1),
                candidate_path.reshape(-1, self.window_points),
            ).reshape(batch_size, candidate_count, self.window_points)
            candidate = _robust_normalize_torch(
                candidate.reshape(-1, self.window_points)
            ).reshape_as(candidate)
            candidate = candidate * candidate_valid.to(candidate.dtype)
        else:
            candidate = clean.new_empty(batch_size, 0, self.window_points)

        return {
            "horizontal": torch.stack([observed, valid.to(observed.dtype)], dim=1),
            "canonical": torch.stack([clean, clean_mask.to(clean.dtype)], dim=1),
            "horizontal_mask": valid,
            "canonical_mask": clean_mask,
            "offset_canonical": torch.stack(
                [candidate, candidate_valid.to(candidate.dtype)], dim=2
            ),
            "offset_mask": candidate_valid,
            "offset_ft": offsets,
            "family_id": self.family_id[scenario_index],
        }


class CanonicalSignalReadout(nn.Module):
    def __init__(self, levels: int, embedding_channels: int, hidden_channels: int = 96) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(levels * embedding_channels, hidden_channels, 1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, hidden_channels, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 1, 1),
        )

    def forward(self, levels: tuple[Tensor, ...]) -> Tensor:
        return self.network(torch.cat(levels, dim=1))[:, 0]


class GeologicalEncoderPretrainer(nn.Module):
    def __init__(self, encoder: GeologicalSignalEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.readout = CanonicalSignalReadout(
            len(encoder.config.context_scales_ft), encoder.config.embedding_channels
        )

    def forward(self, batch: dict[str, Tensor]) -> dict[str, object]:
        horizontal = self.encoder.encode_horizontal(
            batch["horizontal"], batch["horizontal_mask"]
        )
        canonical = self.encoder.encode_typewell(
            batch["canonical"], batch["canonical_mask"]
        )
        candidates = batch["offset_canonical"]
        batch_size, candidate_count, channels, length = candidates.shape
        candidate_encoded = self.encoder.encode_typewell(
            candidates.reshape(batch_size * candidate_count, channels, length),
            batch["offset_mask"].reshape(batch_size * candidate_count, length),
        )
        candidate_final = candidate_encoded["final"].reshape(
            batch_size, candidate_count, -1, length
        )
        reconstruction = self.readout(horizontal["levels"])
        return {
            "horizontal": horizontal,
            "canonical": canonical,
            "candidate_final": candidate_final,
            "reconstruction": reconstruction,
        }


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
    # Per-position embeddings are L2-normalized. Their natural component scale
    # is 1/sqrt(C), not 1 as in unnormalized VICReg representations.
    target_standard_deviation = 1.0 / (embedding.shape[1] ** 0.5)
    variance = (
        F.relu(target_standard_deviation - standard_deviation).mean()
        / target_standard_deviation
    )
    covariance = samples.T @ samples / max(samples.shape[0] - 1, 1)
    covariance = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance = covariance.square().sum() / covariance.shape[0]
    return variance, covariance


def geological_encoder_loss(
    batch: dict[str, Tensor],
    output: dict[str, object],
    config: GeologicalEncoderLossConfig,
    *,
    offset_factor: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    horizontal = output["horizontal"]
    canonical = output["canonical"]
    mask = batch["horizontal_mask"] & batch["canonical_mask"]
    horizontal_levels = horizontal["levels"]
    canonical_levels = canonical["levels"]
    if len(config.level_weights) != len(horizontal_levels):
        raise ValueError("level_weights must match encoder levels")
    level_weight_sum = max(sum(config.level_weights), 1.0e-6)
    alignment = batch["horizontal"].new_zeros(())
    for weight, horizontal_level, canonical_level in zip(
        config.level_weights, horizontal_levels, canonical_levels
    ):
        difference = F.smooth_l1_loss(
            horizontal_level, canonical_level, reduction="none"
        )
        alignment = alignment + float(weight) * _masked_mean(difference, mask) / level_weight_sum

    horizontal_final = horizontal["final"]
    canonical_final = canonical["final"]
    variance_h, covariance_h = _vicreg_terms(horizontal_final, batch["horizontal_mask"])
    variance_t, covariance_t = _vicreg_terms(canonical_final, batch["canonical_mask"])
    variance = 0.5 * (variance_h + variance_t)
    covariance = 0.5 * (covariance_h + covariance_t)

    point_distance = (horizontal_final - canonical_final).square().sum(dim=1)
    positive_distance = (
        point_distance * mask.to(point_distance.dtype)
    ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
    candidates = output["candidate_final"]
    candidate_mask = batch["offset_mask"] & batch["horizontal_mask"][:, None, :]
    candidate_distance_point = (
        horizontal_final[:, None] - candidates
    ).square().sum(dim=2)
    candidate_distance = (
        candidate_distance_point * candidate_mask.to(candidate_distance_point.dtype)
    ).sum(dim=-1) / candidate_mask.sum(dim=-1).clamp_min(1)
    margin = (
        batch["offset_ft"].abs() * float(config.offset_margin_per_ft)
    ).clamp_max(float(config.offset_margin_max))
    offset_valid = candidate_mask.float().mean(dim=-1) >= 0.90
    offset_hinge = F.relu(
        positive_distance[:, None] - candidate_distance + margin[None, :]
    )
    offset_loss = (
        offset_hinge * offset_valid.to(offset_hinge.dtype)
    ).sum() / offset_valid.sum().clamp_min(1)
    offset_accuracy = (
        ((candidate_distance > positive_distance[:, None]) & offset_valid).sum()
        / offset_valid.sum().clamp_min(1)
    )

    reconstruction = output["reconstruction"]
    target = batch["canonical"][:, 0]
    reconstruction_error = F.smooth_l1_loss(reconstruction, target, reduction="none")
    reconstruction_loss = _masked_mean(reconstruction_error, batch["horizontal_mask"])
    reconstruction_rmse = torch.sqrt(
        _masked_mean((reconstruction - target).square(), batch["horizontal_mask"]) + 1.0e-8
    )

    confidence_target = torch.exp(
        -point_distance.detach() / max(float(config.confidence_temperature), 1.0e-6)
    ).clamp(0.0, 1.0)
    confidence_loss = 0.5 * (
        _masked_mean(
            F.binary_cross_entropy_with_logits(
                horizontal["confidence_logits"], confidence_target, reduction="none"
            ),
            mask,
        )
        + _masked_mean(
            F.binary_cross_entropy_with_logits(
                canonical["confidence_logits"], confidence_target, reduction="none"
            ),
            mask,
        )
    )

    total = (
        float(config.alignment_weight) * alignment
        + float(config.representation_weight) * variance
        + float(config.covariance_weight) * covariance
        + float(config.offset_weight) * float(offset_factor) * offset_loss
        + float(config.reconstruction_weight) * reconstruction_loss
        + float(config.confidence_weight) * confidence_loss
    )
    metrics = {
        "loss": total.detach(),
        "alignment": alignment.detach(),
        "variance": variance.detach(),
        "covariance": covariance.detach(),
        "offset_loss": offset_loss.detach(),
        "offset_accuracy": offset_accuracy.detach(),
        "reconstruction_loss": reconstruction_loss.detach(),
        "reconstruction_rmse": reconstruction_rmse.detach(),
        "confidence_loss": confidence_loss.detach(),
    }
    return total, metrics


__all__ = [
    "CanonicalSignalReadout",
    "GeologicalEncoderLossConfig",
    "GeologicalEncoderPretrainer",
    "GpuGeologicalEncoderBatcher",
    "geological_encoder_loss",
]
