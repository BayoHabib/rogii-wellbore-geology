"""Matching-readout denoising with anchor-guided synthetic observations.

Datasets return compact source material. ``materialize_denoising_batch`` then
performs interpolation, trajectory warping, grouped blur and anchor-residual
transfer as one batched Torch graph on GPU or CPU. The active denoiser is not a
separate signal U-Net: it is the Typewell readout of the MD-by-TVT matcher.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import Dataset

from models.probabilistic_typewell_reconstruction import (
    ReconstructionLossConfig,
    reconstruction_objective,
)
from models.reference_calibrated_typewell_model import sample_typewell
from models.typewell_matching_image import build_matching_image_torch


def _float_cpu_tensor(value: np.ndarray | Tensor) -> Tensor:
    """Convert once, retaining the zero-copy NumPy path when the ABI permits it."""
    if isinstance(value, Tensor):
        return value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    array = np.asarray(value, dtype=np.float32)
    try:
        return torch.from_numpy(array).contiguous()
    except RuntimeError as error:
        if "Numpy is not available" not in str(error):
            raise
        return torch.tensor(array.tolist(), dtype=torch.float32)


class DenoisingSource(IntEnum):
    TYPEWELL_SYNTHETIC = 0
    ANCHOR_TRANSFER = 1
    ANCHOR_REPLICA = 2
    IDENTITY = 3


@dataclass(frozen=True)
class AnchorAugmentationConfig:
    path_scale_min: float = 0.70
    path_scale_max: float = 1.35
    path_translation_fraction: float = 0.08
    path_oscillation_bins: float = 0.75
    residual_scale_min: float = 0.40
    residual_scale_max: float = 1.20
    residual_stretch_min: float = 0.65
    residual_stretch_max: float = 1.50
    gain_jitter: float = 0.12
    offset_jitter: float = 0.12
    blur_sigma_min: float = 0.0
    blur_sigma_max: float = 2.5
    blur_radius: int = 8
    generic_noise_min: float = 0.04
    generic_noise_max: float = 0.22
    visible_fraction: float = 0.08


@dataclass(frozen=True)
class MatchingReadoutLossConfig:
    readout_weight: float = 1.0
    mixture_weight: float = 0.5
    multiscale_weight: float = 0.1
    position_weight: float = 0.0
    visible_weight: float = 0.1
    position_sigma_bins: float = 1.5
    position_radius_bins: int = 4
    signal_sigma: float = 0.25
    readout_huber_beta: float = 0.25
    multiscale_windows: tuple[int, ...] = (5, 17, 65)
    mixture_chunk_size: int = 0


@dataclass(frozen=True)
class AnchorRecord:
    anchor_id: str
    typewell_gr: np.ndarray
    observed_anchor: np.ndarray
    canonical_anchor: np.ndarray

    def __post_init__(self) -> None:
        typewell = np.asarray(self.typewell_gr)
        observed = np.asarray(self.observed_anchor)
        canonical = np.asarray(self.canonical_anchor)
        if typewell.ndim != 1 or observed.ndim != 1 or canonical.ndim != 1:
            raise ValueError("AnchorRecord signals must be one-dimensional")
        if len(typewell) < 2 or len(observed) < 2 or len(observed) != len(canonical):
            raise ValueError("AnchorRecord has incompatible or degenerate signals")


def make_anchor_record(
    anchor_id: str,
    horizontal_gr: np.ndarray,
    typewell_gr: np.ndarray,
    path_position: np.ndarray,
    visible_mask: np.ndarray,
) -> AnchorRecord:
    """Build an anchor using only the visible part of a real well."""
    observed = np.asarray(horizontal_gr, dtype=np.float32)
    typewell = np.asarray(typewell_gr, dtype=np.float32)
    path = np.asarray(path_position, dtype=np.float32)
    visible = np.asarray(visible_mask, dtype=bool)
    if observed.shape != path.shape or observed.shape != visible.shape:
        raise ValueError("horizontal_gr, path_position and visible_mask must share a shape")
    indices = np.flatnonzero(visible & np.isfinite(observed) & np.isfinite(path))
    if len(indices) < 2:
        raise ValueError("anchor must contain at least two finite visible samples")
    position = np.clip(path[indices], 0.0, len(typewell) - 1.0)
    canonical = np.interp(position, np.arange(len(typewell)), typewell).astype(np.float32)
    return AnchorRecord(
        anchor_id=str(anchor_id),
        typewell_gr=typewell.copy(),
        observed_anchor=observed[indices].astype(np.float32),
        canonical_anchor=canonical,
    )


class AnchorSourceDataset(Dataset[dict[str, Tensor | str]]):
    """Compact source dataset; no expensive augmentation runs in workers."""

    def __init__(
        self,
        records: Sequence[AnchorRecord],
        path_bank: np.ndarray | Tensor,
        source: DenoisingSource,
        samples_per_epoch: int,
        anchor_width: int = 128,
        seed: int = 123,
        path_regime_ids: Sequence[int] | np.ndarray | Tensor | None = None,
    ) -> None:
        if not records or samples_per_epoch < 1 or anchor_width < 2:
            raise ValueError("records, samples_per_epoch and anchor_width must be non-degenerate")
        paths = _float_cpu_tensor(path_bank)
        if paths.ndim != 2 or paths.shape[0] < 1 or paths.shape[1] < 2:
            raise ValueError("path_bank must be [P,N] with P >= 1 and N >= 2")
        typewell_width = len(records[0].typewell_gr)
        if any(len(record.typewell_gr) != typewell_width for record in records):
            raise ValueError("all Typewells must be resampled to the same width")
        self.records = tuple(records)
        self.typewells = tuple(_float_cpu_tensor(record.typewell_gr) for record in records)
        self.observed_anchors = tuple(
            _float_cpu_tensor(record.observed_anchor) for record in records
        )
        self.canonical_anchors = tuple(
            _float_cpu_tensor(record.canonical_anchor) for record in records
        )
        self.path_bank = paths.contiguous()
        if path_regime_ids is None:
            self.path_regime_ids = torch.full((len(paths),), -1, dtype=torch.long)
        else:
            if isinstance(path_regime_ids, Tensor):
                regimes = path_regime_ids.detach().to(device="cpu", dtype=torch.long)
            else:
                regimes = torch.tensor(np.asarray(path_regime_ids).tolist(), dtype=torch.long)
            if regimes.ndim != 1 or len(regimes) != len(paths):
                raise ValueError("path_regime_ids must contain one label per path")
            self.path_regime_ids = regimes.contiguous()
        self.source = DenoisingSource(source)
        self.samples_per_epoch = int(samples_per_epoch)
        self.anchor_width = int(anchor_width)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        # Two co-prime strides avoid coupling the anchor and path cycles.
        shifted = int(index) + self.epoch * self.samples_per_epoch
        record_index = (self.seed + 1000003 * shifted) % len(self.records)
        path_index = (self.seed + 1299721 * shifted) % len(self.path_bank)
        record = self.records[record_index]
        observed_anchor = self.observed_anchors[record_index]
        canonical_anchor = self.canonical_anchors[record_index]
        observed = torch.zeros(self.anchor_width, dtype=torch.float32)
        canonical = torch.zeros_like(observed)
        length = min(len(observed_anchor), self.anchor_width)
        source_start = max(0, (len(observed_anchor) - length) // 2)
        observed[:length] = observed_anchor[source_start : source_start + length]
        canonical[:length] = canonical_anchor[source_start : source_start + length]
        return {
            "typewell_gr": self.typewells[record_index],
            "base_path": self.path_bank[path_index],
            "observed_anchor": observed,
            "canonical_anchor": canonical,
            "anchor_length": torch.tensor(length, dtype=torch.long),
            "source_id": torch.tensor(int(self.source), dtype=torch.long),
            "anchor_index": torch.tensor(record_index, dtype=torch.long),
            "path_index": torch.tensor(path_index, dtype=torch.long),
            "regime_id": self.path_regime_ids[path_index],
            "anchor_id": record.anchor_id,
        }


def _uniform(
    batch: int,
    minimum: float,
    maximum: float,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    return minimum + (maximum - minimum) * torch.rand(batch, device=device, generator=generator)


def estimate_anchor_affine(
    observed_anchor: Tensor,
    canonical_anchor: Tensor,
    anchor_length: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Batched least-squares appearance and zero-mean visible residual."""
    width = observed_anchor.shape[-1]
    coordinate = torch.arange(width, device=observed_anchor.device)[None]
    mask = coordinate < anchor_length[:, None]
    weights = mask.to(observed_anchor.dtype)
    count = weights.sum(dim=-1).clamp_min(1.0)
    observed_mean = (observed_anchor * weights).sum(dim=-1) / count
    canonical_mean = (canonical_anchor * weights).sum(dim=-1) / count
    centered_observed = observed_anchor - observed_mean[:, None]
    centered_canonical = canonical_anchor - canonical_mean[:, None]
    covariance = (centered_observed * centered_canonical * weights).sum(dim=-1)
    variance = (centered_canonical.square() * weights).sum(dim=-1).clamp_min(1.0e-5)
    gain = (covariance / variance).clamp(0.35, 2.50)
    offset = observed_mean - gain * canonical_mean
    residual = (observed_anchor - gain[:, None] * canonical_anchor - offset[:, None]) * weights
    residual_mean = residual.sum(dim=-1) / count
    residual = (residual - residual_mean[:, None]) * weights
    return gain, offset, residual


def _reflect_resample(
    signal: Tensor,
    lengths: Tensor,
    output_length: int,
    stretch: Tensor,
    phase: Tensor,
) -> Tensor:
    """Linear reflection tiling without discontinuous circular seams."""
    batch, width = signal.shape
    lengths = lengths.clamp(2, width)
    coordinate = torch.arange(output_length, device=signal.device, dtype=signal.dtype)[None]
    raw = phase[:, None] + stretch[:, None] * coordinate
    edge = (lengths - 1).to(signal.dtype)[:, None]
    period = 2.0 * edge
    folded = torch.remainder(raw, period)
    position = torch.where(folded <= edge, folded, period - folded).clamp_min(0.0)
    lower = position.floor().long().clamp(0, width - 1)
    upper = (lower + 1).minimum((lengths - 1)[:, None])
    fraction = position - lower.to(position.dtype)
    return signal.gather(1, lower) * (1.0 - fraction) + signal.gather(1, upper) * fraction


def _grouped_gaussian_blur(signal: Tensor, sigma: Tensor, radius: int) -> Tensor:
    if radius <= 0:
        return signal
    coordinate = torch.arange(-radius, radius + 1, device=signal.device, dtype=signal.dtype)[None]
    safe_sigma = sigma[:, None].clamp_min(0.20)
    kernel = torch.exp(-0.5 * (coordinate / safe_sigma).square())
    impulse = torch.zeros_like(kernel)
    impulse[:, radius] = 1.0
    kernel = torch.where((sigma > 0.05)[:, None], kernel / kernel.sum(dim=-1, keepdim=True), impulse)
    padded = F.pad(signal[:, None], (radius, radius), mode="replicate").transpose(0, 1)
    return F.conv1d(padded, kernel[:, None], groups=signal.shape[0]).transpose(0, 1)[:, 0]


def warp_tvt_path(
    base_path: Tensor,
    n_tvt: int,
    config: AnchorAugmentationConfig,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Physically bounded TVT translation/contraction with small oscillations."""
    batch, length = base_path.shape
    scale = _uniform(batch, config.path_scale_min, config.path_scale_max, base_path.device, generator)
    translation = _uniform(
        batch,
        -config.path_translation_fraction * n_tvt,
        config.path_translation_fraction * n_tvt,
        base_path.device,
        generator,
    )
    center = base_path.mean(dim=-1, keepdim=True)
    phase = _uniform(batch, 0.0, 2.0 * math.pi, base_path.device, generator)
    cycles = _uniform(batch, 0.5, 4.0, base_path.device, generator)
    coordinate = torch.linspace(0.0, 1.0, length, device=base_path.device)[None]
    oscillation = float(config.path_oscillation_bins) * torch.sin(
        2.0 * math.pi * cycles[:, None] * coordinate + phase[:, None]
    )
    path = center + scale[:, None] * (base_path - center) + translation[:, None] + oscillation
    path = path.clamp(0.0, float(n_tvt - 1))
    return path, {"path_scale": scale, "path_translation": translation}


def materialize_denoising_batch(
    batch: dict[str, Tensor],
    config: AnchorAugmentationConfig,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Create denoising pairs from compact collated source records."""
    typewell = batch["typewell_gr"].float()
    base_path = batch["base_path"].float()
    source = batch["source_id"].long()
    path, path_metadata = warp_tvt_path(base_path, typewell.shape[-1], config, generator)
    clean = sample_typewell(typewell[:, None], path)[:, 0]
    gain, offset, residual = estimate_anchor_affine(
        batch["observed_anchor"].float(),
        batch["canonical_anchor"].float(),
        batch["anchor_length"].long(),
    )
    size = typewell.shape[0]
    stretch = _uniform(
        size, config.residual_stretch_min, config.residual_stretch_max, typewell.device, generator
    )
    phase = _uniform(size, 0.0, 1.0, typewell.device, generator) * batch["anchor_length"].float()
    transferred_residual = _reflect_resample(
        residual, batch["anchor_length"].long(), clean.shape[-1], stretch, phase
    )
    blur_sigma = _uniform(size, config.blur_sigma_min, config.blur_sigma_max, typewell.device, generator)
    blurred = _grouped_gaussian_blur(clean, blur_sigma, config.blur_radius)
    gain_jitter = _uniform(size, -config.gain_jitter, config.gain_jitter, typewell.device, generator)
    offset_jitter = _uniform(size, -config.offset_jitter, config.offset_jitter, typewell.device, generator)
    residual_scale = _uniform(
        size, config.residual_scale_min, config.residual_scale_max, typewell.device, generator
    )
    transferred = (
        gain[:, None] * (1.0 + gain_jitter[:, None]) * blurred
        + offset[:, None]
        + offset_jitter[:, None]
        + residual_scale[:, None] * transferred_residual
    )
    generic_noise_scale = _uniform(
        size, config.generic_noise_min, config.generic_noise_max, typewell.device, generator
    )
    white_noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    noise_correlation = _uniform(size, 0.2, 2.0, typewell.device, generator)
    generic_noise = _grouped_gaussian_blur(white_noise, noise_correlation, config.blur_radius)
    generic_noise = generic_noise / generic_noise.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1.0e-4)
    generic = (
        (1.0 + gain_jitter[:, None]) * blurred
        + offset_jitter[:, None]
        + generic_noise_scale[:, None] * generic_noise
    )
    replica_observed = _reflect_resample(
        batch["observed_anchor"].float(), batch["anchor_length"].long(), clean.shape[-1], stretch, phase
    )
    replica_clean = _reflect_resample(
        batch["canonical_anchor"].float(), batch["anchor_length"].long(), clean.shape[-1], stretch, phase
    )
    is_replica = source == int(DenoisingSource.ANCHOR_REPLICA)
    is_transfer = source == int(DenoisingSource.ANCHOR_TRANSFER)
    is_identity = source == int(DenoisingSource.IDENTITY)
    observed = torch.where(is_transfer[:, None], transferred, generic)
    observed = torch.where(is_replica[:, None], replica_observed, observed)
    target = torch.where(is_replica[:, None], replica_clean, clean)
    observed = torch.where(is_identity[:, None], clean, observed)
    target = torch.where(is_identity[:, None], clean, target)
    visible_count = max(2, int(round(clean.shape[-1] * config.visible_fraction)))
    visible_mask = torch.zeros_like(target)
    visible_mask[:, :visible_count] = 1.0
    visible_canonical = target * visible_mask
    return {
        **batch,
        **path_metadata,
        "path": path,
        "h_gr": observed,
        "clean_gr": target,
        "visible_mask": visible_mask,
        "visible_canonical": visible_canonical,
        "anchor_gain": gain,
        "anchor_offset": offset,
        "residual_scale": residual_scale,
        "blur_sigma": blur_sigma,
    }


class MatchingReadoutDenoiser(nn.Module):
    """Expose the active MD-by-TVT matcher as a signal reconstruction model.

    ``matcher`` is normally ``AnisotropicUNetAligner``. Keeping it injected
    avoids duplicating the active architecture in this data-generation module.
    """

    def __init__(self, matcher: nn.Module) -> None:
        super().__init__()
        self.matcher = matcher

    def forward(
        self,
        observed_gr: Tensor,
        typewell_gr: Tensor,
        visible_position: Tensor,
        visible_mask: Tensor,
        matching_image: Tensor | None = None,
        return_activations: bool = False,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        image = matching_image
        if image is None:
            image = build_matching_image_torch(
                observed_gr, typewell_gr, visible_position, visible_mask
            )
        if return_activations:
            logits, activations = self.matcher(image, return_activations=True)
        else:
            logits = self.matcher(image)
            activations = None
        probabilities = torch.softmax(logits.float(), dim=-1)
        reconstructed = torch.bmm(
            probabilities, typewell_gr.float().unsqueeze(-1)
        ).squeeze(-1)
        output: dict[str, Tensor | dict[str, Tensor]] = {
            "matching_image": image,
            "logits": logits,
            "probabilities": probabilities,
            "denoised_gr": reconstructed,
        }
        if activations is not None:
            output["activations"] = activations
        return output


def matching_readout_objective(
    output: dict[str, Tensor | dict[str, Tensor]],
    typewell_gr: Tensor,
    target_gr: Tensor,
    target_position: Tensor,
    visible_mask: Tensor,
    config: MatchingReadoutLossConfig,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Use the reconstruction losses of the current matcher architecture."""
    logits = output["logits"]
    if not isinstance(logits, Tensor):
        raise TypeError("output['logits'] must be a Tensor")
    total, parts, _ = reconstruction_objective(
        logits=logits,
        typewell_gr=typewell_gr,
        clean_signal=target_gr,
        target_position=target_position,
        visible_mask=visible_mask,
        config=ReconstructionLossConfig(
            position_weight=config.position_weight,
            readout_weight=config.readout_weight,
            mixture_weight=config.mixture_weight,
            multiscale_weight=config.multiscale_weight,
            visible_weight=config.visible_weight,
            position_sigma_bins=config.position_sigma_bins,
            position_radius_bins=config.position_radius_bins,
            signal_sigma=config.signal_sigma,
            readout_huber_beta=config.readout_huber_beta,
            multiscale_windows=config.multiscale_windows,
            mixture_chunk_size=config.mixture_chunk_size,
        ),
    )
    return total, parts


__all__ = [
    "AnchorAugmentationConfig",
    "AnchorRecord",
    "AnchorSourceDataset",
    "DenoisingSource",
    "MatchingReadoutDenoiser",
    "MatchingReadoutLossConfig",
    "estimate_anchor_affine",
    "matching_readout_objective",
    "make_anchor_record",
    "materialize_denoising_batch",
    "warp_tvt_path",
]
