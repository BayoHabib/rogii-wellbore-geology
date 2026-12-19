"""Adapter from the dual-domain geological encoder to PF segment scores."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)


class GeologicalPFComparator(nn.Module):
    """Score paired segments with the exact distance used by offset training."""

    def __init__(self, encoder: GeologicalSignalEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, horizontal: Tensor, projected_typewell: Tensor) -> dict[str, Tensor]:
        if horizontal.ndim != 3 or projected_typewell.shape != horizontal.shape:
            raise ValueError("paired signals must share shape [B,2,L]")
        horizontal_mask = horizontal[:, 1] > 0.5
        typewell_mask = projected_typewell[:, 1] > 0.5
        valid = horizontal_mask & typewell_mask
        horizontal_output = self.encoder.encode_horizontal(horizontal, horizontal_mask)
        typewell_output = self.encoder.encode_typewell(projected_typewell, typewell_mask)
        point_distance = (
            horizontal_output["final"] - typewell_output["final"]
        ).square().sum(dim=1)
        distance = (
            point_distance * valid.to(point_distance.dtype)
        ).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
        return {
            "score": -distance,
            "distance": distance,
            "horizontal_confidence": horizontal_output["confidence"],
            "typewell_confidence": typewell_output["confidence"],
        }


def geological_pf_comparator_from_checkpoint(checkpoint: dict[str, object]) -> GeologicalPFComparator:
    config = GeologicalSignalEncoderConfig(**checkpoint["encoder_config"])
    encoder = GeologicalSignalEncoder(config)
    encoder.load_state_dict(checkpoint["encoder"])
    return GeologicalPFComparator(encoder)


__all__ = ["GeologicalPFComparator", "geological_pf_comparator_from_checkpoint"]
