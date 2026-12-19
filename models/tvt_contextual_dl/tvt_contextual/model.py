from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

from .data import (
    WellBatch,
    anchor_values,
    build_anchor_corridor,
    gr_feature_channels,
    validate_scope,
)
from .decoder import DecodeResult, StructuredViterbiDecoder
from .encoders import AnchorContextEncoder, FiLMAdapter, SharedTCNEncoder
from .gating import ConservativeRetractionGate, blend_with_anchor, posterior_diagnostics
from .matching import SpeedConditionedMatcher
from .priors import (
    GeometrySignPrior,
    TransitionCueHead,
    add_geometry_sign_prior,
    add_transition_width_prior,
    speed_sign_indices,
)


@dataclass
class LocalPotentials:
    scores: Tensor
    horizontal_features: Tensor
    type_features: Tensor
    anchor_context: Tensor
    geometry_logits: Tensor
    transition_cues: dict[str, Tensor]
    corridor_mask: Tensor
    sampling_validity: Tensor


def _standardize(x: Tensor) -> Tensor:
    median = x.median(dim=-1, keepdim=True).values
    mad = (x - median).abs().median(dim=-1, keepdim=True).values
    scale = (1.4826 * mad).clamp_min(1e-3)
    return (x - median) / scale


class ContextualTVTModel(nn.Module):
    """Architecture modulaire alignée avec le scope GR -> candidats -> contexte -> TVT."""

    def __init__(
        self,
        feature_dim: int = 24,
        context_dim: int = 24,
        matching_window: int = 9,
        geometry_weight: float = 0.25,
        transition_weight: float = 0.10,
        static_speed_weight: float = 0.05,
        detector_radius: float = 0.25,
        corridor_max_velocity: float = 0.30,
        corridor_base_width: float = 0.5,
        gr_input_channels: int = 1,
    ) -> None:
        super().__init__()
        if gr_input_channels < 1:
            raise ValueError("gr_input_channels doit etre >= 1.")
        self.gr_input_channels = int(gr_input_channels)
        self.shared_encoder = SharedTCNEncoder(
            in_channels=self.gr_input_channels,
            hidden_channels=feature_dim,
            out_channels=feature_dim,
            dilations=(1, 2, 4, 8),
        )
        self.horizontal_adapter = nn.Conv1d(feature_dim, feature_dim, 1)
        self.type_adapter = nn.Conv1d(feature_dim, feature_dim, 1)
        self.anchor_encoder = AnchorContextEncoder(
            context_dim=context_dim,
            hidden_channels=context_dim,
        )
        self.film = FiLMAdapter(feature_dim, context_dim)
        self.matcher = SpeedConditionedMatcher(window=matching_window)
        self.geometry_prior = GeometrySignPrior()
        self.transition_head = TransitionCueHead(feature_dim)
        self.retraction_gate = ConservativeRetractionGate(learnable=True)

        self.geometry_weight = float(geometry_weight)
        self.transition_weight = float(transition_weight)
        self.static_speed_weight = float(static_speed_weight)
        self.detector_radius = float(detector_radius)
        self.corridor_max_velocity = float(corridor_max_velocity)
        self.corridor_base_width = float(corridor_base_width)

    def local_potentials(
        self,
        batch: WellBatch,
        speed_grid: Tensor,
    ) -> LocalPotentials:
        validate_scope(batch)
        if speed_grid.ndim != 1:
            raise ValueError("speed_grid doit être [K].")

        h_channels, t_channels = gr_feature_channels(batch)
        if h_channels.shape[1] != self.gr_input_channels:
            raise ValueError(
                "Le batch contient "
                f"{h_channels.shape[1]} canaux GR, mais le modele en attend "
                f"{self.gr_input_channels}."
            )
        horizontal_gr = _standardize(h_channels)
        type_gr = _standardize(t_channels)

        shared_h = self.shared_encoder(horizontal_gr)
        shared_t = self.shared_encoder(type_gr)
        h_features = self.horizontal_adapter(shared_h)
        t_features = self.type_adapter(shared_t)

        context = self.anchor_encoder(batch)
        t_features = self.film(t_features, context)

        anchors = batch.anchor_indices()
        anchor_tvt = anchor_values(batch)
        corridor = build_anchor_corridor(
            tvt_type=batch.tvt_type,
            md=batch.md,
            anchor_indices=anchors,
            anchor_tvt=anchor_tvt,
            max_abs_velocity=self.corridor_max_velocity,
            base_half_width=self.corridor_base_width,
        )

        scores, validity = self.matcher(
            horizontal_features=h_features,
            type_features=t_features,
            md=batch.md,
            tvt_type=batch.tvt_type,
            speed_grid=speed_grid,
            candidate_mask=corridor,
        )

        geometry_logits = self.geometry_prior(batch.md, batch.xyz)
        scores = add_geometry_sign_prior(
            scores,
            geometry_logits,
            speed_grid,
            weight=self.geometry_weight,
        )

        cues = self.transition_head(h_features)
        scores = add_transition_width_prior(
            scores,
            cues,
            speed_grid,
            detector_radius=self.detector_radius,
            weight=self.transition_weight,
        )

        scores = (
            scores
            - self.static_speed_weight
            * speed_grid.abs()[None, None, None, :].to(scores)
        )

        return LocalPotentials(
            scores=scores,
            horizontal_features=h_features,
            type_features=t_features,
            anchor_context=context,
            geometry_logits=geometry_logits,
            transition_cues=cues,
            corridor_mask=corridor,
            sampling_validity=validity,
        )

    @torch.no_grad()
    def decode(
        self,
        batch: WellBatch,
        speed_grid: Tensor,
        decoder: Optional[StructuredViterbiDecoder] = None,
    ) -> tuple[DecodeResult, Tensor, LocalPotentials]:
        if decoder is None:
            decoder = StructuredViterbiDecoder()

        local = self.local_potentials(batch, speed_grid)
        anchors = batch.anchor_indices()
        anchor_tvt = anchor_values(batch)

        decoded = decoder.decode_batch(
            scores=local.scores,
            tvt_grid=batch.tvt_type,
            speed_grid=speed_grid,
            md=batch.md,
            anchor_indices=anchors,
            anchor_tvt=anchor_tvt,
        )

        # Le préfixe reste exactement celui qui est observé.
        structured = decoded.tvt_path.clone()
        observed = batch.observed_mask.bool()
        structured[observed] = batch.tvt_visible[observed]

        diagnostics = posterior_diagnostics(local.scores)
        entropy = diagnostics["entropy"]
        margin = diagnostics["margin"]

        geometry_probs = local.geometry_logits.softmax(dim=-1)
        speed_categories = speed_sign_indices(speed_grid)
        selected_categories = speed_categories[decoded.speed_indices]
        geometry_agreement = geometry_probs.gather(
            2, selected_categories[:, :, None]
        ).squeeze(2)

        boundary_confidence = (
            torch.sigmoid(local.transition_cues["boundary_logit"])
            * local.transition_cues["confidence"]
        )
        alpha = self.retraction_gate(
            entropy=entropy,
            margin=margin,
            geometry_agreement=geometry_agreement,
            boundary_confidence=boundary_confidence,
        )
        alpha[observed] = 1.0

        blended = blend_with_anchor(structured, anchor_tvt, alpha)
        blended[observed] = batch.tvt_visible[observed]
        return decoded, blended, local
