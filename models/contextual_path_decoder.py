"""Joint autoregressive decoder over contextual TVT candidate clouds."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ContextualPathDecoderConfig:
    matcher_embedding_dim: int = 64
    token_dim: int = 96
    set_slots: int = 4
    temporal_dim: int = 128
    temporal_layers: int = 4
    temporal_heads: int = 8
    temporal_ff_dim: int = 256
    decoder_hidden_dim: int = 128
    dropout: float = 0.10
    max_refinement_ft: float = 5.0
    physical_candidate_attention: bool = False
    physical_neighbor_offsets: tuple[int, ...] = (-4, -2, -1, 1, 2, 4)
    physical_edge_hidden_dim: int = 64
    physical_path_transition: bool = False
    physical_transition_hidden_dim: int = 64
    transition_residual_scale_ft: float = 5.0
    transition_slope_scale: float = 0.02
    transition_hard_residual_ft: float = 0.0


@dataclass(frozen=True)
class ContextualPathLossConfig:
    tolerance_ft: float = 5.0
    point_huber_delta_ft: float = 5.0
    point_weight: float = 0.02
    fine_weight: float = 0.25
    transition_huber_delta_ft: float = 2.0
    transition_weight: float = 0.05
    corner_weight: float = 0.05
    corner_slope_scale: float = 0.02


def _gather_candidates(values: Tensor, index: Tensor) -> Tensor:
    """Gather candidate dimension 2 with an index shaped [B,N]."""
    if values.ndim == 3:
        return torch.gather(values, 2, index[..., None]).squeeze(2)
    if values.ndim == 4:
        expanded = index[..., None, None].expand(-1, -1, 1, values.shape[-1])
        return torch.gather(values, 2, expanded).squeeze(2)
    raise ValueError("candidate tensors must have shape [B,N,K] or [B,N,K,D]")


class CandidateSetEncoder(nn.Module):
    """Preserve several candidate modes with learned set-attention slots."""

    def __init__(self, config: ContextualPathDecoderConfig) -> None:
        super().__init__()
        cfg = config
        input_dim = 4 * cfg.matcher_embedding_dim + 4
        self.token_network = nn.Sequential(
            nn.Linear(input_dim, 2 * cfg.token_dim),
            nn.LayerNorm(2 * cfg.token_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.token_dim, cfg.token_dim),
            nn.LayerNorm(cfg.token_dim),
        )
        self.slot_queries = nn.Parameter(torch.randn(cfg.set_slots, cfg.token_dim) / math.sqrt(cfg.token_dim))
        self.slot_key = nn.Linear(cfg.token_dim, cfg.token_dim, bias=False)
        self.slot_value = nn.Linear(cfg.token_dim, cfg.token_dim, bias=False)
        self.slot_output = nn.Sequential(
            nn.Linear(cfg.set_slots * cfg.token_dim, cfg.temporal_dim),
            nn.LayerNorm(cfg.temporal_dim),
        )

    def pool_tokens(self, tokens: Tensor, candidate_valid: Tensor) -> Tensor:
        keys = self.slot_key(tokens)
        values = self.slot_value(tokens)
        attention_logits = torch.einsum("sd,bnkd->bnsk", self.slot_queries, keys) / math.sqrt(tokens.shape[-1])
        attention_logits = attention_logits.masked_fill(~candidate_valid[:, :, None, :], -1.0e4)
        attention = torch.softmax(attention_logits.float(), dim=-1).to(values.dtype)
        attention = attention * candidate_valid[:, :, None, :].to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        slots = torch.einsum("bnsk,bnkd->bnsd", attention, values)
        return self.slot_output(slots.flatten(-2))

    def forward(
        self,
        horizontal_embedding: Tensor,
        typewell_embedding: Tensor,
        rate_logits: Tensor,
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if typewell_embedding.ndim != 5:
            raise ValueError("typewell_embedding must have shape [B,N,K,R,D]")
        batch, steps, candidates, rates, embedding = typewell_embedding.shape
        if horizontal_embedding.shape != (batch, steps, embedding):
            raise ValueError("horizontal and Typewell matcher embeddings are inconsistent")
        if rate_logits.shape != (batch, steps, candidates, rates):
            raise ValueError("rate_logits must have shape [B,N,K,R]")
        if candidate_rates.shape != rate_logits.shape:
            raise ValueError("candidate_rates must have shape [B,N,K,R]")
        if local_logits.shape != (batch, steps, candidates):
            raise ValueError("local_logits must have shape [B,N,K]")

        rate_probability = torch.softmax(rate_logits.float(), dim=-1).to(typewell_embedding.dtype)
        pooled_typewell = (rate_probability[..., None] * typewell_embedding).sum(dim=3)
        expected_rate = (rate_probability * candidate_rates).sum(dim=-1)
        rate_entropy = -(rate_probability.float() * rate_probability.float().clamp_min(1.0e-8).log()).sum(dim=-1)
        horizontal = horizontal_embedding[:, :, None, :].expand(-1, -1, candidates, -1)

        valid_float = candidate_valid.to(candidate_tvt.dtype)
        minimum = candidate_tvt.masked_fill(~candidate_valid, float("inf")).amin(dim=(1, 2), keepdim=True)
        maximum = candidate_tvt.masked_fill(~candidate_valid, float("-inf")).amax(dim=(1, 2), keepdim=True)
        center = 0.5 * (minimum + maximum)
        scale = (maximum - minimum).clamp_min(1.0)
        normalized_tvt = (candidate_tvt - center) / scale
        local_log_probability = F.log_softmax(local_logits.float(), dim=-1).to(candidate_tvt.dtype)
        numeric = torch.stack(
            [normalized_tvt, local_log_probability, expected_rate, rate_entropy.to(expected_rate.dtype)],
            dim=-1,
        )
        features = torch.cat(
            [horizontal, pooled_typewell, (horizontal - pooled_typewell).abs(), horizontal * pooled_typewell, numeric],
            dim=-1,
        )
        tokens = self.token_network(features) * valid_float[..., None]

        evidence = self.pool_tokens(tokens, candidate_valid)
        return tokens, evidence, expected_rate


class PhysicalCandidateAttention(nn.Module):
    """Attend only to candidate continuations compatible with local TVT rates."""

    def __init__(self, config: ContextualPathDecoderConfig) -> None:
        super().__init__()
        dim = config.token_dim
        hidden = config.physical_edge_hidden_dim
        self.offsets = tuple(int(value) for value in config.physical_neighbor_offsets if int(value) != 0)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.edge_score = nn.Sequential(
            nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.edge_value = nn.Sequential(
            nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.output = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        tokens: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        trajectory_xy: Tensor,
    ) -> Tensor:
        if trajectory_xy.shape != (*md.shape, 2):
            raise ValueError("trajectory_xy must have shape [B,N,2]")
        batch, steps, candidates, dim = tokens.shape
        rates = candidate_rates.shape[-1]
        source_query = self.query(tokens)
        score_parts = []
        message_parts = []
        mask_parts = []
        positions = torch.arange(steps, device=tokens.device)
        for offset in self.offsets:
            target_tokens = torch.roll(tokens, shifts=-offset, dims=1)
            target_tvt = torch.roll(candidate_tvt, shifts=-offset, dims=1)
            target_valid = torch.roll(candidate_valid, shifts=-offset, dims=1)
            target_md = torch.roll(md, shifts=-offset, dims=1)
            target_xy = torch.roll(trajectory_xy, shifts=-offset, dims=1)
            boundary = ((positions + offset) >= 0) & ((positions + offset) < steps)

            delta_md = target_md - md
            delta_xy = target_xy - trajectory_xy
            predicted_tvt = (
                candidate_tvt[..., None]
                + candidate_rates * delta_md[:, :, None, None]
            )
            distance = (
                predicted_tvt[..., None] - target_tvt[:, :, None, None, :]
            ).abs()
            target_index = distance.argmin(dim=-1)
            flat_index = target_index.reshape(batch, steps, candidates * rates)
            gathered_tokens = torch.gather(
                target_tokens,
                2,
                flat_index[..., None].expand(-1, -1, -1, dim),
            ).reshape(batch, steps, candidates, rates, dim)
            gathered_tvt = torch.gather(target_tvt, 2, flat_index).reshape(
                batch, steps, candidates, rates
            )
            gathered_valid = torch.gather(target_valid, 2, flat_index).reshape(
                batch, steps, candidates, rates
            )

            horizontal_distance = delta_xy.float().square().sum(dim=-1).sqrt()
            edge = torch.stack(
                [
                    delta_md[:, :, None, None].expand(-1, -1, candidates, rates) / 200.0,
                    delta_xy[:, :, 0, None, None].expand(-1, -1, candidates, rates) / 200.0,
                    delta_xy[:, :, 1, None, None].expand(-1, -1, candidates, rates) / 200.0,
                    (horizontal_distance / delta_md.abs().clamp_min(1.0))[:, :, None, None].expand(-1, -1, candidates, rates),
                    (gathered_tvt - predicted_tvt) / 5.0,
                    candidate_rates / 0.05,
                ],
                dim=-1,
            ).to(tokens.dtype)
            content = (
                source_query[..., None, :] * self.key(gathered_tokens)
            ).sum(dim=-1) / math.sqrt(dim)
            score = content + self.edge_score(edge).squeeze(-1)
            valid = (
                candidate_valid[..., None]
                & gathered_valid
                & boundary[None, :, None, None]
            )
            message = self.value(gathered_tokens) + self.edge_value(edge)
            score_parts.append(score)
            message_parts.append(message)
            mask_parts.append(valid)

        scores = torch.cat(score_parts, dim=-1)
        messages = torch.cat(message_parts, dim=3)
        valid_edges = torch.cat(mask_parts, dim=-1)
        scores = scores.masked_fill(~valid_edges, -1.0e4)
        attention = torch.softmax(scores.float(), dim=-1).to(tokens.dtype)
        attention = attention * valid_edges.to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        aggregate = (attention[..., None] * messages).sum(dim=3)
        return self.norm(tokens + self.output(aggregate))


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class PhysicalPathTransition(nn.Module):
    """Score path extensions using rate-compatible, MD-aware transitions."""

    def __init__(self, config: ContextualPathDecoderConfig) -> None:
        super().__init__()
        self.residual_scale = float(config.transition_residual_scale_ft)
        self.slope_scale = float(config.transition_slope_scale)
        self.hard_residual = float(config.transition_hard_residual_ft)
        hidden = config.physical_transition_hidden_dim
        self.learned_score = nn.Sequential(
            nn.Linear(11, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.log_rate_penalty = nn.Parameter(torch.tensor(_inverse_softplus(0.5)))
        self.log_slope_penalty = nn.Parameter(torch.tensor(_inverse_softplus(0.25)))
        self.log_corner_cost = nn.Parameter(torch.tensor(_inverse_softplus(0.25)))

    @staticmethod
    def _huber_unit(value: Tensor) -> Tensor:
        absolute = value.abs()
        return torch.where(absolute <= 1.0, 0.5 * absolute.square(), absolute - 0.5)

    def forward(
        self,
        candidate_tvt: Tensor,
        previous_tvt: Tensor,
        previous_rates: Tensor,
        previous_slope: Tensor,
        slope_valid: Tensor,
        corner_logit: Tensor,
        delta_md: Tensor,
        delta_xy: Tensor,
    ) -> Tensor:
        if delta_xy.shape != (*delta_md.shape, 2):
            raise ValueError("delta_xy must have shape [...,2] matching delta_md")
        safe_delta_md = torch.where(
            delta_md.abs() >= 1.0e-4,
            delta_md,
            torch.ones_like(delta_md),
        )
        delta_tvt = candidate_tvt - previous_tvt[..., None]
        implied_slope = delta_tvt / safe_delta_md[..., None]
        predicted_tvt = (
            previous_tvt[..., None, None]
            + previous_rates[..., None, :] * delta_md[..., None, None]
        )
        residuals = candidate_tvt[..., None] - predicted_tvt
        best_index = residuals.abs().argmin(dim=-1, keepdim=True)
        best_residual = torch.gather(residuals, -1, best_index).squeeze(-1)
        expanded_rates = previous_rates[..., None, :].expand_as(residuals)
        best_rate = torch.gather(expanded_rates, -1, best_index).squeeze(-1)
        slope_change = implied_slope - previous_slope[..., None]
        horizontal_distance = delta_xy.float().square().sum(dim=-1).sqrt()
        xy_speed = horizontal_distance / delta_md.abs().clamp_min(1.0)
        slope_flag = slope_valid.to(candidate_tvt.dtype)[..., None].expand_as(candidate_tvt)
        features = torch.stack(
            [
                delta_md[..., None].expand_as(candidate_tvt) / 200.0,
                delta_tvt / 25.0,
                implied_slope / 0.05,
                best_rate / 0.05,
                best_residual / self.residual_scale,
                slope_change / self.slope_scale,
                delta_xy[..., 0, None].expand_as(candidate_tvt) / 200.0,
                delta_xy[..., 1, None].expand_as(candidate_tvt) / 200.0,
                horizontal_distance[..., None].expand_as(candidate_tvt) / 200.0,
                xy_speed[..., None].expand_as(candidate_tvt),
                slope_flag,
            ],
            dim=-1,
        ).to(candidate_tvt.dtype)
        score = self.learned_score(features).squeeze(-1)
        rate_penalty = F.softplus(self.log_rate_penalty) * self._huber_unit(
            best_residual / self.residual_scale
        )
        slope_penalty = F.softplus(self.log_slope_penalty) * self._huber_unit(
            slope_change / self.slope_scale
        )
        continue_score = -rate_penalty - slope_penalty
        corner_score = -rate_penalty - F.softplus(self.log_corner_cost)
        corner_logit = corner_logit[..., None].expand_as(candidate_tvt)
        mixture = torch.logaddexp(
            F.logsigmoid(-corner_logit) + continue_score,
            F.logsigmoid(corner_logit) + corner_score,
        )
        physical_score = torch.where(slope_flag.bool(), mixture, -rate_penalty)
        score = score + physical_score
        if self.hard_residual > 0.0:
            score = score.masked_fill(best_residual.abs() > self.hard_residual, -1.0e4)
        return score


class ContextualPathDecoder(nn.Module):
    """Encode all evidence bidirectionally and decode a normalized joint path."""

    def __init__(self, config: ContextualPathDecoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or ContextualPathDecoderConfig()
        cfg = self.config
        self.candidate_encoder = CandidateSetEncoder(cfg)
        self.physical_attention = (
            PhysicalCandidateAttention(cfg) if cfg.physical_candidate_attention else None
        )
        self.md_position = nn.Sequential(
            nn.Linear(9, cfg.temporal_dim),
            nn.GELU(),
            nn.Linear(cfg.temporal_dim, cfg.temporal_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.temporal_dim,
            nhead=cfg.temporal_heads,
            dim_feedforward=cfg.temporal_ff_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(layer, num_layers=cfg.temporal_layers)
        self.decoder = nn.GRU(
            input_size=cfg.temporal_dim + cfg.token_dim,
            hidden_size=cfg.decoder_hidden_dim,
            batch_first=True,
        )
        self.path_query = nn.Linear(cfg.decoder_hidden_dim + cfg.temporal_dim, cfg.token_dim, bias=False)
        self.path_key = nn.Linear(cfg.token_dim, cfg.token_dim, bias=False)
        self.corner_head = (
            nn.Sequential(
                nn.Linear(cfg.decoder_hidden_dim + cfg.temporal_dim, cfg.temporal_dim // 2),
                nn.GELU(),
                nn.Linear(cfg.temporal_dim // 2, 1),
            )
            if cfg.physical_path_transition else None
        )
        self.transition_score = nn.Sequential(
            nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.physical_transition = (
            PhysicalPathTransition(cfg) if cfg.physical_path_transition else None
        )
        self.local_logit_scale = nn.Parameter(torch.tensor(1.0))
        self.refinement_head = nn.Sequential(
            nn.Linear(cfg.decoder_hidden_dim + cfg.temporal_dim + cfg.token_dim, cfg.temporal_dim),
            nn.GELU(),
            nn.Linear(cfg.temporal_dim, 1),
        )

    def _position_encoding(self, md: Tensor) -> Tensor:
        origin = md[:, :1]
        span = (md[:, -1:] - origin).clamp_min(1.0)
        coordinate = 2.0 * (md - origin) / span - 1.0
        features = [coordinate]
        for frequency in (1.0, 2.0, 4.0, 8.0):
            features.extend(
                [torch.sin(math.pi * frequency * coordinate), torch.cos(math.pi * frequency * coordinate)]
            )
        return self.md_position(torch.stack(features, dim=-1))

    def encode(
        self,
        horizontal_embedding: Tensor,
        typewell_embedding: Tensor,
        rate_logits: Tensor,
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        trajectory_xy: Tensor | None = None,
    ) -> dict[str, Tensor]:
        tokens, evidence, expected_rate = self.candidate_encoder(
            horizontal_embedding,
            typewell_embedding,
            rate_logits,
            local_logits,
            candidate_tvt,
            candidate_rates,
            candidate_valid,
        )
        if self.physical_attention is not None:
            if trajectory_xy is None:
                raise ValueError("trajectory_xy is required by physical candidate attention")
            tokens = self.physical_attention(
                tokens,
                candidate_tvt,
                candidate_rates,
                candidate_valid,
                md,
                trajectory_xy,
            )
            evidence = self.candidate_encoder.pool_tokens(tokens, candidate_valid)
        temporal = self.temporal_encoder(evidence + self._position_encoding(md))
        return {
            "tokens": tokens,
            "temporal": temporal,
            "expected_rate": expected_rate,
            "md": md,
        }

    def teacher_forced(
        self,
        encoded: dict[str, Tensor],
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        teacher_index: Tensor,
        trajectory_xy: Tensor | None = None,
    ) -> dict[str, Tensor]:
        tokens = encoded["tokens"]
        temporal = encoded["temporal"]
        selected_token = _gather_candidates(tokens, teacher_index)
        selected_tvt = _gather_candidates(candidate_tvt, teacher_index)
        previous_token = torch.zeros_like(selected_token)
        previous_token[:, 1:] = selected_token[:, :-1]
        decoder_input = torch.cat([temporal, previous_token], dim=-1)
        hidden, _ = self.decoder(decoder_input)
        corner_logits = (
            self.corner_head(torch.cat([hidden, temporal], dim=-1)).squeeze(-1)
            if self.corner_head is not None else hidden.new_zeros(hidden.shape[:2])
        )
        query = self.path_query(torch.cat([hidden, temporal], dim=-1))
        key = self.path_key(tokens)
        score = torch.einsum("bnd,bnkd->bnk", query, key) / math.sqrt(tokens.shape[-1])
        previous_tvt = selected_tvt.clone()
        previous_tvt[:, 1:] = selected_tvt[:, :-1]
        if self.physical_transition is None:
            delta = (candidate_tvt - previous_tvt[:, :, None]) / 25.0
            transition = self.transition_score(torch.stack([delta, delta.abs()], dim=-1)).squeeze(-1)
        else:
            if trajectory_xy is None:
                raise ValueError("trajectory_xy is required by physical path transitions")
            selected_rates = _gather_candidates(candidate_rates, teacher_index)
            previous_rates = selected_rates.clone()
            previous_rates[:, 1:] = selected_rates[:, :-1]
            delta_md = torch.zeros_like(md)
            delta_md[:, 1:] = md[:, 1:] - md[:, :-1]
            delta_xy = torch.zeros_like(trajectory_xy)
            delta_xy[:, 1:] = trajectory_xy[:, 1:] - trajectory_xy[:, :-1]
            realized_slope = torch.zeros_like(selected_tvt)
            realized_slope[:, 1:] = (
                (selected_tvt[:, 1:] - selected_tvt[:, :-1])
                / delta_md[:, 1:].clamp_min(1.0e-4)
            )
            previous_slope = torch.zeros_like(selected_tvt)
            previous_slope[:, 2:] = realized_slope[:, 1:-1]
            slope_valid = torch.zeros_like(selected_tvt, dtype=torch.bool)
            slope_valid[:, 2:] = True
            transition = self.physical_transition(
                candidate_tvt, previous_tvt, previous_rates, previous_slope,
                slope_valid, corner_logits, delta_md, delta_xy,
            )
        transition[:, 0] = 0.0
        logits = score + self.local_logit_scale * local_logits + transition
        logits = logits.masked_fill(~candidate_valid, -1.0e4)
        refinement_input = torch.cat(
            [
                hidden[:, :, None, :].expand(-1, -1, tokens.shape[2], -1),
                temporal[:, :, None, :].expand(-1, -1, tokens.shape[2], -1),
                tokens,
            ],
            dim=-1,
        )
        fine_offset = self.config.max_refinement_ft * torch.tanh(
            self.refinement_head(refinement_input).squeeze(-1)
        )
        result = {
            "logits": logits,
            "fine_offset": fine_offset,
            "hidden": hidden,
            **encoded,
        }
        if self.corner_head is not None:
            result["corner_logits"] = corner_logits
        return result

    def forward(
        self,
        horizontal_embedding: Tensor,
        typewell_embedding: Tensor,
        rate_logits: Tensor,
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        teacher_index: Tensor,
        trajectory_xy: Tensor | None = None,
    ) -> dict[str, Tensor]:
        encoded = self.encode(
            horizontal_embedding,
            typewell_embedding,
            rate_logits,
            local_logits,
            candidate_tvt,
            candidate_rates,
            candidate_valid,
            md,
            trajectory_xy,
        )
        return self.teacher_forced(
            encoded, local_logits, candidate_tvt, candidate_rates, candidate_valid,
            md, teacher_index, trajectory_xy,
        )

    def scheduled_forward(
        self,
        horizontal_embedding: Tensor,
        typewell_embedding: Tensor,
        rate_logits: Tensor,
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        teacher_index: Tensor,
        visible_mask: Tensor,
        teacher_probability: float,
        trajectory_xy: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Autoregressive training with detached scheduled candidate choices."""
        encoded = self.encode(
            horizontal_embedding,
            typewell_embedding,
            rate_logits,
            local_logits,
            candidate_tvt,
            candidate_rates,
            candidate_valid,
            md,
            trajectory_xy,
        )
        tokens = encoded["tokens"]
        temporal = encoded["temporal"]
        batch, steps, candidates, _ = tokens.shape
        hidden = tokens.new_zeros(batch, self.config.decoder_hidden_dim)
        previous_token = tokens.new_zeros(batch, self.config.token_dim)
        previous_tvt = candidate_tvt.new_zeros(batch)
        previous_rates = candidate_rates.new_zeros(batch, candidate_rates.shape[-1])
        previous_slope = candidate_tvt.new_zeros(batch)
        slope_valid = torch.zeros(batch, device=tokens.device, dtype=torch.bool)
        logits_parts = []
        fine_parts = []
        expected_tvt_parts = []
        previous_tvt_parts = []
        corner_parts = []
        for step in range(steps):
            hidden = self._gru_step(
                torch.cat([temporal[:, step], previous_token], dim=-1), hidden
            )
            query = self.path_query(torch.cat([hidden, temporal[:, step]], dim=-1))
            corner_logit = (
                self.corner_head(torch.cat([hidden, temporal[:, step]], dim=-1)).squeeze(-1)
                if self.corner_head is not None else hidden.new_zeros(batch)
            )
            key = self.path_key(tokens[:, step])
            score = torch.einsum("bd,bkd->bk", query, key) / math.sqrt(tokens.shape[-1])
            if self.physical_transition is None:
                delta = (candidate_tvt[:, step] - previous_tvt[:, None]) / 25.0
                transition = self.transition_score(
                    torch.stack([delta, delta.abs()], dim=-1)
                ).squeeze(-1)
            else:
                if trajectory_xy is None:
                    raise ValueError("trajectory_xy is required by physical path transitions")
                delta_md = torch.zeros_like(previous_tvt) if step == 0 else md[:, step] - md[:, step - 1]
                delta_xy = torch.zeros_like(trajectory_xy[:, step]) if step == 0 else trajectory_xy[:, step] - trajectory_xy[:, step - 1]
                transition = self.physical_transition(
                    candidate_tvt[:, step], previous_tvt, previous_rates,
                    previous_slope, slope_valid, corner_logit, delta_md, delta_xy,
                )
            if step == 0:
                transition.zero_()
            logits = score + self.local_logit_scale * local_logits[:, step] + transition
            logits = logits.masked_fill(~candidate_valid[:, step], -1.0e4)
            fine_input = torch.cat(
                [
                    hidden[:, None, :].expand(-1, candidates, -1),
                    temporal[:, step, None, :].expand(-1, candidates, -1),
                    tokens[:, step],
                ],
                dim=-1,
            )
            fine = self.config.max_refinement_ft * torch.tanh(
                self.refinement_head(fine_input).squeeze(-1)
            )
            probability = torch.softmax(logits.float(), dim=-1)
            expected_tvt = (probability * candidate_tvt[:, step].float()).sum(dim=-1)
            predicted_index = logits.detach().argmax(dim=-1)
            if teacher_probability >= 1.0:
                selected_index = teacher_index[:, step]
            elif teacher_probability <= 0.0:
                selected_index = predicted_index
            else:
                teacher_choice = torch.rand(batch, device=tokens.device) < teacher_probability
                teacher_choice |= visible_mask[:, step].bool()
                selected_index = torch.where(
                    teacher_choice, teacher_index[:, step], predicted_index
                )
            logits_parts.append(logits)
            fine_parts.append(fine)
            expected_tvt_parts.append(expected_tvt)
            previous_tvt_parts.append(previous_tvt)
            corner_parts.append(corner_logit)
            selected_tvt = _gather_candidates(
                candidate_tvt[:, step : step + 1], selected_index[:, None]
            )[:, 0]
            selected_rates = _gather_candidates(
                candidate_rates[:, step : step + 1], selected_index[:, None]
            )[:, 0]
            if step > 0:
                delta_md = (md[:, step] - md[:, step - 1]).clamp_min(1.0e-4)
                previous_slope = (selected_tvt - previous_tvt) / delta_md
                slope_valid = torch.ones_like(slope_valid)
            previous_token = _gather_candidates(
                tokens[:, step : step + 1], selected_index[:, None]
            )[:, 0]
            previous_tvt = selected_tvt
            previous_rates = selected_rates
        result = {
            "logits": torch.stack(logits_parts, dim=1),
            "fine_offset": torch.stack(fine_parts, dim=1),
            "rollout_expected_tvt": torch.stack(expected_tvt_parts, dim=1),
            "rollout_previous_tvt": torch.stack(previous_tvt_parts, dim=1),
            **encoded,
        }
        if self.corner_head is not None:
            result["corner_logits"] = torch.stack(corner_parts, dim=1)
        return result

    @torch.inference_mode()
    def beam_search(
        self,
        horizontal_embedding: Tensor,
        typewell_embedding: Tensor,
        rate_logits: Tensor,
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        known_index: Tensor,
        visible_mask: Tensor,
        trajectory_xy: Tensor | None = None,
        beam_width: int = 16,
    ) -> dict[str, Tensor]:
        encoded = self.encode(
            horizontal_embedding,
            typewell_embedding,
            rate_logits,
            local_logits,
            candidate_tvt,
            candidate_rates,
            candidate_valid,
            md,
            trajectory_xy,
        )
        paths = []
        scores = []
        for batch_index in range(candidate_tvt.shape[0]):
            path, score = self._beam_single(
                encoded["tokens"][batch_index],
                encoded["temporal"][batch_index],
                local_logits[batch_index],
                candidate_tvt[batch_index],
                candidate_rates[batch_index],
                candidate_valid[batch_index],
                md[batch_index],
                known_index[batch_index],
                visible_mask[batch_index],
                None if trajectory_xy is None else trajectory_xy[batch_index],
                beam_width,
            )
            paths.append(path)
            scores.append(score)
        path_index = torch.stack(paths)
        selected_tvt = _gather_candidates(candidate_tvt, path_index)
        teacher = self.teacher_forced(
            encoded, local_logits, candidate_tvt, candidate_rates, candidate_valid,
            md, path_index, trajectory_xy,
        )
        selected_offset = _gather_candidates(teacher["fine_offset"], path_index)
        result = {
            "path_index": path_index,
            "path_tvt": selected_tvt,
            "refined_tvt": selected_tvt + selected_offset,
            "path_score": torch.stack(scores),
        }
        if "corner_logits" in teacher:
            result["corner_probability"] = torch.sigmoid(teacher["corner_logits"].float())
        return result

    def _beam_single(
        self,
        tokens: Tensor,
        temporal: Tensor,
        local_logits: Tensor,
        candidate_tvt: Tensor,
        candidate_rates: Tensor,
        candidate_valid: Tensor,
        md: Tensor,
        known_index: Tensor,
        visible_mask: Tensor,
        trajectory_xy: Tensor | None,
        beam_width: int,
    ) -> tuple[Tensor, Tensor]:
        width = max(1, int(beam_width))
        hidden = tokens.new_zeros(1, self.config.decoder_hidden_dim)
        previous_token = tokens.new_zeros(1, self.config.token_dim)
        previous_tvt = candidate_tvt.new_zeros(1)
        previous_rates = candidate_rates.new_zeros(1, candidate_rates.shape[-1])
        previous_slope = candidate_tvt.new_zeros(1)
        slope_valid = torch.zeros(1, device=tokens.device, dtype=torch.bool)
        beam_score = candidate_tvt.new_zeros(1)
        paths = torch.empty((1, 0), device=tokens.device, dtype=torch.long)
        for step in range(tokens.shape[0]):
            evidence = temporal[step : step + 1].expand(hidden.shape[0], -1)
            hidden = self.decoder.cell(torch.cat([evidence, previous_token], dim=-1), hidden) if hasattr(self.decoder, "cell") else self._gru_step(torch.cat([evidence, previous_token], dim=-1), hidden)
            query = self.path_query(torch.cat([hidden, evidence], dim=-1))
            corner_logit = (
                self.corner_head(torch.cat([hidden, evidence], dim=-1)).squeeze(-1)
                if self.corner_head is not None else hidden.new_zeros(hidden.shape[0])
            )
            key = self.path_key(tokens[step])
            logits = query @ key.transpose(0, 1) / math.sqrt(tokens.shape[-1])
            if self.physical_transition is None:
                delta = (candidate_tvt[step][None, :] - previous_tvt[:, None]) / 25.0
                transition = self.transition_score(torch.stack([delta, delta.abs()], dim=-1)).squeeze(-1)
            else:
                if trajectory_xy is None:
                    raise ValueError("trajectory_xy is required by physical path transitions")
                delta_md = candidate_tvt.new_zeros(hidden.shape[0]) if step == 0 else (md[step] - md[step - 1]).expand(hidden.shape[0])
                delta_xy = candidate_tvt.new_zeros(hidden.shape[0], 2) if step == 0 else (trajectory_xy[step] - trajectory_xy[step - 1]).expand(hidden.shape[0], -1)
                transition = self.physical_transition(
                    candidate_tvt[step][None, :].expand(hidden.shape[0], -1),
                    previous_tvt, previous_rates, previous_slope, slope_valid,
                    corner_logit, delta_md, delta_xy,
                )
            if step == 0:
                transition.zero_()
            logits = logits + self.local_logit_scale * local_logits[step][None, :] + transition
            logits = logits.masked_fill(~candidate_valid[step][None, :], -1.0e4)
            if bool(visible_mask[step]):
                selected = known_index[step].reshape(1)
                parent = torch.zeros(1, device=tokens.device, dtype=torch.long)
                beam_score = beam_score[:1]
                hidden = hidden[:1]
                paths = paths[:1]
                previous_tvt = previous_tvt[:1]
                previous_rates = previous_rates[:1]
                previous_slope = previous_slope[:1]
                slope_valid = slope_valid[:1]
            else:
                total = beam_score[:, None] + F.log_softmax(logits.float(), dim=-1)
                keep = min(width, total.numel())
                beam_score, flat = torch.topk(total.flatten(), k=keep)
                parent = torch.div(flat, logits.shape[-1], rounding_mode="floor")
                selected = flat.remainder(logits.shape[-1])
                hidden = hidden[parent]
                paths = paths[parent]
                previous_tvt = previous_tvt[parent]
                previous_rates = previous_rates[parent]
                previous_slope = previous_slope[parent]
                slope_valid = slope_valid[parent]
            paths = torch.cat([paths, selected[:, None]], dim=1)
            selected_tvt = candidate_tvt[step, selected]
            if step > 0:
                realized_slope = (selected_tvt - previous_tvt) / (md[step] - md[step - 1]).clamp_min(1.0e-4)
                previous_slope = realized_slope
                slope_valid = torch.ones_like(slope_valid)
            previous_token = tokens[step, selected]
            previous_tvt = selected_tvt
            previous_rates = candidate_rates[step, selected]
        best = beam_score.argmax()
        return paths[best], beam_score[best]

    def _gru_step(self, inputs: Tensor, hidden: Tensor) -> Tensor:
        output, next_hidden = self.decoder(inputs[:, None, :], hidden[None, :, :])
        return next_hidden[0]


def contextual_path_objective(
    output: dict[str, Tensor],
    candidate_tvt: Tensor,
    target_tvt: Tensor,
    supervision_mask: Tensor,
    candidate_valid: Tensor,
    config: ContextualPathLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or ContextualPathLossConfig()
    logits = output["logits"].float()
    distance = (candidate_tvt.float() - target_tvt.float()[:, :, None]).abs()
    positive = (distance <= cfg.tolerance_ft) & candidate_valid
    supervised = supervision_mask.bool() & positive.any(dim=-1)
    log_probability = F.log_softmax(logits, dim=-1)
    positive_log_mass = torch.logsumexp(log_probability.masked_fill(~positive, -1.0e4), dim=-1)
    joint_loss = -(positive_log_mass * supervised).sum() / supervised.sum().clamp_min(1)

    probability = torch.softmax(logits, dim=-1)
    point_cost = F.huber_loss(
        candidate_tvt.float(),
        target_tvt.float()[:, :, None].expand_as(candidate_tvt),
        reduction="none",
        delta=cfg.point_huber_delta_ft,
    ) / cfg.point_huber_delta_ft
    point_row = (probability * point_cost).sum(dim=-1)
    point_loss = (point_row * supervised).sum() / supervised.sum().clamp_min(1)

    oracle_index = distance.masked_fill(~candidate_valid, float("inf")).argmin(dim=-1)
    oracle_tvt = _gather_candidates(candidate_tvt, oracle_index)
    oracle_offset = _gather_candidates(output["fine_offset"], oracle_index)
    fine_rows = supervised & ((oracle_tvt - target_tvt).abs() <= cfg.tolerance_ft)
    fine_cost = F.huber_loss(
        oracle_tvt.float() + oracle_offset.float(),
        target_tvt.float(),
        reduction="none",
        delta=1.0,
    )
    fine_loss = (fine_cost * fine_rows).sum() / fine_rows.sum().clamp_min(1)
    transition_loss = logits.new_zeros(())
    if "rollout_expected_tvt" in output:
        predicted_delta = output["rollout_expected_tvt"].float() - output["rollout_previous_tvt"].float()
        target_delta = target_tvt.float().clone()
        target_delta[:, 1:] = target_tvt.float()[:, 1:] - target_tvt.float()[:, :-1]
        transition_rows = supervision_mask.bool().clone()
        transition_rows[:, 0] = False
        transition_cost = F.huber_loss(
            predicted_delta,
            target_delta,
            reduction="none",
            delta=cfg.transition_huber_delta_ft,
        ) / cfg.transition_huber_delta_ft
        transition_loss = (
            transition_cost * transition_rows
        ).sum() / transition_rows.sum().clamp_min(1)
    corner_loss = logits.new_zeros(())
    if "corner_logits" in output:
        md = output["md"].float()
        target = target_tvt.float()
        delta_md = (md[:, 1:] - md[:, :-1]).clamp_min(1.0e-4)
        slope = torch.zeros_like(target)
        slope[:, 1:] = (target[:, 1:] - target[:, :-1]) / delta_md
        slope_change = torch.zeros_like(target)
        slope_change[:, 2:] = slope[:, 2:] - slope[:, 1:-1]
        corner_target = 1.0 - torch.exp(
            -slope_change.abs() / max(cfg.corner_slope_scale, 1.0e-6)
        )
        corner_rows = supervision_mask.bool().clone()
        corner_rows[:, :2] = False
        corner_cost = F.binary_cross_entropy_with_logits(
            output["corner_logits"].float(), corner_target, reduction="none"
        )
        corner_loss = (
            corner_cost * corner_rows
        ).sum() / corner_rows.sum().clamp_min(1)
    total = (
        joint_loss
        + cfg.point_weight * point_loss
        + cfg.fine_weight * fine_loss
        + cfg.transition_weight * transition_loss
        + cfg.corner_weight * corner_loss
    )
    with torch.no_grad():
        positive_mass = (probability * positive).sum(dim=-1)
        coverage = (positive.any(dim=-1) & supervision_mask.bool()).sum() / supervision_mask.sum().clamp_min(1)
    return total, {
        "joint_loss": joint_loss,
        "point_loss": point_loss,
        "fine_loss": fine_loss,
        "transition_loss": transition_loss,
        "corner_loss": corner_loss,
        "positive_mass": (positive_mass * supervised).sum() / supervised.sum().clamp_min(1),
        "positive_coverage": coverage.float(),
    }


__all__ = [
    "CandidateSetEncoder",
    "ContextualPathDecoder",
    "ContextualPathDecoderConfig",
    "ContextualPathLossConfig",
    "contextual_path_objective",
]
