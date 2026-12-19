'''Read GR_h through a bank of projected Typewell trajectory hypotheses.'''

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.geological_signal_encoder import GeologicalSignalEncoder


@dataclass(frozen=True)
class ContextualGRReaderConfig:
    hidden_channels: int = 96
    tcn_layers: int = 5
    dropout: float = 0.10
    attention_temperature: float = 0.75
    known_tvt_tolerance_ft: float = 1.0e-3
    state_tcn_layers: int = 4
    state_rate_scale_ft_per_ft: float = 0.35
    state_coordinate_scale_ft: float = 50.0
    detach_state_inputs: bool = True
    global_curve_temperature: float = 0.50
    projection_kernel_radii_ft: tuple[float, ...] = (0.0, 1.0, 2.5, 5.0)
    projection_window_radius_ft: float = 6.0
    projection_window_step_ft: float = 1.0


@dataclass(frozen=True)
class ContextualGRReaderLossConfig:
    readout_weight: float = 1.0
    derivative_weight: float = 0.25
    multiscale_weight: float = 0.25
    global_listwise_weight: float = 0.50
    local_alignment_weight: float = 0.10
    global_target_tau_ft: float = 2.0
    local_target_tau_ft: float = 2.0
    state_position_weight: float = 1.0
    state_slope_weight: float = 0.25
    state_curvature_weight: float = 0.05
    selected_projection_weight: float = 0.75
    selected_projection_derivative_weight: float = 0.25
    observation_readout_weight: float = 0.20
    projection_width_weight: float = 0.01
    projection_smooth_weight: float = 0.01


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, values: Tensor, mask: Tensor) -> Tensor:
        return (values + self.net(values)) * mask[:, None].to(values.dtype)


def _masked_softmax(logits: Tensor, mask: Tensor, dim: int) -> Tensor:
    masked = logits.masked_fill(~mask, -1.0e4)
    probability = torch.softmax(masked, dim=dim)
    return probability * mask.to(probability.dtype)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask.to(values.dtype)).sum() / mask.sum().clamp_min(1).to(values.dtype)


def _pool_same(values: Tensor, width: int) -> Tensor:
    if width <= 1:
        return values
    width = min(width | 1, values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1)
    if width <= 1:
        return values
    return F.avg_pool1d(F.pad(values, (width // 2, width // 2), mode='replicate'), width, stride=1)


class ContextualGRReader(nn.Module):
    '''GR_h is the query sequence; projected candidates are its read memory.'''

    def __init__(
        self,
        encoder: GeologicalSignalEncoder,
        config: ContextualGRReaderConfig | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config or ContextualGRReaderConfig()
        cfg = self.config
        embedding = encoder.config.embedding_channels
        levels = len(encoder.config.context_scales_ft)
        self.level_interactions = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(4 * embedding, cfg.hidden_channels, 1),
                nn.GELU(),
                nn.Conv1d(cfg.hidden_channels, cfg.hidden_channels, 5, padding=2, groups=cfg.hidden_channels),
                nn.GELU(),
            )
            for _ in range(levels)
        )
        self.memory_fusion = nn.Sequential(
            nn.Conv1d(levels * cfg.hidden_channels, cfg.hidden_channels, 1),
            nn.GroupNorm(1, cfg.hidden_channels),
            nn.GELU(),
        )
        self.history_stem = nn.Sequential(
            nn.Conv1d(embedding + 1, cfg.hidden_channels, 1),
            nn.GELU(),
        )
        self.history_tcn = nn.ModuleList(
            _ResidualBlock(cfg.hidden_channels, 2 ** layer, cfg.dropout)
            for layer in range(cfg.tcn_layers)
        )
        self.query = nn.Conv1d(cfg.hidden_channels, cfg.hidden_channels, 1)
        self.key = nn.Conv1d(cfg.hidden_channels, cfg.hidden_channels, 1)
        self.value = nn.Conv1d(cfg.hidden_channels, cfg.hidden_channels, 1)
        self.local_logit = nn.Conv1d(cfg.hidden_channels, 1, 1)
        self.reader_stem = nn.Sequential(
            nn.Conv1d(2 * cfg.hidden_channels + 1, cfg.hidden_channels, 1),
            nn.GELU(),
        )
        self.reader_tcn = nn.ModuleList(
            _ResidualBlock(cfg.hidden_channels, 2 ** layer, cfg.dropout)
            for layer in range(cfg.tcn_layers)
        )
        self.refine_query = nn.Conv1d(cfg.hidden_channels, cfg.hidden_channels, 1)
        self.refine_key = nn.Conv1d(cfg.hidden_channels, cfg.hidden_channels, 1)
        self.refine_logit = nn.Conv1d(cfg.hidden_channels, 1, 1)
        # Candidate paths are read memory, never a categorical state that can
        # switch at each MD. The decoder integrates a continuous TVT rate.
        self.state_stem = nn.Sequential(
            nn.Conv1d(cfg.hidden_channels + 3, cfg.hidden_channels, 1),
            nn.GELU(),
        )
        self.state_tcn = nn.ModuleList(
            _ResidualBlock(cfg.hidden_channels, 2 ** layer, cfg.dropout)
            for layer in range(cfg.state_tcn_layers)
        )
        self.state_rate = nn.Conv1d(cfg.hidden_channels, 1, 1)
        radii = torch.as_tensor(cfg.projection_kernel_radii_ft, dtype=torch.float32)
        offsets = torch.arange(
            -float(cfg.projection_window_radius_ft),
            float(cfg.projection_window_radius_ft) + 0.5 * float(cfg.projection_window_step_ft),
            float(cfg.projection_window_step_ft),
            dtype=torch.float32,
        )
        kernels = []
        for radius in radii:
            if float(radius) <= 1.0e-6:
                kernel = torch.zeros_like(offsets)
                kernel[offsets.abs().argmin()] = 1.0
            else:
                kernel = torch.exp(-0.5 * (offsets / radius).square())
                kernel = kernel / kernel.sum().clamp_min(1.0e-8)
            kernels.append(kernel)
        self.register_buffer('projection_offsets_ft', offsets, persistent=False)
        self.register_buffer('projection_kernels', torch.stack(kernels), persistent=False)
        self.register_buffer('projection_radii_ft', radii, persistent=False)
        self.projection_controller = nn.Sequential(
            nn.Conv1d(cfg.hidden_channels + 1, cfg.hidden_channels, 1),
            nn.GELU(),
            nn.Conv1d(cfg.hidden_channels, len(radii), 1),
        )

    def _prediction_mask(self, candidate_tvt: Tensor, mask: Tensor, candidate_valid: Tensor) -> Tensor:
        finite_tvt = torch.nan_to_num(candidate_tvt, nan=0.0)
        upper = finite_tvt.masked_fill(~candidate_valid[:, :, None], -float('inf')).amax(dim=1)
        lower = finite_tvt.masked_fill(~candidate_valid[:, :, None], float('inf')).amin(dim=1)
        spread = torch.nan_to_num(upper - lower, nan=0.0, posinf=0.0, neginf=0.0)
        diverged = spread > float(self.config.known_tvt_tolerance_ft)
        return (diverged.cumsum(dim=1) > 0) & mask

    @staticmethod
    def _last_known_index(known_mask: Tensor) -> Tensor:
        indices = torch.arange(known_mask.shape[1], device=known_mask.device)[None]
        return (indices * known_mask.long()).amax(dim=1)

    def _decode_continuous_state(
        self,
        reader: Tensor,
        probability: Tensor,
        candidate_tvt: Tensor,
        candidate_valid: Tensor,
        known_mask: Tensor,
        mask: Tensor,
        md: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        valid = candidate_valid[:, :, None] & mask[:, None]
        safe_tvt = torch.nan_to_num(candidate_tvt.float())
        state_probability = probability.detach() if self.config.detach_state_inputs else probability
        local_reference = (state_probability * safe_tvt).sum(dim=1)
        local_variance = (
            state_probability * (safe_tvt - local_reference[:, None]).square()
        ).sum(dim=1)
        local_dispersion = local_variance.clamp_min(0.0).sqrt()

        known_tvt = (
            safe_tvt * valid.to(safe_tvt.dtype)
        ).sum(dim=1) / valid.sum(dim=1).clamp_min(1).to(safe_tvt.dtype)
        anchor_index = self._last_known_index(known_mask)
        anchor_tvt = known_tvt.gather(1, anchor_index[:, None])
        relative_reference = (
            local_reference - anchor_tvt
        ) / max(float(self.config.state_coordinate_scale_ft), 1.0)
        relative_dispersion = local_dispersion / max(float(self.config.state_coordinate_scale_ft), 1.0)
        state_input = torch.cat(
            [
                reader.detach() if self.config.detach_state_inputs else reader,
                relative_reference[:, None],
                relative_dispersion[:, None],
                known_mask[:, None].to(reader.dtype),
            ],
            dim=1,
        )
        state_features = self.state_stem(state_input)
        for block in self.state_tcn:
            state_features = block(state_features, mask)
        rate = torch.tanh(self.state_rate(state_features)[:, 0])
        rate = rate * float(self.config.state_rate_scale_ft_per_ft)
        delta_md = (md[:, 1:] - md[:, :-1]).clamp_min(0.0)
        increments = torch.cat([torch.zeros_like(rate[:, :1]), rate[:, 1:] * delta_md], dim=1)
        cumulative = increments.cumsum(dim=1)
        anchor_cumulative = cumulative.gather(1, anchor_index[:, None])
        state_tvt = anchor_tvt + cumulative - anchor_cumulative
        state_tvt = torch.where(known_mask, known_tvt, state_tvt)
        return state_tvt, rate, local_reference, local_dispersion

    @staticmethod
    def _sample_typewell(
        typewell_tvt: Tensor,
        typewell_gr: Tensor,
        typewell_mask: Tensor,
        query_tvt: Tensor,
    ) -> tuple[Tensor, Tensor]:
        '''Vectorized linear reads on padded, sorted Typewell grids.'''
        batch, _, length, offsets = query_tvt.shape
        last_index = typewell_mask.long().sum(dim=1).sub(1).clamp_min(1)
        lower_bound = typewell_tvt[:, :1]
        upper_bound = typewell_tvt.gather(1, last_index[:, None])
        flat_query = query_tvt.reshape(batch, -1)
        valid = (flat_query >= lower_bound) & (flat_query <= upper_bound)
        right = torch.searchsorted(typewell_tvt.contiguous(), flat_query, right=False)
        right = right.clamp_min(1)
        right = torch.minimum(right, last_index[:, None])
        left = right - 1
        left_tvt = typewell_tvt.gather(1, left)
        right_tvt = typewell_tvt.gather(1, right)
        left_gr = typewell_gr.gather(1, left)
        right_gr = typewell_gr.gather(1, right)
        fraction = (flat_query - left_tvt) / (right_tvt - left_tvt).clamp_min(1.0e-6)
        values = left_gr + fraction * (right_gr - left_gr)
        return values.reshape(batch, -1, length, offsets), valid.reshape(batch, -1, length, offsets)

    def _project_typewell(
        self,
        history: Tensor,
        horizontal: Tensor,
        candidates: Tensor,
        candidate_tvt: Tensor,
        candidate_mask: Tensor,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        '''Shared local Typewell projection for every trajectory at each MD.'''
        if not all(key in batch for key in ('typewell_tvt', 'typewell_gr', 'typewell_mask')):
            fallback = candidates[:, :, 0]
            weights = fallback.new_zeros(history.shape[0], self.projection_kernels.shape[0], history.shape[-1])
            weights[:, 0] = 1.0
            return fallback, weights, fallback.new_zeros(())
        controller_input = torch.cat([history, horizontal[:, :1]], dim=1)
        mixture = torch.softmax(self.projection_controller(controller_input), dim=1)
        query = candidate_tvt[:, :, :, None] + self.projection_offsets_ft[None, None, None]
        sampled, sample_valid = self._sample_typewell(
            batch['typewell_tvt'].float(),
            batch['typewell_gr'].float(),
            batch['typewell_mask'].bool(),
            query,
        )
        kernel = torch.einsum('bql,qo->blo', mixture, self.projection_kernels)
        valid = sample_valid & candidate_mask[:, :, :, None]
        effective = kernel[:, None] * valid.to(kernel.dtype)
        effective = effective / effective.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        projected = (effective * sampled).sum(dim=-1)
        fallback = candidates[:, :, 0]
        has_support = valid.any(dim=-1)
        projected = torch.where(has_support, projected, fallback)
        expected_radius = (mixture * self.projection_radii_ft[None, :, None]).sum(dim=1)
        smoothness = (mixture[:, :, 1:] - mixture[:, :, :-1]).abs().mean()
        return projected, mixture, expected_radius.mean() + smoothness

    def state_parameters(self):
        yield from self.state_stem.parameters()
        yield from self.state_tcn.parameters()
        yield from self.state_rate.parameters()

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        horizontal = batch['horizontal']
        candidates = batch['candidates']
        mask = batch['mask'].bool()
        candidate_mask = batch['candidate_mask'].bool()
        candidate_tvt = batch['candidate_tvt']
        candidate_valid = batch.get('candidate_valid', candidate_mask.any(dim=-1)).bool()
        if horizontal.ndim != 3 or candidates.ndim != 4:
            raise ValueError('horizontal must be [B,2,L] and candidates [B,K,2,L]')
        batch_size, candidate_count, channels, length = candidates.shape
        if horizontal.shape != (batch_size, channels, length):
            raise ValueError('horizontal and candidates must share B, C, L')
        common = candidate_mask & mask[:, None] & candidate_valid[:, :, None]
        prediction_mask = self._prediction_mask(candidate_tvt, mask, candidate_valid)
        known_channel = (~prediction_mask).to(horizontal.dtype)[:, None]

        horizontal_output = self.encoder.encode_horizontal(horizontal, mask)
        horizontal_final = horizontal_output['final']
        history = self.history_stem(torch.cat([horizontal_final, known_channel], dim=1))
        for block in self.history_tcn:
            history = block(history, mask)
        projected_gr, projection_mixture, projection_regularizer = self._project_typewell(
            history,
            horizontal,
            candidates,
            candidate_tvt,
            common,
            batch,
        )
        projected_candidates = torch.stack(
            [projected_gr, common.to(projected_gr.dtype)],
            dim=2,
        )
        flat_candidates = projected_candidates.reshape(batch_size * candidate_count, channels, length)
        flat_common = common.reshape(batch_size * candidate_count, length)
        candidate_output = self.encoder.encode_typewell(flat_candidates, flat_common)
        horizontal_levels = horizontal_output['levels']
        candidate_levels = candidate_output['levels']
        interactions: list[Tensor] = []
        for horizontal_level, candidate_level, head in zip(
            horizontal_levels, candidate_levels, self.level_interactions
        ):
            h = horizontal_level[:, None].expand(-1, candidate_count, -1, -1)
            t = candidate_level.reshape(batch_size, candidate_count, -1, length)
            pair = torch.cat([h, t, (h - t).abs(), h * t], dim=2)
            interactions.append(head(pair.reshape(batch_size * candidate_count, -1, length)))
        memory = self.memory_fusion(torch.cat(interactions, dim=1))
        memory = memory * flat_common[:, None].to(memory.dtype)
        memory = memory.reshape(batch_size, candidate_count, -1, length)

        query = self.query(history)[:, None]
        memory_flat = memory.reshape(batch_size * candidate_count, -1, length)
        key = self.key(memory_flat).reshape(batch_size, candidate_count, -1, length)
        value = self.value(memory_flat).reshape(batch_size, candidate_count, -1, length)
        scale = key.shape[2] ** -0.5
        initial_logits = (query * key).sum(dim=2) * scale
        initial_logits = initial_logits + self.local_logit(memory_flat).reshape(batch_size, candidate_count, length)[:, :, :]
        initial_probability = _masked_softmax(
            initial_logits / max(float(self.config.attention_temperature), 1.0e-4), common, dim=1
        )
        read_memory = (initial_probability[:, :, None] * value).sum(dim=1)
        reader = self.reader_stem(torch.cat([history, read_memory, known_channel], dim=1))
        for block in self.reader_tcn:
            reader = block(reader, mask)
        refined_query = self.refine_query(reader)[:, None]
        refined_key = self.refine_key(memory_flat).reshape(batch_size, candidate_count, -1, length)
        logits = initial_logits + (refined_query * refined_key).sum(dim=2) * scale
        logits = logits + self.refine_logit(memory_flat).reshape(batch_size, candidate_count, length)
        probability = _masked_softmax(
            logits / max(float(self.config.attention_temperature), 1.0e-4), common, dim=1
        )
        reconstructed_gr = (probability * projected_gr).sum(dim=1)
        known_mask = ~prediction_mask & mask
        state_tvt, state_rate, local_reference_tvt, local_dispersion_ft = self._decode_continuous_state(
            reader,
            probability,
            candidate_tvt,
            candidate_valid,
            known_mask,
            mask,
            batch['md'].float(),
        )
        evidence_mask = common & prediction_mask[:, None]
        log_probability = probability.clamp_min(1.0e-8).log()
        curve_score = (
            (log_probability * evidence_mask.to(log_probability.dtype)).sum(dim=-1)
            / evidence_mask.sum(dim=-1).clamp_min(1).to(log_probability.dtype)
        )
        curve_score = curve_score.masked_fill(~candidate_valid, -1.0e4)
        curve_probability = _masked_softmax(
            curve_score / max(float(self.config.global_curve_temperature), 1.0e-4),
            candidate_valid,
            dim=1,
        )
        selected_gr = (curve_probability[:, :, None] * projected_gr).sum(dim=1)
        return {
            'probability': probability,
            'initial_probability': initial_probability,
            'reconstructed_gr': reconstructed_gr,
            'curve_score': curve_score,
            'curve_probability': curve_probability,
            'selected_gr': selected_gr,
            'candidate_clean_gr': projected_gr,
            'projection_mixture': projection_mixture,
            'projection_regularizer': projection_regularizer,
            'prediction_mask': prediction_mask,
            'known_mask': known_mask,
            'logits': logits,
            'continuous_tvt': state_tvt,
            'continuous_rate': state_rate,
            'local_reference_tvt': local_reference_tvt,
            'local_dispersion_ft': local_dispersion_ft,
        }


def contextual_gr_reader_loss(
    output: dict[str, Tensor],
    batch: dict[str, Tensor],
    config: ContextualGRReaderLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    '''Supervise GR reading first; TVT labels only regularize the interpretation.'''
    cfg = config or ContextualGRReaderLossConfig()
    observed = batch['horizontal'][:, 0].float()
    observed_mask = batch['mask'].bool()
    prediction_mask = output['prediction_mask'].bool() & observed_mask
    reconstruction = output['reconstructed_gr'].float()
    score = output['curve_score'].float()
    error = batch['candidate_error_ft'].float()
    candidate_valid = batch.get('candidate_valid', torch.isfinite(error)).bool() & torch.isfinite(error)
    masked_error = error.masked_fill(~candidate_valid, float('inf'))
    masked_score = score.masked_fill(~candidate_valid, -1.0e4)
    global_target = torch.softmax(
        (-masked_error / max(float(cfg.global_target_tau_ft), 1.0e-4)).masked_fill(~candidate_valid, -1.0e4),
        dim=1,
    )
    global_listwise = -(
        global_target * torch.log_softmax(masked_score, dim=1)
    ).sum(dim=1).mean()
    oracle_index = masked_error.argmin(dim=1)
    projected_gr = output['candidate_clean_gr'].float()
    oracle_gr = projected_gr.gather(
        1,
        oracle_index[:, None, None].expand(-1, 1, projected_gr.shape[-1]),
    )[:, 0]
    readout = _masked_mean(
        F.smooth_l1_loss(reconstruction, oracle_gr, reduction='none', beta=0.10),
        prediction_mask,
    )
    observation_readout = _masked_mean(
        F.smooth_l1_loss(reconstruction, observed, reduction='none', beta=0.10),
        prediction_mask,
    )
    derivative_mask = prediction_mask[:, 1:] & prediction_mask[:, :-1]
    derivative = _masked_mean(
        F.smooth_l1_loss(
            reconstruction[:, 1:] - reconstruction[:, :-1],
            oracle_gr[:, 1:] - oracle_gr[:, :-1],
            reduction='none',
            beta=0.10,
        ),
        derivative_mask,
    )
    multiscale = observed.new_zeros(())
    for width in (5, 17, 33):
        pred_smooth = _pool_same(reconstruction[:, None], width)[:, 0]
        oracle_smooth = _pool_same(oracle_gr[:, None], width)[:, 0]
        multiscale = multiscale + _masked_mean(
            F.smooth_l1_loss(pred_smooth, oracle_smooth, reduction='none', beta=0.10),
            prediction_mask,
        )
    multiscale = multiscale / 3.0
    selected_projection = _masked_mean(
        F.smooth_l1_loss(output['selected_gr'].float(), oracle_gr, reduction='none', beta=0.10),
        prediction_mask,
    )
    selected_projection_derivative = _masked_mean(
        F.smooth_l1_loss(
            output['selected_gr'].float()[:, 1:] - output['selected_gr'].float()[:, :-1],
            oracle_gr[:, 1:] - oracle_gr[:, :-1],
            reduction='none',
            beta=0.10,
        ),
        prediction_mask[:, 1:] & prediction_mask[:, :-1],
    )

    local_alignment = observed.new_zeros(())
    if 'true_tvt' in batch:
        true_tvt = batch['true_tvt'].float()
        local_error = (batch['candidate_tvt'].float() - true_tvt[:, None]).abs()
        local_error = local_error.masked_fill(~candidate_valid[:, :, None], float('inf'))
        local_target = torch.softmax(
            (-local_error / max(float(cfg.local_target_tau_ft), 1.0e-4)).masked_fill(
                ~candidate_valid[:, :, None], -1.0e4
            ),
            dim=1,
        )
        local_cross_entropy = -(
            local_target * output['probability'].clamp_min(1.0e-8).log()
        ).sum(dim=1)
        local_alignment = _masked_mean(local_cross_entropy, prediction_mask)

    state_position = observed.new_zeros(())
    state_slope = observed.new_zeros(())
    state_curvature = observed.new_zeros(())
    if 'true_tvt' in batch:
        true_tvt = batch['true_tvt'].float()
        state_tvt = output['continuous_tvt'].float()
        state_position = _masked_mean(
            F.smooth_l1_loss(state_tvt, true_tvt, reduction='none', beta=2.0),
            prediction_mask,
        )
        delta_md = (batch['md'][:, 1:] - batch['md'][:, :-1]).float().clamp_min(1.0e-3)
        true_rate = (true_tvt[:, 1:] - true_tvt[:, :-1]) / delta_md
        predicted_rate = (state_tvt[:, 1:] - state_tvt[:, :-1]) / delta_md
        slope_mask = prediction_mask[:, 1:] & prediction_mask[:, :-1]
        state_slope = _masked_mean(
            F.smooth_l1_loss(predicted_rate, true_rate, reduction='none', beta=0.02),
            slope_mask,
        )
        curvature_mask = slope_mask[:, 1:] & slope_mask[:, :-1]
        state_curvature = _masked_mean(
            F.smooth_l1_loss(
                predicted_rate[:, 1:] - predicted_rate[:, :-1],
                true_rate[:, 1:] - true_rate[:, :-1],
                reduction='none',
                beta=0.02,
            ),
            curvature_mask,
        )

    total = (
        float(cfg.readout_weight) * readout
        + float(cfg.derivative_weight) * derivative
        + float(cfg.multiscale_weight) * multiscale
        + float(cfg.global_listwise_weight) * global_listwise
        + float(cfg.local_alignment_weight) * local_alignment
        + float(cfg.state_position_weight) * state_position
        + float(cfg.state_slope_weight) * state_slope
        + float(cfg.state_curvature_weight) * state_curvature
        + float(cfg.selected_projection_weight) * selected_projection
        + float(cfg.selected_projection_derivative_weight) * selected_projection_derivative
        + float(cfg.observation_readout_weight) * observation_readout
        + (
            float(cfg.projection_width_weight)
            + float(cfg.projection_smooth_weight)
        ) * output['projection_regularizer']
    )
    selected = masked_score.argmax(dim=1)
    selected_error = masked_error.gather(1, selected[:, None])[:, 0]
    oracle_error = masked_error.min(dim=1).values
    return total, {
        'loss': total.detach(),
        'readout': readout.detach(),
        'observation_readout': observation_readout.detach(),
        'projection_regularizer': output['projection_regularizer'].detach(),
        'derivative': derivative.detach(),
        'multiscale': multiscale.detach(),
        'global_listwise': global_listwise.detach(),
        'selected_projection': selected_projection.detach(),
        'selected_projection_derivative': selected_projection_derivative.detach(),
        'local_alignment': local_alignment.detach(),
        'state_position': state_position.detach(),
        'state_slope': state_slope.detach(),
        'state_curvature': state_curvature.detach(),
        'selected_error_ft': selected_error.mean().detach(),
        'oracle_error_ft': oracle_error.mean().detach(),
        'prediction_fraction': prediction_mask.float().mean().detach(),
    }


__all__ = [
    'ContextualGRReader',
    'ContextualGRReaderConfig',
    'ContextualGRReaderLossConfig',
    'contextual_gr_reader_loss',
]
