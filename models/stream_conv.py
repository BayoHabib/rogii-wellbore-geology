"""Lightweight streaming convolutional histogram filter for Typewell alignment.

The model aligns a horizontal log sequence with a Typewell while preserving a
possibly multimodal belief over the Typewell TVT axis.

Why this implementation is lightweight
--------------------------------------
* It never materializes the full [B, Lh, Lt] evidence matrix.
* It computes one evidence row [B, Lt] at a time.
* It propagates the full belief with a small grouped Conv1d kernel.
* It uses depthwise-separable temporal blocks with a small latent dimension.
* It can compute training NLL online without storing the full belief sequence.

Core recursion
--------------
    prior_i = MarkovConv(posterior_{i-1})
    prior_i = (1-rho_i) * prior_i + rho_i * reset_i
    posterior_i(j) ∝ prior_i(j) * exp(gamma_i * evidence_i(j))

Important assumption
--------------------
The Typewell must be sampled on an approximately uniform TVT grid. This is the
condition that turns the local Markov transition into a convolution. Resample
the Typewell before calling the model when its TVT spacing is irregular.

Tensor conventions
------------------
horizontal_x: [B, Ch, Lh]
typewell_x:   [B, Ct, Lt]
horizontal_md:[Lh] or [B, Lh]
tvt_type:     [Lt] or [B, Lt]
type_mask:    [Lt] or [B, Lt]
anchor_tvt:   [B], [Lh], or [B, Lh]
geometry_shift_ft_per_md: [B], [Lh], or [B, Lh]
target_state_index: [B, Lh], optional integer target states
target_mask: [B, Lh], optional valid-target mask
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class StreamingHistogramFilterConfig:
    # Encoders
    h_in: int = 3
    t_in: int = 3
    hidden: int = 32
    kernel_size: int = 5
    dilations: tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.05
    max_groupnorm_groups: int = 8
    causal_horizontal: bool = True

    # Observation potential
    evidence_temperature: float = 0.15
    max_evidence_weight: float = 1.0
    evidence_gate_bias: float = -2.0
    use_contextual_fusion: bool = True
    fusion_hidden: int = 64
    fusion_chunk_size: int = 2048
    max_fusion_correction: float = 1.0

    # Drift-diffusion transition
    max_residual_shift_ft_per_md: float = 2.0
    min_diffusion_ft_per_sqrt_md: float = 0.25
    max_diffusion_ft_per_sqrt_md: float = 8.0
    min_step_sigma_ft: float = 0.05
    transition_half_width_bins: int = 32
    transition_n_sigma: float = 4.0

    # Uniform-grid validation
    tvt_uniformity_relative_tolerance: float = 0.08
    min_tvt_spacing_ft: float = 1.0e-4

    # Initialization / anchors
    init_sigma_ft: float = 8.0
    anchor_prior_weight: float = 0.0
    anchor_sigma_ft: float = 12.0

    # Rare recovery mixture
    max_reset_probability: float = 0.03
    reset_gate_bias: float = -5.0
    reset_sigma_ft: float = 40.0

    # Numerical
    invalid_logit: float = -1.0e4


def _valid_group_count(channels: int, max_groups: int) -> int:
    for groups in range(min(channels, max_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _expand_axis(
    tensor: torch.Tensor,
    batch_size: int,
    expected_length: int,
    name: str,
) -> torch.Tensor:
    if tensor.ndim == 1:
        if tensor.shape[0] != expected_length:
            raise ValueError(
                f"{name} has length {tensor.shape[0]}, expected {expected_length}."
            )
        tensor = tensor.unsqueeze(0).expand(batch_size, -1)
    elif tensor.ndim != 2:
        raise ValueError(f"{name} must have shape [L] or [B, L].")

    if tensor.shape != (batch_size, expected_length):
        raise ValueError(
            f"{name} has shape {tuple(tensor.shape)}, expected "
            f"({batch_size}, {expected_length})."
        )
    return tensor


def _expand_optional_sequence(
    tensor: torch.Tensor | None,
    batch_size: int,
    length: int,
    name: str,
) -> torch.Tensor | None:
    if tensor is None:
        return None

    if tensor.ndim == 1:
        if tensor.shape[0] == batch_size:
            return tensor[:, None].expand(-1, length)
        if tensor.shape[0] == length:
            return tensor[None, :].expand(batch_size, -1)
        raise ValueError(
            f"{name} shape {tuple(tensor.shape)} matches neither B={batch_size} "
            f"nor L={length}."
        )

    if tensor.ndim == 2 and tensor.shape == (batch_size, length):
        return tensor

    raise ValueError(f"{name} must have shape [B], [L], or [B, L].")


def _expand_type_mask(
    type_mask: torch.Tensor | None,
    batch_size: int,
    n_type: int,
    device: torch.device,
) -> torch.Tensor:
    if type_mask is None:
        mask = torch.ones(
            batch_size,
            n_type,
            dtype=torch.bool,
            device=device,
        )
    else:
        mask = _expand_axis(
            type_mask,
            batch_size=batch_size,
            expected_length=n_type,
            name="type_mask",
        ).to(device=device, dtype=torch.bool)

    if not bool(mask.any(dim=-1).all()):
        raise ValueError("Every batch item must contain at least one valid Typewell state.")
    return mask


def _gaussian_log_potential(
    center_tvt: torch.Tensor,
    tvt_type: torch.Tensor,
    sigma_ft: float | torch.Tensor,
) -> torch.Tensor:
    if center_tvt.ndim != 1:
        raise ValueError("center_tvt must have shape [B].")

    if torch.is_tensor(sigma_ft):
        sigma = sigma_ft.to(
            device=center_tvt.device,
            dtype=center_tvt.dtype,
        )
        if sigma.ndim == 0:
            sigma = sigma.expand_as(center_tvt)
        if sigma.shape != center_tvt.shape:
            raise ValueError("sigma_ft must be scalar or have shape [B].")
    else:
        sigma = torch.full_like(center_tvt, float(sigma_ft))

    sigma = sigma.clamp_min(1.0e-4)
    return -0.5 * (
        (tvt_type - center_tvt[:, None]) / sigma[:, None]
    ).square()


def expected_tvt_from_belief(
    belief: torch.Tensor,
    tvt_type: torch.Tensor,
) -> torch.Tensor:
    """Decode an expected TVT from [B, Lt] or [B, Lh, Lt] beliefs."""
    if belief.ndim == 2:
        if tvt_type.ndim == 1:
            tvt_type = tvt_type.unsqueeze(0).expand(belief.shape[0], -1)
        return torch.einsum("bk,bk->b", belief, tvt_type)

    if belief.ndim == 3:
        if tvt_type.ndim == 1:
            tvt_type = tvt_type.unsqueeze(0).expand(belief.shape[0], -1)
        return torch.einsum("blk,bk->bl", belief, tvt_type)

    raise ValueError("belief must have shape [B, Lt] or [B, Lh, Lt].")


class SharedDepthwiseSeparableBlock(nn.Module):
    """Shared lightweight TCN block with selectable causal padding."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        max_groups: int,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")

        self.kernel_size = kernel_size
        self.dilation = dilation

        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
            groups=channels,
            bias=False,
        )
        self.norm_depthwise = nn.GroupNorm(
            _valid_group_count(channels, max_groups),
            channels,
        )
        self.pointwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=1,
            bias=False,
        )
        self.norm_pointwise = nn.GroupNorm(
            _valid_group_count(channels, max_groups),
            channels,
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def _pad(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        total_padding = self.dilation * (self.kernel_size - 1)
        if causal:
            return F.pad(x, (total_padding, 0))
        left = total_padding // 2
        right = total_padding - left
        return F.pad(x, (left, right))

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        residual = x
        hidden = self.depthwise(self._pad(x, causal=causal))
        hidden = self.act(self.norm_depthwise(hidden))
        hidden = self.pointwise(hidden)
        hidden = self.drop(self.norm_pointwise(hidden))
        return self.act(residual + hidden)


class LightweightSharedLogEncoder(nn.Module):
    """Domain-specific stems followed by a shared lightweight backbone."""

    def __init__(self, cfg: StreamingHistogramFilterConfig) -> None:
        super().__init__()
        groups = _valid_group_count(cfg.hidden, cfg.max_groupnorm_groups)

        self.horizontal_stem = nn.Sequential(
            nn.Conv1d(cfg.h_in, cfg.hidden, kernel_size=1, bias=False),
            nn.GroupNorm(groups, cfg.hidden),
            nn.SiLU(),
        )
        self.typewell_stem = nn.Sequential(
            nn.Conv1d(cfg.t_in, cfg.hidden, kernel_size=1, bias=False),
            nn.GroupNorm(groups, cfg.hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                SharedDepthwiseSeparableBlock(
                    channels=cfg.hidden,
                    kernel_size=cfg.kernel_size,
                    dilation=dilation,
                    dropout=cfg.dropout,
                    max_groups=cfg.max_groupnorm_groups,
                )
                for dilation in cfg.dilations
            ]
        )
        self.horizontal_norm = nn.GroupNorm(groups, cfg.hidden)
        self.typewell_norm = nn.GroupNorm(groups, cfg.hidden)
        self.causal_horizontal = cfg.causal_horizontal

    def _run_backbone(
        self,
        hidden: torch.Tensor,
        causal: bool,
    ) -> torch.Tensor:
        for block in self.blocks:
            hidden = block(hidden, causal=causal)
        return hidden

    def encode_horizontal(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.horizontal_stem(x)
        hidden = self._run_backbone(
            hidden,
            causal=self.causal_horizontal,
        )
        hidden = self.horizontal_norm(hidden)
        return hidden.transpose(1, 2).contiguous()

    def encode_typewell(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.typewell_stem(x)
        hidden = self._run_backbone(hidden, causal=False)
        hidden = self.typewell_norm(hidden)
        return hidden.transpose(1, 2).contiguous()


class StreamingConvolutionalTypewellFilter(nn.Module):
    """Streaming histogram filter with a convolutional Markov transition."""

    N_RELIABILITY_FEATURES = 5

    def __init__(self, cfg: StreamingHistogramFilterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = LightweightSharedLogEncoder(cfg)

        self.query_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.key_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)

        transition_hidden = max(8, cfg.hidden // 2)
        self.transition_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden),
            nn.Linear(cfg.hidden, transition_hidden),
            nn.SiLU(),
            nn.Linear(transition_hidden, 2),
        )

        gate_input = cfg.hidden + self.N_RELIABILITY_FEATURES
        self.evidence_gate = nn.Linear(gate_input, 1)
        self.reset_gate = nn.Linear(gate_input, 1)

        fusion_input = cfg.hidden * 2 + self.N_RELIABILITY_FEATURES + 5
        fusion_hidden = max(8, int(cfg.fusion_hidden))
        self.posterior_fusion = nn.Sequential(
            nn.Linear(fusion_input, fusion_hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(fusion_hidden, 3),
        )

        nn.init.zeros_(self.evidence_gate.weight)
        nn.init.constant_(
            self.evidence_gate.bias,
            float(cfg.evidence_gate_bias),
        )
        nn.init.zeros_(self.reset_gate.weight)
        nn.init.constant_(
            self.reset_gate.bias,
            float(cfg.reset_gate_bias),
        )
        final_fusion = self.posterior_fusion[-1]
        if isinstance(final_fusion, nn.Linear):
            nn.init.zeros_(final_fusion.weight)
            nn.init.zeros_(final_fusion.bias)

    def _contextual_posterior_logits(
        self,
        prior: torch.Tensor,
        evidence_logits: torch.Tensor,
        typewell_embeddings: torch.Tensor,
        horizontal_state: torch.Tensor,
        reliability_features: torch.Tensor,
        evidence_weight: torch.Tensor,
        anchor_step: torch.Tensor | None,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse prior, evidence, and anchor with a conservative residual MLP."""
        log_prior = prior.clamp_min(1.0e-12).log()
        base_logits = log_prior + evidence_weight[:, None] * evidence_logits

        if anchor_step is None:
            anchor_logits = torch.zeros_like(base_logits)
            anchor_distance = torch.zeros_like(base_logits)
        else:
            anchor_logits = _gaussian_log_potential(
                center_tvt=anchor_step,
                tvt_type=tvt_type,
                sigma_ft=self.cfg.anchor_sigma_ft,
            )
            anchor_distance = (
                (tvt_type - anchor_step[:, None])
                / max(float(self.cfg.anchor_sigma_ft), 1.0e-4)
            ).clamp(-8.0, 8.0)
            if float(self.cfg.anchor_prior_weight) > 0.0:
                base_logits = base_logits + float(self.cfg.anchor_prior_weight) * anchor_logits

        if not self.cfg.use_contextual_fusion:
            return base_logits, {
                "fusion_correction": torch.zeros_like(base_logits),
                "prior_retention": torch.ones_like(base_logits),
                "evidence_gain": torch.ones_like(base_logits),
            }

        batch_size, n_type = prior.shape
        scalar_features = torch.stack(
            [
                log_prior.clamp(-40.0, 5.0),
                evidence_logits.clamp(-40.0, 40.0),
                anchor_logits.clamp(-40.0, 5.0),
                anchor_distance,
                evidence_weight[:, None].expand(-1, n_type),
            ],
            dim=-1,
        )

        chunk_size = int(self.cfg.fusion_chunk_size)
        if chunk_size <= 0:
            chunk_size = n_type
        raw_chunks = []
        for start in range(0, n_type, chunk_size):
            end = min(start + chunk_size, n_type)
            width = end - start
            h_context = horizontal_state[:, None, :].expand(-1, width, -1)
            reliability = reliability_features[:, None, :].expand(-1, width, -1)
            fusion_features = torch.cat(
                [
                    h_context,
                    typewell_embeddings[:, start:end, :],
                    reliability,
                    scalar_features[:, start:end, :],
                ],
                dim=-1,
            )
            raw_chunks.append(self.posterior_fusion(fusion_features))
        raw = torch.cat(raw_chunks, dim=1)
        prior_retention = 1.0 + 0.5 * torch.tanh(raw[..., 0])
        evidence_gain = 1.0 + 0.5 * torch.tanh(raw[..., 1])
        correction = float(self.cfg.max_fusion_correction) * torch.tanh(raw[..., 2])
        posterior_logits = (
            prior_retention * log_prior
            + evidence_gain * evidence_weight[:, None] * evidence_logits
            + correction
        )
        if anchor_step is not None and float(self.cfg.anchor_prior_weight) > 0.0:
            posterior_logits = posterior_logits + float(self.cfg.anchor_prior_weight) * anchor_logits

        posterior_logits = torch.where(type_mask, posterior_logits, torch.full_like(posterior_logits, float(self.cfg.invalid_logit)))
        return posterior_logits, {
            "fusion_correction": correction,
            "prior_retention": prior_retention,
            "evidence_gain": evidence_gain,
        }

    def _validate_uniform_tvt_grid(
        self,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return one representative positive TVT spacing per batch item."""
        differences = tvt_type[:, 1:] - tvt_type[:, :-1]
        valid = (
            type_mask[:, 1:]
            & type_mask[:, :-1]
            & (differences.abs() >= float(self.cfg.min_tvt_spacing_ft))
        )
        if not bool(valid.any(dim=-1).all()):
            bad = torch.nonzero(~valid.any(dim=-1), as_tuple=False).flatten()
            raise ValueError(
                "Could not infer TVT spacing for batch item(s): "
                + ", ".join(str(int(i)) for i in bad[:8].detach().cpu())
            )

        first_valid = valid.to(torch.int64).argmax(dim=-1)
        first_sign = torch.sign(differences.gather(1, first_valid[:, None])).squeeze(1)
        sign = torch.sign(differences)
        if not bool(((sign == first_sign[:, None]) | ~valid).all()):
            raise ValueError("tvt_type must be monotone within every valid Typewell.")

        absolute = differences.abs().masked_fill(~valid, float("nan"))
        spacing = torch.nanmedian(absolute, dim=-1).values
        relative_error = (
            (differences.abs() - spacing[:, None]).abs()
            / spacing[:, None].clamp_min(float(self.cfg.min_tvt_spacing_ft))
        ).masked_fill(~valid, -1.0)
        max_relative_error = relative_error.max(dim=-1).values

        if not bool((max_relative_error <= float(self.cfg.tvt_uniformity_relative_tolerance)).all()):
            bad = torch.nonzero(
                max_relative_error > float(self.cfg.tvt_uniformity_relative_tolerance),
                as_tuple=False,
            ).flatten()
            raise ValueError(
                "The Typewell TVT grid is too irregular for the convolutional "
                "transition. Resample it to a uniform TVT grid. Bad batch item(s): "
                + ", ".join(str(int(i)) for i in bad[:8].detach().cpu())
            )

        return spacing

    def _transition_parameters(
        self,
        horizontal_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.transition_head(horizontal_state)

        residual_shift_ft_per_md = torch.tanh(raw[:, 0]) * float(
            self.cfg.max_residual_shift_ft_per_md
        )

        diffusion01 = torch.sigmoid(raw[:, 1])
        diffusion_ft_per_sqrt_md = float(
            self.cfg.min_diffusion_ft_per_sqrt_md
        ) + diffusion01 * (
            float(self.cfg.max_diffusion_ft_per_sqrt_md)
            - float(self.cfg.min_diffusion_ft_per_sqrt_md)
        )
        return residual_shift_ft_per_md, diffusion_ft_per_sqrt_md

    def _build_transition_kernel(
        self,
        tvt_spacing_ft: torch.Tensor,
        delta_md: torch.Tensor,
        total_shift_ft_per_md: torch.Tensor,
        diffusion_ft_per_sqrt_md: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Build one small discrete displacement kernel per batch item."""
        half_width = int(self.cfg.transition_half_width_bins)
        offsets_bins = torch.arange(
            -half_width,
            half_width + 1,
            device=tvt_spacing_ft.device,
            dtype=tvt_spacing_ft.dtype,
        )

        expected_shift_ft = total_shift_ft_per_md * delta_md
        step_sigma_ft = (
            diffusion_ft_per_sqrt_md * delta_md.sqrt()
        ).clamp_min(float(self.cfg.min_step_sigma_ft))

        offsets_ft = tvt_spacing_ft[:, None] * offsets_bins[None, :]
        standardized = (
            offsets_ft - expected_shift_ft[:, None]
        ) / step_sigma_ft[:, None]

        kernel_logits = -0.5 * standardized.square()
        physical_support = standardized.abs() <= float(
            self.cfg.transition_n_sigma
        )

        # Guarantee one valid offset if the requested shift lies outside the
        # finite configured support.
        nearest = standardized.abs().argmin(dim=-1)
        physical_support.scatter_(1, nearest[:, None], True)

        kernel_logits = kernel_logits.masked_fill(
            ~physical_support,
            float(self.cfg.invalid_logit),
        )
        kernel = torch.softmax(kernel_logits, dim=-1)

        max_representable_shift = tvt_spacing_ft * float(half_width)
        support_saturated = (
            expected_shift_ft.abs()
            + float(self.cfg.transition_n_sigma) * step_sigma_ft
            > max_representable_shift
        )

        diagnostics = {
            "expected_shift_ft": expected_shift_ft,
            "step_sigma_ft": step_sigma_ft,
            "transition_support_saturated": support_saturated.to(
                tvt_spacing_ft.dtype
            ),
        }
        return kernel, diagnostics

    @staticmethod
    def _grouped_xcorr(
        signal: torch.Tensor,
        kernel: torch.Tensor,
    ) -> torch.Tensor:
        """Per-example 1D cross-correlation.

        signal: [B, L]
        kernel: [B, W]
        output: [B, L]
        """
        batch_size, _ = signal.shape
        width = kernel.shape[-1]
        padding = width // 2

        grouped_signal = signal.unsqueeze(0)
        grouped_kernel = kernel.unsqueeze(1)
        output = F.conv1d(
            grouped_signal,
            grouped_kernel,
            padding=padding,
            groups=batch_size,
        )
        return output.squeeze(0)

    def _propagate_belief(
        self,
        previous_belief: torch.Tensor,
        type_mask: torch.Tensor,
        transition_kernel: torch.Tensor,
    ) -> torch.Tensor:
        """Boundary-corrected Markov propagation by two Conv1d calls."""
        mask_float = type_mask.to(previous_belief.dtype)

        # c_k = sum_j mask_j K(j-k). This renormalizes the truncated kernel for
        # every previous state near a boundary or masked region.
        source_normalizer = self._grouped_xcorr(
            mask_float,
            transition_kernel,
        ).clamp_min(1.0e-12)

        normalized_source = (
            previous_belief * mask_float / source_normalizer
        )

        # Conv1d is cross-correlation. Flipping turns it into the desired
        # convolution sum_k b(k) K(j-k).
        prior = self._grouped_xcorr(
            normalized_source,
            transition_kernel.flip(-1),
        )
        prior = prior * mask_float
        return prior / prior.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)

    def _evidence_logits_step(
        self,
        horizontal_embedding_step: torch.Tensor,
        typewell_keys: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = F.normalize(
            self.query_proj(horizontal_embedding_step),
            dim=-1,
        )
        temperature = max(float(self.cfg.evidence_temperature), 1.0e-6)
        logits = torch.einsum("bd,bkd->bk", query, typewell_keys)
        logits = logits / temperature
        return logits.masked_fill(
            ~type_mask,
            float(self.cfg.invalid_logit),
        )

    def _reliability_features(
        self,
        prior: torch.Tensor,
        evidence_logits: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        prior = prior.clamp_min(1.0e-12)
        prior = prior / prior.sum(dim=-1, keepdim=True)

        evidence_log_probability = torch.log_softmax(
            evidence_logits,
            dim=-1,
        )
        evidence_probability = evidence_log_probability.exp()

        valid_count = type_mask.sum(dim=-1).clamp_min(2).to(prior.dtype)
        normalization = valid_count.log()

        prior_log = prior.log()
        prior_entropy = -(prior * prior_log).sum(dim=-1) / normalization
        evidence_entropy = -(
            evidence_probability * evidence_log_probability
        ).sum(dim=-1) / normalization

        top_count = min(2, evidence_probability.shape[-1])
        top_values = evidence_probability.topk(top_count, dim=-1).values
        if top_count == 1:
            evidence_margin = top_values[:, 0]
        else:
            evidence_margin = top_values[:, 0] - top_values[:, 1]

        mixture = 0.5 * (prior + evidence_probability)
        mixture_log = mixture.clamp_min(1.0e-12).log()
        js_divergence = 0.5 * (
            (prior * (prior_log - mixture_log)).sum(dim=-1)
            + (
                evidence_probability
                * (evidence_log_probability - mixture_log)
            ).sum(dim=-1)
        ) / math.log(2.0)

        overlap = (prior * evidence_probability).sum(dim=-1)

        features = torch.stack(
            [
                prior_entropy,
                evidence_entropy,
                evidence_margin,
                js_divergence,
                overlap,
            ],
            dim=-1,
        )
        diagnostics = {
            "prior_entropy": prior_entropy,
            "evidence_entropy": evidence_entropy,
            "evidence_margin": evidence_margin,
            "prior_evidence_js": js_divergence,
            "prior_evidence_overlap": overlap,
        }
        return features, diagnostics

    def _reset_distribution(
        self,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
        anchor_tvt_step: torch.Tensor | None,
    ) -> torch.Tensor:
        if anchor_tvt_step is None:
            reset_logits = torch.zeros_like(tvt_type)
        else:
            reset_logits = _gaussian_log_potential(
                center_tvt=anchor_tvt_step,
                tvt_type=tvt_type,
                sigma_ft=self.cfg.reset_sigma_ft,
            )

        reset_logits = reset_logits.masked_fill(
            ~type_mask,
            float(self.cfg.invalid_logit),
        )
        return torch.softmax(reset_logits, dim=-1)

    def _initial_belief(
        self,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
        anchor_tvt_step: torch.Tensor | None,
        initial_belief: torch.Tensor | None,
    ) -> torch.Tensor:
        if initial_belief is not None:
            if initial_belief.shape != tvt_type.shape:
                raise ValueError("initial_belief must have shape [B, Lt].")
            belief = initial_belief.to(
                device=tvt_type.device,
                dtype=tvt_type.dtype,
            ).clamp_min(0.0)
            belief = belief * type_mask.to(belief.dtype)
            return belief / belief.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-12)

        if anchor_tvt_step is None:
            logits = torch.zeros_like(tvt_type)
        else:
            logits = _gaussian_log_potential(
                center_tvt=anchor_tvt_step,
                tvt_type=tvt_type,
                sigma_ft=self.cfg.init_sigma_ft,
            )

        logits = logits.masked_fill(
            ~type_mask,
            float(self.cfg.invalid_logit),
        )
        return torch.softmax(logits, dim=-1)

    def forward(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        tvt_type: torch.Tensor,
        horizontal_md: torch.Tensor,
        type_mask: torch.Tensor | None = None,
        anchor_tvt: torch.Tensor | None = None,
        initial_belief: torch.Tensor | None = None,
        geometry_shift_ft_per_md: torch.Tensor | None = None,
        tvt_spacing_ft: torch.Tensor | None = None,
        target_state_index: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        return_belief_sequence: bool = False,
        return_evidence_sequence: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the streaming filter.

        By default, only the final [B, Lt] belief and scalar summaries over MD
        are retained. If targets are provided, state NLL is accumulated online.
        """
        if horizontal_x.ndim != 3 or typewell_x.ndim != 3:
            raise ValueError(
                "horizontal_x and typewell_x must have shape [B, C, L]."
            )

        batch_size, _, n_horizontal = horizontal_x.shape
        type_batch_size, _, n_type = typewell_x.shape
        if type_batch_size != batch_size:
            raise ValueError(
                "horizontal_x and typewell_x must share the same batch size."
            )

        device = horizontal_x.device
        dtype = horizontal_x.dtype

        horizontal_md = _expand_axis(
            horizontal_md,
            batch_size=batch_size,
            expected_length=n_horizontal,
            name="horizontal_md",
        ).to(device=device, dtype=dtype)

        tvt_type = _expand_axis(
            tvt_type,
            batch_size=batch_size,
            expected_length=n_type,
            name="tvt_type",
        ).to(device=device, dtype=dtype)

        type_mask = _expand_type_mask(
            type_mask,
            batch_size=batch_size,
            n_type=n_type,
            device=device,
        )

        anchor_sequence = _expand_optional_sequence(
            anchor_tvt,
            batch_size=batch_size,
            length=n_horizontal,
            name="anchor_tvt",
        )
        if anchor_sequence is not None:
            anchor_sequence = anchor_sequence.to(device=device, dtype=dtype)

        geometry_shift = _expand_optional_sequence(
            geometry_shift_ft_per_md,
            batch_size=batch_size,
            length=n_horizontal,
            name="geometry_shift_ft_per_md",
        )
        if geometry_shift is None:
            geometry_shift = torch.zeros(
                batch_size,
                n_horizontal,
                device=device,
                dtype=dtype,
            )
        else:
            geometry_shift = geometry_shift.to(device=device, dtype=dtype)

        if target_state_index is not None:
            if target_state_index.shape != (batch_size, n_horizontal):
                raise ValueError(
                    "target_state_index must have shape [B, Lh]."
                )
            target_state_index = target_state_index.to(
                device=device,
                dtype=torch.long,
            )
            if target_mask is None:
                target_mask = torch.ones(
                    batch_size,
                    n_horizontal,
                    device=device,
                    dtype=torch.bool,
                )
            else:
                if target_mask.shape != (batch_size, n_horizontal):
                    raise ValueError("target_mask must have shape [B, Lh].")
                target_mask = target_mask.to(device=device, dtype=torch.bool)

        if tvt_spacing_ft is None:
            tvt_spacing_ft = self._validate_uniform_tvt_grid(
                tvt_type,
                type_mask,
            ).to(device=device, dtype=dtype)
        else:
            tvt_spacing_ft = tvt_spacing_ft.to(device=device, dtype=dtype)
            if tvt_spacing_ft.ndim == 0:
                tvt_spacing_ft = tvt_spacing_ft.expand(batch_size)
            if tvt_spacing_ft.shape != (batch_size,):
                raise ValueError(
                    f"tvt_spacing_ft must have shape [B], got {tuple(tvt_spacing_ft.shape)}."
                )
            tvt_spacing_ft = tvt_spacing_ft.abs().clamp_min(float(self.cfg.min_tvt_spacing_ft))

        horizontal_embeddings = self.encoder.encode_horizontal(horizontal_x)
        typewell_embeddings = self.encoder.encode_typewell(typewell_x)
        typewell_keys = F.normalize(
            self.key_proj(typewell_embeddings),
            dim=-1,
        )

        initial_anchor = (
            anchor_sequence[:, 0]
            if anchor_sequence is not None
            else None
        )
        belief = self._initial_belief(
            tvt_type=tvt_type,
            type_mask=type_mask,
            anchor_tvt_step=initial_anchor,
            initial_belief=initial_belief,
        )

        expected_tvt_steps: list[torch.Tensor] = []
        map_state_steps: list[torch.Tensor] = []
        posterior_entropy_steps: list[torch.Tensor] = []
        posterior_peak_steps: list[torch.Tensor] = []
        evidence_weight_steps: list[torch.Tensor] = []
        reset_probability_steps: list[torch.Tensor] = []
        fusion_correction_steps: list[torch.Tensor] = []
        prior_retention_steps: list[torch.Tensor] = []
        evidence_gain_steps: list[torch.Tensor] = []
        residual_shift_steps: list[torch.Tensor] = []
        total_shift_steps: list[torch.Tensor] = []
        diffusion_steps: list[torch.Tensor] = []
        expected_shift_steps: list[torch.Tensor] = []
        step_sigma_steps: list[torch.Tensor] = []
        support_saturation_steps: list[torch.Tensor] = []
        prior_entropy_steps: list[torch.Tensor] = []
        evidence_entropy_steps: list[torch.Tensor] = []
        evidence_margin_steps: list[torch.Tensor] = []
        js_steps: list[torch.Tensor] = []
        overlap_steps: list[torch.Tensor] = []

        belief_sequence: list[torch.Tensor] = []
        evidence_sequence: list[torch.Tensor] = []

        nll_sum = torch.zeros((), device=device, dtype=dtype)
        nll_count = torch.zeros((), device=device, dtype=dtype)

        for index in range(n_horizontal):
            state_step = horizontal_embeddings[:, index, :]
            anchor_step = (
                anchor_sequence[:, index]
                if anchor_sequence is not None
                else None
            )

            if index == 0:
                prior = belief
                residual_shift = torch.zeros(
                    batch_size,
                    device=device,
                    dtype=dtype,
                )
                total_shift = torch.zeros_like(residual_shift)
                diffusion = torch.zeros_like(residual_shift)
                transition_diagnostics = {
                    "expected_shift_ft": torch.zeros_like(residual_shift),
                    "step_sigma_ft": torch.zeros_like(residual_shift),
                    "transition_support_saturated": torch.zeros_like(
                        residual_shift
                    ),
                }
            else:
                delta_md = (
                    horizontal_md[:, index]
                    - horizontal_md[:, index - 1]
                ).abs().clamp_min(1.0e-3)

                residual_shift, diffusion = self._transition_parameters(
                    state_step
                )
                total_shift = geometry_shift[:, index] + residual_shift

                transition_kernel, transition_diagnostics = (
                    self._build_transition_kernel(
                        tvt_spacing_ft=tvt_spacing_ft,
                        delta_md=delta_md,
                        total_shift_ft_per_md=total_shift,
                        diffusion_ft_per_sqrt_md=diffusion,
                    )
                )
                prior = self._propagate_belief(
                    previous_belief=belief,
                    type_mask=type_mask,
                    transition_kernel=transition_kernel,
                )

            evidence_logits = self._evidence_logits_step(
                horizontal_embedding_step=state_step,
                typewell_keys=typewell_keys,
                type_mask=type_mask,
            )

            reliability_features, reliability = self._reliability_features(
                prior=prior,
                evidence_logits=evidence_logits,
                type_mask=type_mask,
            )
            gate_input = torch.cat(
                [state_step, reliability_features],
                dim=-1,
            )

            evidence_weight = float(
                self.cfg.max_evidence_weight
            ) * torch.sigmoid(
                self.evidence_gate(gate_input)
            ).squeeze(-1)

            reset_probability = float(
                self.cfg.max_reset_probability
            ) * torch.sigmoid(
                self.reset_gate(gate_input)
            ).squeeze(-1)

            reset_distribution = self._reset_distribution(
                tvt_type=tvt_type,
                type_mask=type_mask,
                anchor_tvt_step=anchor_step,
            )
            prior = (
                (1.0 - reset_probability[:, None]) * prior
                + reset_probability[:, None] * reset_distribution
            )
            prior = prior / prior.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-12)

            posterior_logits, fusion_diagnostics = self._contextual_posterior_logits(
                prior=prior,
                evidence_logits=evidence_logits,
                typewell_embeddings=typewell_embeddings,
                horizontal_state=state_step,
                reliability_features=reliability_features,
                evidence_weight=evidence_weight,
                anchor_step=anchor_step,
                tvt_type=tvt_type,
                type_mask=type_mask,
            )

            posterior_logits = posterior_logits.masked_fill(
                ~type_mask,
                float(self.cfg.invalid_logit),
            )
            log_belief = torch.log_softmax(posterior_logits, dim=-1)
            belief = log_belief.exp()

            if target_state_index is not None:
                target_index_step = target_state_index[:, index]
                valid_target = target_mask[:, index]
                in_range = (
                    (target_index_step >= 0)
                    & (target_index_step < n_type)
                )
                valid_target = valid_target & in_range

                safe_target = target_index_step.clamp(0, n_type - 1)
                target_log_probability = log_belief.gather(
                    1,
                    safe_target[:, None],
                ).squeeze(1)

                nll_sum = nll_sum - (
                    target_log_probability * valid_target.to(dtype)
                ).sum()
                nll_count = nll_count + valid_target.to(dtype).sum()

            expected_tvt = expected_tvt_from_belief(belief, tvt_type)
            posterior_entropy = -(belief * log_belief).sum(dim=-1)
            posterior_peak = belief.max(dim=-1).values

            expected_tvt_steps.append(expected_tvt)
            map_state_steps.append(belief.argmax(dim=-1))
            posterior_entropy_steps.append(posterior_entropy)
            posterior_peak_steps.append(posterior_peak)
            evidence_weight_steps.append(evidence_weight)
            reset_probability_steps.append(reset_probability)
            fusion_correction_steps.append(
                fusion_diagnostics["fusion_correction"].abs().mean(dim=-1)
            )
            prior_retention_steps.append(
                fusion_diagnostics["prior_retention"].mean(dim=-1)
            )
            evidence_gain_steps.append(
                fusion_diagnostics["evidence_gain"].mean(dim=-1)
            )
            residual_shift_steps.append(residual_shift)
            total_shift_steps.append(total_shift)
            diffusion_steps.append(diffusion)
            expected_shift_steps.append(
                transition_diagnostics["expected_shift_ft"]
            )
            step_sigma_steps.append(
                transition_diagnostics["step_sigma_ft"]
            )
            support_saturation_steps.append(
                transition_diagnostics["transition_support_saturated"]
            )
            prior_entropy_steps.append(reliability["prior_entropy"])
            evidence_entropy_steps.append(reliability["evidence_entropy"])
            evidence_margin_steps.append(reliability["evidence_margin"])
            js_steps.append(reliability["prior_evidence_js"])
            overlap_steps.append(reliability["prior_evidence_overlap"])

            if return_belief_sequence:
                belief_sequence.append(belief)
            if return_evidence_sequence:
                evidence_sequence.append(evidence_logits)

        output: dict[str, torch.Tensor] = {
            "final_belief": belief,
            "expected_tvt": torch.stack(expected_tvt_steps, dim=1),
            "map_state_index": torch.stack(map_state_steps, dim=1),
            "posterior_entropy": torch.stack(
                posterior_entropy_steps,
                dim=1,
            ),
            "posterior_peak": torch.stack(posterior_peak_steps, dim=1),
            "evidence_weight": torch.stack(evidence_weight_steps, dim=1),
            "reset_probability": torch.stack(
                reset_probability_steps,
                dim=1,
            ),
            "fusion_correction_abs_mean": torch.stack(
                fusion_correction_steps,
                dim=1,
            ),
            "prior_retention": torch.stack(
                prior_retention_steps,
                dim=1,
            ),
            "evidence_gain": torch.stack(evidence_gain_steps, dim=1),
            "transition_residual_shift_ft_per_md": torch.stack(
                residual_shift_steps,
                dim=1,
            ),
            "transition_total_shift_ft_per_md": torch.stack(
                total_shift_steps,
                dim=1,
            ),
            "transition_diffusion_ft_per_sqrt_md": torch.stack(
                diffusion_steps,
                dim=1,
            ),
            "expected_shift_ft": torch.stack(expected_shift_steps, dim=1),
            "step_sigma_ft": torch.stack(step_sigma_steps, dim=1),
            "transition_support_saturated": torch.stack(
                support_saturation_steps,
                dim=1,
            ),
            "prior_entropy": torch.stack(prior_entropy_steps, dim=1),
            "evidence_entropy": torch.stack(
                evidence_entropy_steps,
                dim=1,
            ),
            "evidence_margin": torch.stack(evidence_margin_steps, dim=1),
            "prior_evidence_js": torch.stack(js_steps, dim=1),
            "prior_evidence_overlap": torch.stack(overlap_steps, dim=1),
        }

        if target_state_index is not None:
            output["state_nll"] = nll_sum / nll_count.clamp_min(1.0)
            output["state_nll_count"] = nll_count

        if return_belief_sequence:
            output["belief"] = torch.stack(belief_sequence, dim=1)

        if return_evidence_sequence:
            output["evidence_logits"] = torch.stack(
                evidence_sequence,
                dim=1,
            )

        return output
