"""Geometry-aware probabilistic Typewell belief reader.

This module implements a differentiable sequential filter over the Typewell TVT
axis. It is designed for horizontal-well to Typewell alignment.

Core update
-----------
    previous posterior
        -> normalized local Markov transition in physical TVT units
        -> optional low-probability reset / relocalization mixture
        -> context-gated Typewell evidence
        -> current posterior

The model preserves multimodal beliefs. It never reduces the previous belief to
a single mean before propagation.

Main architectural biases
-------------------------
1. Multi-scale CNN encoders extract local and medium-range GR motifs.
2. A cosine score is used as an observation potential, not as the final decoder.
3. Transition drift is expressed in ft TVT per ft MD.
4. Transition diffusion scales as sqrt(delta_MD), consistent with a
   drift-diffusion process.
5. A normalized Markov kernel propagates the full belief.
6. The evidence gate depends on the horizontal state, uncertainty, sharpness,
   and prior/evidence agreement.
7. A weak reset component allows recovery from tracking failures.
8. Optional geometry supplies a nominal drift; the network learns only a
   bounded residual correction.

Tensor conventions
------------------
horizontal_x: [B, Ch, Lh]
typewell_x:   [B, Ct, Lt]
tvt_type:     [Lt] or [B, Lt]
horizontal_md:[Lh] or [B, Lh]
type_mask:    [Lt] or [B, Lt]
anchor_tvt:   [B], [Lh], or [B, Lh]
geometry_shift_ft_per_md: [B], [Lh], or [B, Lh]
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GeometryAwareReaderConfig:
    # Inputs and representation
    h_in: int = 3
    t_in: int = 3
    hidden: int = 64
    n_blocks: int = 4
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.05

    # Observation / evidence potential
    evidence_temperature: float = 0.15
    max_evidence_weight: float = 1.0
    evidence_gate_bias: float = -2.0

    # Drift-diffusion transition
    max_residual_shift_ft_per_md: float = 2.0
    min_transition_diffusion_ft_per_sqrt_md: float = 0.25
    max_transition_diffusion_ft_per_sqrt_md: float = 8.0
    min_step_sigma_ft: float = 0.05
    transition_n_sigma: float = 4.0

    # Dynamic local transition support
    min_transition_window_bins: int = 8
    max_transition_window_bins: int = 256
    transition_chunk_bins: int = 512
    transition_offset_chunk_bins: int = 64
    detach_sequential_belief: bool = True
    checkpoint_transition: bool = True
    min_tvt_spacing_ft: float = 1.0e-3

    # Initial and anchor priors
    init_sigma_ft: float = 8.0
    anchor_prior_weight: float = 0.0
    anchor_sigma_ft: float = 12.0

    # Recovery / relocalization
    max_reset_probability: float = 0.05
    reset_gate_bias: float = -5.0
    reset_sigma_ft: float = 40.0

    # Optional horizontal self-attention
    use_horizontal_self_attention: bool = False
    horizontal_attention_heads: int = 4
    horizontal_attention_dropout: float = 0.05
    use_md_position_encoding: bool = True


def valid_group_count(channels: int, max_groups: int = 8) -> int:
    """Return the largest valid GroupNorm group count not exceeding max_groups."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct(nn.Module):
    """Length-preserving Conv1d -> GroupNorm -> SiLU -> Dropout."""

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel: int = 3,
        dilation: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("ConvNormAct expects an odd kernel for symmetric same padding.")
        padding = (kernel // 2) * dilation
        self.conv = nn.Conv1d(
            cin,
            cout,
            kernel_size=kernel,
            padding=padding,
            dilation=dilation,
        )
        self.norm = nn.GroupNorm(
            num_groups=valid_group_count(cout),
            num_channels=cout,
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.conv(x))))


class DilatedResidualBlock(nn.Module):
    """Parallel multi-dilation residual block preserving sequence resolution."""

    def __init__(
        self,
        channels: int,
        dilations: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        if not dilations:
            raise ValueError("dilations must contain at least one value.")
        branch_width = max(8, math.ceil(channels / len(dilations)))
        self.branches = nn.ModuleList(
            [
                ConvNormAct(
                    channels,
                    branch_width,
                    kernel=3,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        merged_channels = branch_width * len(dilations)
        self.proj = nn.Conv1d(merged_channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(
            num_groups=valid_group_count(channels),
            num_channels=channels,
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi_scale = torch.cat([branch(x) for branch in self.branches], dim=1)
        residual = self.proj(multi_scale)
        return self.act(self.norm(x + residual))


class MultiScaleGREncoder(nn.Module):
    """High-resolution multi-scale encoder for horizontal or Typewell logs."""

    def __init__(
        self,
        in_channels: int,
        cfg: GeometryAwareReaderConfig,
        name: str,
    ) -> None:
        super().__init__()
        self.name = name
        self.stem = nn.Sequential(
            ConvNormAct(
                in_channels,
                cfg.hidden,
                kernel=5,
                dropout=cfg.dropout,
            ),
            ConvNormAct(
                cfg.hidden,
                cfg.hidden,
                kernel=3,
                dropout=cfg.dropout,
            ),
        )
        self.blocks = nn.ModuleList(
            [
                DilatedResidualBlock(
                    cfg.hidden,
                    cfg.dilations,
                    cfg.dropout,
                )
                for _ in range(cfg.n_blocks)
            ]
        )
        self.out = nn.Conv1d(cfg.hidden, cfg.hidden, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, C, L], got shape={tuple(x.shape)}.")

        activations: dict[str, torch.Tensor] = {}
        hidden = self.stem(x)
        if return_activations:
            activations[f"{self.name}.stem"] = hidden

        for block_index, block in enumerate(self.blocks, start=1):
            hidden = block(hidden)
            if return_activations:
                activations[f"{self.name}.block{block_index}"] = hidden

        hidden = self.out(hidden)
        if return_activations:
            activations[f"{self.name}.out"] = hidden

        # Sequence-first convention for matching and attention: [B, L, D].
        return hidden.transpose(1, 2).contiguous(), activations


def _expand_axis(
    tensor: torch.Tensor,
    batch_size: int,
    expected_length: int | None = None,
    name: str = "tensor",
) -> torch.Tensor:
    """Expand [L] to [B, L], preserving [B, L]."""
    if tensor.ndim == 1:
        if expected_length is not None and tensor.shape[0] != expected_length:
            raise ValueError(
                f"{name} has length {tensor.shape[0]}, expected {expected_length}."
            )
        tensor = tensor.unsqueeze(0).expand(batch_size, -1)
    elif tensor.ndim != 2:
        raise ValueError(f"{name} must have shape [L] or [B, L].")
    if tensor.shape[0] != batch_size:
        raise ValueError(
            f"{name} batch dimension is {tensor.shape[0]}, expected {batch_size}."
        )
    if expected_length is not None and tensor.shape[1] != expected_length:
        raise ValueError(
            f"{name} has length {tensor.shape[1]}, expected {expected_length}."
        )
    return tensor


def _expand_optional_sequence(
    tensor: torch.Tensor | None,
    batch_size: int,
    length: int,
    name: str,
) -> torch.Tensor | None:
    """Expand scalar-like sequence inputs to [B, L]."""
    if tensor is None:
        return None
    if tensor.ndim == 1:
        if tensor.shape[0] == batch_size:
            return tensor[:, None].expand(-1, length)
        if tensor.shape[0] == length:
            return tensor[None, :].expand(batch_size, -1)
        raise ValueError(
            f"{name} with shape {tuple(tensor.shape)} matches neither B={batch_size} "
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
    """Return a boolean Typewell mask of shape [B, Lt]."""
    if type_mask is None:
        return torch.ones(batch_size, n_type, dtype=torch.bool, device=device)
    mask = _expand_axis(
        type_mask,
        batch_size=batch_size,
        expected_length=n_type,
        name="type_mask",
    )
    mask = mask.to(device=device, dtype=torch.bool)
    if not torch.all(mask.any(dim=-1)):
        raise ValueError("Every batch element must contain at least one valid Typewell state.")
    return mask


def masked_fill_invalid(
    logits: torch.Tensor,
    mask: torch.Tensor | None,
    invalid_value: float = -1.0e4,
) -> torch.Tensor:
    """Mask the final Typewell axis of a [B, ..., Lt] tensor."""
    if mask is None:
        return logits
    expanded = mask
    while expanded.ndim < logits.ndim:
        expanded = expanded.unsqueeze(1)
    return logits.masked_fill(~expanded.bool(), invalid_value)


def tvt_gaussian_logits(
    center_tvt: torch.Tensor,
    tvt_type: torch.Tensor,
    sigma_ft: float | torch.Tensor,
) -> torch.Tensor:
    """Return unnormalized Gaussian log-potentials on the Typewell TVT axis."""
    if center_tvt.ndim != 1:
        raise ValueError("center_tvt must have shape [B].")
    batch_size = center_tvt.shape[0]
    tvt = _expand_axis(tvt_type, batch_size, name="tvt_type").to(
        device=center_tvt.device,
        dtype=center_tvt.dtype,
    )
    if torch.is_tensor(sigma_ft):
        sigma = sigma_ft.to(device=center_tvt.device, dtype=center_tvt.dtype)
        if sigma.ndim == 0:
            sigma = sigma.expand_as(center_tvt)
        if sigma.shape != center_tvt.shape:
            raise ValueError("Tensor sigma_ft must be scalar or have shape [B].")
    else:
        sigma = torch.full_like(center_tvt, float(sigma_ft))
    sigma = sigma.clamp_min(1.0e-4)
    return -0.5 * ((tvt - center_tvt[:, None]) / sigma[:, None]).square()


def expectation_from_belief(
    belief: torch.Tensor,
    tvt_type: torch.Tensor,
) -> torch.Tensor:
    """Decode expected TVT from belief over Typewell states."""
    if belief.ndim != 3:
        raise ValueError("belief must have shape [B, Lh, Lt].")
    tvt = _expand_axis(
        tvt_type,
        batch_size=belief.shape[0],
        expected_length=belief.shape[-1],
        name="tvt_type",
    ).to(device=belief.device, dtype=belief.dtype)
    return torch.einsum("blk,bk->bl", belief, tvt)


class MDPositionEncoder(nn.Module):
    """Encode normalized MD position for horizontal self-attention."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, horizontal_md: torch.Tensor) -> torch.Tensor:
        # horizontal_md: [B, Lh]
        md0 = horizontal_md[:, :1]
        span = (horizontal_md[:, -1:] - md0).abs().clamp_min(1.0e-3)
        relative = (horizontal_md - md0) / span
        features = torch.stack(
            [
                relative,
                torch.sin(math.pi * relative),
                torch.cos(math.pi * relative),
            ],
            dim=-1,
        )
        return self.net(features)


class HorizontalSelfAttentionRefiner(nn.Module):
    """Optional horizontal context refiner with residual pre-norm attention."""

    def __init__(self, hidden: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if hidden % num_heads != 0:
            raise ValueError(
                f"hidden={hidden} must be divisible by num_heads={num_heads}."
            )
        self.norm_attn = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normalized = self.norm_attn(hidden)
        attention_output, attention_weights = self.attn(
            normalized,
            normalized,
            normalized,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        hidden = hidden + self.drop(attention_output)
        hidden = hidden + self.drop(self.ff(self.norm_ff(hidden)))
        return hidden, attention_weights if need_weights else None


class GeometryAwareProbabilisticTypewellReader(nn.Module):
    """Differentiable sequential belief filter over the Typewell TVT axis."""

    # Gate features:
    # [prior entropy, evidence entropy, evidence top-2 margin,
    #  Jensen-Shannon divergence, prior/evidence overlap]
    N_GATE_FEATURES = 5

    def __init__(self, cfg: GeometryAwareReaderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.horizontal_encoder = MultiScaleGREncoder(cfg.h_in, cfg, name="h")
        self.typewell_encoder = MultiScaleGREncoder(cfg.t_in, cfg, name="t")

        self.md_position_encoder = (
            MDPositionEncoder(cfg.hidden)
            if cfg.use_horizontal_self_attention and cfg.use_md_position_encoding
            else None
        )
        self.horizontal_self_attention = (
            HorizontalSelfAttentionRefiner(
                hidden=cfg.hidden,
                num_heads=cfg.horizontal_attention_heads,
                dropout=cfg.horizontal_attention_dropout,
            )
            if cfg.use_horizontal_self_attention
            else None
        )

        self.state_dim = (
            cfg.hidden * 2 if cfg.use_horizontal_self_attention else cfg.hidden
        )

        self.query_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.key_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)

        self.transition_head = nn.Sequential(
            nn.Linear(self.state_dim, cfg.hidden),
            nn.SiLU(),
            nn.Linear(cfg.hidden, 2),
        )

        gate_input_dim = self.state_dim + self.N_GATE_FEATURES
        self.evidence_gate = nn.Sequential(
            nn.Linear(gate_input_dim, cfg.hidden),
            nn.SiLU(),
            nn.Linear(cfg.hidden, 1),
        )
        self.reset_gate = nn.Sequential(
            nn.Linear(gate_input_dim, cfg.hidden),
            nn.SiLU(),
            nn.Linear(cfg.hidden, 1),
        )
        self._initialize_gates()

    def _initialize_gates(self) -> None:
        # Start with weak evidence and extremely rare resets.
        nn.init.zeros_(self.evidence_gate[-1].weight)
        nn.init.constant_(
            self.evidence_gate[-1].bias,
            float(self.cfg.evidence_gate_bias),
        )
        nn.init.zeros_(self.reset_gate[-1].weight)
        nn.init.constant_(
            self.reset_gate[-1].bias,
            float(self.cfg.reset_gate_bias),
        )

    def encode(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        horizontal_md: torch.Tensor,
        return_activations: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        horizontal, h_acts = self.horizontal_encoder(
            horizontal_x,
            return_activations=return_activations,
        )
        typewell, t_acts = self.typewell_encoder(
            typewell_x,
            return_activations=return_activations,
        )

        activations: dict[str, torch.Tensor] = {}
        activations.update(h_acts)
        activations.update(t_acts)

        local_horizontal = horizontal
        if self.horizontal_self_attention is not None:
            attention_input = horizontal
            if self.md_position_encoder is not None:
                position_embedding = self.md_position_encoder(horizontal_md)
                attention_input = attention_input + position_embedding
                if return_activations:
                    activations["h.md_position_embedding"] = position_embedding.transpose(
                        1, 2
                    ).contiguous()

            horizontal, attention_weights = self.horizontal_self_attention(
                attention_input,
                need_weights=return_activations,
            )
            if return_activations:
                activations["h.self_attention_out"] = horizontal.transpose(
                    1, 2
                ).contiguous()
                activations["h.self_attention_delta"] = (
                    horizontal - attention_input
                ).transpose(1, 2).contiguous()
                if attention_weights is not None:
                    activations["h.self_attention_weights"] = attention_weights

            state = torch.cat([local_horizontal, horizontal], dim=-1)
        else:
            state = horizontal

        # Keep the observation matcher local. Self-attention and MD position
        # enrich only the transition/gating state, preventing a positional
        # shortcut from entering the horizontal-Typewell cosine score.
        return local_horizontal, typewell, state, activations

    def evidence_logits(
        self,
        horizontal: torch.Tensor,
        typewell: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Cosine observation potential over all horizontal/Typewell pairs."""
        query = F.normalize(self.query_proj(horizontal), dim=-1)
        key = F.normalize(self.key_proj(typewell), dim=-1)
        temperature = max(float(self.cfg.evidence_temperature), 1.0e-6)
        logits = torch.einsum("bld,bkd->blk", query, key) / temperature
        return masked_fill_invalid(logits, type_mask)

    def transition_parameters(
        self,
        state_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict residual drift and diffusion coefficient."""
        raw = self.transition_head(state_step)
        residual_shift = torch.tanh(raw[:, 0]) * float(
            self.cfg.max_residual_shift_ft_per_md
        )
        diffusion01 = torch.sigmoid(raw[:, 1])
        diffusion = float(
            self.cfg.min_transition_diffusion_ft_per_sqrt_md
        ) + diffusion01 * (
            float(self.cfg.max_transition_diffusion_ft_per_sqrt_md)
            - float(self.cfg.min_transition_diffusion_ft_per_sqrt_md)
        )
        return residual_shift, diffusion

    @staticmethod
    def _normalized_entropy(
        log_prob: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> torch.Tensor:
        probability = log_prob.exp()
        entropy = -(probability * log_prob).sum(dim=-1)
        valid_count = type_mask.sum(dim=-1).clamp_min(2).to(log_prob.dtype)
        return entropy / valid_count.log()

    def _gate_features(
        self,
        prior_log_prob: torch.Tensor,
        evidence_logits_step: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        evidence_log_prob = torch.log_softmax(
            masked_fill_invalid(evidence_logits_step, type_mask),
            dim=-1,
        )

        prior_probability = prior_log_prob.exp()
        evidence_probability = evidence_log_prob.exp()

        prior_entropy = self._normalized_entropy(prior_log_prob, type_mask)
        evidence_entropy = self._normalized_entropy(evidence_log_prob, type_mask)

        top_k = min(2, evidence_probability.shape[-1])
        top_values = evidence_probability.topk(k=top_k, dim=-1).values
        if top_k == 1:
            margin = top_values[:, 0]
        else:
            margin = top_values[:, 0] - top_values[:, 1]

        mixture_probability = 0.5 * (
            prior_probability + evidence_probability
        ).clamp_min(1.0e-12)
        mixture_log = mixture_probability.log()
        js_divergence = 0.5 * (
            (
                prior_probability
                * (prior_log_prob - mixture_log)
            ).sum(dim=-1)
            + (
                evidence_probability
                * (evidence_log_prob - mixture_log)
            ).sum(dim=-1)
        )
        # Normalize JS to approximately [0, 1].
        js_divergence = js_divergence / math.log(2.0)

        overlap = (prior_probability * evidence_probability).sum(dim=-1)

        features = torch.stack(
            [
                prior_entropy,
                evidence_entropy,
                margin,
                js_divergence,
                overlap,
            ],
            dim=-1,
        )
        diagnostics = {
            "prior_entropy": prior_entropy,
            "evidence_entropy": evidence_entropy,
            "evidence_margin": margin,
            "prior_evidence_js": js_divergence,
            "prior_evidence_overlap": overlap,
        }
        return features, diagnostics

    def evidence_weight(
        self,
        state_step: torch.Tensor,
        gate_features: torch.Tensor,
    ) -> torch.Tensor:
        gate_input = torch.cat([state_step, gate_features], dim=-1)
        return float(self.cfg.max_evidence_weight) * torch.sigmoid(
            self.evidence_gate(gate_input)
        ).squeeze(-1)

    def reset_probability(
        self,
        state_step: torch.Tensor,
        gate_features: torch.Tensor,
    ) -> torch.Tensor:
        gate_input = torch.cat([state_step, gate_features], dim=-1)
        return float(self.cfg.max_reset_probability) * torch.sigmoid(
            self.reset_gate(gate_input)
        ).squeeze(-1)

    def init_log_belief(
        self,
        batch_size: int,
        n_type: int,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
        anchor_tvt: torch.Tensor | None,
        initial_belief: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if initial_belief is not None:
            if initial_belief.shape != (batch_size, n_type):
                raise ValueError(
                    "initial_belief must have shape [B, Lt], got "
                    f"{tuple(initial_belief.shape)}."
                )
            logits = initial_belief.to(device=device, dtype=dtype).clamp_min(
                1.0e-12
            ).log()
        elif anchor_tvt is not None:
            logits = tvt_gaussian_logits(
                anchor_tvt.to(device=device, dtype=dtype),
                tvt_type,
                self.cfg.init_sigma_ft,
            )
        else:
            logits = torch.zeros(
                batch_size,
                n_type,
                device=device,
                dtype=dtype,
            )

        logits = masked_fill_invalid(logits, type_mask)
        return torch.log_softmax(logits, dim=-1)

    def reset_log_distribution(
        self,
        batch_size: int,
        n_type: int,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
        anchor_tvt_step: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Broad anchor distribution, or uniform valid-state distribution."""
        if anchor_tvt_step is not None:
            logits = tvt_gaussian_logits(
                anchor_tvt_step.to(device=device, dtype=dtype),
                tvt_type,
                self.cfg.reset_sigma_ft,
            )
        else:
            logits = torch.zeros(
                batch_size,
                n_type,
                device=device,
                dtype=dtype,
            )
        logits = masked_fill_invalid(logits, type_mask)
        return torch.log_softmax(logits, dim=-1)

    def _minimum_valid_tvt_spacing(
        self,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Conservative per-example positive spacing used to size the window."""
        differences = (tvt_type[:, 1:] - tvt_type[:, :-1]).abs()
        adjacent_valid = type_mask[:, 1:] & type_mask[:, :-1]
        positive = differences >= float(self.cfg.min_tvt_spacing_ft)
        usable = adjacent_valid & positive

        inf = torch.full_like(differences, float("inf"))
        spacing = torch.where(usable, differences, inf).amin(dim=-1)

        fallback = torch.full_like(spacing, 1.0)
        spacing = torch.where(torch.isfinite(spacing), spacing, fallback)
        return spacing.clamp_min(float(self.cfg.min_tvt_spacing_ft))

    def _dynamic_half_window(
        self,
        tvt_type: torch.Tensor,
        type_mask: torch.Tensor,
        expected_shift_ft: torch.Tensor,
        step_sigma_ft: torch.Tensor,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        spacing = self._minimum_valid_tvt_spacing(tvt_type, type_mask)
        radius_ft = expected_shift_ft.abs() + float(
            self.cfg.transition_n_sigma
        ) * step_sigma_ft
        requested_bins = torch.ceil(radius_ft / spacing).to(torch.long)
        requested_bins = requested_bins.clamp_min(
            int(self.cfg.min_transition_window_bins)
        )
        saturated = requested_bins > int(
            self.cfg.max_transition_window_bins
        )
        half_window = int(
            requested_bins.max().clamp_max(
                int(self.cfg.max_transition_window_bins)
            ).item()
        )
        half_window = max(
            int(self.cfg.min_transition_window_bins),
            min(half_window, int(self.cfg.max_transition_window_bins)),
        )
        return half_window, requested_bins, saturated

    def propagate_log_belief(
        self,
        prev_log_belief: torch.Tensor,
        tvt_type: torch.Tensor,
        delta_md: torch.Tensor,
        total_shift_ft_per_md: torch.Tensor,
        diffusion_ft_per_sqrt_md: torch.Tensor,
        type_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Propagate the full belief through a normalized local Markov kernel.

        The kernel is normalized over each previous state k:

            P(z_i=j | z_{i-1}=k)

        The current prior is then:

            prior_i(j) = sum_k posterior_{i-1}(k) P(j | k)
        """
        if prev_log_belief.ndim != 2:
            raise ValueError("prev_log_belief must have shape [B, Lt].")

        batch_size, n_type = prev_log_belief.shape
        tvt = _expand_axis(
            tvt_type,
            batch_size=batch_size,
            expected_length=n_type,
            name="tvt_type",
        ).to(
            device=prev_log_belief.device,
            dtype=prev_log_belief.dtype,
        )

        delta_md = delta_md.to(
            device=prev_log_belief.device,
            dtype=prev_log_belief.dtype,
        ).clamp_min(1.0e-3)
        total_shift = total_shift_ft_per_md.to(
            device=prev_log_belief.device,
            dtype=prev_log_belief.dtype,
        )
        diffusion = diffusion_ft_per_sqrt_md.to(
            device=prev_log_belief.device,
            dtype=prev_log_belief.dtype,
        )

        expected_shift_ft = total_shift * delta_md
        step_sigma_ft = (
            diffusion * delta_md.sqrt()
        ).clamp_min(float(self.cfg.min_step_sigma_ft))

        half_window, requested_bins, saturated = self._dynamic_half_window(
            tvt,
            type_mask,
            expected_shift_ft,
            step_sigma_ft,
        )

        offsets = torch.arange(
            -half_window,
            half_window + 1,
            device=prev_log_belief.device,
            dtype=torch.long,
        )
        width = offsets.numel()
        base_index = torch.arange(
            n_type,
            device=prev_log_belief.device,
            dtype=torch.long,
        )
        chunk_bins = int(self.cfg.transition_chunk_bins)
        if chunk_bins <= 0:
            chunk_bins = n_type

        offset_chunk_bins = int(self.cfg.transition_offset_chunk_bins)
        if offset_chunk_bins <= 0:
            offset_chunk_bins = width

        # ---------------------------------------------------------------
        # 1. Normalize the transition kernel over targets j for every
        #    previous state k. Chunk both previous-state bins and local
        #    offsets to avoid materializing [B, W, Lt] at full width.
        # ---------------------------------------------------------------
        kernel_log_normalizer = torch.empty_like(prev_log_belief)
        for start in range(0, n_type, chunk_bins):
            end = min(n_type, start + chunk_bins)
            prev_index = base_index[start:end]
            prev_chunk_normalizer = torch.full(
                (batch_size, end - start),
                -1.0e4,
                device=prev_log_belief.device,
                dtype=prev_log_belief.dtype,
            )
            for offset_start in range(0, width, offset_chunk_bins):
                offset_end = min(width, offset_start + offset_chunk_bins)
                offset_chunk = offsets[offset_start:offset_end]
                target_from_prev = prev_index[None, :] + offset_chunk[:, None]  # [Wo, Cprev]
                valid_target_index = (target_from_prev >= 0) & (target_from_prev < n_type)
                target_from_prev_clamped = target_from_prev.clamp(0, n_type - 1)
                gather_target = target_from_prev_clamped.unsqueeze(0).expand(batch_size, -1, -1)

                tvt_target_from_prev = tvt[:, None, :].expand(-1, offset_chunk.numel(), -1).gather(2, gather_target)
                tvt_prev_base = tvt[:, None, start:end].expand(-1, offset_chunk.numel(), -1)
                step_from_prev = tvt_target_from_prev - tvt_prev_base

                transition_potential_from_prev = -0.5 * (
                    ((step_from_prev - expected_shift_ft[:, None, None]) / step_sigma_ft[:, None, None]).square()
                )

                target_valid_from_prev = type_mask[:, None, :].expand(-1, offset_chunk.numel(), -1).gather(2, gather_target)
                previous_valid = type_mask[:, None, start:end].expand(-1, offset_chunk.numel(), -1)
                kernel_valid = valid_target_index[None, :, :] & target_valid_from_prev & previous_valid
                transition_potential_from_prev = transition_potential_from_prev.masked_fill(~kernel_valid, -1.0e4)
                prev_chunk_normalizer = torch.logaddexp(
                    prev_chunk_normalizer,
                    torch.logsumexp(transition_potential_from_prev, dim=1),
                )
            kernel_log_normalizer[:, start:end] = prev_chunk_normalizer

        # ---------------------------------------------------------------
        # 2. Evaluate all previous-state candidates contributing to each
        #    target j, subtracting the row-wise Markov normalizer.
        # ---------------------------------------------------------------
        propagated = torch.empty_like(prev_log_belief)
        for start in range(0, n_type, chunk_bins):
            end = min(n_type, start + chunk_bins)
            target_index = base_index[start:end]
            target_chunk_log_prob = torch.full(
                (batch_size, end - start),
                -1.0e4,
                device=prev_log_belief.device,
                dtype=prev_log_belief.dtype,
            )
            for offset_start in range(0, width, offset_chunk_bins):
                offset_end = min(width, offset_start + offset_chunk_bins)
                offset_chunk = offsets[offset_start:offset_end]
                prev_for_target = target_index[None, :] - offset_chunk[:, None]  # [Wo, Ctarget]
                valid_prev_index = (prev_for_target >= 0) & (prev_for_target < n_type)
                prev_for_target_clamped = prev_for_target.clamp(0, n_type - 1)
                gather_prev = prev_for_target_clamped.unsqueeze(0).expand(batch_size, -1, -1)

                prev_log = prev_log_belief[:, None, :].expand(-1, offset_chunk.numel(), -1).gather(2, gather_prev)
                tvt_prev_for_target = tvt[:, None, :].expand(-1, offset_chunk.numel(), -1).gather(2, gather_prev)
                tvt_target_base = tvt[:, None, start:end].expand(-1, offset_chunk.numel(), -1)
                step_for_target = tvt_target_base - tvt_prev_for_target

                transition_potential_for_target = -0.5 * (
                    ((step_for_target - expected_shift_ft[:, None, None]) / step_sigma_ft[:, None, None]).square()
                )
                gathered_normalizer = kernel_log_normalizer[:, None, :].expand(-1, offset_chunk.numel(), -1).gather(2, gather_prev)

                previous_valid_for_target = type_mask[:, None, :].expand(-1, offset_chunk.numel(), -1).gather(2, gather_prev)
                target_valid = type_mask[:, None, start:end].expand(-1, offset_chunk.numel(), -1)
                candidate_valid = valid_prev_index[None, :, :] & previous_valid_for_target & target_valid

                candidates = (prev_log + transition_potential_for_target - gathered_normalizer).masked_fill(
                    ~candidate_valid,
                    -1.0e4,
                )
                target_chunk_log_prob = torch.logaddexp(
                    target_chunk_log_prob,
                    torch.logsumexp(candidates, dim=1),
                )
            propagated[:, start:end] = target_chunk_log_prob
        propagated = masked_fill_invalid(propagated, type_mask)
        propagated = torch.log_softmax(propagated, dim=-1)

        diagnostics = {
            "expected_shift_ft": expected_shift_ft,
            "step_sigma_ft": step_sigma_ft,
            "requested_half_window_bins": requested_bins.to(
                prev_log_belief.dtype
            ),
            "used_half_window_bins": torch.full_like(
                expected_shift_ft,
                float(half_window),
            ),
            "window_saturated": saturated.to(prev_log_belief.dtype),
        }
        return propagated, diagnostics

    @staticmethod
    def _mix_log_distributions(
        local_log_prob: torch.Tensor,
        reset_log_prob: torch.Tensor,
        reset_probability: torch.Tensor,
    ) -> torch.Tensor:
        probability = reset_probability.clamp(1.0e-8, 1.0 - 1.0e-8)
        mixed = torch.logaddexp(
            torch.log1p(-probability)[:, None] + local_log_prob,
            probability.log()[:, None] + reset_log_prob,
        )
        return torch.log_softmax(mixed, dim=-1)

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
        return_activations: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if horizontal_x.ndim != 3 or typewell_x.ndim != 3:
            raise ValueError("horizontal_x and typewell_x must have shape [B, C, L].")

        batch_size, _, n_horizontal = horizontal_x.shape
        type_batch, _, n_type = typewell_x.shape
        if type_batch != batch_size:
            raise ValueError("horizontal_x and typewell_x must share the same batch size.")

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
        mask = _expand_type_mask(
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

        horizontal, typewell, state, activations = self.encode(
            horizontal_x,
            typewell_x,
            horizontal_md,
            return_activations=return_activations,
        )
        evidence = self.evidence_logits(horizontal, typewell, mask)

        initial_anchor = (
            anchor_sequence[:, 0] if anchor_sequence is not None else None
        )
        previous_log_belief = self.init_log_belief(
            batch_size=batch_size,
            n_type=n_type,
            tvt_type=tvt_type,
            type_mask=mask,
            anchor_tvt=initial_anchor,
            initial_belief=initial_belief,
            device=device,
            dtype=dtype,
        )

        prior_steps: list[torch.Tensor] = []
        belief_logit_steps: list[torch.Tensor] = []
        belief_steps: list[torch.Tensor] = []
        evidence_weight_steps: list[torch.Tensor] = []
        reset_probability_steps: list[torch.Tensor] = []
        residual_shift_steps: list[torch.Tensor] = []
        total_shift_steps: list[torch.Tensor] = []
        diffusion_steps: list[torch.Tensor] = []

        diagnostic_names = [
            "prior_entropy",
            "evidence_entropy",
            "evidence_margin",
            "prior_evidence_js",
            "prior_evidence_overlap",
            "expected_shift_ft",
            "step_sigma_ft",
            "requested_half_window_bins",
            "used_half_window_bins",
            "window_saturated",
        ]
        diagnostic_steps: dict[str, list[torch.Tensor]] = {
            name: [] for name in diagnostic_names
        }

        for index in range(n_horizontal):
            state_step = state[:, index, :]
            evidence_step = evidence[:, index, :]
            anchor_step = (
                anchor_sequence[:, index]
                if anchor_sequence is not None
                else None
            )

            if index == 0:
                local_prior = previous_log_belief
                residual_shift = torch.zeros(
                    batch_size,
                    device=device,
                    dtype=dtype,
                )
                total_shift = torch.zeros_like(residual_shift)
                # No transition is applied at the first sample.
                diffusion = torch.zeros_like(residual_shift)
                transition_diagnostics = {
                    "expected_shift_ft": torch.zeros_like(residual_shift),
                    "step_sigma_ft": torch.full_like(
                        residual_shift,
                        float(self.cfg.init_sigma_ft),
                    ),
                    "requested_half_window_bins": torch.zeros_like(
                        residual_shift
                    ),
                    "used_half_window_bins": torch.zeros_like(
                        residual_shift
                    ),
                    "window_saturated": torch.zeros_like(residual_shift),
                }
            else:
                delta_md = (
                    horizontal_md[:, index]
                    - horizontal_md[:, index - 1]
                ).abs()
                residual_shift, diffusion = self.transition_parameters(
                    state_step
                )
                total_shift = (
                    geometry_shift[:, index] + residual_shift
                )
                if self.training and self.cfg.checkpoint_transition:
                    local_prior = checkpoint(
                        lambda prev_log, tvt_arg, delta_arg, shift_arg, diffusion_arg: self.propagate_log_belief(
                            prev_log_belief=prev_log,
                            tvt_type=tvt_arg,
                            delta_md=delta_arg,
                            total_shift_ft_per_md=shift_arg,
                            diffusion_ft_per_sqrt_md=diffusion_arg,
                            type_mask=mask,
                        )[0],
                        previous_log_belief,
                        tvt_type,
                        delta_md,
                        total_shift,
                        diffusion,
                        use_reentrant=False,
                    )
                    expected_shift_ft = total_shift * delta_md
                    step_sigma_ft = (
                        diffusion * delta_md.sqrt()
                    ).clamp_min(float(self.cfg.min_step_sigma_ft))
                    half_window, requested_bins, saturated = self._dynamic_half_window(
                        tvt_type,
                        mask,
                        expected_shift_ft,
                        step_sigma_ft,
                    )
                    transition_diagnostics = {
                        "expected_shift_ft": expected_shift_ft,
                        "step_sigma_ft": step_sigma_ft,
                        "requested_half_window_bins": requested_bins.to(dtype),
                        "used_half_window_bins": torch.full_like(
                            expected_shift_ft,
                            float(half_window),
                        ),
                        "window_saturated": saturated.to(dtype),
                    }
                else:
                    local_prior, transition_diagnostics = (
                        self.propagate_log_belief(
                            prev_log_belief=previous_log_belief,
                            tvt_type=tvt_type,
                            delta_md=delta_md,
                            total_shift_ft_per_md=total_shift,
                            diffusion_ft_per_sqrt_md=diffusion,
                            type_mask=mask,
                        )
                    )

            # Preliminary statistics drive the rare reset mechanism.
            preliminary_features, _ = self._gate_features(
                local_prior,
                evidence_step,
                mask,
            )
            reset_probability = self.reset_probability(
                state_step,
                preliminary_features,
            )
            reset_log_prob = self.reset_log_distribution(
                batch_size=batch_size,
                n_type=n_type,
                tvt_type=tvt_type,
                type_mask=mask,
                anchor_tvt_step=anchor_step,
                device=device,
                dtype=dtype,
            )
            prior = self._mix_log_distributions(
                local_prior,
                reset_log_prob,
                reset_probability,
            )

            # Recompute reliability features after the reset mixture.
            gate_features, gate_diagnostics = self._gate_features(
                prior,
                evidence_step,
                mask,
            )
            evidence_weight = self.evidence_weight(
                state_step,
                gate_features,
            )

            logits = prior + evidence_weight[:, None] * evidence_step
            if (
                anchor_step is not None
                and self.cfg.anchor_prior_weight > 0.0
            ):
                anchor_logits = tvt_gaussian_logits(
                    anchor_step,
                    tvt_type,
                    self.cfg.anchor_sigma_ft,
                )
                logits = logits + float(
                    self.cfg.anchor_prior_weight
                ) * anchor_logits

            logits = masked_fill_invalid(logits, mask)
            log_belief = torch.log_softmax(logits, dim=-1)
            belief = log_belief.exp()

            prior_steps.append(prior.detach())
            belief_logit_steps.append(logits)
            belief_steps.append(belief.detach())
            evidence_weight_steps.append(evidence_weight.detach())
            reset_probability_steps.append(reset_probability.detach())
            residual_shift_steps.append(residual_shift.detach())
            total_shift_steps.append(total_shift.detach())
            diffusion_steps.append(diffusion.detach())

            combined_diagnostics = {
                **gate_diagnostics,
                **transition_diagnostics,
            }
            for name in diagnostic_names:
                diagnostic_steps[name].append(combined_diagnostics[name].detach())

            previous_log_belief = (
                log_belief.detach()
                if self.cfg.detach_sequential_belief
                else log_belief
            )

        output: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "prior_logits": torch.stack(prior_steps, dim=1),
            "evidence_logits": evidence.detach(),
            "evidence_weight": torch.stack(
                evidence_weight_steps,
                dim=1,
            ),
            "reset_probability": torch.stack(
                reset_probability_steps,
                dim=1,
            ),
            "belief_logits": torch.stack(
                belief_logit_steps,
                dim=1,
            ),
            "belief": torch.stack(belief_steps, dim=1),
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
        }

        for name, values in diagnostic_steps.items():
            output[name] = torch.stack(values, dim=1)

        if return_activations:
            output["activations"] = activations

        return output
