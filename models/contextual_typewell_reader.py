"""Contextual Typewell Reader.

This module implements the first auditable version of the sequential
Typewell-memory formulation:

    horizontal GR context -> query q_t
    typewell GR context   -> memory m_k
    q_t x m_k             -> emission logits over TVT_typewell
    previous belief       -> sequential transition prior
    emission + prior      -> next belief over TVT_typewell

The design intentionally avoids:
    - direct anchor + delta regression,
    - handcrafted GR texture features,
    - hard anchor constraints,
    - aggressive pooling that destroys MD resolution.

Every block can optionally return activations for visual audit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ContextualReaderConfig:
    h_in: int = 3
    t_in: int = 3
    hidden: int = 64
    n_blocks: int = 4
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.05
    emission_mode: str = "cosine"
    temperature: float = 0.07
    transition_sigma_bins: float = 4.0
    anchor_sigma_bins: float = 12.0
    anchor_window_bins: int = 0
    init_from_anchor: bool = False
    anchor_prior_weight: float = 0.05
    transition_mode: str = "mean_gaussian"
    transition_prior_weight: float = 0.20
    transition_max_step_ft_per_md: float = 4.0
    transition_sigma_ft_per_md: float = 1.0
    transition_window_bins: int = 24
    zone_classes: int = 0
    zone_match_weight: float = 0.0


def valid_group_count(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ConvNormAct(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int = 3, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        pad = (kernel // 2) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel, padding=pad, dilation=dilation)
        self.norm = nn.GroupNorm(num_groups=valid_group_count(cout), num_channels=cout)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.conv(x))))


class DilatedResidualBlock(nn.Module):
    """Multi-dilation residual block that preserves sequence resolution."""

    def __init__(self, channels: int, dilations: tuple[int, ...], dropout: float):
        super().__init__()
        branch_width = max(8, channels // len(dilations))
        self.branches = nn.ModuleList(
            [ConvNormAct(channels, branch_width, kernel=3, dilation=d, dropout=dropout) for d in dilations]
        )
        self.proj = nn.Conv1d(branch_width * len(dilations), channels, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=valid_group_count(channels), num_channels=channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([b(x) for b in self.branches], dim=1)
        y = self.proj(y)
        return self.act(self.norm(x + y))


class MultiScaleGREncoder(nn.Module):
    """High-resolution GR encoder for horizontal or typewell sequences."""

    def __init__(self, in_channels: int, cfg: ContextualReaderConfig, name: str):
        super().__init__()
        self.name = name
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, cfg.hidden, kernel=5, dilation=1, dropout=cfg.dropout),
            ConvNormAct(cfg.hidden, cfg.hidden, kernel=3, dilation=1, dropout=cfg.dropout),
        )
        self.blocks = nn.ModuleList(
            [DilatedResidualBlock(cfg.hidden, cfg.dilations, cfg.dropout) for _ in range(cfg.n_blocks)]
        )
        self.out = nn.Conv1d(cfg.hidden, cfg.hidden, kernel_size=1)

    def forward(self, x: torch.Tensor, return_activations: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # x: [B, C, L]
        acts: dict[str, torch.Tensor] = {}
        h = self.stem(x)
        if return_activations:
            acts[f"{self.name}.stem"] = h
        for i, block in enumerate(self.blocks, 1):
            h = block(h)
            if return_activations:
                acts[f"{self.name}.block{i}"] = h
        h = self.out(h)
        if return_activations:
            acts[f"{self.name}.out"] = h
        # return sequence-first for attention-like scoring: [B, L, D]
        return h.transpose(1, 2).contiguous(), acts


def masked_fill_invalid(logits: torch.Tensor, mask: torch.Tensor | None, dim: int = -1) -> torch.Tensor:
    if mask is None:
        return logits
    while mask.ndim < logits.ndim:
        mask = mask.unsqueeze(1)
    return logits.masked_fill(~mask.bool(), -1.0e4)


class ContextualTypewellReader(nn.Module):
    """Sequential probabilistic reader over encoded Typewell memory."""

    def __init__(self, cfg: ContextualReaderConfig):
        super().__init__()
        self.cfg = cfg
        self.horizontal_encoder = MultiScaleGREncoder(cfg.h_in, cfg, name="h")
        self.typewell_encoder = MultiScaleGREncoder(cfg.t_in, cfg, name="t")
        self.query_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.key_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.h_confidence = nn.Linear(cfg.hidden, 1)
        self.t_confidence = nn.Linear(cfg.hidden, 1)
        self.h_bias = nn.Linear(cfg.hidden, 1)
        self.t_bias = nn.Linear(cfg.hidden, 1)
        self.h_zone_head = nn.Linear(cfg.hidden, cfg.zone_classes) if cfg.zone_classes > 0 else None
        self.t_zone_head = nn.Linear(cfg.hidden, cfg.zone_classes) if cfg.zone_classes > 0 else None
        self.transition_head = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.SiLU(),
            nn.Linear(cfg.hidden, 3),
        )
        self._init_emission_auxiliary_heads()

    def _init_emission_auxiliary_heads(self) -> None:
        for layer in [self.h_confidence, self.t_confidence, self.h_bias, self.t_bias]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        return_activations: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        h, h_acts = self.horizontal_encoder(horizontal_x, return_activations=return_activations)
        t, t_acts = self.typewell_encoder(typewell_x, return_activations=return_activations)
        acts = {}
        acts.update(h_acts)
        acts.update(t_acts)
        return h, t, acts

    def emission_logits(
        self,
        h: torch.Tensor,
        t: torch.Tensor,
        type_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mode = self.cfg.emission_mode
        if mode == "cosine":
            q = F.normalize(self.query_proj(h), dim=-1)
            k = F.normalize(self.key_proj(t), dim=-1)
            logits = torch.einsum("bld,bkd->blk", q, k) / max(self.cfg.temperature, 1e-6)
        elif mode == "bilinear_no_norm":
            q = self.query_proj(h)
            k = self.key_proj(t)
            scale = (q.shape[-1] ** 0.5) * max(self.cfg.temperature, 1e-6)
            logits = torch.einsum("bld,bkd->blk", q, k) / scale
        elif mode == "confidence_cosine":
            q = F.normalize(self.query_proj(h), dim=-1)
            k = F.normalize(self.key_proj(t), dim=-1)
            cosine = torch.einsum("bld,bkd->blk", q, k)
            h_conf = 1.0 + 0.5 * torch.tanh(self.h_confidence(h))
            t_conf = 1.0 + 0.5 * torch.tanh(self.t_confidence(t))
            h_bias = self.h_bias(h)
            t_bias = self.t_bias(t)
            logits = (h_conf * cosine * t_conf.transpose(1, 2) + h_bias + t_bias.transpose(1, 2)) / max(
                self.cfg.temperature, 1e-6
            )
        else:
            raise ValueError(f"Unknown emission_mode: {mode}")
        return masked_fill_invalid(logits, type_mask, dim=-1)

    def transition_logits_from_belief(
        self,
        h: torch.Tensor,
        prev_belief: torch.Tensor,
        n_type: int,
    ) -> torch.Tensor:
        """Build a differentiable transition prior around previous belief.

        The transition head predicts a signed local shift in bins and a sigma
        multiplier from h_t. This is a prior, not a hard Viterbi constraint.
        """
        device = h.device
        bins = torch.arange(n_type, device=device, dtype=h.dtype)
        prev_mean = torch.sum(prev_belief * bins[None, :], dim=-1)  # [B]
        raw = self.transition_head(h)  # [B, 3]
        shift = torch.tanh(raw[:, 0]) * 4.0
        sigma = F.softplus(raw[:, 1]) + self.cfg.transition_sigma_bins
        center = prev_mean + shift
        prior = -0.5 * ((bins[None, :] - center[:, None]) / sigma[:, None]).pow(2)
        return prior

    def local_logsumexp_transition(
        self,
        prev_log_belief: torch.Tensor,
        tvt_type: torch.Tensor,
        delta_md: torch.Tensor,
        type_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Propagate the full belief through a local TVT-continuity transition.

        For short MD steps, large TVT jumps are heavily penalized. Unlike the
        mean-Gaussian transition, this keeps multiple previous modes alive.
        """
        bsz, n_type = prev_log_belief.shape
        if tvt_type.ndim == 1:
            tvt_type = tvt_type.unsqueeze(0).expand(bsz, -1)
        delta_md = delta_md.clamp_min(1e-3)
        max_step = self.cfg.transition_max_step_ft_per_md * delta_md
        sigma = self.cfg.transition_sigma_ft_per_md * delta_md
        half_window = max(int(self.cfg.transition_window_bins), 0)
        if half_window <= 0:
            return prev_log_belief

        candidates = []
        for offset in range(-half_window, half_window + 1):
            shifted = torch.full_like(prev_log_belief, -1.0e4)
            if offset < 0:
                shifted[:, :offset] = prev_log_belief[:, -offset:]
                tvt_prev = torch.full_like(tvt_type, torch.nan)
                tvt_prev[:, :offset] = tvt_type[:, -offset:]
            elif offset > 0:
                shifted[:, offset:] = prev_log_belief[:, :-offset]
                tvt_prev = torch.full_like(tvt_type, torch.nan)
                tvt_prev[:, offset:] = tvt_type[:, :-offset]
            else:
                shifted = prev_log_belief
                tvt_prev = tvt_type

            step = (tvt_type - tvt_prev).abs()
            excess = (step - max_step[:, None]).clamp_min(0.0)
            penalty = -0.5 * (excess / sigma[:, None].clamp_min(1e-3)).pow(2)
            penalty = torch.nan_to_num(penalty, nan=-1.0e4, neginf=-1.0e4, posinf=0.0)
            candidates.append(shifted + self.cfg.transition_prior_weight * penalty)

        propagated = torch.logsumexp(torch.stack(candidates, dim=0), dim=0)
        if type_mask is not None:
            propagated = propagated.masked_fill(~type_mask.bool(), -1.0e4)
        return propagated

    def anchor_prior_logits(self, anchor_index: torch.Tensor, n_type: int) -> torch.Tensor:
        device = anchor_index.device
        dtype = anchor_index.dtype
        bins = torch.arange(n_type, device=device, dtype=dtype)
        sigma = max(float(self.cfg.anchor_sigma_bins), 1e-6)
        return -0.5 * ((bins[None, :] - anchor_index[:, None]) / sigma).pow(2)

    def anchor_window_mask(self, anchor_index: torch.Tensor, n_type: int) -> torch.Tensor:
        """Return [B, Lh, Lt] mask limiting Typewell search around anchor.

        This is a hard admissible-search window, not a soft anchor prior.
        Set cfg.anchor_window_bins <= 0 to disable it.
        """
        if self.cfg.anchor_window_bins <= 0:
            return torch.ones(
                anchor_index.shape[0],
                anchor_index.shape[1],
                n_type,
                device=anchor_index.device,
                dtype=torch.bool,
            )
        bins = torch.arange(n_type, device=anchor_index.device, dtype=anchor_index.dtype)
        return (bins[None, None, :] - anchor_index[:, :, None]).abs() <= float(self.cfg.anchor_window_bins)

    def forward(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        type_mask: torch.Tensor | None = None,
        anchor_index: torch.Tensor | None = None,
        initial_belief: torch.Tensor | None = None,
        horizontal_md: torch.Tensor | None = None,
        tvt_type: torch.Tensor | None = None,
        sequential: bool = True,
        return_activations: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        h, t, acts = self.encode(horizontal_x, typewell_x, return_activations=return_activations)
        emission = self.emission_logits(h, t, type_mask=type_mask)
        zone_logits_h = self.h_zone_head(h) if self.h_zone_head is not None else None
        zone_logits_t = self.t_zone_head(t) if self.t_zone_head is not None else None
        if (
            zone_logits_h is not None
            and zone_logits_t is not None
            and self.cfg.zone_match_weight > 0
        ):
            # Soft same-zone compatibility. It is learned from GR on both
            # sequences; no geology/surface mask is required at inference.
            zone_match = torch.logsumexp(
                F.log_softmax(zone_logits_h, dim=-1)[:, :, None, :]
                + F.log_softmax(zone_logits_t, dim=-1)[:, None, :, :],
                dim=-1,
            )
            emission = emission + self.cfg.zone_match_weight * zone_match
        bsz, n_h, n_t = emission.shape
        if anchor_index is not None and self.cfg.anchor_window_bins > 0:
            emission = emission.masked_fill(~self.anchor_window_mask(anchor_index, n_t), -1.0e4)

        if not sequential:
            belief_logits = emission
            if anchor_index is not None and self.cfg.anchor_prior_weight > 0:
                anchor_logits = torch.stack(
                    [self.anchor_prior_logits(anchor_index[:, i], n_t) for i in range(n_h)], dim=1
                )
                belief_logits = belief_logits + self.cfg.anchor_prior_weight * anchor_logits
            belief_logits = masked_fill_invalid(belief_logits, type_mask, dim=-1)
            belief = torch.softmax(belief_logits, dim=-1)
            out = {"emission_logits": emission, "belief_logits": belief_logits, "belief": belief}
            if zone_logits_h is not None:
                out["zone_logits_h"] = zone_logits_h
                out["zone_logits_t"] = zone_logits_t
            if return_activations:
                out["activations"] = acts
            return out

        if initial_belief is None:
            if self.cfg.init_from_anchor and anchor_index is not None:
                init_logits = self.anchor_prior_logits(anchor_index[:, 0], n_t)
                init_logits = masked_fill_invalid(init_logits, type_mask, dim=-1)
                prev_belief = torch.softmax(init_logits, dim=-1)
            else:
                prev_belief = None
        else:
            prev_belief = initial_belief

        logits_steps = []
        belief_steps = []
        transition_steps = []
        prev_log_belief = prev_belief.clamp_min(1e-9).log() if prev_belief is not None else None
        for i in range(n_h):
            step_logits = emission[:, i, :]
            if (
                prev_log_belief is not None
                and self.cfg.transition_mode == "local_logsumexp"
                and tvt_type is not None
                and horizontal_md is not None
            ):
                if i == 0:
                    delta_md = torch.ones(bsz, device=horizontal_x.device, dtype=horizontal_x.dtype)
                else:
                    delta_md = (horizontal_md[:, i] - horizontal_md[:, i - 1]).abs().to(horizontal_x.dtype)
                propagated = self.local_logsumexp_transition(
                    prev_log_belief,
                    tvt_type.to(horizontal_x.dtype),
                    delta_md,
                    type_mask=type_mask,
                )
                step_logits = step_logits + propagated
                trans = propagated
            elif prev_belief is not None and self.cfg.transition_prior_weight > 0:
                trans = self.transition_logits_from_belief(h[:, i, :], prev_belief, n_t)
                step_logits = step_logits + self.cfg.transition_prior_weight * trans
            else:
                trans = torch.zeros_like(step_logits)
            if anchor_index is not None and self.cfg.anchor_prior_weight > 0:
                step_logits = step_logits + self.cfg.anchor_prior_weight * self.anchor_prior_logits(anchor_index[:, i], n_t)
            step_logits = masked_fill_invalid(step_logits, type_mask, dim=-1)
            cur_belief = torch.softmax(step_logits, dim=-1)
            logits_steps.append(step_logits)
            belief_steps.append(cur_belief)
            transition_steps.append(trans)
            prev_belief = cur_belief
            prev_log_belief = torch.log_softmax(step_logits, dim=-1)

        belief_logits = torch.stack(logits_steps, dim=1)
        belief = torch.stack(belief_steps, dim=1)
        transition_logits = torch.stack(transition_steps, dim=1)
        out = {
            "emission_logits": emission,
            "transition_logits": transition_logits,
            "belief_logits": belief_logits,
            "belief": belief,
        }
        if zone_logits_h is not None:
            out["zone_logits_h"] = zone_logits_h
            out["zone_logits_t"] = zone_logits_t
        if return_activations:
            out["activations"] = acts
        return out


def expectation_from_belief(belief: torch.Tensor, tvt_type: torch.Tensor) -> torch.Tensor:
    """Decode expected TVT from belief over typewell samples.

    belief: [B, Lh, Lt]
    tvt_type: [B, Lt] or [Lt]
    """
    if tvt_type.ndim == 1:
        tvt_type = tvt_type.unsqueeze(0).expand(belief.shape[0], -1)
    return torch.einsum("blk,bk->bl", belief, tvt_type)
