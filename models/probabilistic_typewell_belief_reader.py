"""Probabilistic Typewell belief reader.

This module translates the current probabilistic formulation into a neural
architecture:

    belief_{t-1}(Typewell)
        -> learned slow transition prior
        -> weak/context-gated Typewell evidence
        -> belief_t(Typewell)

The main inductive bias is not direct GR-to-Typewell matching.  The model
maintains a compact, persistent belief over the Typewell axis and only lets
GR/Typewell evidence update that belief through a learned confidence gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from models.contextual_typewell_reader import MultiScaleGREncoder, masked_fill_invalid


@dataclass
class ProbabilisticReaderConfig:
    h_in: int = 3
    t_in: int = 3
    hidden: int = 64
    n_blocks: int = 4
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.05
    evidence_temperature: float = 0.15
    max_shift_ft_per_md: float = 2.0
    min_transition_sigma_ft: float = 0.25
    max_transition_sigma_ft: float = 8.0
    transition_window_bins: int = 32
    init_sigma_ft: float = 8.0
    anchor_prior_weight: float = 0.0
    anchor_sigma_ft: float = 12.0
    max_evidence_weight: float = 1.0
    evidence_gate_bias: float = -2.0
    use_horizontal_self_attention: bool = False
    horizontal_attention_heads: int = 4
    horizontal_attention_dropout: float = 0.05


def _expand_tvt(tvt_type: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tvt_type.ndim == 1:
        tvt_type = tvt_type.unsqueeze(0).expand(batch_size, -1)
    return tvt_type


def tvt_gaussian_logits(center_tvt: torch.Tensor, tvt_type: torch.Tensor, sigma_ft: float | torch.Tensor) -> torch.Tensor:
    """Gaussian logits on the Typewell TVT axis."""
    tvt_type = _expand_tvt(tvt_type, center_tvt.shape[0]).to(center_tvt.dtype)
    if not torch.is_tensor(sigma_ft):
        sigma = torch.full_like(center_tvt, float(sigma_ft))
    else:
        sigma = sigma_ft.to(center_tvt.dtype)
    sigma = sigma.clamp_min(1e-4)
    return -0.5 * ((tvt_type - center_tvt[:, None]) / sigma[:, None]).pow(2)


def expectation_from_belief(belief: torch.Tensor, tvt_type: torch.Tensor) -> torch.Tensor:
    """Decode expected TVT from belief over Typewell samples."""
    tvt_type = _expand_tvt(tvt_type, belief.shape[0]).to(belief.dtype)
    return torch.einsum("blk,bk->bl", belief, tvt_type)


class HorizontalSelfAttentionRefiner(nn.Module):
    """Intra-well GR_h self-attention used as contextual state, not as decoder.

    The CNN encoder keeps local motif extraction. This block lets each MD
    position compare itself to other horizontal positions, exposing repeated
    motifs and durable regime changes to the probabilistic filter.
    """

    def __init__(self, hidden: int, num_heads: int, dropout: float):
        super().__init__()
        if hidden % num_heads != 0:
            raise ValueError(f"hidden={hidden} must be divisible by num_heads={num_heads}")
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

    def forward(self, h: torch.Tensor, need_weights: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        z = self.norm_attn(h)
        attn_out, attn_weights = self.attn(
            z,
            z,
            z,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        h = h + self.drop(attn_out)
        h = h + self.drop(self.ff(self.norm_ff(h)))
        return h, attn_weights if need_weights else None


class ProbabilisticTypewellBeliefReader(nn.Module):
    """Sequential neural belief filter over the Typewell TVT axis."""

    def __init__(self, cfg: ProbabilisticReaderConfig):
        super().__init__()
        self.cfg = cfg
        self.horizontal_encoder = MultiScaleGREncoder(cfg.h_in, cfg, name="h")
        self.typewell_encoder = MultiScaleGREncoder(cfg.t_in, cfg, name="t")
        self.horizontal_self_attention = (
            HorizontalSelfAttentionRefiner(
                cfg.hidden,
                num_heads=cfg.horizontal_attention_heads,
                dropout=cfg.horizontal_attention_dropout,
            )
            if cfg.use_horizontal_self_attention
            else None
        )
        state_dim = cfg.hidden * 2 if cfg.use_horizontal_self_attention else cfg.hidden
        self.query_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.key_proj = nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.transition_head = nn.Sequential(
            nn.Linear(state_dim, cfg.hidden),
            nn.SiLU(),
            nn.Linear(cfg.hidden, 2),
        )
        self.evidence_gate = nn.Linear(state_dim, 1)
        nn.init.zeros_(self.evidence_gate.weight)
        nn.init.constant_(self.evidence_gate.bias, float(cfg.evidence_gate_bias))

    def encode(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        return_activations: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        h, h_acts = self.horizontal_encoder(horizontal_x, return_activations=return_activations)
        t, t_acts = self.typewell_encoder(typewell_x, return_activations=return_activations)
        acts: dict[str, torch.Tensor] = {}
        acts.update(h_acts)
        acts.update(t_acts)
        if self.horizontal_self_attention is not None:
            h_local = h
            h, attn = self.horizontal_self_attention(h, need_weights=return_activations)
            if return_activations:
                acts["h.self_attention_out"] = h.transpose(1, 2).contiguous()
                acts["h.self_attention_delta"] = (h - h_local).transpose(1, 2).contiguous()
                if attn is not None:
                    acts["h.self_attention_weights"] = attn
        return h, t, acts

    def evidence_logits(self, h: torch.Tensor, t: torch.Tensor, type_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = F.normalize(self.query_proj(h), dim=-1)
        k = F.normalize(self.key_proj(t), dim=-1)
        logits = torch.einsum("bld,bkd->blk", q, k) / max(float(self.cfg.evidence_temperature), 1e-6)
        return masked_fill_invalid(logits, type_mask, dim=-1)

    def transition_parameters(self, state_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.transition_head(state_step)
        shift_ft_per_md = torch.tanh(raw[:, 0]) * float(self.cfg.max_shift_ft_per_md)
        sigma01 = torch.sigmoid(raw[:, 1])
        sigma_ft = float(self.cfg.min_transition_sigma_ft) + sigma01 * (
            float(self.cfg.max_transition_sigma_ft) - float(self.cfg.min_transition_sigma_ft)
        )
        return shift_ft_per_md, sigma_ft

    def evidence_weight(self, state: torch.Tensor) -> torch.Tensor:
        return float(self.cfg.max_evidence_weight) * torch.sigmoid(self.evidence_gate(state)).squeeze(-1)

    def horizontal_state(self, h: torch.Tensor, acts: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.cfg.use_horizontal_self_attention:
            return h
        local = acts.get("h.out")
        if local is None:
            raise RuntimeError("h.out activation is required when horizontal self-attention is enabled")
        local_seq = local.transpose(1, 2).contiguous()
        return torch.cat([local_seq, h], dim=-1)

    def init_log_belief(
        self,
        batch_size: int,
        n_type: int,
        tvt_type: torch.Tensor,
        anchor_tvt: torch.Tensor | None = None,
        initial_belief: torch.Tensor | None = None,
        type_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if initial_belief is not None:
            logits = initial_belief.clamp_min(1e-9).log()
        elif anchor_tvt is not None:
            logits = tvt_gaussian_logits(anchor_tvt, tvt_type, self.cfg.init_sigma_ft)
        else:
            logits = torch.zeros(batch_size, n_type, device=device, dtype=dtype)
        logits = masked_fill_invalid(logits, type_mask, dim=-1)
        return torch.log_softmax(logits, dim=-1)

    def propagate_log_belief(
        self,
        prev_log_belief: torch.Tensor,
        tvt_type: torch.Tensor,
        delta_md: torch.Tensor,
        shift_ft_per_md: torch.Tensor,
        sigma_ft: torch.Tensor,
        type_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Propagate a full possibly multimodal log belief by local TVT continuity."""
        bsz, n_type = prev_log_belief.shape
        tvt_type = _expand_tvt(tvt_type, bsz).to(prev_log_belief.dtype)
        delta_md = delta_md.to(prev_log_belief.dtype).clamp_min(1e-3)
        expected_shift = shift_ft_per_md.to(prev_log_belief.dtype) * delta_md
        sigma = (sigma_ft.to(prev_log_belief.dtype) * delta_md.sqrt()).clamp_min(float(self.cfg.min_transition_sigma_ft))
        half_window = max(int(self.cfg.transition_window_bins), 0)
        if half_window <= 0:
            out = prev_log_belief
            return masked_fill_invalid(out, type_mask, dim=-1)

        offsets = torch.arange(-half_window, half_window + 1, device=prev_log_belief.device)
        target_idx = torch.arange(n_type, device=prev_log_belief.device)
        prev_idx = target_idx[None, :] - offsets[:, None]  # [W, K]
        valid = (prev_idx >= 0) & (prev_idx < n_type)
        prev_idx = prev_idx.clamp(0, n_type - 1).long()

        gather_idx = prev_idx.unsqueeze(0).expand(bsz, -1, -1)
        prev_log = prev_log_belief[:, None, :].expand(-1, offsets.numel(), -1).gather(2, gather_idx)
        tvt_prev = tvt_type[:, None, :].expand(-1, offsets.numel(), -1).gather(2, gather_idx)

        step = tvt_type[:, None, :] - tvt_prev
        penalty = -0.5 * ((step - expected_shift[:, None, None]) / sigma[:, None, None]).pow(2)
        candidates = (prev_log + penalty).masked_fill(~valid[None, :, :], -1.0e4)
        out = torch.logsumexp(candidates, dim=1)
        out = masked_fill_invalid(out, type_mask, dim=-1)
        return torch.log_softmax(out, dim=-1)

    def forward(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        tvt_type: torch.Tensor,
        horizontal_md: torch.Tensor,
        type_mask: torch.Tensor | None = None,
        anchor_tvt: torch.Tensor | None = None,
        initial_belief: torch.Tensor | None = None,
        return_activations: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        h, t, acts = self.encode(
            horizontal_x,
            typewell_x,
            return_activations=return_activations or self.cfg.use_horizontal_self_attention,
        )
        state = self.horizontal_state(h, acts)
        if not return_activations:
            acts = {}
        evidence = self.evidence_logits(h, t, type_mask=type_mask)
        gate = self.evidence_weight(state)
        bsz, n_h, n_type = evidence.shape
        tvt_type = _expand_tvt(tvt_type, bsz).to(horizontal_x.dtype)

        if anchor_tvt is not None and anchor_tvt.ndim == 2:
            init_anchor = anchor_tvt[:, 0]
        else:
            init_anchor = anchor_tvt
        prev_log = self.init_log_belief(
            bsz,
            n_type,
            tvt_type,
            anchor_tvt=init_anchor,
            initial_belief=initial_belief,
            type_mask=type_mask,
            device=horizontal_x.device,
            dtype=horizontal_x.dtype,
        )

        prior_steps = []
        logits_steps = []
        belief_steps = []
        shift_steps = []
        sigma_steps = []
        for i in range(n_h):
            if i == 0:
                prior = prev_log
                shift = torch.zeros(bsz, device=horizontal_x.device, dtype=horizontal_x.dtype)
                sigma = torch.full_like(shift, float(self.cfg.init_sigma_ft))
            else:
                delta_md = (horizontal_md[:, i] - horizontal_md[:, i - 1]).abs().to(horizontal_x.dtype)
                shift, sigma = self.transition_parameters(state[:, i, :])
                prior = self.propagate_log_belief(prev_log, tvt_type, delta_md, shift, sigma, type_mask=type_mask)

            logits = prior + gate[:, i, None] * evidence[:, i, :]
            if anchor_tvt is not None and anchor_tvt.ndim == 2 and self.cfg.anchor_prior_weight > 0:
                anchor_logits = tvt_gaussian_logits(anchor_tvt[:, i].to(horizontal_x.dtype), tvt_type, self.cfg.anchor_sigma_ft)
                logits = logits + float(self.cfg.anchor_prior_weight) * anchor_logits
            logits = masked_fill_invalid(logits, type_mask, dim=-1)
            log_belief = torch.log_softmax(logits, dim=-1)
            belief = log_belief.exp()

            prior_steps.append(prior)
            logits_steps.append(logits)
            belief_steps.append(belief)
            shift_steps.append(shift)
            sigma_steps.append(sigma)
            prev_log = log_belief

        out: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "prior_logits": torch.stack(prior_steps, dim=1),
            "evidence_logits": evidence,
            "evidence_weight": gate,
            "belief_logits": torch.stack(logits_steps, dim=1),
            "belief": torch.stack(belief_steps, dim=1),
            "transition_shift_ft_per_md": torch.stack(shift_steps, dim=1),
            "transition_sigma_ft": torch.stack(sigma_steps, dim=1),
        }
        if return_activations:
            out["activations"] = acts
        return out
