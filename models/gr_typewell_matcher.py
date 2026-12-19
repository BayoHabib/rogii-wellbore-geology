"""Multi-scale GR/Typewell matcher.

The module contains the model and loss only. Dataset construction, candidate
sampling and fold management stay outside the model so that the same matcher
can be used for synthetic pre-training and real-well evaluation.

Inputs use channel-first tensors:

    query:     [B, Cq, Nq]
    candidate: [B, K, Ct, Nt] or [B, Ct, Nt]
    masks:     [B, Nq] and [B, K, Nt] / [B, Nt]

No future TVT or surface is required by the forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _masked_pool(features: Tensor, mask: Tensor | None) -> Tensor:
    """Return concatenated masked mean and max over the sequence axis."""
    if mask is None:
        return torch.cat([features.mean(dim=-1), features.amax(dim=-1)], dim=-1)
    if mask.ndim != 2 or mask.shape[:1] != features.shape[:1] or mask.shape[-1] != features.shape[-1]:
        raise ValueError("mask must be [B,N] and match features [B,D,N].")
    valid = mask.to(dtype=features.dtype).unsqueeze(1)
    count = valid.sum(dim=-1).clamp_min(1.0)
    mean = (features * valid).sum(dim=-1) / count
    neg_inf = torch.finfo(features.dtype).min
    masked = features.masked_fill(valid == 0, neg_inf)
    maximum = masked.amax(dim=-1)
    no_valid = mask.sum(dim=-1) == 0
    maximum = maximum.masked_fill(no_valid.unsqueeze(-1), 0.0)
    return torch.cat([mean, maximum], dim=-1)


class MultiScaleConvEncoder(nn.Module):
    """Separate multi-scale encoder for one signal family."""

    def __init__(
        self,
        in_channels: int,
        hidden: int = 96,
        embedding_dim: int = 128,
        kernels: Sequence[int] = (5, 15, 41, 81),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if not kernels or any(int(k) < 3 or int(k) % 2 == 0 for k in kernels):
            raise ValueError("kernels must be non-empty odd integers >= 3")
        if hidden < len(kernels):
            raise ValueError("hidden must be >= the number of kernels")
        branch_widths = [hidden // len(kernels)] * len(kernels)
        for i in range(hidden % len(kernels)):
            branch_widths[i] += 1
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels, width, kernel_size=int(kernel), padding=int(kernel) // 2),
                    nn.GroupNorm(1, width),
                    nn.GELU(),
                )
                for kernel, width in zip(kernels, branch_widths)
            ]
        )
        self.mix = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.projection = nn.Sequential(
            nn.Linear(2 * hidden, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.output_dim = int(embedding_dim)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3:
            raise ValueError("x must be [B,C,N]")
        h = torch.cat([branch(x) for branch in self.branches], dim=1)
        h = self.mix(h)
        return F.normalize(self.projection(_masked_pool(h, mask)), dim=-1)


def _finite_difference(x: Tensor) -> Tensor:
    if x.shape[-1] < 2:
        return torch.zeros_like(x)
    return F.pad(x[..., 1:] - x[..., :-1], (1, 0))


def _shift_sequence(x: Tensor, shift: int) -> Tensor:
    if shift == 0:
        return x
    out = torch.zeros_like(x)
    if shift > 0:
        out[..., shift:] = x[..., :-shift]
    else:
        out[..., :shift] = x[..., -shift:]
    return out


class LocalAlignmentReranker(nn.Module):
    """High-resolution local scorer for GR_h/typewell candidate pairs."""

    def __init__(
        self,
        query_channels: int,
        candidate_channels: int,
        hidden: int = 64,
        shifts: Sequence[int] = (-2, -1, 0, 1, 2),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.channels = max(1, min(int(query_channels), int(candidate_channels)))
        self.shifts = tuple(int(s) for s in shifts)
        pair_channels = 7 * self.channels
        branch_widths = [hidden // 3] * 3
        for i in range(hidden % 3):
            branch_widths[i] += 1
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(pair_channels, width, kernel_size=kernel, padding=kernel // 2),
                    nn.GroupNorm(1, width),
                    nn.GELU(),
                )
                for kernel, width in zip((3, 7, 15), branch_widths)
            ]
        )
        self.mix = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        shift_dim = 2 * self.channels * len(self.shifts)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + shift_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        query: Tensor,
        candidates: Tensor,
        query_mask: Tensor | None = None,
        candidate_mask: Tensor | None = None,
    ) -> Tensor:
        if query.ndim != 3 or candidates.ndim != 4:
            raise ValueError("query must be [B,C,N] and candidates [B,K,C,N]")
        bsz, count, _, candidate_width = candidates.shape
        width = min(query.shape[-1], candidate_width)
        q = query[:, : self.channels, :width]
        c = candidates[:, :, : self.channels, :width]
        q = q[:, None, :, :].expand(-1, count, -1, -1).reshape(bsz * count, self.channels, width)
        c = c.reshape(bsz * count, self.channels, width)

        mask = None
        if query_mask is not None and candidate_mask is not None:
            qm = query_mask[:, :width].to(dtype=torch.bool)
            cm = candidate_mask[:, :, :width].to(dtype=torch.bool)
            mask = (qm[:, None, :] & cm).reshape(bsz * count, width)

        dq = _finite_difference(q)
        dc = _finite_difference(c)
        pair = torch.cat([q, c, q - c, q * c, dq, dc, dq - dc], dim=1)
        h = self.mix(torch.cat([branch(pair) for branch in self.branches], dim=1))
        pooled = _masked_pool(h, mask)

        shift_stats: list[Tensor] = []
        valid = mask.to(dtype=q.dtype).unsqueeze(1) if mask is not None else None
        for shift in self.shifts:
            shifted = _shift_sequence(c, shift)
            shifted_mask = _shift_sequence(valid, shift) if valid is not None else None
            if shifted_mask is None:
                denom = float(width)
                mean_abs = (q - shifted).abs().sum(dim=-1) / max(denom, 1.0)
                mean_product = (q * shifted).sum(dim=-1) / max(denom, 1.0)
            else:
                pair_valid = valid * shifted_mask
                denom = pair_valid.sum(dim=-1).clamp_min(1.0)
                mean_abs = ((q - shifted).abs() * pair_valid).sum(dim=-1) / denom
                mean_product = (q * shifted * pair_valid).sum(dim=-1) / denom
            shift_stats.extend([mean_abs, mean_product])
        stats = torch.cat(shift_stats, dim=1)
        return self.head(torch.cat([pooled, stats], dim=1)).reshape(bsz, count)


class AnchorAwareScoreModulator(nn.Module):
    """Explicit score bias and local-GR gate from candidate TVT relative to anchor.

    The dataloader provides candidate features where columns 2 and 3 are:

    - ``(candidate_tvt - anchor_tvt) / 100``
    - ``abs(candidate_tvt - anchor_tvt) / 100``

    This module turns those coordinates into an interpretable score component:

    ``score = global_score + bias(delta) + local_weight * gate(delta) * local_score``

    Final layers are zero-initialized, so a newly-created modulator starts as an
    identity: ``bias=0`` and ``gate=1``.
    """

    def __init__(
        self,
        hidden: int = 32,
        fourier_scales: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.fourier_scales = tuple(float(s) for s in fourier_scales)
        if any(scale <= 0.0 for scale in self.fourier_scales):
            raise ValueError("fourier scales must be positive")
        input_dim = 2 + 2 * len(self.fourier_scales)
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.bias_head = nn.Linear(hidden, 1)
        self.gate_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.bias_head.weight)
        nn.init.zeros_(self.bias_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def forward(self, candidate_features: Tensor) -> tuple[Tensor, Tensor]:
        if candidate_features.ndim != 3 or candidate_features.shape[-1] < 4:
            raise ValueError("candidate_features must be [B,K,D] with D >= 4")
        rel_anchor = candidate_features[..., 2:3]
        abs_rel_anchor = candidate_features[..., 3:4]
        fourier: list[Tensor] = []
        for scale in self.fourier_scales:
            phase = rel_anchor / float(scale)
            fourier.extend([torch.sin(phase), torch.cos(phase)])
        x = torch.cat([rel_anchor, abs_rel_anchor, *fourier], dim=-1)
        h = self.trunk(x.to(dtype=candidate_features.dtype))
        bias = self.bias_head(h).squeeze(-1)
        gate = 2.0 * torch.sigmoid(self.gate_head(h).squeeze(-1))
        return bias, gate


@dataclass(frozen=True)
class MatcherConfig:
    query_channels: int
    candidate_channels: int
    trajectory_dim: int = 11
    candidate_feature_dim: int = 4
    hidden: int = 96
    embedding_dim: int = 128
    kernels: tuple[int, ...] = (5, 15, 41, 81)
    dropout: float = 0.10
    pair_hidden: int = 128
    candidate_context_layers: int = 1
    candidate_context_heads: int = 4
    local_rerank_hidden: int = 64
    local_rerank_weight: float = 0.25
    local_rerank_shifts: tuple[int, ...] = (-2, -1, 0, 1, 2)
    anchor_aware_score: bool = False
    anchor_aware_hidden: int = 32
    anchor_fourier_scales: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


class GRTypewellMatcher(nn.Module):
    """Dual encoder with local pairwise auxiliary heads.

    Retrieval uses cosine similarity between independently encoded query and
    candidate windows. Pair heads are evaluated for each candidate and are
    intended for reranking or auxiliary supervision.
    """

    def __init__(self, cfg: MatcherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.query_encoder = MultiScaleConvEncoder(
            cfg.query_channels, cfg.hidden, cfg.embedding_dim, cfg.kernels, cfg.dropout
        )
        self.candidate_encoder = MultiScaleConvEncoder(
            cfg.candidate_channels, cfg.hidden, cfg.embedding_dim, cfg.kernels, cfg.dropout
        )
        self.trajectory_encoder: nn.Module | None
        trajectory_hidden = 0
        if cfg.trajectory_dim > 0:
            trajectory_hidden = max(32, cfg.pair_hidden // 2)
            self.trajectory_encoder = nn.Sequential(
                nn.Linear(cfg.trajectory_dim, trajectory_hidden),
                nn.LayerNorm(trajectory_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
        else:
            self.trajectory_encoder = None
        candidate_feature_hidden = 0
        if cfg.candidate_feature_dim > 0:
            candidate_feature_hidden = max(16, cfg.pair_hidden // 4)
            self.candidate_feature_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(cfg.candidate_feature_dim, candidate_feature_hidden),
                nn.LayerNorm(candidate_feature_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
        else:
            self.candidate_feature_encoder = None
        pair_dim = 4 * cfg.embedding_dim + trajectory_hidden + candidate_feature_hidden
        self.pair_projection = nn.Sequential(
            nn.Linear(pair_dim, cfg.pair_hidden),
            nn.LayerNorm(cfg.pair_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        if cfg.candidate_context_layers > 0:
            heads = max(1, min(int(cfg.candidate_context_heads), int(cfg.pair_hidden)))
            while cfg.pair_hidden % heads != 0 and heads > 1:
                heads -= 1
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.pair_hidden,
                nhead=heads,
                dim_feedforward=4 * cfg.pair_hidden,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.candidate_context: nn.Module | None = nn.TransformerEncoder(
                layer, num_layers=int(cfg.candidate_context_layers)
            )
        else:
            self.candidate_context = None
        if cfg.local_rerank_weight != 0.0 and cfg.local_rerank_hidden > 0:
            self.local_reranker: nn.Module | None = LocalAlignmentReranker(
                cfg.query_channels,
                cfg.candidate_channels,
                hidden=cfg.local_rerank_hidden,
                shifts=cfg.local_rerank_shifts,
                dropout=cfg.dropout,
            )
        else:
            self.local_reranker = None
        if cfg.anchor_aware_score:
            if cfg.candidate_feature_dim < 4:
                raise ValueError("anchor_aware_score requires candidate_feature_dim >= 4")
            self.anchor_modulator: nn.Module | None = AnchorAwareScoreModulator(
                hidden=cfg.anchor_aware_hidden,
                fourier_scales=cfg.anchor_fourier_scales,
                dropout=cfg.dropout,
            )
        else:
            self.anchor_modulator = None
        self.score_head = nn.Linear(cfg.pair_hidden, 1)
        self.delta_head = nn.Linear(cfg.pair_hidden, 1)
        self.sign_head = nn.Linear(cfg.pair_hidden, 1)
        self.log_sigma_head = nn.Linear(cfg.pair_hidden, 1)

    def encode_query(self, query: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.query_encoder(query, mask)

    def encode_candidates(self, candidates: Tensor, mask: Tensor | None = None) -> Tensor:
        if candidates.ndim == 3:
            return self.candidate_encoder(candidates, mask)
        if candidates.ndim != 4:
            raise ValueError("candidates must be [B,C,N] or [B,K,C,N]")
        bsz, count, channels, width = candidates.shape
        flat = candidates.reshape(bsz * count, channels, width)
        flat_mask = None
        if mask is not None:
            if mask.shape != (bsz, count, width):
                raise ValueError("candidate mask must be [B,K,N]")
            flat_mask = mask.reshape(bsz * count, width)
        return self.candidate_encoder(flat, flat_mask).reshape(bsz, count, -1)

    def forward(
        self,
        query: Tensor,
        candidates: Tensor,
        query_mask: Tensor | None = None,
        candidate_mask: Tensor | None = None,
        candidate_valid: Tensor | None = None,
        trajectory: Tensor | None = None,
        candidate_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        q = self.encode_query(query, query_mask)
        c = self.encode_candidates(candidates, candidate_mask)
        if c.ndim == 2:
            c = c[:, None, :]
        if c.shape[0] != q.shape[0] or c.shape[-1] != q.shape[-1]:
            raise ValueError("query and candidate embedding shapes are incompatible")
        q_expand = q[:, None, :].expand_as(c)
        pair = torch.cat([q_expand, c, torch.abs(q_expand - c), q_expand * c], dim=-1)
        if self.trajectory_encoder is not None:
            if trajectory is None or trajectory.ndim != 2 or trajectory.shape != (q.shape[0], self.cfg.trajectory_dim):
                raise ValueError(
                    f"trajectory must be [B,{self.cfg.trajectory_dim}] when trajectory_dim > 0"
                )
            trajectory_embedding = self.trajectory_encoder(trajectory.to(dtype=q.dtype))
            pair = torch.cat([pair, trajectory_embedding[:, None, :].expand(-1, c.shape[1], -1)], dim=-1)
        if self.candidate_feature_encoder is not None:
            if (
                candidate_features is None
                or candidate_features.ndim != 3
                or candidate_features.shape[:2] != c.shape[:2]
                or candidate_features.shape[-1] != self.cfg.candidate_feature_dim
            ):
                raise ValueError(
                    f"candidate_features must be [B,K,{self.cfg.candidate_feature_dim}] when candidate_feature_dim > 0"
                )
            feature_embedding = self.candidate_feature_encoder(candidate_features.to(dtype=q.dtype))
            pair = torch.cat([pair, feature_embedding], dim=-1)
        pair = self.pair_projection(pair)
        if self.candidate_context is not None:
            padding_mask = None
            if candidate_valid is not None:
                if candidate_valid.shape[:2] != pair.shape[:2]:
                    raise ValueError("candidate_valid must be [B,K]")
                padding_mask = ~candidate_valid.to(dtype=torch.bool)
            pair = self.candidate_context(pair, src_key_padding_mask=padding_mask)
        retrieval_logits = torch.einsum("bd,bkd->bk", q, c)
        global_score = self.score_head(pair).squeeze(-1)
        local_score = None
        anchor_bias = torch.zeros_like(global_score)
        anchor_local_gate = torch.ones_like(global_score)
        score_logits = global_score
        if self.anchor_modulator is not None:
            if candidate_features is None:
                raise ValueError("anchor-aware scoring requires candidate_features")
            anchor_bias, anchor_local_gate = self.anchor_modulator(candidate_features.to(dtype=global_score.dtype))
            score_logits = score_logits + anchor_bias
        if self.local_reranker is not None:
            local_candidates = candidates[:, None, :, :] if candidates.ndim == 3 else candidates
            local_candidate_mask = candidate_mask[:, None, :] if candidate_mask is not None and candidate_mask.ndim == 2 else candidate_mask
            local_score = self.local_reranker(query, local_candidates, query_mask, local_candidate_mask)
            score_logits = score_logits + float(self.cfg.local_rerank_weight) * anchor_local_gate * local_score
        if candidate_valid is not None:
            if candidate_valid.shape != retrieval_logits.shape:
                raise ValueError("candidate_valid must be [B,K]")
            invalid = ~candidate_valid.to(dtype=torch.bool)
            retrieval_logits = retrieval_logits.masked_fill(invalid, torch.finfo(retrieval_logits.dtype).min / 4)
            global_score = global_score.masked_fill(invalid, torch.finfo(global_score.dtype).min / 4)
            score_logits = score_logits.masked_fill(invalid, torch.finfo(score_logits.dtype).min / 4)
            if local_score is not None:
                local_score = local_score.masked_fill(invalid, torch.finfo(local_score.dtype).min / 4)
            anchor_bias = anchor_bias.masked_fill(invalid, 0.0)
            anchor_local_gate = anchor_local_gate.masked_fill(invalid, 0.0)
        return {
            "query_embedding": q,
            "candidate_embeddings": c,
            "retrieval_logits": retrieval_logits,
            "global_score": global_score,
            "local_score": local_score if local_score is not None else torch.zeros_like(score_logits),
            "anchor_bias": anchor_bias,
            "anchor_local_gate": anchor_local_gate,
            "score_logits": score_logits,
            "pair_score": score_logits,
            "delta_tvt": self.delta_head(pair).squeeze(-1),
            "sign_logits": self.sign_head(pair).squeeze(-1),
            "log_sigma": self.log_sigma_head(pair).squeeze(-1).clamp(-8.0, 5.0),
        }


def matcher_loss(
    outputs: dict[str, Tensor],
    target_index: Tensor,
    delta_target: Tensor | None = None,
    sign_target: Tensor | None = None,
    sign_valid: Tensor | None = None,
    labels: Tensor | None = None,
    candidate_tvt: Tensor | None = None,
    true_tvt: Tensor | None = None,
    loss_candidate_mask: Tensor | None = None,
    *,
    retrieval_weight: float = 0.10,
    hard_match_weight: float = 0.35,
    margin_weight: float = 0.10,
    margin: float = 0.25,
    local_pairwise_weight: float = 0.20,
    near_tvt_radius_ft: float = 16.0,
    near_margin: float = 0.50,
    delta_weight: float = 0.5,
    ordinal_weight: float = 0.25,
    ordinal_scale_ft: float = 100.0,
    sign_weight: float = 0.25,
    uncertainty_weight: float = 0.05,
) -> dict[str, Tensor]:
    """Compute retrieval and auxiliary losses for candidate batches."""
    logits = outputs.get("score_logits", outputs["pair_score"])
    if loss_candidate_mask is not None:
        if loss_candidate_mask.shape != logits.shape:
            raise ValueError("loss_candidate_mask must be [B,K]")
        target_mask = torch.zeros_like(loss_candidate_mask, dtype=torch.bool)
        target_mask.scatter_(1, target_index.long()[:, None], True)
        valid_loss = loss_candidate_mask.to(dtype=torch.bool) | target_mask
        logits = logits.masked_fill(~valid_loss, torch.finfo(logits.dtype).min / 4)
    else:
        valid_loss = torch.ones_like(logits, dtype=torch.bool)
    if labels is None:
        match = F.cross_entropy(logits, target_index.long())
    else:
        soft = labels.to(dtype=logits.dtype)
        soft = soft.masked_fill(~valid_loss, 0.0)
        soft = soft / soft.sum(dim=1, keepdim=True).clamp_min(1e-6)
        match = -(soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    total = match
    result = {"loss_match": match}

    if hard_match_weight > 0.0:
        hard_match = F.cross_entropy(logits, target_index.long())
        total = total + float(hard_match_weight) * hard_match
        result["loss_hard_match"] = hard_match

    if margin_weight > 0.0:
        target_score = logits.gather(1, target_index[:, None])
        candidate_ids = torch.arange(logits.shape[1], device=logits.device)[None, :]
        non_target = (candidate_ids != target_index[:, None]) & valid_loss
        margin_loss = F.relu(float(margin) + logits - target_score)
        margin_loss = margin_loss.masked_select(non_target)
        margin_loss = margin_loss.mean() if margin_loss.numel() else logits.new_zeros(())
        total = total + float(margin_weight) * margin_loss
        result["loss_margin"] = margin_loss

    if (
        local_pairwise_weight > 0.0
        and candidate_tvt is not None
        and true_tvt is not None
        and logits.shape[1] > 1
    ):
        tvt_distance = (candidate_tvt.to(dtype=logits.dtype) - true_tvt.to(dtype=logits.dtype)[:, None]).abs()
        target_score = logits.gather(1, target_index[:, None])
        candidate_ids = torch.arange(logits.shape[1], device=logits.device)[None, :]
        non_target = (candidate_ids != target_index[:, None]) & valid_loss
        near = (tvt_distance > 1e-6) & (tvt_distance <= float(near_tvt_radius_ft)) & non_target
        weight = (1.0 - tvt_distance / max(float(near_tvt_radius_ft), 1e-6)).clamp_min(0.0)
        local_margin = float(near_margin) * weight
        local_pairwise = F.relu(local_margin + logits - target_score)
        local_pairwise = local_pairwise.masked_select(near)
        local_pairwise = local_pairwise.mean() if local_pairwise.numel() else logits.new_zeros(())
        total = total + float(local_pairwise_weight) * local_pairwise
        result["loss_local_pairwise"] = local_pairwise

    if retrieval_weight > 0.0:
        retrieval = F.cross_entropy(outputs["retrieval_logits"], target_index.long())
        total = total + float(retrieval_weight) * retrieval
        result["loss_retrieval_aux"] = retrieval

    if ordinal_weight > 0.0 and candidate_tvt is not None and true_tvt is not None:
        probs = torch.softmax(logits, dim=1)
        tvt_error = candidate_tvt.to(dtype=logits.dtype) - true_tvt.to(dtype=logits.dtype)[:, None]
        ordinal = (probs * tvt_error.square()).sum(dim=1).mean().sqrt()
        ordinal_normalized = ordinal / max(float(ordinal_scale_ft), 1e-6)
        total = total + float(ordinal_weight) * ordinal_normalized
        result["loss_ordinal_tvt"] = ordinal

    if delta_target is not None:
        delta = F.smooth_l1_loss(
            outputs["delta_tvt"].gather(1, target_index[:, None]).squeeze(1),
            delta_target.to(outputs["delta_tvt"].dtype),
        )
        total = total + float(delta_weight) * delta
        result["loss_delta"] = delta
    if sign_target is not None:
        sign_logits = outputs["sign_logits"].gather(1, target_index[:, None]).squeeze(1)
        target = sign_target.to(sign_logits.dtype)
        if sign_valid is None:
            sign = F.binary_cross_entropy_with_logits(sign_logits, target)
        else:
            valid = sign_valid.to(dtype=torch.bool)
            sign = (
                F.binary_cross_entropy_with_logits(sign_logits[valid], target[valid])
                if bool(valid.any())
                else sign_logits.new_zeros(())
            )
        total = total + float(sign_weight) * sign
        result["loss_sign"] = sign
    if uncertainty_weight > 0.0 and delta_target is not None:
        log_sigma = outputs["log_sigma"].gather(1, target_index[:, None]).squeeze(1)
        residual = outputs["delta_tvt"].gather(1, target_index[:, None]).squeeze(1).detach() - delta_target
        uncertainty = 0.5 * (torch.exp(-2.0 * log_sigma) * residual.square() + 2.0 * log_sigma)
        uncertainty = uncertainty.mean()
        total = total + float(uncertainty_weight) * uncertainty
        result["loss_uncertainty"] = uncertainty
    result["loss"] = total
    return result


__all__ = [
    "GRTypewellMatcher",
    "MatcherConfig",
    "MultiScaleConvEncoder",
    "AnchorAwareScoreModulator",
    "matcher_loss",
]
