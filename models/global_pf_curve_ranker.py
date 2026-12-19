"""Global, listwise ranking of complete PF trajectory candidates.

The ranker preserves longitudinal evidence before producing one score per
complete trajectory.  Ground-truth TVT is consumed only by
``global_curve_ranking_loss`` and is never an inference input.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.geological_signal_encoder import GeologicalSignalEncoder


@dataclass(frozen=True)
class GlobalCurveRankerConfig:
    hidden_channels: int = 96
    global_tokens: int = 64
    tcn_layers: int = 4
    set_attention_heads: int = 4
    set_attention_layers: int = 2
    dropout: float = 0.10
    use_path_geometry: bool = True
    path_scale_ft: float = 20.0
    angle_tiebreak_shortlist: int = 0
    angle_supports_ft: tuple[float, ...] = (32.0, 64.0, 128.0, 256.0)
    # --- 2026-07-25 additions (all opt-in; defaults reproduce v2/v3) ---
    # (1) weight the token pooling by inter-candidate TVT disagreement so the
    #     tokens concentrate where the bank actually diverges
    divergence_weighted_pooling: bool = False
    divergence_pool_strength: float = 1.0
    # (2) stratigraphic-position channels (candidate TVT deviation from the
    #     bank median, in repeat units) so +-k*Delta aliases become visible
    use_strat_position: bool = False
    strat_delta_default_ft: float = 25.0
    # (3) pairwise divergence head over the neural top-N shortlist
    pairwise_shortlist: int = 0
    pairwise_divergence_threshold_ft: float = 2.0
    # (4) field/candidate conditioning: per-candidate basin-position extras
    #     [B,K,E] and per-well field context [B,F] (e.g. anchor residual vs
    #     the kriged field) injected before the set competition
    candidate_extra_dim: int = 0
    field_context_dim: int = 0
    # (5) VERIFIER mode: score each curve independently of the rest of the
    #     bank (the set transformer is bypassed) so that the score is an
    #     ABSOLUTE quality estimate, comparable across banks and wells.
    #     Train with quality_regression_weight > 0 in the loss.
    absolute_scoring: bool = False
    # (6) LOCAL GR informativeness w(MD): a per-position, truth-free,
    #     bank-free weight (models/gr_local_informativeness). It focuses the
    #     scorer on intervals whose GR reliably pins the correspondence, so a
    #     candidate that matches THERE scores higher -> reorders candidates
    #     (affects selection, unlike a per-well scalar). Both paths are
    #     bank-invariant, so they are allowed with absolute_scoring.
    local_info_channel: bool = False     # w as an extra input channel
    local_info_pool: bool = False        # w as the token-pooling weight
    local_info_pool_strength: float = 1.0


@dataclass(frozen=True)
class GlobalCurveRankingLossConfig:
    target_tau_ft: float = 2.0
    score_temperature: float = 0.5
    listwise_weight: float = 0.25
    recall_mass_weight: float = 1.0
    topk_membership_weight: float = 0.5
    hard_alias_weight: float = 0.25
    risk_weight: float = 0.05
    retrieval_topk: int = 64
    retrieval_tolerance_ft: float = 5.0
    topk_margin: float = 0.25
    hard_alias_gap_ft: float = 5.0
    hard_alias_margin: float = 0.5
    hard_alias_topk: int = 8
    recall_tolerances_ft: tuple[float, ...] = (1.0, 2.0, 5.0)
    # --- 2026-07-25 additions (0.0 weight = disabled, v2 behavior) ---
    # margin between imperfect neighbors, PROPORTIONAL to the error gap in
    # feet: softplus(per_ft*min(gap, cap) - (S_better - S_worse))
    neighbor_margin_weight: float = 0.0
    neighbor_margin_per_ft: float = 0.05
    neighbor_margin_cap_ft: float = 20.0
    neighbor_margin_min_gap_ft: float = 1.0
    # BCE on the pairwise divergence head (needs pairwise_shortlist > 0)
    pairwise_weight: float = 0.0
    # VERIFIER regression: sigmoid(score) must equal exp(-error/tau) --
    # maximal for the true curve, ~0 for bad candidates, monotone between.
    # Combine with neighbor_margin_weight for the coherence constraint and
    # absolute_scoring=True in the model config.
    quality_regression_weight: float = 0.0
    quality_tau_ft: float = 8.0


class _ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, values: Tensor) -> Tensor:
        return self.norm(values.transpose(1, 2)).transpose(1, 2)


class _GlobalResidualBlock(nn.Module):
    """Non-causal block: the score may use both sides of the complete path."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            dilation=dilation,
            padding=2 * dilation,
            groups=channels,
        )
        self.norm = _ChannelLayerNorm(channels)
        self.expand = nn.Conv1d(channels, 3 * channels, 1)
        self.contract = nn.Conv1d(3 * channels, channels, 1)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.full((1, channels, 1), 1.0e-2))

    def forward(self, values: Tensor, mask: Tensor) -> Tensor:
        residual = values
        values = self.depthwise(values)
        values = self.norm(values)
        values = self.contract(self.dropout(F.gelu(self.expand(values))))
        values = residual + self.scale * values
        return values * mask[:, None].to(values.dtype)


def _masked_adaptive_average(
    values: Tensor, mask: Tensor, tokens: int,
    point_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    weight = mask[:, None].to(values.dtype)
    if point_weight is not None:
        weight = weight * point_weight[:, None].to(values.dtype)
    numerator = F.adaptive_avg_pool1d(values * weight, tokens)
    denominator = F.adaptive_avg_pool1d(weight, tokens)
    pooled_mask = denominator[:, 0] > 0.0
    pooled = numerator / denominator.clamp_min(1.0e-6)
    return pooled * pooled_mask[:, None].to(pooled.dtype), pooled_mask


def bank_divergence_weight(candidate_tvt: Tensor, candidate_mask: Tensor,
                           strength: float) -> Tensor:
    """Per-point pooling weight from inter-candidate TVT disagreement.

    candidate_tvt/candidate_mask: [B,K,L] -> weight [B,L] in [1, 1+strength],
    normalized by the per-well mean disagreement (scale-free). Inference-safe:
    uses only the bank itself.
    """
    m = candidate_mask.to(candidate_tvt.dtype)
    count = m.sum(dim=1).clamp_min(1.0)
    mean = (candidate_tvt * m).sum(dim=1) / count
    var = ((candidate_tvt - mean[:, None]) ** 2 * m).sum(dim=1) / count
    std = var.clamp_min(0.0).sqrt()
    row_valid = candidate_mask.any(dim=1)
    denom = (std * row_valid.to(std.dtype)).sum(dim=1) / row_valid.sum(
        dim=1).clamp_min(1).to(std.dtype)
    rel = std / denom[:, None].clamp_min(1.0e-6)
    return 1.0 + float(strength) * rel.clamp(0.0, 4.0)


def _strat_position_channels(candidate_tvt: Tensor, candidate_mask: Tensor,
                             delta_ft: Tensor) -> Tensor:
    """[B,K,3,L]: deviation from the bank median in repeat units + periodic
    encoding. A +-k*Delta repeat alias reads dev ~ +-k while sharing the GR
    projection -- this is what makes repeats distinguishable at all."""
    m = candidate_mask.to(candidate_tvt.dtype)
    filled = candidate_tvt.masked_fill(~candidate_mask, float("nan"))
    med = filled.nanmedian(dim=1).values                     # [B,L]
    med = torch.where(torch.isnan(med), torch.zeros_like(med), med)
    dev = (candidate_tvt - med[:, None]) / delta_ft[:, None, None].clamp_min(1.0)
    dev = dev.clamp(-4.0, 4.0)
    two_pi = 2.0 * torch.pi
    out = torch.stack([dev, torch.sin(two_pi * dev), torch.cos(two_pi * dev)],
                      dim=2)
    return out * m[:, :, None]


def _masked_softmax(logits: Tensor, mask: Tensor, dim: int) -> Tensor:
    masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    probability = torch.softmax(masked, dim=dim)
    return probability * mask.to(probability.dtype)


def _path_geometry(candidate_tvt: Tensor, md: Tensor, mask: Tensor, scale_ft: float) -> Tensor:
    """Translation-invariant path descriptors available at inference."""
    delta_md = torch.diff(md, dim=-1, prepend=md[:, :1]).clamp_min(1.0e-3)
    delta_tvt = torch.diff(candidate_tvt, dim=-1, prepend=candidate_tvt[..., :1])
    slope = delta_tvt / delta_md[:, None]
    delta_slope = torch.diff(slope, dim=-1, prepend=slope[..., :1])
    curvature = delta_slope / delta_md[:, None]
    relative = (candidate_tvt - candidate_tvt[..., :1]) / max(float(scale_ft), 1.0e-3)
    geometry = torch.stack(
        [relative, slope.clamp(-2.0, 2.0), (10.0 * curvature).clamp(-2.0, 2.0)],
        dim=2,
    )
    return geometry * mask[:, :, None].to(geometry.dtype)


def anchor_relative_angle_energy(
    candidate_tvt: Tensor,
    md: Tensor,
    mask: Tensor,
    supports_ft: tuple[float, ...] = (32.0, 64.0, 128.0, 256.0),
) -> Tensor:
    """Mean absolute secant angle to the horizontal anchor, in degrees.

    Search indices are derived from physical MD distances. Padded MD values are
    made monotonic before ``searchsorted`` and are excluded by ``mask``.
    """
    if candidate_tvt.ndim != 3 or md.ndim != 2 or mask.shape != candidate_tvt.shape:
        raise ValueError("candidate_tvt, md and mask must have shapes [B,K,L], [B,L], [B,K,L]")
    batch_size, candidate_count, length = candidate_tvt.shape
    row_mask = mask.any(dim=1)
    valid_count = row_mask.sum(dim=1).clamp_min(1)
    last_index = (valid_count - 1).clamp_max(length - 1)
    last_md = md.gather(1, last_index[:, None])
    position = torch.arange(length, device=md.device)[None]
    padded_md = last_md + (position - last_index[:, None] + 1).clamp_min(1).to(md.dtype)
    monotonic_md = torch.where(row_mask, md, padded_md)

    energies: list[Tensor] = []
    for support in supports_ft:
        if float(support) <= 0.0:
            raise ValueError("angle supports must be positive")
        previous = torch.searchsorted(
            monotonic_md.contiguous(),
            (md - float(support)).contiguous(),
            right=False,
        ).clamp_max(length - 1)
        previous_md = monotonic_md.gather(1, previous)
        gather_index = previous[:, None].expand(batch_size, candidate_count, length)
        previous_tvt = candidate_tvt.gather(2, gather_index)
        previous_valid = mask.gather(2, gather_index)
        denominator = md - previous_md
        valid = mask & previous_valid & (denominator[:, None] > 1.0e-3)
        angle = torch.rad2deg(
            torch.atan2(candidate_tvt - previous_tvt, denominator[:, None].clamp_min(1.0e-3))
        ).abs()
        count = valid.sum(dim=-1).clamp_min(1)
        energies.append((angle * valid.to(angle.dtype)).sum(dim=-1) / count)
    return torch.stack(energies, dim=-1).mean(dim=-1)


def angle_tiebreak_scores(
    score: Tensor,
    angle_energy: Tensor,
    candidate_valid: Tensor,
    shortlist: int,
) -> Tensor:
    """Retain neural top-K candidates and rank that shortlist by angle only."""
    if score.shape != angle_energy.shape or score.shape != candidate_valid.shape:
        raise ValueError("score, angle_energy and candidate_valid must share shape [B,K]")
    if shortlist <= 0:
        return score
    k = min(max(int(shortlist), 1), score.shape[1])
    admissible = score.masked_fill(~candidate_valid, -1.0e4).topk(k, dim=1).indices
    selection_score = torch.full_like(score, -1.0e4)
    selected_energy = angle_energy.gather(1, admissible).to(selection_score.dtype)
    selection_score.scatter_(1, admissible, -selected_energy)
    return selection_score.masked_fill(~candidate_valid, -1.0e4)


class PairwiseDivergenceHead(nn.Module):
    """Compare two shortlisted candidates ONLY where their paths diverge.

    Input per pair: the fused per-point features of both candidates and their
    signed TVT gap, masked to |gap| > threshold. Output: logit that candidate
    i is closer to the truth than candidate j (trained both orders).
    """

    def __init__(self, channels: int, threshold_ft: float = 2.0) -> None:
        super().__init__()
        self.threshold_ft = float(threshold_ft)
        self.mix = nn.Sequential(
            nn.Conv1d(2 * channels + 1, channels, 1),
            nn.GELU(),
            nn.Conv1d(channels, channels, 5, padding=2, groups=channels),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels // 2),
            nn.GELU(),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, feats_i: Tensor, feats_j: Tensor, tvt_i: Tensor,
                tvt_j: Tensor, common: Tensor) -> Tensor:
        """feats_*: [P,H,L], tvt_*: [P,L], common: [P,L] -> logits [P]."""
        gap = tvt_i - tvt_j
        zone = common & (gap.abs() > self.threshold_ft)
        signed = (gap / max(self.threshold_ft, 1.0e-3)).clamp(-8.0, 8.0)
        x = torch.cat(
            [feats_i - feats_j, feats_i + feats_j, signed[:, None]], dim=1)
        x = self.mix(x) * zone[:, None].to(x.dtype)
        denom = zone.sum(dim=-1).clamp_min(1).to(x.dtype)
        pooled = x.sum(dim=-1) / denom[:, None]
        logit = self.head(pooled)[:, 0]
        # pairs with no divergence zone carry no information
        return logit * zone.any(dim=-1).to(logit.dtype)


class GlobalPFCurveRanker(nn.Module):
    """Rank a bank of complete trajectories from their projected GR signals.

    Expected inference fields:

    ``horizontal`` [B,2,L], ``candidates`` [B,K,2,L], ``mask`` [B,L],
    ``candidate_mask`` [B,K,L], ``candidate_tvt`` [B,K,L], ``md`` [B,L],
    and optionally ``candidate_valid`` [B,K].
    """

    def __init__(
        self,
        encoder: GeologicalSignalEncoder,
        config: GlobalCurveRankerConfig | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config or GlobalCurveRankerConfig()
        cfg = self.config
        # A pure per-curve scorer must judge a curve on its OWN merit only.
        # absolute_scoring bypasses the set competition; it is incompatible
        # with any feature that reads bank-level statistics or the kriging
        # construct, which would make the score depend on the rest of the
        # bank again. Enforce it here rather than trust the caller.
        if cfg.absolute_scoring:
            offenders = [
                name for name, on in (
                    ("divergence_weighted_pooling",
                     cfg.divergence_weighted_pooling),
                    ("use_strat_position", cfg.use_strat_position),
                    ("candidate_extra_dim", cfg.candidate_extra_dim > 0),
                    ("field_context_dim", cfg.field_context_dim > 0),
                ) if on
            ]
            if offenders:
                raise ValueError(
                    "absolute_scoring is a pure per-curve scorer and cannot "
                    "be combined with bank/kriging-dependent features: "
                    + ", ".join(offenders))
        embedding = encoder.config.embedding_channels
        levels = len(encoder.config.context_scales_ft)

        self.level_interactions = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(4 * embedding, cfg.hidden_channels, 1),
                nn.GELU(),
                nn.Conv1d(
                    cfg.hidden_channels,
                    cfg.hidden_channels,
                    5,
                    padding=2,
                    groups=cfg.hidden_channels,
                ),
                nn.GELU(),
            )
            for _ in range(levels)
        )
        fusion_inputs = levels * cfg.hidden_channels
        geometry_channels = 3 + (3 if cfg.use_strat_position else 0)
        if cfg.use_path_geometry:
            self.geometry_projection = nn.Sequential(
                nn.Conv1d(geometry_channels, cfg.hidden_channels // 2, 1),
                nn.GELU(),
            )
            fusion_inputs += cfg.hidden_channels // 2
        else:
            self.geometry_projection = None
        if cfg.local_info_channel:
            self.local_info_projection = nn.Sequential(
                nn.Conv1d(1, cfg.hidden_channels // 4, 1),
                nn.GELU(),
            )
            fusion_inputs += cfg.hidden_channels // 4
        else:
            self.local_info_projection = None
        self.pairwise_head = (
            PairwiseDivergenceHead(cfg.hidden_channels,
                                   cfg.pairwise_divergence_threshold_ft)
            if cfg.pairwise_shortlist > 0 else None
        )
        conditioning = cfg.candidate_extra_dim + cfg.field_context_dim
        if conditioning > 0:
            self.conditioning_projection = nn.Sequential(
                nn.Linear(cfg.hidden_channels + conditioning,
                          cfg.hidden_channels),
                nn.LayerNorm(cfg.hidden_channels),
                nn.GELU(),
            )
        else:
            self.conditioning_projection = None
        self.level_fusion = nn.Sequential(
            nn.Conv1d(fusion_inputs, cfg.hidden_channels, 1),
            _ChannelLayerNorm(cfg.hidden_channels),
            nn.GELU(),
        )
        self.global_tcn = nn.ModuleList(
            _GlobalResidualBlock(cfg.hidden_channels, 2**layer, cfg.dropout)
            for layer in range(cfg.tcn_layers)
        )
        self.evidence_head = nn.Conv1d(cfg.hidden_channels, 1, 1)
        self.attention_head = nn.Conv1d(cfg.hidden_channels, 1, 1)
        self.curve_projection = nn.Sequential(
            nn.Linear(2 * cfg.hidden_channels, cfg.hidden_channels),
            nn.LayerNorm(cfg.hidden_channels),
            nn.GELU(),
        )
        set_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_channels,
            nhead=cfg.set_attention_heads,
            dim_feedforward=4 * cfg.hidden_channels,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.candidate_context = nn.TransformerEncoder(
            set_layer, num_layers=cfg.set_attention_layers
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_channels),
            nn.Linear(cfg.hidden_channels, cfg.hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_channels // 2, 1),
        )

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        horizontal = batch["horizontal"]
        candidates = batch["candidates"]
        mask = batch["mask"].bool()
        candidate_mask = batch["candidate_mask"].bool()
        candidate_tvt = batch["candidate_tvt"]
        md = batch["md"]
        if horizontal.ndim != 3 or candidates.ndim != 4:
            raise ValueError("horizontal and candidates must have shapes [B,2,L] and [B,K,2,L]")
        batch_size, candidate_count, channels, length = candidates.shape
        if horizontal.shape != (batch_size, channels, length):
            raise ValueError("horizontal and candidates must share B, C and L")
        if candidate_mask.shape != (batch_size, candidate_count, length):
            raise ValueError("candidate_mask must have shape [B,K,L]")
        if candidate_tvt.shape != (batch_size, candidate_count, length):
            raise ValueError("candidate_tvt must have shape [B,K,L]")
        if md.shape != (batch_size, length):
            raise ValueError("md must have shape [B,L]")
        candidate_valid = batch.get(
            "candidate_valid",
            candidate_mask.any(dim=-1),
        ).bool()
        if not bool(candidate_valid.any(dim=1).all()):
            raise ValueError("every bank must contain at least one valid candidate")

        horizontal_output = self.encoder.encode_horizontal(horizontal, mask)
        flat_candidates = candidates.reshape(batch_size * candidate_count, channels, length)
        flat_candidate_mask = candidate_mask.reshape(batch_size * candidate_count, length)
        candidate_output = self.encoder.encode_typewell(flat_candidates, flat_candidate_mask)
        common = mask[:, None] & candidate_mask
        flat_common = common.reshape(batch_size * candidate_count, length)

        interactions: list[Tensor] = []
        for horizontal_level, candidate_level, head in zip(
            horizontal_output["levels"], candidate_output["levels"], self.level_interactions
        ):
            h = horizontal_level[:, None].expand(-1, candidate_count, -1, -1)
            t = candidate_level.reshape(batch_size, candidate_count, -1, length)
            pair = torch.cat([h, t, (h - t).abs(), h * t], dim=2)
            interactions.append(head(pair.reshape(batch_size * candidate_count, -1, length)))

        # local GR informativeness w(MD): per-well, bank-free [B,L] -> [B,K,L]
        info = None
        if self.config.local_info_channel or self.config.local_info_pool:
            info = batch.get("local_info")
            if info is None:
                info = torch.ones(batch_size, length,
                                  device=candidate_tvt.device,
                                  dtype=candidate_tvt.dtype)
            info = info.to(candidate_tvt.dtype)

        fused_inputs = interactions
        if self.geometry_projection is not None:
            geometry = _path_geometry(candidate_tvt, md, common, self.config.path_scale_ft)
            if self.config.use_strat_position:
                delta_ft = batch.get(
                    "repeat_delta",
                    torch.full((batch_size,),
                               float(self.config.strat_delta_default_ft),
                               device=candidate_tvt.device,
                               dtype=candidate_tvt.dtype),
                ).to(candidate_tvt.dtype)
                strat = _strat_position_channels(candidate_tvt, common, delta_ft)
                geometry = torch.cat([geometry, strat], dim=2)
            geometry_channels = geometry.shape[2]
            fused_inputs.append(
                self.geometry_projection(
                    geometry.reshape(batch_size * candidate_count,
                                     geometry_channels, length))
            )
        if self.local_info_projection is not None:
            info_ch = info[:, None, None, :].expand(
                batch_size, candidate_count, 1, length
            ).reshape(batch_size * candidate_count, 1, length)
            fused_inputs.append(self.local_info_projection(info_ch))
        local = self.level_fusion(torch.cat(fused_inputs, dim=1))
        local = local * flat_common[:, None].to(local.dtype)
        point_weight = None
        if self.config.divergence_weighted_pooling:
            div_w = bank_divergence_weight(
                candidate_tvt, common, self.config.divergence_pool_strength)
            point_weight = div_w[:, None, :].expand(
                batch_size, candidate_count, length
            ).reshape(batch_size * candidate_count, length)
        if self.config.local_info_pool:
            # focus the token pooling on informative positions; mean-normalized
            # per well so it reweights rather than globally rescales
            s = float(self.config.local_info_pool_strength)
            w = 1.0 + s * (info - info.mean(dim=1, keepdim=True))
            w = w.clamp_min(0.05)[:, None, :].expand(
                batch_size, candidate_count, length
            ).reshape(batch_size * candidate_count, length)
            point_weight = w if point_weight is None else point_weight * w
        tokens, token_mask = _masked_adaptive_average(
            local, flat_common, self.config.global_tokens,
            point_weight=point_weight,
        )
        for block in self.global_tcn:
            tokens = block(tokens, token_mask)

        attention_logits = self.attention_head(tokens)[:, 0]
        attention = _masked_softmax(attention_logits, token_mask, dim=-1)
        attended = (tokens * attention[:, None]).sum(dim=-1)
        denominator = token_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(tokens.dtype)
        mean = (tokens * token_mask[:, None].to(tokens.dtype)).sum(dim=-1) / denominator
        curve_embedding = self.curve_projection(torch.cat([attended, mean], dim=-1))
        curve_embedding = curve_embedding.reshape(batch_size, candidate_count, -1)
        if self.conditioning_projection is not None:
            extras = []
            if self.config.candidate_extra_dim > 0:
                extra = batch.get("candidate_extra")
                if extra is None:
                    extra = curve_embedding.new_zeros(
                        batch_size, candidate_count,
                        self.config.candidate_extra_dim)
                extras.append(extra.to(curve_embedding.dtype))
            if self.config.field_context_dim > 0:
                context = batch.get("field_context")
                if context is None:
                    context = curve_embedding.new_zeros(
                        batch_size, self.config.field_context_dim)
                extras.append(context.to(curve_embedding.dtype)[:, None].expand(
                    -1, candidate_count, -1))
            curve_embedding = self.conditioning_projection(
                torch.cat([curve_embedding, *extras], dim=-1))
        if self.config.absolute_scoring:
            # verifier mode: no cross-candidate mixing -> the score of a
            # curve does not depend on which other curves are in the bank
            contextual = curve_embedding
        else:
            contextual = self.candidate_context(
                curve_embedding,
                src_key_padding_mask=~candidate_valid,
            )
        score = self.score_head(contextual).squeeze(-1)
        score = score.masked_fill(~candidate_valid, -1.0e4)
        angle_energy = anchor_relative_angle_energy(
            candidate_tvt,
            md,
            common,
            self.config.angle_supports_ft,
        )
        selection_score = angle_tiebreak_scores(
            score,
            angle_energy,
            candidate_valid,
            self.config.angle_tiebreak_shortlist,
        )
        probability = _masked_softmax(score, candidate_valid, dim=1)
        entropy = -(probability.clamp_min(1.0e-8).log() * probability).sum(dim=1)
        normalizer = candidate_valid.sum(dim=1).clamp_min(2).to(score.dtype).log()
        confidence = 1.0 - entropy / normalizer

        pairwise_logits = None
        pairwise_pairs = None
        if self.pairwise_head is not None:
            n = min(int(self.config.pairwise_shortlist), candidate_count)
            top = score.masked_fill(~candidate_valid, -1.0e4).topk(n, dim=1).indices
            pair_i, pair_j = torch.triu_indices(
                n, n, offset=1, device=score.device)
            idx_i = top[:, pair_i]                                    # [B,P]
            idx_j = top[:, pair_j]
            local_bk = local.reshape(batch_size, candidate_count, -1, length)
            def _gather(idx: Tensor, source: Tensor) -> Tensor:
                expanded = idx[:, :, None, None].expand(
                    -1, -1, source.shape[2], length)
                return source.gather(1, expanded)
            f_i = _gather(idx_i, local_bk).reshape(-1, local_bk.shape[2], length)
            f_j = _gather(idx_j, local_bk).reshape(-1, local_bk.shape[2], length)
            t_i = candidate_tvt.gather(
                1, idx_i[:, :, None].expand(-1, -1, length)).reshape(-1, length)
            t_j = candidate_tvt.gather(
                1, idx_j[:, :, None].expand(-1, -1, length)).reshape(-1, length)
            c_ij = (common.gather(1, idx_i[:, :, None].expand(-1, -1, length))
                    & common.gather(1, idx_j[:, :, None].expand(-1, -1, length))
                    ).reshape(-1, length)
            pairwise_logits = self.pairwise_head(
                f_i, f_j, t_i, t_j, c_ij).reshape(batch_size, -1)
            pairwise_pairs = torch.stack([idx_i, idx_j], dim=-1)      # [B,P,2]

        return {
            **({"pairwise_logits": pairwise_logits,
                "pairwise_pairs": pairwise_pairs}
               if pairwise_logits is not None else {}),
            "score": score,
            "selection_score": selection_score,
            "angle_energy": angle_energy,
            "probability": probability,
            "confidence": confidence.clamp(0.0, 1.0),
            "candidate_embedding": contextual,
            "token_attention": attention.reshape(
                batch_size, candidate_count, self.config.global_tokens
            ),
            "local_evidence": self.evidence_head(tokens)[:, 0].reshape(
                batch_size, candidate_count, self.config.global_tokens
            ),
            "token_mask": token_mask.reshape(
                batch_size, candidate_count, self.config.global_tokens
            ),
        }


def global_curve_ranking_loss(
    batch: dict[str, Tensor],
    output: dict[str, Tensor],
    config: GlobalCurveRankingLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Physically graded listwise loss with model-hard trajectory aliases."""
    cfg = config or GlobalCurveRankingLossConfig()
    score = output["score"].float()
    error = batch["candidate_error_ft"].float()
    valid = batch.get("candidate_valid", torch.isfinite(error)).bool() & torch.isfinite(error)
    if not bool(valid.any(dim=1).all()):
        raise ValueError("every bank must have a finite candidate error")
    masked_error = error.masked_fill(~valid, float("inf"))
    masked_score = score.masked_fill(~valid, -1.0e4)
    tau = max(float(cfg.target_tau_ft), 1.0e-4)
    temperature = max(float(cfg.score_temperature), 1.0e-4)

    target_logits = (-masked_error / tau).masked_fill(~valid, -1.0e4)
    target = torch.softmax(target_logits, dim=1) * valid.to(score.dtype)
    log_probability = torch.log_softmax(masked_score / temperature, dim=1)
    listwise = -(target * log_probability).sum(dim=1).mean()

    best_error, best_index = masked_error.min(dim=1)
    best_score = masked_score.gather(1, best_index[:, None])[:, 0]

    # Retrieval is a set-valued objective.  Reward probability mass assigned
    # to any physically acceptable curve; if the bank has no such curve, use
    # its oracle so that the row still provides a useful gradient.
    acceptable = valid & (masked_error <= float(cfg.retrieval_tolerance_ft))
    bank_has_acceptable = acceptable.any(dim=1)
    oracle_mask = torch.zeros_like(acceptable).scatter(1, best_index[:, None], True)
    recall_positive = torch.where(
        bank_has_acceptable[:, None], acceptable, oracle_mask
    )
    scaled_score = masked_score / temperature
    positive_log_mass = torch.logsumexp(
        scaled_score.masked_fill(~recall_positive, -1.0e4), dim=1
    ) - torch.logsumexp(scaled_score, dim=1)
    recall_mass = -positive_log_mass.mean()

    # The desired top-K is the K physically closest valid curves in each
    # bank.  Pairwise separation of this set from its complement directly
    # trains a homogeneous shortlist instead of only a correct top-1.
    retrieval_label = max(int(cfg.retrieval_topk), 1)
    retrieval_k = min(retrieval_label, score.shape[1])
    valid_count = valid.sum(dim=1)
    target_count = valid_count.clamp_max(retrieval_k)
    error_order = torch.argsort(masked_error, dim=1)
    error_rank = torch.empty_like(error_order)
    rank_values = torch.arange(score.shape[1], device=score.device)[None].expand_as(error_order)
    error_rank.scatter_(1, error_order, rank_values)
    target_topk = valid & (error_rank < target_count[:, None])
    outside_topk = valid & ~target_topk
    pair_valid = target_topk[:, :, None] & outside_topk[:, None, :]
    pair_rows = F.softplus(
        float(cfg.topk_margin)
        + masked_score[:, None, :]
        - masked_score[:, :, None]
    )
    topk_membership = (
        (pair_rows * pair_valid.to(pair_rows.dtype)).sum()
        / pair_valid.sum().clamp_min(1)
    )

    alias_mask = valid & (masked_error >= best_error[:, None] + float(cfg.hard_alias_gap_ft))
    alias_score = masked_score.masked_fill(~alias_mask, -1.0e4)
    topk = min(max(int(cfg.hard_alias_topk), 1), score.shape[1])
    hard_score = alias_score.topk(topk, dim=1).values
    hard_valid = hard_score > -5.0e3
    hard_rows = F.softplus(
        float(cfg.hard_alias_margin) + hard_score - best_score[:, None]
    )
    hard_alias = (hard_rows * hard_valid).sum() / hard_valid.sum().clamp_min(1)

    probability = _masked_softmax(masked_score / temperature, valid, dim=1)
    risk = (probability * masked_error.masked_fill(~valid, 0.0).clamp_max(100.0)).sum(dim=1).mean() / 100.0

    # ft-proportional neighbor margin: every ordered pair (i better, j worse)
    # with gap >= min_gap must be separated by per_ft * min(gap, cap)
    neighbor_margin = score.new_zeros(())
    if float(cfg.neighbor_margin_weight) > 0.0:
        gap = masked_error[:, None, :] - masked_error[:, :, None]  # e_j - e_i
        pair_ok = (valid[:, :, None] & valid[:, None, :]
                   & (gap >= float(cfg.neighbor_margin_min_gap_ft))
                   & torch.isfinite(gap))
        target_margin = float(cfg.neighbor_margin_per_ft) * gap.clamp_max(
            float(cfg.neighbor_margin_cap_ft))
        separation = masked_score[:, :, None] - masked_score[:, None, :]
        rows = F.softplus(target_margin - separation)
        neighbor_margin = (
            (rows * pair_ok.to(rows.dtype)).sum()
            / pair_ok.sum().clamp_min(1)
        )

    # pairwise divergence head: which of the two shortlisted curves is closer
    pairwise = score.new_zeros(())
    if (float(cfg.pairwise_weight) > 0.0
            and output.get("pairwise_logits") is not None):
        logits = output["pairwise_logits"].float()          # [B,P]
        pairs = output["pairwise_pairs"]                     # [B,P,2]
        err_i = masked_error.gather(1, pairs[..., 0])
        err_j = masked_error.gather(1, pairs[..., 1])
        label = (err_i < err_j).to(logits.dtype)
        pgap = (err_i - err_j).abs()
        pair_ok = (torch.isfinite(err_i) & torch.isfinite(err_j)
                   & (pgap >= float(cfg.neighbor_margin_min_gap_ft)))
        weight = pgap.clamp_max(float(cfg.neighbor_margin_cap_ft)) \
            / float(cfg.neighbor_margin_cap_ft)
        bce = F.binary_cross_entropy_with_logits(
            logits, label, reduction="none")
        pairwise = ((bce * weight * pair_ok.to(bce.dtype)).sum()
                    / pair_ok.sum().clamp_min(1))

    # verifier regression: sigmoid(score) -> exp(-error/tau)
    quality_regression = score.new_zeros(())
    if float(cfg.quality_regression_weight) > 0.0:
        q_target = torch.exp(
            -masked_error.clamp_max(200.0) / max(float(cfg.quality_tau_ft),
                                                 1.0e-3))
        q_hat = torch.sigmoid(score)
        q_res = (q_hat - q_target).masked_fill(~valid, 0.0)
        quality_regression = F.huber_loss(
            q_res, torch.zeros_like(q_res), delta=0.25, reduction="sum"
        ) / valid.sum().clamp_min(1)

    total = (
        float(cfg.listwise_weight) * listwise
        + float(cfg.recall_mass_weight) * recall_mass
        + float(cfg.topk_membership_weight) * topk_membership
        + float(cfg.hard_alias_weight) * hard_alias
        + float(cfg.risk_weight) * risk
        + float(cfg.neighbor_margin_weight) * neighbor_margin
        + float(cfg.pairwise_weight) * pairwise
        + float(cfg.quality_regression_weight) * quality_regression
    )

    selection_score = output.get("selection_score", masked_score).float()
    selection_score = selection_score.masked_fill(~valid, -1.0e4)
    raw_selected = masked_score.argmax(dim=1)
    raw_selected_error = masked_error.gather(1, raw_selected[:, None])[:, 0]
    selected = selection_score.argmax(dim=1)
    selected_error = masked_error.gather(1, selected[:, None])[:, 0]
    metrics: dict[str, Tensor] = {
        "loss": total.detach(),
        "listwise": listwise.detach(),
        "recall_mass": recall_mass.detach(),
        "topk_membership": topk_membership.detach(),
        "hard_alias": hard_alias.detach(),
        "risk": risk.detach(),
        "neighbor_margin": neighbor_margin.detach(),
        "pairwise": pairwise.detach(),
        "quality_regression": quality_regression.detach(),
        "top1_accuracy": (selected == best_index).float().mean().detach(),
        "selected_rmse_ft": torch.sqrt(selected_error.square().mean()).detach(),
        "oracle_rmse_ft": torch.sqrt(best_error.square().mean()).detach(),
        # Epoch aggregation must average squared errors before taking sqrt.
        "selected_mse_ft2": selected_error.square().mean().detach(),
        "raw_selected_mse_ft2": raw_selected_error.square().mean().detach(),
        "oracle_mse_ft2": best_error.square().mean().detach(),
        "mean_confidence": output["confidence"].mean().detach(),
        "bank_positive_rate": bank_has_acceptable.float().mean().detach(),
    }
    # coherence metrics: does a high score really mean a close curve?
    with torch.no_grad():
        rank_of = lambda x, m: torch.argsort(  # noqa: E731
            torch.argsort(x.masked_fill(~m, float("inf")), dim=1), dim=1
        ).float()
        rs = rank_of(-masked_score, valid)
        re = rank_of(masked_error, valid)
        n_v = valid.sum(dim=1).clamp_min(2).float()
        rs = rs.masked_fill(~valid, 0.0)
        re = re.masked_fill(~valid, 0.0)
        ms = (rs.sum(dim=1) / n_v)[:, None]
        me = (re.sum(dim=1) / n_v)[:, None]
        cov = ((rs - ms) * (re - me) * valid).sum(dim=1)
        sd = (((rs - ms) ** 2 * valid).sum(dim=1).sqrt()
              * ((re - me) ** 2 * valid).sum(dim=1).sqrt()).clamp_min(1e-6)
        metrics["score_error_spearman"] = (cov / sd).mean().detach()
        metrics["top1_within_2ft_of_oracle"] = (
            (selected_error <= best_error + 2.0).float().mean().detach())
    score_topk = masked_score.topk(min(2, score.shape[1]), dim=1).values
    if score_topk.shape[1] == 2:
        metrics["top1_top2_score_margin"] = (
            score_topk[:, 0] - score_topk[:, 1]
        ).mean().detach()
    if "candidate_tvt" in batch and "candidate_mask" in batch:
        curve_k = min(5, score.shape[1])
        curve_indices = masked_score.topk(curve_k, dim=1).indices
        gather_path = curve_indices[..., None].expand(-1, -1, batch["candidate_tvt"].shape[-1])
        top_paths = batch["candidate_tvt"].gather(1, gather_path)
        top_masks = batch["candidate_mask"].bool().gather(1, gather_path)
        pair_mask = top_masks[:, :, None] & top_masks[:, None, :]
        pair_delta = top_paths[:, :, None] - top_paths[:, None, :]
        pair_count = pair_mask.sum(dim=-1).clamp_min(1)
        pair_rmse = torch.sqrt(
            (pair_delta.square() * pair_mask.to(pair_delta.dtype)).sum(dim=-1)
            / pair_count
        )
        metrics["top5_diameter_rmse_ft"] = pair_rmse.amax(dim=(1, 2)).mean().detach()
    retrieval_indices = masked_score.topk(retrieval_k, dim=1).indices
    retrieval_errors = masked_error.gather(1, retrieval_indices)
    retrieval_valid = valid.gather(1, retrieval_indices)
    retrieval_denominator = retrieval_valid.sum(dim=1).clamp_min(1)
    retrieval_mean_error = (
        retrieval_errors.masked_fill(~retrieval_valid, 0.0).sum(dim=1)
        / retrieval_denominator
    )
    metrics[f"top{retrieval_label}_mean_error_ft"] = retrieval_mean_error.mean().detach()
    sorted_retrieval_error = retrieval_errors.masked_fill(~retrieval_valid, float("inf")).sort(dim=1).values
    q90_index = (
        torch.ceil(0.9 * retrieval_denominator.to(torch.float32)).to(torch.long) - 1
    ).clamp_min(0)
    metrics[f"top{retrieval_label}_q90_error_ft"] = (
        sorted_retrieval_error.gather(1, q90_index[:, None])[:, 0].mean().detach()
    )
    for tolerance in cfg.recall_tolerances_ft:
        top5_k = min(5, score.shape[1])
        top_indices = masked_score.topk(top5_k, dim=1).indices
        top_errors = masked_error.gather(1, top_indices)
        key = str(float(tolerance)).rstrip("0").rstrip(".")
        metrics[f"top5_recall_{key}ft"] = (
            top_errors.min(dim=1).values <= float(tolerance)
        ).float().mean().detach()
        bank_hit = best_error <= float(tolerance)
        retrieval_hit = (
            retrieval_errors.masked_fill(~retrieval_valid, float("inf")).min(dim=1).values
            <= float(tolerance)
        )
        retrieval_precision = (
            ((retrieval_errors <= float(tolerance)) & retrieval_valid).sum(dim=1)
            / retrieval_denominator
        )
        available_positive = ((masked_error <= float(tolerance)) & valid).sum(dim=1)
        precision_ceiling = (
            available_positive.clamp_max(retrieval_k) / retrieval_denominator
        )
        metrics[f"bank_recall_{key}ft"] = bank_hit.float().mean().detach()
        metrics[f"top{retrieval_label}_recall_{key}ft"] = retrieval_hit.float().mean().detach()
        metrics[f"top{retrieval_label}_precision_{key}ft"] = retrieval_precision.mean().detach()
        metrics[f"bank_top{retrieval_label}_precision_ceiling_{key}ft"] = (
            precision_ceiling.mean().detach()
        )
        metrics[f"top{retrieval_label}_conditional_recall_{key}ft"] = (
            (retrieval_hit & bank_hit).sum().to(torch.float32)
            / bank_hit.sum().clamp_min(1)
        ).detach()
    return total, metrics


__all__ = [
    "GlobalCurveRankerConfig",
    "GlobalCurveRankingLossConfig",
    "GlobalPFCurveRanker",
    "PairwiseDivergenceHead",
    "anchor_relative_angle_energy",
    "angle_tiebreak_scores",
    "bank_divergence_weight",
    "global_curve_ranking_loss",
]
