"""TST3D-inspired differentiable Typewell reader.

This module starts from the core idea in TST3D: a Typewell reading is not a
free pointwise similarity matrix.  It is a structural trajectory hypothesis
through the Typewell.  Each hypothesis samples the Typewell GR along a plausible
path and is scored by how well the resulting forward-modeled GR explains the
horizontal GR.

The first implementation is intentionally small and auditable:
  - candidate trajectories are local affine corrections around the geometry path;
  - evidence is a robust GR reconstruction score;
  - the output remains a distribution over hypotheses, so ambiguity is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from models.geological_feature_pyramid import FixedGeologicalFrontEnd


@dataclass
class TST3DForwardReaderConfig:
    offsets: tuple[float, ...] = (-24.0, -16.0, -8.0, -4.0, 0.0, 4.0, 8.0, 16.0, 24.0)
    residual_rates: tuple[float, ...] = (-1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5)
    candidate_reference_mode: str = "geometry"
    global_start_fractions: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
    global_end_fractions: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
    trajectory_family: str = "affine"
    curvatures: tuple[float, ...] = (-0.5, 0.0, 0.5)
    break_positions: tuple[float, ...] = (-0.5, 0.0, 0.5)
    post_rate_deltas: tuple[float, ...] = (-0.5, 0.0, 0.5)
    rupture_jumps: tuple[float, ...] = (0.0,)
    spline_knot_values: tuple[float, ...] = (-24.0, -12.0, 0.0, 12.0, 24.0)
    oscillation_amplitudes: tuple[float, ...] = (0.0, 8.0, 16.0)
    oscillation_frequencies: tuple[float, ...] = (1.0, 2.0)
    oscillation_phases: tuple[float, ...] = (0.0, 1.57079632679)
    evidence_temperature: float = 0.08
    geometry_prior_sigma_bins: float = 48.0
    normalize_gr: bool = True
    smooth_reconstruction: bool = True
    score_mode: str = "gr"
    primitive_weights: tuple[float, ...] = (0.5, 0.5, 1.0, 0.75, 1.25, 1.25, 0.75, 0.75, 0.35, 0.35)


@dataclass
class TST3DLearnedMatcherConfig(TST3DForwardReaderConfig):
    scorer_hidden: int = 64
    scorer_dropout: float = 0.05
    residual_norm_bins: float = 32.0
    fixed_score_weight: float = 0.10
    matcher_kind: str = "local_conv"


def valid_group_count(channels: int, max_groups: int = 8) -> int:
    for group_count in range(min(max_groups, channels), 0, -1):
        if channels % group_count == 0:
            return group_count
    return 1


def _flat_meshgrid(*values: Tensor) -> tuple[Tensor, ...]:
    grids = torch.meshgrid(*values, indexing="ij")
    return tuple(g.reshape(-1) for g in grids)


def _piecewise_linear_spline(centered: Tensor, left: Tensor, mid: Tensor, right: Tensor) -> Tensor:
    left_alpha = (centered + 1.0).clamp(0.0, 1.0)
    right_alpha = centered.clamp(0.0, 1.0)
    left_branch = (1.0 - left_alpha)[None, :] * left[:, None] + left_alpha[None, :] * mid[:, None]
    right_branch = (1.0 - right_alpha)[None, :] * mid[:, None] + right_alpha[None, :] * right[:, None]
    return torch.where(centered[None, :] <= 0.0, left_branch, right_branch)


def structured_candidate_trajectories(
    geometry_index: Tensor,
    typewell_length: int,
    reference_mode: str,
    family: str,
    offsets: Tensor,
    rates: Tensor,
    global_start_fractions: Tensor,
    global_end_fractions: Tensor,
    curvatures: Tensor,
    break_positions: Tensor,
    post_rate_deltas: Tensor,
    rupture_jumps: Tensor,
    spline_knot_values: Tensor,
    oscillation_amplitudes: Tensor,
    oscillation_frequencies: Tensor,
    oscillation_phases: Tensor,
) -> Tensor:
    """Build structured Typewell trajectories.

    reference_mode:
      - geometry: residual trajectories are added around geometry_index.
      - global: residual trajectories are added around absolute Typewell
        start/end paths, independent of geometry_index.

    family:
      - affine: offset + signed rate
      - quadratic: affine + low-frequency curvature
      - piecewise: affine + post-break slope change and optional durable jump
      - spline: three-knot low-frequency residual path
      - oscillatory: affine + bounded sinusoidal residual
      - all: concatenation of the above banks
    """
    if geometry_index.ndim != 2:
        raise ValueError("geometry_index must have shape [B, P].")
    _, points = geometry_index.shape
    dtype = geometry_index.dtype
    device = geometry_index.device
    centered = torch.linspace(-1.0, 1.0, points, device=device, dtype=dtype)
    span = float(max(points - 1, 1))
    offsets = offsets.to(device=device, dtype=dtype)
    rates = rates.to(device=device, dtype=dtype)
    global_start_fractions = global_start_fractions.to(device=device, dtype=dtype)
    global_end_fractions = global_end_fractions.to(device=device, dtype=dtype)
    curvatures = curvatures.to(device=device, dtype=dtype)
    break_positions = break_positions.to(device=device, dtype=dtype)
    post_rate_deltas = post_rate_deltas.to(device=device, dtype=dtype)
    rupture_jumps = rupture_jumps.to(device=device, dtype=dtype)
    spline_knot_values = spline_knot_values.to(device=device, dtype=dtype)
    oscillation_amplitudes = oscillation_amplitudes.to(device=device, dtype=dtype)
    oscillation_frequencies = oscillation_frequencies.to(device=device, dtype=dtype)
    oscillation_phases = oscillation_phases.to(device=device, dtype=dtype)

    def affine_bank() -> Tensor:
        off, rate = _flat_meshgrid(offsets, rates)
        return off[:, None] + rate[:, None] * centered[None, :] * span

    def quadratic_bank() -> Tensor:
        off, rate, curvature = _flat_meshgrid(offsets, rates, curvatures)
        bowl = centered.square() - centered.square().mean()
        return off[:, None] + rate[:, None] * centered[None, :] * span + curvature[:, None] * bowl[None, :] * span

    def piecewise_bank() -> Tensor:
        off, rate, break_pos, post_delta, jump = _flat_meshgrid(
            offsets, rates, break_positions, post_rate_deltas, rupture_jumps
        )
        denom = (1.0 - break_pos).clamp_min(1.0e-3)
        after = ((centered[None, :] - break_pos[:, None]) / denom[:, None]).clamp_min(0.0)
        smooth_step = torch.sigmoid(16.0 * (centered[None, :] - break_pos[:, None]))
        return (
            off[:, None]
            + rate[:, None] * centered[None, :] * span
            + post_delta[:, None] * after * span
            + jump[:, None] * smooth_step
        )

    def spline_bank() -> Tensor:
        left, mid, right = _flat_meshgrid(spline_knot_values, spline_knot_values, spline_knot_values)
        return _piecewise_linear_spline(centered, left, mid, right)

    def oscillatory_bank() -> Tensor:
        off, rate, amp, freq, phase = _flat_meshgrid(
            offsets, rates, oscillation_amplitudes, oscillation_frequencies, oscillation_phases
        )
        wave = torch.sin(torch.pi * freq[:, None] * (centered[None, :] + 1.0) + phase[:, None])
        taper = torch.sin(torch.pi * (centered + 1.0) / 2.0).clamp_min(0.0)
        return off[:, None] + rate[:, None] * centered[None, :] * span + amp[:, None] * wave * taper[None, :]

    builders = {
        "affine": affine_bank,
        "quadratic": quadratic_bank,
        "piecewise": piecewise_bank,
        "spline": spline_bank,
        "oscillatory": oscillatory_bank,
    }
    if family == "all":
        residual = torch.cat([builder() for builder in builders.values()], dim=0)
    elif family in builders:
        residual = builders[family]()
    else:
        raise ValueError("trajectory_family must be affine, quadratic, piecewise, spline, oscillatory, or all.")
    if reference_mode == "geometry":
        base = geometry_index[:, None, :]
    elif reference_mode == "global":
        start, end = _flat_meshgrid(global_start_fractions, global_end_fractions)
        alpha = torch.linspace(0.0, 1.0, points, device=device, dtype=dtype)
        scale = float(max(int(typewell_length) - 1, 1))
        base = ((1.0 - alpha)[None, :] * start[:, None] + alpha[None, :] * end[:, None]) * scale
        base = base[None, :, :].expand(geometry_index.shape[0], -1, -1)
    else:
        raise ValueError("candidate_reference_mode must be 'geometry' or 'global'.")
    return (base[:, :, None, :] + residual[None, None, :, :]).reshape(geometry_index.shape[0], -1, points)


def standardize_sequence(x: Tensor, eps: float = 1.0e-6) -> Tensor:
    """Standardize over the last dimension, preserving batch/hypothesis axes."""
    return (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True).clamp_min(eps)


def linear_sample_typewell(typewell_gr: Tensor, positions: Tensor) -> Tensor:
    """Sample Typewell GR at floating Typewell indices.

    typewell_gr: [B, 1, Lt] or [1, 1, Lt]
    positions: [B, H, P]
    returns: [B, H, P]
    """
    if typewell_gr.ndim != 3 or typewell_gr.shape[1] != 1:
        raise ValueError("typewell_gr must have shape [B, 1, Lt] or [1, 1, Lt].")
    if positions.ndim != 3:
        raise ValueError("positions must have shape [B, H, P].")
    if typewell_gr.shape[0] == 1 and positions.shape[0] != 1:
        typewell_gr = typewell_gr.expand(positions.shape[0], -1, -1)
    elif typewell_gr.shape[0] != positions.shape[0]:
        raise ValueError(
            f"Batch mismatch: typewell batch={typewell_gr.shape[0]} positions batch={positions.shape[0]}."
        )

    length = typewell_gr.shape[-1]
    pos = positions.clamp(0.0, float(length - 1) - 1.0e-5)
    left = pos.floor().long()
    right = (left + 1).clamp_max(length - 1)
    alpha = pos - left.to(pos.dtype)
    base = typewell_gr[:, 0, :]
    base = base[:, None, :].expand(-1, positions.shape[1], -1)
    y0 = base.gather(2, left)
    y1 = base.gather(2, right)
    return (1.0 - alpha) * y0 + alpha * y1


def linear_sample_features(features: Tensor, positions: Tensor) -> Tensor:
    """Sample feature sequence [B, C, L] at [B, H, P] positions.

    Returns [B, H, C, P].
    """
    if features.ndim != 3:
        raise ValueError("features must have shape [B, C, L].")
    if positions.ndim != 3:
        raise ValueError("positions must have shape [B, H, P].")
    if features.shape[0] == 1 and positions.shape[0] != 1:
        features = features.expand(positions.shape[0], -1, -1)
    elif features.shape[0] != positions.shape[0]:
        raise ValueError(f"Batch mismatch: features batch={features.shape[0]} positions batch={positions.shape[0]}.")

    bsz, channels, length = features.shape
    hyp = positions.shape[1]
    pos = positions.clamp(0.0, float(length - 1) - 1.0e-5)
    left = pos.floor().long()
    right = (left + 1).clamp_max(length - 1)
    alpha = pos - left.to(pos.dtype)
    base = features[:, None, :, :].expand(-1, hyp, -1, -1)
    gather_left = left[:, :, None, :].expand(-1, -1, channels, -1)
    gather_right = right[:, :, None, :].expand(-1, -1, channels, -1)
    y0 = base.gather(3, gather_left)
    y1 = base.gather(3, gather_right)
    return (1.0 - alpha[:, :, None, :]) * y0 + alpha[:, :, None, :] * y1


class TST3DForwardModelReader(nn.Module):
    """Score local structural reading hypotheses by GR forward modeling.

    The module is parameter-free in this initial form.  This is deliberate: the
    first question is whether the Typewell contains enough information when read
    through geological trajectories.  Learned hypothesis proposal can be added
    after this scorer is scientifically validated.
    """

    def __init__(self, cfg: TST3DForwardReaderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TST3DForwardReaderConfig()
        if self.cfg.score_mode not in {"gr", "primitive"}:
            raise ValueError("score_mode must be 'gr' or 'primitive'.")
        offsets = torch.tensor(self.cfg.offsets, dtype=torch.float32)
        rates = torch.tensor(self.cfg.residual_rates, dtype=torch.float32)
        self.register_buffer("candidate_offsets", offsets)
        self.register_buffer("candidate_rates", rates)
        self.register_buffer("global_start_fractions", torch.tensor(self.cfg.global_start_fractions, dtype=torch.float32))
        self.register_buffer("global_end_fractions", torch.tensor(self.cfg.global_end_fractions, dtype=torch.float32))
        self.register_buffer("candidate_curvatures", torch.tensor(self.cfg.curvatures, dtype=torch.float32))
        self.register_buffer("candidate_break_positions", torch.tensor(self.cfg.break_positions, dtype=torch.float32))
        self.register_buffer("candidate_post_rate_deltas", torch.tensor(self.cfg.post_rate_deltas, dtype=torch.float32))
        self.register_buffer("candidate_rupture_jumps", torch.tensor(self.cfg.rupture_jumps, dtype=torch.float32))
        self.register_buffer("candidate_spline_knot_values", torch.tensor(self.cfg.spline_knot_values, dtype=torch.float32))
        self.register_buffer(
            "candidate_oscillation_amplitudes", torch.tensor(self.cfg.oscillation_amplitudes, dtype=torch.float32)
        )
        self.register_buffer(
            "candidate_oscillation_frequencies", torch.tensor(self.cfg.oscillation_frequencies, dtype=torch.float32)
        )
        self.register_buffer("candidate_oscillation_phases", torch.tensor(self.cfg.oscillation_phases, dtype=torch.float32))
        self.front_end = FixedGeologicalFrontEnd()

    def candidate_trajectories(self, geometry_index: Tensor, typewell_length: int) -> Tensor:
        """Build affine residual trajectories around a geometry/anchor path.

        geometry_index: [B, P] Typewell-index estimate at sampled MD points.
        returns: [B, H, P] candidate Typewell-index paths.
        """
        return structured_candidate_trajectories(
            geometry_index,
            typewell_length,
            self.cfg.candidate_reference_mode,
            self.cfg.trajectory_family,
            self.candidate_offsets,
            self.candidate_rates,
            self.global_start_fractions,
            self.global_end_fractions,
            self.candidate_curvatures,
            self.candidate_break_positions,
            self.candidate_post_rate_deltas,
            self.candidate_rupture_jumps,
            self.candidate_spline_knot_values,
            self.candidate_oscillation_amplitudes,
            self.candidate_oscillation_frequencies,
            self.candidate_oscillation_phases,
        )

    def score_candidates(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        candidate_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return hypothesis logits and reconstructed GR for each trajectory."""
        if horizontal_gr.ndim == 3:
            if horizontal_gr.shape[1] != 1:
                raise ValueError("horizontal_gr must have one GR channel.")
            horizontal_gr = horizontal_gr[:, 0, :]
        if horizontal_gr.ndim != 2:
            raise ValueError("horizontal_gr must have shape [B, P] or [B, 1, P].")
        reconstructed = linear_sample_typewell(typewell_gr, candidate_index)

        if self.cfg.score_mode == "primitive":
            mismatch = self._primitive_mismatch(horizontal_gr, typewell_gr, candidate_index)
        else:
            target = horizontal_gr[:, None, :].expand_as(reconstructed)
            if self.cfg.normalize_gr:
                reconstructed_for_score = standardize_sequence(reconstructed)
                target_for_score = standardize_sequence(target)
            else:
                reconstructed_for_score = reconstructed
                target_for_score = target

            if self.cfg.smooth_reconstruction:
                mismatch = F.smooth_l1_loss(reconstructed_for_score, target_for_score, reduction="none")
            else:
                mismatch = (reconstructed_for_score - target_for_score).abs()
            mismatch = mismatch.mean(dim=-1)

        temperature = max(float(self.cfg.evidence_temperature), 1.0e-6)
        logits = -mismatch / temperature

        if self.cfg.geometry_prior_sigma_bins > 0:
            sigma = max(float(self.cfg.geometry_prior_sigma_bins), 1.0e-6)
            residual = candidate_index - candidate_index.mean(dim=1, keepdim=True)
            geometry_prior = -0.5 * residual.square().mean(dim=-1) / (sigma * sigma)
            logits = logits + geometry_prior

        return logits, reconstructed

    def _primitive_mismatch(self, horizontal_gr: Tensor, typewell_gr: Tensor, candidate_index: Tensor) -> Tensor:
        h_features = self.front_end(horizontal_gr[:, None, :])
        t_features = self.front_end(typewell_gr)
        h_features = h_features[:, None, :, :].expand(-1, candidate_index.shape[1], -1, -1)
        t_sampled = linear_sample_features(t_features, candidate_index)
        if self.cfg.normalize_gr:
            h_features = standardize_sequence(h_features)
            t_sampled = standardize_sequence(t_sampled)
        if self.cfg.smooth_reconstruction:
            mismatch = F.smooth_l1_loss(t_sampled, h_features, reduction="none")
        else:
            mismatch = (t_sampled - h_features).abs()
        weights = torch.tensor(self.cfg.primitive_weights, device=mismatch.device, dtype=mismatch.dtype)
        if weights.numel() != mismatch.shape[2]:
            raise ValueError(f"primitive_weights has {weights.numel()} entries, expected {mismatch.shape[2]}.")
        weights = weights / weights.mean().clamp_min(1.0e-6)
        return (mismatch * weights[None, None, :, None]).mean(dim=(-1, -2))

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        geometry_index: Tensor,
    ) -> dict[str, Tensor]:
        candidate_index = self.candidate_trajectories(geometry_index, typewell_gr.shape[-1])
        logits, reconstructed = self.score_candidates(horizontal_gr, typewell_gr, candidate_index)
        probability = torch.softmax(logits, dim=-1)
        expected_index = torch.einsum("bh,bhp->bp", probability, candidate_index)
        expected_gr = torch.einsum("bh,bhp->bp", probability, reconstructed)
        best = logits.argmax(dim=-1)
        best_index = candidate_index.gather(1, best[:, None, None].expand(-1, 1, candidate_index.shape[-1]))[:, 0]
        best_gr = reconstructed.gather(1, best[:, None, None].expand(-1, 1, reconstructed.shape[-1]))[:, 0]
        entropy = -(probability.clamp_min(1.0e-9) * probability.clamp_min(1.0e-9).log()).sum(dim=-1)
        return {
            "candidate_index": candidate_index,
            "candidate_gr": reconstructed,
            "hypothesis_logits": logits,
            "hypothesis_probability": probability,
            "expected_index": expected_index,
            "expected_gr": expected_gr,
            "best_index": best_index,
            "best_gr": best_gr,
            "hypothesis_entropy": entropy,
        }


class CandidateTrajectoryScorer(nn.Module):
    """Small sequence scorer for a horizontal segment and candidate Typewell read."""

    def __init__(self, primitive_channels: int, hidden: int, dropout: float) -> None:
        super().__init__()
        in_channels = 4 * primitive_channels + 3
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4),
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        horizontal_features: Tensor,
        sampled_typewell_features: Tensor,
        residual: Tensor,
        offsets: Tensor,
        rates: Tensor,
    ) -> Tensor:
        # horizontal_features, sampled_typewell_features: [B, H, C, P]
        diff = sampled_typewell_features - horizontal_features
        features = torch.cat(
            [
                horizontal_features,
                sampled_typewell_features,
                diff.abs(),
                horizontal_features * sampled_typewell_features,
                residual[:, :, None, :],
                offsets[:, :, None, :],
                rates[:, :, None, :],
            ],
            dim=2,
        )
        bsz, hyp, channels, points = features.shape
        x = features.reshape(bsz * hyp, channels, points)
        y = self.net(x)
        pooled = torch.cat([y.mean(dim=-1), y.amax(dim=-1)], dim=-1)
        return self.head(pooled).view(bsz, hyp)


class SequenceContextEncoder(nn.Module):
    """Shared multi-scale sequence encoder used by the general matcher."""

    def __init__(self, channels: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.GroupNorm(valid_group_count(hidden), hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList()
        for dilation in (1, 2, 4, 8):
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation, groups=hidden),
                    nn.Conv1d(hidden, hidden, kernel_size=1),
                    nn.GroupNorm(valid_group_count(hidden), hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )

    def forward(self, x: Tensor) -> Tensor:
        y = self.stem(x)
        for block in self.blocks:
            y = y + block(y)
        return y


class GeneralGeologicalSequenceMatcher(nn.Module):
    """General segment-segment matcher for geological Typewell reads.

    This scorer compares two complete geological sequences rather than only a
    pointwise primitive mismatch.  It sees contextual embeddings, first-order
    changes, local residual trajectory metadata, and global sequence summaries.
    """

    def __init__(self, primitive_channels: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.encoder = SequenceContextEncoder(primitive_channels, hidden, dropout)
        pair_channels = 6 * hidden + 3
        self.pair_net = nn.Sequential(
            nn.Conv1d(pair_channels, hidden, kernel_size=1),
            nn.GroupNorm(valid_group_count(hidden), hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GroupNorm(valid_group_count(hidden), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
            nn.GroupNorm(valid_group_count(hidden), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4),
            nn.GroupNorm(valid_group_count(hidden), hidden),
            nn.GELU(),
        )
        summary_dim = 4 * hidden + 4
        self.head = nn.Sequential(
            nn.Linear(summary_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    @staticmethod
    def _delta(x: Tensor) -> Tensor:
        return F.pad(x[..., 1:] - x[..., :-1], (1, 0))

    def forward(
        self,
        horizontal_features: Tensor,
        sampled_typewell_features: Tensor,
        residual: Tensor,
        offsets: Tensor,
        rates: Tensor,
    ) -> Tensor:
        # horizontal_features, sampled_typewell_features: [B, H, C, P]
        bsz, hyp, channels, points = horizontal_features.shape
        h = horizontal_features.reshape(bsz * hyp, channels, points)
        t = sampled_typewell_features.reshape(bsz * hyp, channels, points)
        h_ctx = self.encoder(h)
        t_ctx = self.encoder(t)
        dh = self._delta(h_ctx)
        dt = self._delta(t_ctx)
        pair = torch.cat(
            [
                h_ctx,
                t_ctx,
                (t_ctx - h_ctx).abs(),
                h_ctx * t_ctx,
                (dt - dh).abs(),
                dh * dt,
                residual.reshape(bsz * hyp, 1, points),
                offsets.reshape(bsz * hyp, 1, points),
                rates.reshape(bsz * hyp, 1, points),
            ],
            dim=1,
        )
        y = self.pair_net(pair)
        local_summary = torch.cat([y.mean(dim=-1), y.amax(dim=-1)], dim=-1)
        sequence_summary = torch.cat(
            [
                (h_ctx - t_ctx).abs().mean(dim=-1),
                (dh - dt).abs().mean(dim=-1),
            ],
            dim=-1,
        )
        deformation_summary = torch.cat(
            [
                residual.reshape(bsz * hyp, points).mean(dim=-1, keepdim=True),
                residual.reshape(bsz * hyp, points).std(dim=-1, keepdim=True),
                offsets.reshape(bsz * hyp, points).mean(dim=-1, keepdim=True),
                rates.reshape(bsz * hyp, points).mean(dim=-1, keepdim=True),
            ],
            dim=-1,
        )
        summary = torch.cat([local_summary, sequence_summary, deformation_summary], dim=-1)
        return self.head(summary).view(bsz, hyp)


class TST3DLearnedMatcher(nn.Module):
    """Learned evidence scorer over TST3D-style trajectory hypotheses."""

    def __init__(self, cfg: TST3DLearnedMatcherConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TST3DLearnedMatcherConfig()
        offsets = torch.tensor(self.cfg.offsets, dtype=torch.float32)
        rates = torch.tensor(self.cfg.residual_rates, dtype=torch.float32)
        self.register_buffer("candidate_offsets", offsets)
        self.register_buffer("candidate_rates", rates)
        self.register_buffer("global_start_fractions", torch.tensor(self.cfg.global_start_fractions, dtype=torch.float32))
        self.register_buffer("global_end_fractions", torch.tensor(self.cfg.global_end_fractions, dtype=torch.float32))
        self.register_buffer("candidate_curvatures", torch.tensor(self.cfg.curvatures, dtype=torch.float32))
        self.register_buffer("candidate_break_positions", torch.tensor(self.cfg.break_positions, dtype=torch.float32))
        self.register_buffer("candidate_post_rate_deltas", torch.tensor(self.cfg.post_rate_deltas, dtype=torch.float32))
        self.register_buffer("candidate_rupture_jumps", torch.tensor(self.cfg.rupture_jumps, dtype=torch.float32))
        self.register_buffer("candidate_spline_knot_values", torch.tensor(self.cfg.spline_knot_values, dtype=torch.float32))
        self.register_buffer(
            "candidate_oscillation_amplitudes", torch.tensor(self.cfg.oscillation_amplitudes, dtype=torch.float32)
        )
        self.register_buffer(
            "candidate_oscillation_frequencies", torch.tensor(self.cfg.oscillation_frequencies, dtype=torch.float32)
        )
        self.register_buffer("candidate_oscillation_phases", torch.tensor(self.cfg.oscillation_phases, dtype=torch.float32))
        self.front_end = FixedGeologicalFrontEnd()
        primitive_channels = len(self.cfg.primitive_weights)
        if self.cfg.matcher_kind == "local_conv":
            self.scorer = CandidateTrajectoryScorer(
                primitive_channels=primitive_channels,
                hidden=int(self.cfg.scorer_hidden),
                dropout=float(self.cfg.scorer_dropout),
            )
        elif self.cfg.matcher_kind == "geological":
            self.scorer = GeneralGeologicalSequenceMatcher(
                primitive_channels=primitive_channels,
                hidden=int(self.cfg.scorer_hidden),
                dropout=float(self.cfg.scorer_dropout),
            )
        else:
            raise ValueError("matcher_kind must be 'local_conv' or 'geological'.")

    def candidate_trajectories(self, geometry_index: Tensor, typewell_length: int) -> Tensor:
        return structured_candidate_trajectories(
            geometry_index,
            typewell_length,
            self.cfg.candidate_reference_mode,
            self.cfg.trajectory_family,
            self.candidate_offsets,
            self.candidate_rates,
            self.global_start_fractions,
            self.global_end_fractions,
            self.candidate_curvatures,
            self.candidate_break_positions,
            self.candidate_post_rate_deltas,
            self.candidate_rupture_jumps,
            self.candidate_spline_knot_values,
            self.candidate_oscillation_amplitudes,
            self.candidate_oscillation_frequencies,
            self.candidate_oscillation_phases,
        )

    def _fixed_logits(self, horizontal_gr: Tensor, typewell_gr: Tensor, candidate_index: Tensor) -> Tensor:
        h_features = self.front_end(horizontal_gr[:, None, :])
        t_features = self.front_end(typewell_gr)
        h_features = h_features[:, None, :, :].expand(-1, candidate_index.shape[1], -1, -1)
        t_sampled = linear_sample_features(t_features, candidate_index)
        if self.cfg.normalize_gr:
            h_features = standardize_sequence(h_features)
            t_sampled = standardize_sequence(t_sampled)
        if self.cfg.smooth_reconstruction:
            mismatch = F.smooth_l1_loss(t_sampled, h_features, reduction="none")
        else:
            mismatch = (t_sampled - h_features).abs()
        weights = torch.tensor(self.cfg.primitive_weights, device=mismatch.device, dtype=mismatch.dtype)
        weights = weights / weights.mean().clamp_min(1.0e-6)
        mismatch = (mismatch * weights[None, None, :, None]).mean(dim=(-1, -2))
        temperature = max(float(self.cfg.evidence_temperature), 1.0e-6)
        logits = -mismatch / temperature
        if self.cfg.geometry_prior_sigma_bins > 0:
            sigma = max(float(self.cfg.geometry_prior_sigma_bins), 1.0e-6)
            residual = candidate_index - candidate_index.mean(dim=1, keepdim=True)
            logits = logits - 0.5 * residual.square().mean(dim=-1) / (sigma * sigma)
        return logits

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        geometry_index: Tensor,
    ) -> dict[str, Tensor]:
        if horizontal_gr.ndim == 3:
            if horizontal_gr.shape[1] != 1:
                raise ValueError("horizontal_gr must have one GR channel.")
            horizontal_gr = horizontal_gr[:, 0, :]
        if horizontal_gr.ndim != 2:
            raise ValueError("horizontal_gr must have shape [B, P] or [B, 1, P].")

        candidate_index = self.candidate_trajectories(geometry_index, typewell_gr.shape[-1])
        candidate_gr = linear_sample_typewell(typewell_gr, candidate_index)
        h_features = self.front_end(horizontal_gr[:, None, :])
        t_features = self.front_end(typewell_gr)
        sampled = linear_sample_features(t_features, candidate_index)
        h_features = h_features[:, None, :, :].expand(-1, candidate_index.shape[1], -1, -1)
        if self.cfg.normalize_gr:
            h_features = standardize_sequence(h_features)
            sampled = standardize_sequence(sampled)

        residual_norm = max(float(self.cfg.residual_norm_bins), 1.0e-6)
        residual = (candidate_index - geometry_index[:, None, :]) / residual_norm
        offsets = residual.mean(dim=-1, keepdim=True).expand_as(residual)
        rates = F.pad(residual[..., 1:] - residual[..., :-1], (1, 0))

        logits = self.scorer(h_features, sampled, residual, offsets, rates)
        if self.cfg.fixed_score_weight != 0:
            logits = logits + float(self.cfg.fixed_score_weight) * self._fixed_logits(
                horizontal_gr,
                typewell_gr,
                candidate_index,
            )

        probability = torch.softmax(logits, dim=-1)
        expected_index = torch.einsum("bh,bhp->bp", probability, candidate_index)
        expected_gr = torch.einsum("bh,bhp->bp", probability, candidate_gr)
        best = logits.argmax(dim=-1)
        best_index = candidate_index.gather(1, best[:, None, None].expand(-1, 1, candidate_index.shape[-1]))[:, 0]
        best_gr = candidate_gr.gather(1, best[:, None, None].expand(-1, 1, candidate_gr.shape[-1]))[:, 0]
        entropy = -(probability.clamp_min(1.0e-9) * probability.clamp_min(1.0e-9).log()).sum(dim=-1)
        return {
            "candidate_index": candidate_index,
            "candidate_gr": candidate_gr,
            "hypothesis_logits": logits,
            "hypothesis_probability": probability,
            "expected_index": expected_index,
            "expected_gr": expected_gr,
            "best_index": best_index,
            "best_gr": best_gr,
            "hypothesis_entropy": entropy,
        }
