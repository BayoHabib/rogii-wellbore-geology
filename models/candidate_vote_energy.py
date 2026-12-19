"""Inference-safe local voting over a fixed bank of complete trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class CandidateVoteConfig:
    window_ft: float = 128.0
    stride_ft: float = 64.0
    smooth_ft: float = 8.0
    temperature: float = 0.35
    ncc_weight: float = 0.35
    derivative_weight: float = 0.25
    min_information: float = 0.10


def _smooth(values: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return values
    maximum = values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1
    kernel = min(kernel | 1, max(maximum, 1))
    pad = kernel // 2
    return F.avg_pool1d(
        F.pad(values[:, None], (pad, pad), mode="replicate"), kernel, stride=1
    )[:, 0]


def _ncc(observed: Tensor, candidates: Tensor) -> Tensor:
    observed = observed - observed.mean()
    candidates = candidates - candidates.mean(dim=-1, keepdim=True)
    denominator = torch.sqrt(
        observed.square().sum() * candidates.square().sum(dim=-1)
    ).clamp_min(1.0e-8)
    return candidates @ observed / denominator


@torch.inference_mode()
def candidate_vote_energy(
    observed: Tensor,
    candidate_projected: Tensor,
    reference_projected: Tensor,
    sample_step_ft: float,
    cfg: CandidateVoteConfig = CandidateVoteConfig(),
) -> dict[str, Tensor]:
    """Aggregate local candidate votes while preserving complete trajectories.

    The reference is used only to make each local score relative and does not
    enter the vote as a hidden truth target. Low-information windows receive a
    small weight; no candidate switching is performed inside a trajectory.
    """
    if observed.ndim != 1 or candidate_projected.ndim != 2:
        raise ValueError("observed must be [points] and candidates [curves, points]")
    count, points = candidate_projected.shape
    if points != observed.numel() or reference_projected.shape != observed.shape:
        raise ValueError("candidate, reference and observed lengths must match")
    step = max(float(sample_step_ft), 1.0e-6)
    window = max(8, int(round(float(cfg.window_ft) / step)))
    stride = max(1, int(round(float(cfg.stride_ft) / step)))
    smooth = max(1, int(round(float(cfg.smooth_ft) / step)))
    if window > points:
        window = points

    votes = torch.zeros(count, device=observed.device)
    weighted_score = torch.zeros_like(votes)
    total_weight = torch.tensor(0.0, device=observed.device)
    window_scores = []
    window_weights = []
    observed_s = _smooth(observed[None], smooth)[0]
    candidate_s = _smooth(candidate_projected, smooth)
    reference_s = _smooth(reference_projected[None], smooth)[0]
    global_scale = (observed_s - observed_s.mean()).abs().median().clamp_min(0.25)

    for start in range(0, max(points - window + 1, 1), stride):
        stop = min(start + window, points)
        if stop - start < 8:
            continue
        obs = observed_s[start:stop]
        cand = candidate_s[:, start:stop]
        ref = reference_s[start:stop]
        local_scale = (obs - obs.mean()).abs().median().clamp_min(0.25)
        information = ((obs - obs.mean()).square().mean().sqrt() / global_scale).clamp(0.0, 3.0)
        information = information.clamp_min(float(cfg.min_information))

        residual = -((cand - obs[None]) / local_scale).square().mean(dim=-1)
        reference_residual = -((ref - obs) / local_scale).square().mean()
        local_ncc = _ncc(obs, cand)
        reference_ncc = _ncc(obs, ref[None])[0]
        cand_d = torch.diff(cand, dim=-1)
        obs_d = torch.diff(obs)
        ref_d = torch.diff(ref)
        derivative = -((cand_d - obs_d[None]) / local_scale).square().mean(dim=-1)
        reference_derivative = -((ref_d - obs_d) / local_scale).square().mean()
        local_score = (
            residual - reference_residual
            + float(cfg.ncc_weight) * (local_ncc - reference_ncc)
            + float(cfg.derivative_weight) * (derivative - reference_derivative)
        )
        probabilities = torch.softmax(local_score / max(float(cfg.temperature), 1.0e-4), dim=0)
        weight = information / (1.0 + float(information))
        votes += weight * probabilities
        weighted_score += weight * local_score
        total_weight += weight
        window_scores.append(local_score)
        window_weights.append(weight)

        if stop == points:
            break

    if not window_scores:
        raise ValueError("no valid voting windows")
    vote_probability = votes / total_weight.clamp_min(1.0e-8)
    vote_score = weighted_score / total_weight.clamp_min(1.0e-8)
    entropy = -(vote_probability.clamp_min(1.0e-8) * vote_probability.clamp_min(1.0e-8).log()).sum()
    entropy = entropy / torch.log(torch.tensor(float(count), device=entropy.device)).clamp_min(1.0)
    reference_index = torch.argmin(
        torch.mean(torch.abs(candidate_projected - reference_projected[None]), dim=-1)
    )
    return {
        "vote_score": vote_score - vote_score[reference_index],
        "vote_probability": vote_probability,
        "vote_entropy": entropy,
        "vote_windows": torch.tensor(len(window_scores), device=observed.device),
        "reference_index": reference_index,
    }


__all__ = ["CandidateVoteConfig", "candidate_vote_energy"]
