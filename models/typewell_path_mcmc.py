"""GPU-vectorized MCMC sampling of high-quality Typewell-matching TVT paths.

The particle filter supplies plausible complete trajectories.  This module
samples the score level set around those trajectories instead of reducing the
bank to one MAP path.  Matching is always evaluated between an explicit
canonical target signal and the Typewell projected along each TVT path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from models.segment_typewell_particle_filter import (
    SegmentParticleFilterConfig,
    SegmentParticleFilterResult,
    _score_projected_segments,
    interpolate_typewell_path,
)


@dataclass(frozen=True)
class TypewellPathMCMCConfig:
    n_curves: int = 1000
    n_chains: int = 1024
    burn_in: int = 40
    iterations: int = 240
    thin: int = 2
    temperature: float = 0.035
    quality_band: float = 0.035
    constraint_score_band: float = 0.060
    proposal_amplitudes_ft: tuple[float, ...] = (0.10, 0.25, 0.50, 1.0, 2.0, 4.0)
    proposal_knot_counts: tuple[int, ...] = (5, 9, 17, 33)
    local_width_fractions: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.40)
    global_proposal_interval: int = 8
    maximum_abs_structural_rate: float = 0.16
    physical_rate_scale: float = 0.08
    physical_curvature_scale: float = 0.025
    physical_weight: float = 0.015
    descriptor_points: int = 48
    minimum_descriptor_distance_ft: float = 0.75
    reservoir_multiplier: int = 6
    score_batch_size: int = 256
    seed_score_band: float = 0.50
    stop_when_full: bool = True


@dataclass
class TypewellPathMCMCResult:
    paths: Tensor
    matching_scores: Tensor
    physical_energies: Tensor
    descriptors: Tensor
    best_score: float
    quality_threshold: float
    constraint_score_threshold: float | None
    acceptance_rate: float
    retained_fraction: float
    attempted_proposals: int
    accepted_proposals: int
    unique_reservoir_size: int
    iterations_completed: int
    device: str


def reconstruct_pf_lineages(
    result: SegmentParticleFilterResult,
    anchor_tvt: float | Tensor,
) -> tuple[Tensor, Tensor]:
    """Reconstruct every final PF lineage and its cumulative local score."""
    if (
        result.segment_particle_paths is None
        or result.segment_particle_scores is None
        or result.segment_parent_indices is None
    ):
        raise ValueError("PF result must store segment particles and parent indices")
    paths = result.segment_particle_paths
    scores = result.segment_particle_scores
    parents = result.segment_parent_indices
    if not paths or not (len(paths) == len(scores) == len(parents)):
        raise ValueError("PF segment histories are empty or inconsistent")
    count = paths[-1].shape[0]
    lineage = torch.arange(count, dtype=torch.long)
    selected_paths: list[Tensor] = []
    selected_scores: list[Tensor] = []
    for path, score, parent in zip(reversed(paths), reversed(scores), reversed(parents)):
        selected_paths.append(path[lineage])
        selected_scores.append(score[lineage])
        lineage = parent[lineage]
    selected_paths.reverse()
    selected_scores.reverse()
    anchor = torch.as_tensor(anchor_tvt, dtype=paths[0].dtype).reshape(1, 1).expand(count, 1)
    complete = torch.cat([anchor, *selected_paths], dim=1)
    cumulative = torch.stack(selected_scores, dim=1).sum(dim=1)
    return complete, cumulative


def _segment_bounds(md: Tensor, segment_length_ft: float) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < md.numel() - 1:
        target = md[start] + float(segment_length_ft)
        end = int(torch.searchsorted(md, target, right=True).item()) - 1
        end = max(start + 1, min(end, md.numel() - 1))
        bounds.append((start, end))
        start = end
    return bounds


@torch.inference_mode()
def score_typewell_paths(
    paths: Tensor,
    md: Tensor,
    target_gr: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    *,
    pf_config: SegmentParticleFilterConfig,
    batch_size: int = 256,
) -> Tensor:
    """Score complete paths against GR_synt with the exact PF GR matcher."""
    if paths.ndim != 2:
        raise ValueError("paths must have shape [paths, points]")
    if md.ndim != 1 or target_gr.ndim != 1 or paths.shape[1] != md.numel():
        raise ValueError("paths, md and target_gr must share the point dimension")
    if target_gr.numel() != md.numel():
        raise ValueError("target_gr must align with md")
    bounds = _segment_bounds(md, pf_config.segment_length_ft)
    output: list[Tensor] = []
    for first in range(0, paths.shape[0], max(1, int(batch_size))):
        current = paths[first : first + max(1, int(batch_size))]
        projected, valid = interpolate_typewell_path(current, typewell_tvt, typewell_gr)
        weighted_score = torch.zeros(current.shape[0], device=current.device, dtype=current.dtype)
        total_points = 0
        for start, end in bounds:
            index = slice(start + 1, end + 1)
            points = end - start
            step = md[start + 1 : end + 1] - md[start:end]
            local = _score_projected_segments(
                target_gr[start],
                target_gr[index],
                projected[:, start],
                projected[:, index],
                valid[:, index],
                float(torch.median(step).item()),
                pf_config,
            )
            weighted_score += points * local
            total_points += points
        output.append(weighted_score / max(total_points, 1))
    return torch.cat(output)


def path_physical_energy(
    paths: Tensor,
    md: Tensor,
    z: Tensor,
    config: TypewellPathMCMCConfig,
) -> tuple[Tensor, Tensor]:
    """Return a weak structural energy and a hard physical-validity mask."""
    step = (md[1:] - md[:-1]).clamp_min(1.0e-6)
    structural = paths + z[None, :]
    rate = torch.diff(structural, dim=1) / step[None, :]
    hard_valid = torch.isfinite(paths).all(dim=1) & (
        rate.abs().amax(dim=1) <= float(config.maximum_abs_structural_rate)
    )
    rate_energy = rate.square().mean(dim=1) / max(config.physical_rate_scale**2, 1.0e-8)
    if rate.shape[1] > 1:
        midpoint_step = 0.5 * (step[1:] + step[:-1])
        curvature = torch.diff(rate, dim=1) / midpoint_step[None, :]
        curvature_energy = curvature.square().mean(dim=1) / max(
            config.physical_curvature_scale**2, 1.0e-8
        )
    else:
        curvature_energy = torch.zeros_like(rate_energy)
    return rate_energy + curvature_energy, hard_valid


def path_descriptors(paths: Tensor, points: int) -> Tensor:
    """Downsample complete TVT paths for diversity accounting."""
    count = max(2, min(int(points), paths.shape[1]))
    return F.interpolate(
        paths[:, None, :], size=count, mode="linear", align_corners=True
    )[:, 0]


def _smooth_proposal(
    chains: int,
    points: int,
    knots: int,
    amplitude: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    noise = torch.randn(
        chains,
        1,
        max(2, int(knots)),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    noise[:, :, 0] = 0.0
    deformation = F.interpolate(noise, size=points, mode="linear", align_corners=True)[:, 0]
    deformation -= deformation[:, :1]
    return float(amplitude) * deformation


def _local_smooth_proposal(
    chains: int,
    points: int,
    width_fraction: float,
    amplitude: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    """Independent Gaussian-bump moves that alter only a local path region."""
    coordinate = torch.linspace(0.0, 1.0, points, device=device, dtype=dtype)[None, :]
    center = torch.rand(chains, 1, device=device, dtype=dtype, generator=generator)
    signed_amplitude = float(amplitude) * torch.randn(
        chains, 1, device=device, dtype=dtype, generator=generator
    )
    width = max(float(width_fraction), 1.0 / max(points - 1, 1))
    bump = signed_amplitude * torch.exp(-0.5 * ((coordinate - center) / width).square())
    bump -= bump[:, :1]
    return bump


def _diverse_seed_indices(
    paths: Tensor,
    scores: Tensor,
    count: int,
    descriptor_points: int,
    score_band: float,
) -> Tensor:
    threshold = scores.max() - float(score_band)
    eligible = torch.nonzero(scores >= threshold, as_tuple=False).flatten()
    if eligible.numel() == 0:
        eligible = torch.argmax(scores).reshape(1)
    descriptors = path_descriptors(paths[eligible], descriptor_points)
    chosen = [int(torch.argmax(scores[eligible]).item())]
    minimum_distance = torch.full(
        (eligible.numel(),), torch.inf, device=paths.device, dtype=paths.dtype
    )
    target = min(int(count), int(eligible.numel()))
    for _ in range(1, target):
        last = descriptors[chosen[-1] : chosen[-1] + 1]
        distance = torch.cdist(descriptors, last).squeeze(1) / np.sqrt(descriptors.shape[1])
        minimum_distance = torch.minimum(minimum_distance, distance)
        minimum_distance[torch.as_tensor(chosen, device=paths.device)] = -1.0
        chosen.append(int(torch.argmax(minimum_distance).item()))
    selected = eligible[torch.as_tensor(chosen, device=paths.device)]
    if selected.numel() < count:
        repeat = selected[torch.arange(count - selected.numel(), device=paths.device) % selected.numel()]
        selected = torch.cat([selected, repeat])
    return selected[:count]


class _CurveReservoir:
    """Reservoir enforcing an actual RMS distance between path descriptors."""

    def __init__(self, distance_ft: float, maximum: int) -> None:
        self.distance_ft = max(float(distance_ft), 1.0e-4)
        self.maximum = max(1, int(maximum))
        self._items: list[tuple[float, float, np.ndarray, np.ndarray]] = []

    def add(self, paths: Tensor, scores: Tensor, energies: Tensor, descriptors: Tensor) -> None:
        p = paths.detach().float().cpu().numpy()
        s = scores.detach().float().cpu().numpy()
        e = energies.detach().float().cpu().numpy()
        d = descriptors.detach().float().cpu().numpy()
        order = np.argsort(-s)
        existing = (
            np.stack([value[3] for value in self._items])
            if self._items
            else np.empty((0, d.shape[1]), dtype=np.float32)
        )
        for index in order:
            descriptor = d[index]
            if len(existing):
                distance = np.sqrt(np.mean((existing - descriptor[None, :]) ** 2, axis=1))
                nearest = int(np.argmin(distance))
                if float(distance[nearest]) < self.distance_ft:
                    if float(s[index]) > self._items[nearest][0]:
                        self._items[nearest] = (
                            float(s[index]), float(e[index]), p[index].copy(), descriptor.copy()
                        )
                        existing[nearest] = descriptor
                    continue
            self._items.append(
                (float(s[index]), float(e[index]), p[index].copy(), descriptor.copy())
            )
            existing = np.concatenate([existing, descriptor[None, :]], axis=0)
        if len(self._items) > 2 * self.maximum:
            self._items.sort(key=lambda value: value[0], reverse=True)
            self._items = self._items[: self.maximum]

    def finalize(self, count: int, threshold: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        values = [value for value in self._items if value[0] >= threshold]
        values.sort(key=lambda value: value[0], reverse=True)
        if not values:
            raise RuntimeError("MCMC reservoir contains no path inside the quality band")
        if len(values) > int(count):
            descriptor_array = np.stack([value[3] for value in values]).astype(np.float32)
            score_array = np.asarray([value[0] for value in values], dtype=np.float32)
            chosen = [0]
            minimum_distance = np.full(len(values), np.inf, dtype=np.float32)
            score_span = max(float(score_array.max() - score_array.min()), 1.0e-6)
            normalized_score = (score_array - score_array.min()) / score_span
            for _ in range(1, int(count)):
                delta = descriptor_array - descriptor_array[chosen[-1]][None, :]
                distance = np.sqrt(np.mean(delta * delta, axis=1))
                minimum_distance = np.minimum(minimum_distance, distance)
                minimum_distance[np.asarray(chosen, dtype=np.int64)] = -np.inf
                # Every item already satisfies the strict score band. A small
                # score tie-breaker avoids selecting numerical edge cases while
                # leaving geometric coverage as the dominant objective.
                utility = minimum_distance + 0.05 * self.distance_ft * normalized_score
                chosen.append(int(np.argmax(utility)))
            values = [values[index] for index in chosen]
        else:
            values = values[: int(count)]
        scores, energies, paths, descriptors = zip(*values)
        return (
            torch.from_numpy(np.stack(paths)),
            torch.tensor(scores, dtype=torch.float32),
            torch.tensor(energies, dtype=torch.float32),
            torch.from_numpy(np.stack(descriptors)),
        )

    def __len__(self) -> int:
        return len(self._items)

    def quality_size(self, threshold: float) -> int:
        return sum(value[0] >= threshold for value in self._items)


@torch.inference_mode()
def sample_typewell_path_level_set(
    initial_paths: Tensor,
    md: Tensor,
    z: Tensor,
    target_gr: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    *,
    pf_config: SegmentParticleFilterConfig,
    constraint_pf_config: SegmentParticleFilterConfig | None = None,
    config: TypewellPathMCMCConfig | None = None,
    device: str | torch.device = "cuda",
    generator: torch.Generator | None = None,
    progress: Callable[[dict[str, float | int]], None] | None = None,
) -> TypewellPathMCMCResult:
    """Sample distinct complete paths near the best GR matching score."""
    cfg = config or TypewellPathMCMCConfig()
    dev = torch.device(device)
    paths = torch.as_tensor(initial_paths, device=dev, dtype=torch.float32)
    md_t = torch.as_tensor(md, device=dev, dtype=torch.float32)
    z_t = torch.as_tensor(z, device=dev, dtype=torch.float32)
    target = torch.as_tensor(target_gr, device=dev, dtype=torch.float32)
    tw_tvt = torch.as_tensor(typewell_tvt, device=dev, dtype=torch.float32)
    tw_gr = torch.as_tensor(typewell_gr, device=dev, dtype=torch.float32)
    if paths.shape[1] != md_t.numel() or z_t.numel() != md_t.numel():
        raise ValueError("initial paths, md and z must align")

    initial_scores = score_typewell_paths(
        paths, md_t, target, tw_tvt, tw_gr,
        pf_config=pf_config, batch_size=cfg.score_batch_size,
    )
    initial_energy, initial_valid = path_physical_energy(paths, md_t, z_t, cfg)
    initial_scores = initial_scores.masked_fill(~initial_valid, -1.0e4)
    constraint_threshold: float | None = None
    initial_constraint_scores: Tensor | None = None
    feasible = initial_valid
    if constraint_pf_config is not None:
        initial_constraint_scores = score_typewell_paths(
            paths,
            md_t,
            target,
            tw_tvt,
            tw_gr,
            pf_config=constraint_pf_config,
            batch_size=cfg.score_batch_size,
        )
        constraint_threshold = float(initial_constraint_scores[initial_valid].max().item()) - float(
            cfg.constraint_score_band
        )
        feasible = initial_valid & (initial_constraint_scores >= constraint_threshold)
        if not bool(feasible.any()):
            raise RuntimeError("no initial path satisfies the matching-score constraint")
    feasible_index = torch.nonzero(feasible, as_tuple=False).flatten()
    relative_seed_index = _diverse_seed_indices(
        paths[feasible_index],
        initial_scores[feasible_index],
        cfg.n_chains,
        cfg.descriptor_points,
        cfg.seed_score_band,
    )
    seed_index = feasible_index[relative_seed_index]
    current = paths[seed_index].clone()
    current_score = initial_scores[seed_index].clone()
    current_energy = initial_energy[seed_index].clone()
    current_constraint_score = (
        initial_constraint_scores[seed_index].clone()
        if initial_constraint_scores is not None
        else None
    )
    best_score = float(current_score.max().item())
    reservoir = _CurveReservoir(
        cfg.minimum_descriptor_distance_ft,
        cfg.n_curves * cfg.reservoir_multiplier,
    )
    attempted = 0
    accepted = 0
    retained = 0
    observed = 0
    iterations_completed = 0

    amplitudes = tuple(float(value) for value in cfg.proposal_amplitudes_ft)
    knot_counts = tuple(int(value) for value in cfg.proposal_knot_counts)
    widths = tuple(float(value) for value in cfg.local_width_fractions)
    if not amplitudes or not knot_counts or not widths:
        raise ValueError("proposal amplitudes, knot counts and local widths cannot be empty")

    for iteration in range(int(cfg.iterations)):
        amplitude = amplitudes[iteration % len(amplitudes)]
        knots = knot_counts[(iteration // len(amplitudes)) % len(knot_counts)]
        use_global = int(cfg.global_proposal_interval) > 0 and (
            iteration % int(cfg.global_proposal_interval) == 0
        )
        if use_global:
            deformation = _smooth_proposal(
                current.shape[0], current.shape[1], knots, amplitude,
                device=dev, dtype=current.dtype, generator=generator,
            )
        else:
            width = widths[(iteration // len(amplitudes)) % len(widths)]
            deformation = _local_smooth_proposal(
                current.shape[0], current.shape[1], width, amplitude,
                device=dev, dtype=current.dtype, generator=generator,
            )
        proposal = current + deformation
        proposal[:, 0] = current[:, 0]
        proposal_score = score_typewell_paths(
            proposal, md_t, target, tw_tvt, tw_gr,
            pf_config=pf_config, batch_size=cfg.score_batch_size,
        )
        proposal_energy, proposal_valid = path_physical_energy(proposal, md_t, z_t, cfg)
        proposal_constraint_score: Tensor | None = None
        if constraint_pf_config is not None:
            proposal_constraint_score = score_typewell_paths(
                proposal,
                md_t,
                target,
                tw_tvt,
                tw_gr,
                pf_config=constraint_pf_config,
                batch_size=cfg.score_batch_size,
            )
            proposal_valid &= proposal_constraint_score >= float(constraint_threshold)
        log_ratio = (
            (proposal_score - current_score) / max(float(cfg.temperature), 1.0e-6)
            - float(cfg.physical_weight) * (proposal_energy - current_energy)
        )
        log_uniform = torch.log(
            torch.rand(current.shape[0], device=dev, generator=generator).clamp_min(1.0e-12)
        )
        accept = proposal_valid & (log_uniform < torch.minimum(log_ratio, torch.zeros_like(log_ratio)))
        current[accept] = proposal[accept]
        current_score[accept] = proposal_score[accept]
        current_energy[accept] = proposal_energy[accept]
        if current_constraint_score is not None and proposal_constraint_score is not None:
            current_constraint_score[accept] = proposal_constraint_score[accept]
        attempted += current.shape[0]
        accepted += int(accept.sum().item())
        best_score = max(best_score, float(current_score.max().item()))
        iterations_completed = iteration + 1

        if iteration >= int(cfg.burn_in) and (iteration - int(cfg.burn_in)) % max(1, int(cfg.thin)) == 0:
            threshold = best_score - float(cfg.quality_band)
            keep = current_score >= threshold
            observed += current.shape[0]
            retained += int(keep.sum().item())
            if bool(keep.any()):
                descriptor = path_descriptors(current[keep], cfg.descriptor_points)
                reservoir.add(current[keep], current_score[keep], current_energy[keep], descriptor)
        if progress is not None:
            current_threshold = best_score - float(cfg.quality_band)
            progress(
                {
                    "iteration": iteration + 1,
                    "best_score": best_score,
                    "acceptance_rate": float(accepted / max(attempted, 1)),
                    "retained_fraction": float(retained / max(observed, 1)),
                    "reservoir_size": reservoir.quality_size(current_threshold),
                }
            )
        if (
            bool(cfg.stop_when_full)
            and iteration >= int(cfg.burn_in)
            and reservoir.quality_size(best_score - float(cfg.quality_band)) >= int(cfg.n_curves)
        ):
            break

    threshold = best_score - float(cfg.quality_band)
    bank_paths, bank_scores, bank_energy, bank_descriptors = reservoir.finalize(
        cfg.n_curves, threshold
    )
    return TypewellPathMCMCResult(
        paths=bank_paths,
        matching_scores=bank_scores,
        physical_energies=bank_energy,
        descriptors=bank_descriptors,
        best_score=best_score,
        quality_threshold=threshold,
        constraint_score_threshold=constraint_threshold,
        acceptance_rate=float(accepted / max(attempted, 1)),
        retained_fraction=float(retained / max(observed, 1)),
        attempted_proposals=attempted,
        accepted_proposals=accepted,
        unique_reservoir_size=reservoir.quality_size(threshold),
        iterations_completed=iterations_completed,
        device=str(dev),
    )


__all__ = [
    "TypewellPathMCMCConfig",
    "TypewellPathMCMCResult",
    "path_descriptors",
    "path_physical_energy",
    "reconstruct_pf_lineages",
    "sample_typewell_path_level_set",
    "score_typewell_paths",
]
