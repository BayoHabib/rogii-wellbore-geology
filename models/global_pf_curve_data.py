"""Whole-well candidate banks for global PF trajectory ranking."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

PF_CANDIDATE = 0
TRUTH_CANDIDATE = 1
MICRO_OFFSET_CANDIDATE = 2
FLAT_ALIAS_CANDIDATE = 3


def select_diverse_curve_indices(
    paths: np.ndarray, scores: np.ndarray, count: int
) -> np.ndarray:
    """Mix high-score PF paths with greedy complete-curve coverage."""
    paths = np.asarray(paths, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if paths.ndim != 2 or scores.shape != (len(paths),):
        raise ValueError("paths and scores must have shapes [N,L] and [N]")
    count = min(max(int(count), 1), len(paths))
    descriptor_x = np.linspace(0, paths.shape[1] - 1, min(64, paths.shape[1]))
    descriptors = np.stack(
        [np.interp(descriptor_x, np.arange(paths.shape[1]), path) for path in paths]
    )
    top_count = min(max(count // 2, 1), len(paths))
    selected = list(np.argsort(scores)[-top_count:][::-1])
    selected_set = set(selected)
    distance = np.full(len(paths), np.inf, dtype=np.float64)
    for index in selected:
        distance = np.minimum(
            distance,
            np.sqrt(np.mean((descriptors - descriptors[index]) ** 2, axis=1)),
        )
    while len(selected) < count:
        distance[list(selected_set)] = -np.inf
        index = int(np.argmax(distance))
        selected.append(index)
        selected_set.add(index)
        distance = np.minimum(
            distance,
            np.sqrt(np.mean((descriptors - descriptors[index]) ** 2, axis=1)),
        )
    return np.asarray(selected, dtype=np.int64)


def select_nested_diverse_curve_indices(
    paths: np.ndarray, scores: np.ndarray, count: int
) -> np.ndarray:
    """Return a nested ordering alternating PF quality and curve coverage."""
    paths = np.asarray(paths, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if paths.ndim != 2 or scores.shape != (len(paths),):
        raise ValueError("paths and scores must have shapes [N,L] and [N]")
    count = min(max(int(count), 1), len(paths))
    descriptor_x = np.linspace(0, paths.shape[1] - 1, min(64, paths.shape[1]))
    descriptors = np.stack(
        [np.interp(descriptor_x, np.arange(paths.shape[1]), path) for path in paths]
    )
    score_order = np.argsort(scores)[::-1]
    selected: list[int] = []
    selected_mask = np.zeros(len(paths), dtype=bool)
    minimum_distance = np.full(len(paths), np.inf, dtype=np.float64)
    score_cursor = 0
    while len(selected) < count:
        use_score = len(selected) % 2 == 0 or not selected
        if use_score:
            while score_cursor < len(score_order) and selected_mask[score_order[score_cursor]]:
                score_cursor += 1
            index = int(score_order[score_cursor])
            score_cursor += 1
        else:
            available_distance = minimum_distance.copy()
            available_distance[selected_mask] = -np.inf
            index = int(np.argmax(available_distance))
        selected.append(index)
        selected_mask[index] = True
        distance = np.sqrt(np.mean((descriptors - descriptors[index]) ** 2, axis=1))
        minimum_distance = np.minimum(minimum_distance, distance)
    return np.asarray(selected, dtype=np.int64)


def curve_mode_descriptors(
    paths: np.ndarray,
    *,
    anchor_index: int = 0,
    samples: int = 32,
) -> np.ndarray:
    """Compact, anchor-relative descriptors of complete TVT trajectories.

    Only the prediction zone is sampled.  Subtracting the value at the
    anchor makes the descriptor represent trajectory shape rather than the
    absolute TVT reference shared by a well.
    """
    paths = np.asarray(paths, dtype=np.float32)
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("paths must have shape [N,L] with L >= 2")
    anchor_index = int(np.clip(anchor_index, 0, paths.shape[1] - 2))
    sample_count = min(max(int(samples), 4), paths.shape[1] - anchor_index)
    positions = np.linspace(
        anchor_index, paths.shape[1] - 1, sample_count, dtype=np.float64
    )
    axis = np.arange(paths.shape[1], dtype=np.float64)
    sampled = np.stack([np.interp(positions, axis, path) for path in paths])
    return (sampled - sampled[:, :1]).astype(np.float32)


def select_mode_diverse_curve_indices(
    paths: np.ndarray,
    scores: np.ndarray,
    count: int,
    *,
    anchor_index: int = 0,
    mode_bin_ft: float = 2.0,
    quality_weight: float = 0.35,
    descriptor_samples: int = 32,
) -> np.ndarray:
    """Return a nested quality/diversity ordering over trajectory modes.

    A mode is the quantized anchor-relative TVT displacement at eight
    locations in the prediction zone.  The first member is the strongest PF
    path.  Subsequent members maximize a normalized quality/diversity utility,
    while unrepresented modes are preferred.  No ground-truth TVT is used.
    """
    paths = np.asarray(paths, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if paths.ndim != 2 or scores.shape != (len(paths),):
        raise ValueError("paths and scores must have shapes [N,L] and [N]")
    if len(paths) == 0:
        return np.empty(0, dtype=np.int64)
    count = min(max(int(count), 1), len(paths))
    mode_bin_ft = max(float(mode_bin_ft), 1.0e-3)
    quality_weight = float(np.clip(quality_weight, 0.0, 1.0))
    descriptors = curve_mode_descriptors(
        paths, anchor_index=anchor_index, samples=descriptor_samples
    )

    finite_scores = np.nan_to_num(
        scores.astype(np.float64), nan=-np.inf, posinf=np.inf, neginf=-np.inf
    )
    finite = np.isfinite(finite_scores)
    if finite.any():
        lo, hi = np.quantile(finite_scores[finite], (0.05, 0.95))
        scale = max(float(hi - lo), 1.0e-6)
        quality = np.clip((finite_scores - lo) / scale, 0.0, 1.0)
        quality[~finite] = 0.0
    else:
        quality = np.zeros(len(paths), dtype=np.float64)

    landmark_count = min(8, descriptors.shape[1])
    landmark_index = np.linspace(
        0, descriptors.shape[1] - 1, landmark_count, dtype=np.int64
    )
    mode_signature = np.rint(
        descriptors[:, landmark_index] / mode_bin_ft
    ).astype(np.int32)
    _, mode_id = np.unique(mode_signature, axis=0, return_inverse=True)
    mode_representative = np.zeros(len(paths), dtype=bool)
    for mode in range(int(mode_id.max()) + 1):
        members = np.flatnonzero(mode_id == mode)
        mode_representative[members[np.argmax(quality[members])]] = True

    selected: list[int] = [int(np.argmax(quality))]
    selected_mask = np.zeros(len(paths), dtype=bool)
    selected_mask[selected[0]] = True
    represented_modes = {int(mode_id[selected[0]])}
    minimum_distance = np.sqrt(
        np.mean((descriptors - descriptors[selected[0]]) ** 2, axis=1)
    ).astype(np.float64)

    while len(selected) < count:
        available = ~selected_mask
        unrepresented = ~np.isin(mode_id, np.fromiter(represented_modes, dtype=np.int64))
        mode_pool = available & unrepresented & mode_representative
        pool = mode_pool if mode_pool.any() else available
        distance_scale = max(float(np.quantile(minimum_distance[available], 0.90)), 1.0e-6)
        diversity = np.clip(minimum_distance / distance_scale, 0.0, 1.0)
        utility = quality_weight * quality + (1.0 - quality_weight) * diversity
        utility[~pool] = -np.inf
        index = int(np.argmax(utility))
        selected.append(index)
        selected_mask[index] = True
        represented_modes.add(int(mode_id[index]))
        distance = np.sqrt(
            np.mean((descriptors - descriptors[index]) ** 2, axis=1)
        )
        minimum_distance = np.minimum(minimum_distance, distance)
    return np.asarray(selected, dtype=np.int64)


def anchored_micro_offset_paths(truth: np.ndarray) -> np.ndarray:
    """Fine physical ranking controls which remain exact at the anchor."""
    truth = np.asarray(truth, dtype=np.float32)
    coordinate = np.linspace(0.0, 1.0, len(truth), dtype=np.float32)
    ramp = np.clip(coordinate / 0.02, 0.0, 1.0)
    offsets = (-5.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 5.0)
    return np.stack([truth + offset * ramp for offset in offsets], axis=0)


def flattened_pf_alias_paths(
    paths: np.ndarray,
    scores: np.ndarray,
    count: int,
    *,
    seed: int,
) -> np.ndarray:
    """Create anchored, weakly oscillating contractions of strong PF paths."""
    paths = np.asarray(paths, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if paths.ndim != 2 or scores.shape != (len(paths),):
        raise ValueError("paths and scores must have shapes [N,L] and [N]")
    count = min(max(int(count), 0), len(paths))
    if count == 0:
        return np.empty((0, paths.shape[1]), dtype=np.float32)
    rng = np.random.default_rng(seed)
    elite_pool = np.argsort(scores)[-min(max(4 * count, count), len(paths)) :]
    base_indices = rng.choice(elite_pool, size=count, replace=False)
    coordinate = np.linspace(0.0, 1.0, paths.shape[1], dtype=np.float32)
    ramp = np.clip(coordinate / 0.02, 0.0, 1.0)
    aliases: list[np.ndarray] = []
    contractions = np.asarray((0.0, 0.08, 0.16, 0.28, 0.4), dtype=np.float32)
    for alias_index, base_index in enumerate(base_indices):
        base = paths[int(base_index)]
        contraction = float(contractions[alias_index % len(contractions)])
        amplitude = float(rng.uniform(0.08, 0.45))
        cycles = float(rng.uniform(0.6, 2.5))
        phase = float(rng.uniform(-np.pi, np.pi))
        oscillation = amplitude * (
            np.sin(2.0 * np.pi * cycles * coordinate + phase) - np.sin(phase)
        ) * ramp
        alias = base[0] + contraction * (base - base[0]) + oscillation
        alias[0] = base[0]
        aliases.append(alias.astype(np.float32))
    return np.stack(aliases, axis=0)


def _strict_axis(axis: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    finite = np.isfinite(axis)
    for value in values:
        if value.ndim == 1:
            finite &= np.isfinite(value)
    order = np.flatnonzero(finite)[np.argsort(axis[finite], kind="stable")]
    order = order[np.r_[True, np.diff(axis[order]) > 0.0]]
    return (axis[order], *(value[..., order] for value in values))


def _robust_shared_scale(observed: np.ndarray, projected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center, scale = _robust_scale_parameters(observed)
    return (
        ((observed - center) / scale).astype(np.float32),
        ((projected - center) / scale).astype(np.float32),
    )


def _robust_scale_parameters(observed: np.ndarray) -> tuple[float, float]:
    center = float(np.median(observed))
    mad = 1.4826 * float(np.median(np.abs(observed - center)))
    return center, max(mad, float(np.std(observed)), 1.0)


def build_global_curve_bank(
    *,
    md: np.ndarray,
    observed_gr: np.ndarray,
    candidate_tvt: np.ndarray,
    typewell_tvt: np.ndarray,
    typewell_gr: np.ndarray,
    true_tvt: np.ndarray | None = None,
    candidate_prior_score: np.ndarray | None = None,
    candidate_kind: np.ndarray | None = None,
    max_points: int = 2048,
) -> dict[str, Tensor]:
    """Project complete TVT candidates and create one tensor bank.

    Resampling is performed on one common physical MD grid.  This bounds GPU
    memory without changing the relative alignment of observed and projected
    signals.
    """
    md = np.asarray(md, dtype=np.float64)
    observed_gr = np.asarray(observed_gr, dtype=np.float64)
    candidate_tvt = np.asarray(candidate_tvt, dtype=np.float64)
    typewell_tvt = np.asarray(typewell_tvt, dtype=np.float64)
    typewell_gr = np.asarray(typewell_gr, dtype=np.float64)
    if candidate_tvt.ndim != 2 or candidate_tvt.shape[1] != len(md):
        raise ValueError("candidate_tvt must have shape [K,L]")
    if observed_gr.shape != md.shape:
        raise ValueError("observed_gr and md must be aligned")
    if true_tvt is not None and np.asarray(true_tvt).shape != md.shape:
        raise ValueError("true_tvt and md must be aligned")
    truth_array = None if true_tvt is None else np.asarray(true_tvt, dtype=np.float64)
    if truth_array is None:
        md, observed_gr, candidate_tvt = _strict_axis(md, observed_gr, candidate_tvt)
    else:
        md, observed_gr, candidate_tvt, truth_array = _strict_axis(
            md, observed_gr, candidate_tvt, truth_array
        )
    tw_valid = np.isfinite(typewell_tvt) & np.isfinite(typewell_gr)
    tw_order = np.flatnonzero(tw_valid)[np.argsort(typewell_tvt[tw_valid], kind="stable")]
    tw_order = tw_order[np.r_[True, np.diff(typewell_tvt[tw_order]) > 0.0]]
    typewell_tvt = typewell_tvt[tw_order]
    typewell_gr = typewell_gr[tw_order]
    if len(md) < 2 or len(typewell_tvt) < 2:
        raise ValueError("MD and Typewell axes require at least two distinct samples")

    original_md = md
    original_candidates = candidate_tvt
    original_truth = truth_array
    points = min(max(int(max_points), 8), len(md))
    if points != len(md):
        md = np.linspace(md[0], md[-1], points, dtype=np.float64)
        observed_gr = np.interp(md, original_md, observed_gr)
        candidate_tvt = np.stack(
            [np.interp(md, original_md, row) for row in original_candidates], axis=0
        )
        if original_truth is not None:
            true_tvt = np.interp(md, original_md, original_truth)
    elif original_truth is not None:
        true_tvt = original_truth

    projected = np.stack(
        [np.interp(row, typewell_tvt, typewell_gr) for row in candidate_tvt], axis=0
    )
    candidate_mask = (
        np.isfinite(candidate_tvt)
        & (candidate_tvt >= typewell_tvt[0])
        & (candidate_tvt <= typewell_tvt[-1])
    )
    observed_mask = np.isfinite(observed_gr)
    observed_filled = np.nan_to_num(observed_gr, nan=float(np.nanmedian(observed_gr)))
    projected_filled = np.nan_to_num(projected, nan=float(np.nanmedian(observed_gr)))
    center, scale = _robust_scale_parameters(observed_filled)
    observed_scaled, projected_scaled = _robust_shared_scale(
        observed_filled, projected_filled
    )
    horizontal = np.stack([observed_scaled, observed_mask.astype(np.float32)], axis=0)
    candidates = np.stack(
        [projected_scaled, candidate_mask.astype(np.float32)], axis=1
    )
    sample: dict[str, Tensor] = {
        "horizontal": torch.from_numpy(horizontal),
        "candidates": torch.from_numpy(candidates),
        "mask": torch.from_numpy(observed_mask),
        "candidate_mask": torch.from_numpy(candidate_mask),
        "candidate_tvt": torch.from_numpy(candidate_tvt.astype(np.float32)),
        "candidate_valid": torch.from_numpy(candidate_mask.any(axis=1)),
        "md": torch.from_numpy(md.astype(np.float32)),
        # Raw Typewell support is retained for a learned, resolution-aware
        # projection around each candidate TVT path.
        "typewell_tvt": torch.from_numpy(typewell_tvt.astype(np.float32)),
        "typewell_gr": torch.from_numpy(((typewell_gr - center) / scale).astype(np.float32)),
    }
    if true_tvt is not None:
        truth = np.asarray(true_tvt, dtype=np.float64)
        error = np.sqrt(np.mean((candidate_tvt - truth[None]) ** 2, axis=1))
        sample["candidate_error_ft"] = torch.from_numpy(error.astype(np.float32))
        sample["true_tvt"] = torch.from_numpy(truth.astype(np.float32))
    if candidate_prior_score is not None:
        prior = np.asarray(candidate_prior_score, dtype=np.float32)
        if prior.shape != (candidate_tvt.shape[0],):
            raise ValueError("candidate_prior_score must have shape [K]")
        sample["candidate_prior_score"] = torch.from_numpy(prior)
    if candidate_kind is not None:
        kind = np.asarray(candidate_kind, dtype=np.int64)
        if kind.shape != (candidate_tvt.shape[0],):
            raise ValueError("candidate_kind must have shape [K]")
        sample["candidate_kind"] = torch.from_numpy(kind)
    return sample


class CachedGlobalCurveBankDataset(Dataset[dict[str, Tensor]]):
    """Lazy, bounded-LRU reader for one-file-per-well trajectory banks."""

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        *,
        shuffle_candidates: bool = True,
        cache_wells: int = 4,
        candidate_count: int | None = None,
        repeats: int = 1,
        truth_probability: float = 1.0,
        micro_offset_probability: float = 1.0,
        flat_aliases: int = 0,
        near_pf_fraction: float = 0.25,
        signal_alias_fraction: float = 0.25,
        signal_alias_gap_ft: float = 5.0,
    ) -> None:
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
        self.root = Path(manifest_path).parent
        self.records = [record for record in payload["wells"] if record["split"] == split]
        self.shuffle_candidates = bool(shuffle_candidates)
        self.cache_wells = max(1, int(cache_wells))
        self.candidate_count = None if candidate_count is None else max(2, int(candidate_count))
        self.repeats = max(1, int(repeats))
        self.truth_probability = float(np.clip(truth_probability, 0.0, 1.0))
        self.micro_offset_probability = float(
            np.clip(micro_offset_probability, 0.0, 1.0)
        )
        self.flat_aliases = max(0, int(flat_aliases))
        self.near_pf_fraction = float(np.clip(near_pf_fraction, 0.0, 1.0))
        self.signal_alias_fraction = float(np.clip(signal_alias_fraction, 0.0, 1.0))
        self.signal_alias_gap_ft = max(float(signal_alias_gap_ft), 0.0)
        self._cache: OrderedDict[str, dict[str, Tensor]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.records) * self.repeats

    def _load(self, relative: str) -> dict[str, Tensor]:
        if relative in self._cache:
            value = self._cache.pop(relative)
            self._cache[relative] = value
            return value
        payload = torch.load(self.root / relative, map_location="cpu", weights_only=True)
        value = payload["bank"] if "bank" in payload else payload
        self._cache[relative] = value
        while len(self._cache) > self.cache_wells:
            self._cache.popitem(last=False)
        return value

    def _sample_indices(self, sample: dict[str, Tensor]) -> Tensor:
        total = int(sample["candidates"].shape[0])
        if self.candidate_count is None or self.candidate_count >= total:
            return torch.arange(total)
        count = self.candidate_count
        kind = sample.get("candidate_kind", torch.full((total,), PF_CANDIDATE))
        selected: list[int] = []

        def choose(indices: Tensor, amount: int) -> None:
            if amount <= 0 or indices.numel() == 0:
                return
            available = indices[~torch.isin(indices, torch.tensor(selected, dtype=torch.long))]
            if available.numel() == 0:
                return
            order = torch.randperm(available.numel())[: min(amount, available.numel())]
            selected.extend(int(index) for index in available[order])

        def choose_ordered(indices: Tensor, amount: int) -> None:
            if amount <= 0 or indices.numel() == 0:
                return
            selected_tensor = torch.tensor(selected, dtype=torch.long)
            available = indices[~torch.isin(indices, selected_tensor)]
            selected.extend(int(index) for index in available[:amount])

        if float(torch.rand(())) < self.truth_probability:
            choose(torch.nonzero(kind == TRUTH_CANDIDATE, as_tuple=True)[0], 1)
        if float(torch.rand(())) < self.micro_offset_probability:
            choose(torch.nonzero(kind == MICRO_OFFSET_CANDIDATE, as_tuple=True)[0], 8)
        choose(
            torch.nonzero(kind == FLAT_ALIAS_CANDIDATE, as_tuple=True)[0],
            self.flat_aliases,
        )

        pf = torch.nonzero(kind == PF_CANDIDATE, as_tuple=True)[0]
        remaining = count - len(selected)
        if remaining > 0 and pf.numel() > 0:
            error = sample.get("candidate_error_ft")
            if error is not None:
                # Always expose the best operational PF teacher and a local
                # physical neighbourhood.  TVT error controls sampling only;
                # it is never returned as an inference feature.
                near_count = min(
                    max(int(round(count * getattr(self, "near_pf_fraction", 0.25))), 1),
                    remaining,
                )
                near_order = pf[torch.argsort(error[pf])]
                choose_ordered(near_order, near_count)

                # Hard signal aliases look convincing in GR space but are
                # physically separated from the PF teacher.  They force the
                # matcher to learn the exact ambiguity observed in audits.
                remaining = count - len(selected)
                if remaining > 0:
                    teacher_error = error[pf].min()
                    alias_mask = error[pf] >= teacher_error + getattr(
                        self, "signal_alias_gap_ft", 5.0
                    )
                    alias_pool = pf[alias_mask]
                    if alias_pool.numel() > 0:
                        observed = sample["horizontal"][0]
                        observed_mask = sample["mask"].bool()
                        projected = sample["candidates"][alias_pool, 0]
                        common = observed_mask[None] & sample["candidate_mask"][alias_pool].bool()
                        denominator = common.sum(dim=1).clamp_min(1)
                        signal_mse = (
                            ((projected - observed[None]).square() * common).sum(dim=1)
                            / denominator
                        )
                        alias_order = alias_pool[torch.argsort(signal_mse)]
                        alias_count = min(
                            int(round(count * getattr(self, "signal_alias_fraction", 0.25))),
                            remaining,
                        )
                        choose_ordered(alias_order, alias_count)

            remaining = count - len(selected)
            prior = sample.get("candidate_prior_score")
            elite_count = min(max(remaining // 4, 4), remaining, pf.numel())
            if prior is not None:
                elite_order = torch.argsort(torch.nan_to_num(prior[pf], nan=-float("inf")), descending=True)
                elite = pf[elite_order[:elite_count]]
                selected.extend(int(index) for index in elite)
            else:
                choose(pf, elite_count)
            choose(pf, count - len(selected))
        if len(selected) < count:
            choose(torch.arange(total), count - len(selected))
        return torch.tensor(selected[:count], dtype=torch.long)

    def __getitem__(self, item: int) -> dict[str, Tensor]:
        record = self.records[int(item) % len(self.records)]
        sample = {key: value.clone() for key, value in self._load(record["file"]).items()}
        order = self._sample_indices(sample)
        candidate_keys = (
            "candidates",
            "candidate_mask",
            "candidate_tvt",
            "candidate_valid",
            "candidate_error_ft",
            "candidate_prior_score",
            "candidate_kind",
            # per-candidate row [K,...]; must follow the same subsample and
            # shuffle as the curves or it desyncs from candidate_error_ft
            "candidate_extra",
        )
        for key in candidate_keys:
            if key in sample:
                sample[key] = sample[key][order]
        if self.shuffle_candidates:
            count = sample["candidates"].shape[0]
            order = torch.randperm(count)
            for key in candidate_keys:
                if key in sample:
                    sample[key] = sample[key][order]
        return sample


def collate_global_curve_banks(samples: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Pad variable candidate counts and lengths without losing masks."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    batch = len(samples)
    max_candidates = max(sample["candidates"].shape[0] for sample in samples)
    max_length = max(sample["horizontal"].shape[-1] for sample in samples)
    horizontal = torch.zeros(batch, 2, max_length)
    candidates = torch.zeros(batch, max_candidates, 2, max_length)
    mask = torch.zeros(batch, max_length, dtype=torch.bool)
    candidate_mask = torch.zeros(batch, max_candidates, max_length, dtype=torch.bool)
    candidate_tvt = torch.zeros(batch, max_candidates, max_length)
    candidate_valid = torch.zeros(batch, max_candidates, dtype=torch.bool)
    md = torch.zeros(batch, max_length)
    truth = torch.zeros(batch, max_length)
    errors = torch.full((batch, max_candidates), float("inf"))
    has_errors = all("candidate_error_ft" in sample for sample in samples)
    has_truth = all("true_tvt" in sample for sample in samples)
    kinds = torch.full((batch, max_candidates), -1, dtype=torch.long)
    has_kinds = all("candidate_kind" in sample for sample in samples)
    has_typewell = all(
        "typewell_tvt" in sample and "typewell_gr" in sample for sample in samples
    )
    max_typewell = max(
        (sample["typewell_tvt"].numel() for sample in samples), default=0
    )
    typewell_tvt = torch.zeros(batch, max_typewell)
    typewell_gr = torch.zeros(batch, max_typewell)
    typewell_mask = torch.zeros(batch, max_typewell, dtype=torch.bool)

    for row, sample in enumerate(samples):
        count, _, length = sample["candidates"].shape
        horizontal[row, :, :length] = sample["horizontal"]
        candidates[row, :count, :, :length] = sample["candidates"]
        mask[row, :length] = sample["mask"]
        candidate_mask[row, :count, :length] = sample["candidate_mask"]
        candidate_tvt[row, :count, :length] = sample["candidate_tvt"]
        candidate_valid[row, :count] = sample.get(
            "candidate_valid", sample["candidate_mask"].any(dim=-1)
        )
        md[row, :length] = sample["md"]
        if length < max_length:
            md[row, length:] = sample["md"][-1]
            candidate_tvt[row, :count, length:] = sample["candidate_tvt"][:, -1, None]
        if has_errors:
            errors[row, :count] = sample["candidate_error_ft"]
        if has_truth:
            truth[row, :length] = sample["true_tvt"]
            if length < max_length:
                truth[row, length:] = sample["true_tvt"][-1]
        if has_kinds:
            kinds[row, :count] = sample["candidate_kind"]
        if has_typewell:
            typewell_length = sample["typewell_tvt"].numel()
            typewell_tvt[row, :typewell_length] = sample["typewell_tvt"]
            typewell_gr[row, :typewell_length] = sample["typewell_gr"]
            typewell_mask[row, :typewell_length] = True
            if typewell_length < max_typewell:
                typewell_tvt[row, typewell_length:] = sample["typewell_tvt"][-1]
                typewell_gr[row, typewell_length:] = sample["typewell_gr"][-1]
    result = {
        "horizontal": horizontal,
        "candidates": candidates,
        "mask": mask,
        "candidate_mask": candidate_mask,
        "candidate_tvt": candidate_tvt,
        "candidate_valid": candidate_valid,
        "md": md,
    }
    if has_errors:
        result["candidate_error_ft"] = errors
    if has_truth:
        result["true_tvt"] = truth
    if has_kinds:
        result["candidate_kind"] = kinds
    if has_typewell:
        result["typewell_tvt"] = typewell_tvt
        result["typewell_gr"] = typewell_gr
        result["typewell_mask"] = typewell_mask
    if all("repeat_delta" in sample for sample in samples):
        result["repeat_delta"] = torch.stack(
            [sample["repeat_delta"].reshape(()) for sample in samples])
    if all("local_info" in sample for sample in samples):
        info = torch.zeros(batch, max_length)
        for row, sample in enumerate(samples):
            length = sample["local_info"].shape[-1]
            info[row, :length] = sample["local_info"].reshape(-1)[:length]
        result["local_info"] = info
    if all("candidate_extra" in sample for sample in samples):
        extra_dim = samples[0]["candidate_extra"].shape[-1]
        extra = torch.zeros(batch, max_candidates, extra_dim)
        for row, sample in enumerate(samples):
            count = sample["candidate_extra"].shape[0]
            extra[row, :count] = sample["candidate_extra"]
        result["candidate_extra"] = extra
    if all("field_context" in sample for sample in samples):
        result["field_context"] = torch.stack(
            [sample["field_context"].reshape(-1) for sample in samples])
    return result


__all__ = [
    "CachedGlobalCurveBankDataset",
    "FLAT_ALIAS_CANDIDATE",
    "MICRO_OFFSET_CANDIDATE",
    "PF_CANDIDATE",
    "TRUTH_CANDIDATE",
    "anchored_micro_offset_paths",
    "build_global_curve_bank",
    "collate_global_curve_banks",
    "flattened_pf_alias_paths",
    "select_diverse_curve_indices",
    "select_nested_diverse_curve_indices",
]
