"""Compact real-data banks for listwise PF candidate training."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from models.segment_typewell_particle_filter import (
    SegmentParticleFilterConfig,
    SegmentParticleFilterResult,
    _score_projected_segments,
    interpolate_typewell_path,
    signed_autocorrelation,
)


def load_pf_real_case(path: Path) -> dict[str, np.ndarray | str]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {
            "md": np.asarray(archive["h_MD"], dtype=np.float64),
            "z": np.asarray(archive["h_Z"], dtype=np.float64),
            "gr": np.asarray(archive["h_GR"], dtype=np.float64),
            "true_tvt": np.asarray(archive["h_TVT"], dtype=np.float64),
            "input_tvt": np.asarray(archive["h_TVT_input"], dtype=np.float64),
        }
        visible = np.asarray(archive["h_visible_mask"], dtype=bool) & np.isfinite(arrays["input_tvt"])
        tw_tvt = np.asarray(archive["t_TVT"], dtype=np.float64)
        tw_gr = np.asarray(archive["t_GR"], dtype=np.float64)
        well_id = str(archive["well_id"].item())
    finite = np.logical_and.reduce(
        [np.isfinite(arrays[name]) for name in ("md", "z", "gr", "true_tvt")]
    )
    order = np.flatnonzero(finite)[np.argsort(arrays["md"][finite], kind="stable")]
    order = order[np.r_[True, np.diff(arrays["md"][order]) > 0.0]]
    valid_tw = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
    tw_order = np.flatnonzero(valid_tw)[np.argsort(tw_tvt[valid_tw], kind="stable")]
    tw_order = tw_order[np.r_[True, np.diff(tw_tvt[tw_order]) > 0.0]]
    return {
        "well_id": well_id,
        **{name: value[order].astype(np.float32) for name, value in arrays.items()},
        "visible": visible[order],
        "typewell_tvt": tw_tvt[tw_order].astype(np.float32),
        "typewell_gr": tw_gr[tw_order].astype(np.float32),
    }


def _resample_rows(values: Tensor, points: int) -> Tensor:
    if values.shape[-1] == int(points):
        return values.float()
    shape = values.shape
    rows = values.reshape(-1, 1, shape[-1]).float()
    sampled = F.interpolate(rows, size=int(points), mode="linear", align_corners=True)
    return sampled.reshape(shape[:-1] + (int(points),))


def _shared_robust_scale(observed: Tensor, candidates: Tensor) -> tuple[Tensor, Tensor]:
    median = observed.median()
    mad = (observed - median).abs().median()
    scale = (1.4826 * mad).clamp_min(1.0e-3)
    return (observed - median) / scale, (candidates - median) / scale


def _candidate_indices(paths: Tensor, scores: Tensor, count: int) -> Tensor:
    available = paths.shape[0]
    wanted = min(max(int(count), 1), available)
    top_count = min(max(wanted // 2, 1), available)
    top = torch.topk(scores, k=top_count, largest=True).indices
    endpoint_order = torch.argsort(paths[:, -1])
    positions = torch.linspace(0, available - 1, wanted, device=paths.device).round().long()
    diverse = endpoint_order[positions]
    merged = torch.unique(torch.cat([top, diverse]), sorted=False)
    if merged.numel() < wanted:
        score_order = torch.argsort(scores, descending=True)
        keep = ~torch.isin(score_order, merged)
        merged = torch.cat([merged, score_order[keep][: wanted - merged.numel()]])
    return merged[:wanted]


def build_well_competitive_banks(
    case: dict[str, np.ndarray | str],
    result: SegmentParticleFilterResult,
    *,
    candidate_count: int = 64,
    points: int = 256,
    autocorrelation_lag_ft: float = 8.0,
    pf_config: SegmentParticleFilterConfig | None = None,
) -> list[dict[str, Tensor]]:
    if result.segment_particle_paths is None or result.segment_particle_scores is None:
        raise ValueError("PF result must store segment particles")
    md = torch.as_tensor(case["md"], dtype=torch.float32)
    observed = torch.as_tensor(case["gr"], dtype=torch.float32)
    true_tvt = torch.as_tensor(case["true_tvt"], dtype=torch.float32)
    typewell_tvt = torch.as_tensor(case["typewell_tvt"], dtype=torch.float32)
    typewell_gr = torch.as_tensor(case["typewell_gr"], dtype=torch.float32)
    visible = torch.as_tensor(case["visible"], dtype=torch.bool)
    input_tvt = torch.as_tensor(case["input_tvt"], dtype=torch.float32)
    anchor_tvt = input_tvt[torch.nonzero(visible, as_tuple=False)[-1, 0]]
    score_config = pf_config or SegmentParticleFilterConfig()
    banks: list[dict[str, Tensor]] = []
    for segment_index, (start_tensor, end_tensor) in enumerate(
        zip(result.segment_start_index, result.segment_end_index)
    ):
        start, end = int(start_tensor), int(end_tensor)
        index = torch.arange(start + 1, end + 1)
        if index.numel() < 8:
            continue
        paths = result.segment_particle_paths[segment_index].float()
        scores = result.segment_particle_scores[segment_index].float()
        selected = _candidate_indices(paths, scores, max(int(candidate_count) - 2, 1))
        selected_paths = paths[selected]
        selected_scores = scores[selected]
        truth = true_tvt[index]
        anchor = torch.full_like(truth, anchor_tvt)
        candidate_paths = torch.cat([truth[None], anchor[None], selected_paths], dim=0)
        projected, valid = interpolate_typewell_path(
            candidate_paths, typewell_tvt, typewell_gr
        )
        oracle_previous, _ = interpolate_typewell_path(
            true_tvt[start : start + 1], typewell_tvt, typewell_gr
        )
        oracle_score = _score_projected_segments(
            observed[start],
            observed[index],
            oracle_previous,
            projected[0:1],
            valid[0:1],
            float(torch.median(md[index] - md[index - 1])),
            score_config,
        )
        physical_score = torch.cat(
            [oracle_score, scores[0:1], selected_scores], dim=0
        )
        error = torch.sqrt((candidate_paths - truth[None]).square().mean(dim=-1))
        observed_segment = observed[index]
        step = float(torch.median(md[index] - md[index - 1]))
        lag = max(1, int(round(float(autocorrelation_lag_ft) / max(step, 1.0e-6))))
        autocorrelation = signed_autocorrelation(observed_segment, lag)
        sampled_observed = _resample_rows(observed_segment, points)
        sampled_projected = _resample_rows(projected, points)
        sampled_paths = _resample_rows(candidate_paths, points)
        sampled_valid = _resample_rows(valid.float(), points) > 0.999
        scaled_observed, scaled_candidates = _shared_robust_scale(
            sampled_observed, sampled_projected
        )
        mask = torch.isfinite(sampled_observed)
        candidate_mask = sampled_valid & torch.isfinite(sampled_projected)
        horizontal = torch.stack(
            [torch.nan_to_num(scaled_observed), mask.float()], dim=0
        )
        candidates = torch.stack(
            [torch.nan_to_num(scaled_candidates), candidate_mask.float()], dim=1
        )
        anchor_indicator = torch.zeros(candidate_paths.shape[0], dtype=torch.bool)
        anchor_indicator[1] = True
        banks.append(
            {
                "horizontal": horizontal.to(torch.float16),
                "candidates": candidates.to(torch.float16),
                "mask": mask,
                "candidate_mask": candidate_mask,
                "candidate_tvt": sampled_paths.to(torch.float16),
                "anchor_tvt": anchor_tvt.float(),
                "physical_score": physical_score.float(),
                "autocorrelation": torch.nan_to_num(autocorrelation, nan=0.0).float(),
                "anchor_indicator": anchor_indicator,
                "candidate_error_ft": error.float(),
                "start_md": md[start].float(),
                "end_md": md[end].float(),
            }
        )
    return banks


class CachedPFCompetitiveDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        split: str,
        *,
        shuffle_candidates: bool = True,
        cache_wells: int = 8,
    ) -> None:
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.root = Path(manifest_path).parent
        self.records = [record for record in payload["wells"] if record["split"] == split]
        self.index = [
            (record["file"], segment)
            for record in self.records
            for segment in range(int(record["segments"]))
        ]
        self.shuffle_candidates = bool(shuffle_candidates)
        self.cache_wells = max(1, int(cache_wells))
        self._cache: OrderedDict[str, list[dict[str, Tensor]]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, relative: str) -> list[dict[str, Tensor]]:
        if relative in self._cache:
            value = self._cache.pop(relative)
            self._cache[relative] = value
            return value
        value = torch.load(self.root / relative, map_location="cpu", weights_only=True)["segments"]
        self._cache[relative] = value
        while len(self._cache) > self.cache_wells:
            self._cache.popitem(last=False)
        return value

    def __getitem__(self, item: int) -> dict[str, Tensor]:
        relative, segment = self.index[int(item)]
        sample = {name: value.clone() for name, value in self._load(relative)[segment].items()}
        candidate_count = sample["candidates"].shape[0]
        if self.shuffle_candidates:
            order = torch.randperm(candidate_count)
            for name in (
                "candidates",
                "candidate_mask",
                "candidate_tvt",
                "physical_score",
                "anchor_indicator",
                "candidate_error_ft",
            ):
                sample[name] = sample[name][order]
        return sample


__all__ = ["CachedPFCompetitiveDataset", "build_well_competitive_banks", "load_pf_real_case"]
