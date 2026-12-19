"""Efficient native-MD patches from raw PF sequential caches."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


def _choose_candidates(scores: Tensor, count: int, generator: torch.Generator) -> Tensor:
    available = scores.numel()
    wanted = min(max(2, int(count)), available)
    quality_count = min(max(wanted // 2, 1), available)
    quality = torch.topk(scores, k=quality_count).indices
    if quality.numel() == wanted:
        return quality
    remaining = torch.arange(available)[~torch.isin(torch.arange(available), quality)]
    permutation = torch.randperm(remaining.numel(), generator=generator)
    return torch.cat([quality, remaining[permutation[: wanted - quality.numel()]]])


class RawPFSequentialSegmentDataset(Dataset[dict[str, Tensor]]):
    """Native, fixed-physical-sample PF patches for causal emission learning.

    The dataset crops native samples; it never interpolates the horizontal GR,
    particle TVT paths, or targets onto a different grid.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        *,
        patch_points: int = 96,
        candidates: int = 64,
        repeats: int = 1,
        seed: int = 20260726,
        cache_wells: int = 4,
    ) -> None:
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.root = Path(manifest_path).parent
        self.records = [record for record in payload["wells"] if record["split"] == split]
        if not self.records:
            raise ValueError(f"no {split!r} wells in {manifest_path}")
        self.patch_points = int(patch_points)
        self.candidates = int(candidates)
        self.repeats = max(1, int(repeats))
        self.seed = int(seed)
        self.cache_wells = max(1, int(cache_wells))
        self.epoch = 0
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._items: list[tuple[dict, int]] = []
        for record in self.records:
            payload = self._load(record)
            for segment_index, segment in enumerate(payload["segments"]):
                if int(segment["particle_tvt"].shape[-1]) >= self.patch_points:
                    self._items.append((record, segment_index))
        if not self._items:
            raise ValueError("no PF segment is long enough for patch_points")

    def _load(self, record: dict) -> dict:
        key = str(record["file"])
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        loaded = torch.load(self.root / key, map_location="cpu", weights_only=True)
        self._cache[key] = loaded
        while len(self._cache) > self.cache_wells:
            self._cache.popitem(last=False)
        return loaded

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._items) * self.repeats

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        base_index = int(index) % len(self._items)
        repeat = int(index) // len(self._items)
        record, segment_index = self._items[base_index]
        payload = self._load(record)
        segment = payload["segments"][segment_index]
        raw = payload["raw"]
        paths = segment["particle_tvt"].float()
        scores = segment["particle_score"].float()
        length = paths.shape[-1]
        generator = torch.Generator().manual_seed(
            self.seed + 104729 * self.epoch + 7919 * repeat + base_index
        )
        max_offset = length - self.patch_points
        offset = int(torch.randint(max_offset + 1, (1,), generator=generator)) if max_offset else 0
        selected = _choose_candidates(scores, self.candidates, generator)
        candidate_tvt = paths[selected, offset : offset + self.patch_points]
        start = int(segment["start_index"]) + 1 + offset
        end = start + self.patch_points
        horizontal = raw["horizontal_gr"][start:end].float()
        truth = raw["true_tvt"][start:end].float()
        tw_tvt = raw["typewell_tvt"].numpy()
        tw_gr = raw["typewell_gr"].numpy()
        flat_tvt = candidate_tvt.numpy().reshape(-1)
        reads = np.interp(flat_tvt, tw_tvt, tw_gr).reshape(candidate_tvt.shape)
        reads = torch.from_numpy(reads.astype(np.float32, copy=False))
        median = horizontal.median()
        scale = (horizontal - median).abs().median().mul(1.4826).clamp_min(1.0e-3)
        horizontal = (horizontal - median) / scale
        reads = (reads - median) / scale
        error_ft = (candidate_tvt - truth[None]).abs()
        return {
            "horizontal": horizontal,
            "candidate_reads": reads,
            "candidate_tvt": candidate_tvt,
            "candidate_error_ft": error_ft,
            "start_index": torch.tensor(start, dtype=torch.int64),
        }


__all__ = ["RawPFSequentialSegmentDataset"]
