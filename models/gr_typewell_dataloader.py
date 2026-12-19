"""Fast lazy DataLoader for candidate-based GR/Typewell matching shards.

The loader is designed for files produced by
``experiments/build_tvt_matching_candidate_dataset.py``. Compressed NPZ files
cannot be memory-mapped, so workers keep one decoded shard in a small LRU cache
and the batch sampler groups indices by shard. This avoids repeatedly
decompressing the same archive while keeping the whole dataset out of RAM.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler


REQUIRED_KEYS = (
    "query_gr",
    "candidate_gr",
    "trajectory",
    "candidate_tvt",
    "true_tvt",
    "anchor_tvt",
    "labels",
    "candidate_type",
    "raw_gr_similarity",
    "well_id",
)


@dataclass(frozen=True)
class ShardInfo:
    path: Path
    length: int


def list_matching_shards(root: str | Path) -> list[Path]:
    paths = sorted(Path(root).glob("matching_candidates_shard*.npz"))
    if not paths:
        raise FileNotFoundError(f"No matching_candidates_shard*.npz found in {root}")
    return paths


def inspect_matching_shards(paths: Sequence[str | Path]) -> list[ShardInfo]:
    """Read shard lengths without decoding the signal arrays."""
    infos: list[ShardInfo] = []
    for raw_path in paths:
        path = Path(raw_path)
        with np.load(path, allow_pickle=False) as archive:
            missing = [key for key in REQUIRED_KEYS if key not in archive.files]
            if missing:
                raise ValueError(f"{path} is missing keys: {missing}")
            length = int(archive["query_gr"].shape[0])
            for key in REQUIRED_KEYS:
                if archive[key].shape[0] != length:
                    raise ValueError(f"inconsistent row count for {key} in {path}")
        infos.append(ShardInfo(path=path, length=length))
    if not infos:
        raise ValueError("At least one shard is required")
    return infos


def split_matching_indices_by_well(
    shards: Sequence[str | Path],
    *,
    val_fraction: float = 0.20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return global row indices split by well, never by individual window."""
    table = _matching_index_table(shards)
    wells = np.unique(table[:, 1])
    rng = np.random.default_rng(seed)
    rng.shuffle(wells)
    n_val = max(1, int(round(len(wells) * float(val_fraction))))
    val_wells = set(wells[:n_val].tolist())
    is_val = np.asarray([well in val_wells for well in table[:, 1]], dtype=bool)
    return table[~is_val, 0].astype(np.int64), table[is_val, 0].astype(np.int64)


def split_matching_indices_by_well_fold(
    shards: Sequence[str | Path],
    *,
    n_folds: int = 5,
    fold: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return train/validation indices for one explicit well-level fold."""
    n_folds = int(n_folds)
    fold = int(fold)
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if fold < 0 or fold >= n_folds:
        raise ValueError("fold must satisfy 0 <= fold < n_folds")
    table = _matching_index_table(shards)
    wells = np.unique(table[:, 1])
    if len(wells) < n_folds:
        raise ValueError(f"n_folds={n_folds} exceeds number of wells={len(wells)}")
    rng = np.random.default_rng(seed)
    rng.shuffle(wells)
    fold_wells = np.array_split(wells, n_folds)
    val_wells = set(fold_wells[fold].tolist())
    is_val = np.asarray([well in val_wells for well in table[:, 1]], dtype=bool)
    return table[~is_val, 0].astype(np.int64), table[is_val, 0].astype(np.int64)


def _matching_index_table(shards: Sequence[str | Path]) -> np.ndarray:
    infos = inspect_matching_shards(shards)
    rows: list[np.ndarray] = []
    offset = 0
    for info in infos:
        with np.load(info.path, allow_pickle=False) as archive:
            well_ids = np.asarray(archive["well_id"]).astype(str)
        rows.append(np.column_stack([np.arange(offset, offset + info.length), well_ids]))
        offset += info.length
    return np.concatenate(rows, axis=0)


def _as_float32(value: np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _as_int64(value: np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.int64)


def _tensor_from_array(value: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """Create a tensor through the buffer protocol, avoiding NumPy ABI calls."""
    if dtype == torch.float32:
        value = np.asarray(value, dtype=np.float32)
    elif dtype == torch.int64:
        value = np.asarray(value, dtype=np.int64)
    else:
        raise TypeError(f"unsupported tensor dtype: {dtype}")
    array = np.ascontiguousarray(value)
    if array.size == 0:
        return torch.empty(array.shape, dtype=dtype)
    return torch.frombuffer(memoryview(array), dtype=dtype).reshape(array.shape)


def _fill_with_row_median(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill non-finite signal samples and return the original validity mask."""
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    if values.ndim == 1:
        finite = values[valid]
        fill = float(np.median(finite)) if finite.size else 0.0
        return np.where(valid, values, fill).astype(np.float32), valid
    if values.ndim != 2:
        raise ValueError("signal rows must be one- or two-dimensional")
    finite_count = valid.sum(axis=1)
    safe = np.where(valid, values, np.nan)
    medians = np.nanmedian(safe, axis=1)
    medians = np.where(finite_count > 0, medians, 0.0).astype(np.float32)
    filled = np.where(valid, values, medians[:, None]).astype(np.float32)
    return filled, valid


def build_candidate_features(
    candidate_tvt: np.ndarray,
    anchor_tvt: float,
    raw_gr_similarity: np.ndarray,
    trajectory: np.ndarray | None = None,
) -> np.ndarray:
    """Build inference-available scalar features for candidate reranking.

    The features intentionally avoid ``candidate_type`` because those ids encode
    how the supervised candidate set was generated. Candidate TVT features are
    allowed here because inference ranks an explicit set of TVT candidates.
    """
    candidate_tvt = np.asarray(candidate_tvt, dtype=np.float32)
    raw_gr_similarity = np.asarray(raw_gr_similarity, dtype=np.float32)
    if candidate_tvt.ndim != 1 or raw_gr_similarity.shape != candidate_tvt.shape:
        raise ValueError("candidate_tvt and raw_gr_similarity must be 1D arrays with the same shape")
    count = int(candidate_tvt.shape[0])
    centered_tvt = candidate_tvt - np.median(candidate_tvt)
    mad = np.median(np.abs(centered_tvt))
    local_scale = max(float(1.4826 * mad), 1.0)
    rel_anchor = candidate_tvt - float(anchor_tvt)

    sim_centered = raw_gr_similarity - np.median(raw_gr_similarity)
    sim_mad = np.median(np.abs(sim_centered))
    sim_scale = max(float(1.4826 * sim_mad), 1e-3)
    sim_z = sim_centered / sim_scale
    sim_max = float(np.max(raw_gr_similarity)) if count else 0.0
    sim_margin_to_best = raw_gr_similarity - sim_max
    sim_margin_to_median = raw_gr_similarity - float(np.median(raw_gr_similarity))

    sim_order = np.argsort(-raw_gr_similarity, kind="mergesort")
    sim_rank = np.empty(count, dtype=np.float32)
    sim_rank[sim_order] = np.arange(count, dtype=np.float32)
    sim_rank_norm = sim_rank / max(float(count - 1), 1.0)

    order = np.argsort(candidate_tvt, kind="mergesort")
    tvt_rank = np.empty(count, dtype=np.float32)
    tvt_rank[order] = np.arange(count, dtype=np.float32)
    tvt_quantile = tvt_rank / max(float(count - 1), 1.0)

    sorted_tvt = candidate_tvt[order]
    left_gap_sorted = np.empty(count, dtype=np.float32)
    right_gap_sorted = np.empty(count, dtype=np.float32)
    if count <= 1:
        left_gap_sorted.fill(0.0)
        right_gap_sorted.fill(0.0)
    else:
        gaps = np.diff(sorted_tvt).astype(np.float32)
        left_gap_sorted[0] = gaps[0]
        left_gap_sorted[1:] = gaps
        right_gap_sorted[-1] = gaps[-1]
        right_gap_sorted[:-1] = gaps
    left_gap = np.empty(count, dtype=np.float32)
    right_gap = np.empty(count, dtype=np.float32)
    left_gap[order] = left_gap_sorted
    right_gap[order] = right_gap_sorted
    nearest_gap = np.minimum(np.abs(left_gap), np.abs(right_gap))

    best_sim_tvt = float(candidate_tvt[int(np.argmax(raw_gr_similarity))]) if count else float(anchor_tvt)
    rel_best_sim = candidate_tvt - best_sim_tvt

    features = [
        centered_tvt / local_scale,
        candidate_tvt / 1000.0,
        rel_anchor / 100.0,
        np.abs(rel_anchor) / 100.0,
        raw_gr_similarity,
        sim_z,
        sim_margin_to_best,
        sim_margin_to_median,
        1.0 - sim_rank_norm,
        tvt_quantile,
        nearest_gap / local_scale,
        rel_best_sim / 100.0,
    ]

    return np.nan_to_num(
        np.column_stack(features).astype(np.float32),
        nan=0.0,
        posinf=20.0,
        neginf=-20.0,
    )


def build_xy_trajectory_features(trajectory: np.ndarray) -> np.ndarray:
    """Keep only MD/XY trajectory features; drop every Z-dependent component."""
    trajectory = np.asarray(trajectory, dtype=np.float32)
    if trajectory.shape != (11,):
        raise ValueError("trajectory must be a 1D array with 11 features")
    # Original order:
    # dMD, dX, dY, dZ, XY distance, dX/dMD, dY/dMD, dZ/dMD,
    # XY speed, inclination proxy, dogleg proxy.
    keep = [0, 1, 2, 4, 5, 6, 8, 10]
    return np.nan_to_num(trajectory[keep].astype(np.float32), nan=0.0, posinf=20.0, neginf=-20.0)


def _collate_matching(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not rows:
        raise ValueError("cannot collate an empty batch")
    return {key: torch.stack([row[key] for row in rows], dim=0) for key in rows[0]}


class MatchingShardDataset(Dataset[dict[str, torch.Tensor]]):
    """Row-indexed dataset with per-worker decoded shard caching."""

    def __init__(
        self,
        shards: Sequence[str | Path],
        *,
        cache_size: int = 1,
        normalize_rows: bool = False,
        indices: np.ndarray | None = None,
        shuffle_candidates: bool = False,
        seed: int = 0,
    ) -> None:
        self.infos = inspect_matching_shards(shards)
        self.cache_size = max(1, int(cache_size))
        self.normalize_rows = bool(normalize_rows)
        self.shuffle_candidates = bool(shuffle_candidates)
        self.seed = int(seed)
        self._offsets = np.cumsum([0] + [info.length for info in self.infos], dtype=np.int64)
        total = int(self._offsets[-1])
        if indices is None:
            self._row_indices = np.arange(total, dtype=np.int64)
        else:
            self._row_indices = np.asarray(indices, dtype=np.int64)
            if np.any(self._row_indices < 0) or np.any(self._row_indices >= total):
                raise IndexError("dataset indices are outside the shard range")
        self._row_shards = np.searchsorted(self._offsets, self._row_indices, side="right") - 1
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return int(len(self._row_indices))

    def shard_for_index(self, index: int) -> int:
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return int(self._row_shards[index])

    def indices_for_shard(self, shard_id: int) -> np.ndarray:
        shard_id = int(shard_id)
        if shard_id < 0 or shard_id >= len(self.infos):
            raise IndexError(shard_id)
        return np.flatnonzero(self._row_shards == shard_id).astype(np.int64)

    def _load_shard(self, shard_id: int) -> dict[str, np.ndarray]:
        cached = self._cache.get(shard_id)
        if cached is not None:
            self._cache.move_to_end(shard_id)
            return cached
        path = self.infos[shard_id].path
        with np.load(path, allow_pickle=False) as archive:
            data = {key: np.asarray(archive[key]) for key in REQUIRED_KEYS}
        self._cache[shard_id] = data
        self._cache.move_to_end(shard_id)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return data

    @staticmethod
    def _row_standardize(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        median = np.median(values, axis=-1, keepdims=True)
        mad = np.median(np.abs(values - median), axis=-1, keepdims=True)
        scale = np.maximum(1.4826 * mad, 1e-6)
        return ((values - median) / scale).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        shard_id = self.shard_for_index(index)
        global_index = int(self._row_indices[index])
        local = global_index - int(self._offsets[shard_id])
        data = self._load_shard(shard_id)
        query = _as_float32(data["query_gr"][local])
        candidates = _as_float32(data["candidate_gr"][local])
        query, query_valid = _fill_with_row_median(query)
        candidates, candidate_valid = _fill_with_row_median(candidates)
        if self.normalize_rows:
            query = self._row_standardize(query[None, :])[0]
            candidates = self._row_standardize(candidates)
        labels = _as_float32(data["labels"][local])
        labels = labels / max(float(labels.sum()), 1e-6)
        candidate_tvt = _as_float32(data["candidate_tvt"][local])
        candidate_type = _as_int64(data["candidate_type"][local])
        raw_gr_similarity = _as_float32(data["raw_gr_similarity"][local])
        if self.shuffle_candidates and len(labels) > 1:
            rng = np.random.default_rng(self.seed + global_index)
            order = rng.permutation(len(labels))
            candidates = candidates[order]
            candidate_valid = candidate_valid[order]
            candidate_tvt = candidate_tvt[order]
            candidate_type = candidate_type[order]
            raw_gr_similarity = raw_gr_similarity[order]
            labels = labels[order]
        target_index = int(np.argmax(labels))
        anchor_tvt = float(data["anchor_tvt"][local])
        trajectory = build_xy_trajectory_features(_as_float32(data["trajectory"][local]))
        candidate_features = build_candidate_features(candidate_tvt, anchor_tvt, raw_gr_similarity)
        return {
            "global_index": torch.tensor(global_index, dtype=torch.int64),
            "query": _tensor_from_array(query[None, :], torch.float32),
            "candidates": _tensor_from_array(candidates[:, None, :], torch.float32),
            "query_mask": torch.frombuffer(memoryview(np.ascontiguousarray(query_valid)), dtype=torch.bool),
            "candidate_mask": torch.frombuffer(
                memoryview(np.ascontiguousarray(candidate_valid)), dtype=torch.bool
            ).reshape(candidate_valid.shape),
            "trajectory": _tensor_from_array(trajectory, torch.float32),
            "candidate_tvt": _tensor_from_array(candidate_tvt, torch.float32),
            "candidate_features": _tensor_from_array(candidate_features, torch.float32),
            "true_tvt": torch.tensor(float(data["true_tvt"][local]), dtype=torch.float32),
            "anchor_tvt": torch.tensor(anchor_tvt, dtype=torch.float32),
            "labels": _tensor_from_array(labels, torch.float32),
            "target_index": torch.tensor(target_index, dtype=torch.int64),
            "candidate_type": _tensor_from_array(candidate_type, torch.int64),
            "raw_gr_similarity": _tensor_from_array(raw_gr_similarity, torch.float32),
        }


class ShardBatchSampler(BatchSampler):
    """Yield batches whose rows belong to one shard.

    This is important for compressed NPZ: a worker decodes a shard once and
    serves many consecutive rows before moving to another archive.
    """

    def __init__(
        self,
        dataset: MatchingShardDataset,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        shard_ids = np.arange(len(self.dataset.infos), dtype=np.int64)
        if self.shuffle:
            rng.shuffle(shard_ids)
        for shard_id in shard_ids:
            indices = self.dataset.indices_for_shard(int(shard_id))
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    yield batch.tolist()

    def __len__(self) -> int:
        total = 0
        for shard_id in range(len(self.dataset.infos)):
            length = len(self.dataset.indices_for_shard(shard_id))
            batches, remainder = divmod(length, self.batch_size)
            total += batches + int(bool(remainder) and not self.drop_last)
        return total


def create_matching_dataloader(
    root: str | Path,
    *,
    batch_size: int = 64,
    workers: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
    cache_size: int = 1,
    normalize_rows: bool = False,
    seed: int = 0,
    indices: np.ndarray | None = None,
    shuffle_candidates: bool = False,
) -> tuple[MatchingShardDataset, DataLoader[dict[str, torch.Tensor]]]:
    """Create the dataset and shard-aware loader for a matching directory."""
    dataset = MatchingShardDataset(
        list_matching_shards(root),
        cache_size=cache_size,
        normalize_rows=normalize_rows,
        indices=indices,
        shuffle_candidates=shuffle_candidates,
        seed=seed,
    )
    sampler = ShardBatchSampler(
        dataset,
        batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=max(0, int(workers)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(workers),
        collate_fn=_collate_matching,
    )
    return dataset, loader


__all__ = [
    "MatchingShardDataset",
    "ShardBatchSampler",
    "ShardInfo",
    "create_matching_dataloader",
    "inspect_matching_shards",
    "list_matching_shards",
    "split_matching_indices_by_well_fold",
    "split_matching_indices_by_well",
]
