"""Prefetched CPU batch streams for geological encoder pretraining."""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from models.geological_encoder_pretraining import GpuGeologicalEncoderBatcher
from models.synthetic_typewell_scenarios import ScenarioBank


class CpuGeologicalBatchStream(IterableDataset[dict[str, torch.Tensor]]):
    """Generate complete vectorized batches in persistent CPU workers."""

    def __init__(
        self,
        typewells: list[np.ndarray],
        bank: ScenarioBank,
        *,
        batch_size: int,
        window_points: int,
        window_length_ft: float,
        offset_ft: tuple[float, ...],
        offset_count: int,
        seed: int,
        family_sampling_probabilities: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.typewells = [np.asarray(values, dtype=np.float32) for values in typewells]
        self.bank = bank
        self.batch_size = int(batch_size)
        self.window_points = int(window_points)
        self.window_length_ft = float(window_length_ft)
        self.offset_ft = tuple(float(value) for value in offset_ft)
        self.seed = int(seed)
        self.family_sampling_probabilities = family_sampling_probabilities
        self.epoch = mp.Value("q", 0)
        self.offset_count = mp.Value("i", int(offset_count))

    def set_epoch(self, epoch: int) -> None:
        self.epoch.value = int(epoch)

    def set_offset_count(self, count: int) -> None:
        self.offset_count.value = max(0, min(int(count), len(self.offset_ft)))

    def __iter__(self):
        worker = get_worker_info()
        worker_id = 0 if worker is None else int(worker.id)
        # Every worker owns one vectorized renderer and one deterministic RNG.
        torch.set_num_threads(1)
        local_seed = self.seed + 1_000_003 * int(self.epoch.value) + 10_007 * worker_id
        renderer = GpuGeologicalEncoderBatcher(
            self.typewells,
            self.bank,
            self.window_points,
            self.window_length_ft,
            "cpu",
            local_seed,
            offset_ft=self.offset_ft,
            family_sampling_probabilities=self.family_sampling_probabilities,
        )
        while True:
            yield renderer.sample_encoder_batch(
                self.batch_size,
                offset_count=int(self.offset_count.value),
            )


def build_geological_batch_loader(
    stream: CpuGeologicalBatchStream,
    *,
    workers: int,
    prefetch_factor: int,
    pin_memory: bool,
) -> DataLoader:
    workers = max(0, int(workers))
    options: dict[str, object] = {
        "dataset": stream,
        "batch_size": None,
        "num_workers": workers,
        "pin_memory": bool(pin_memory),
    }
    if workers:
        options.update(
            persistent_workers=True,
            prefetch_factor=max(1, int(prefetch_factor)),
        )
    return DataLoader(**options)


def build_cached_geological_batches(
    typewells: list[np.ndarray],
    bank: ScenarioBank,
    *,
    batches: int,
    batch_size: int,
    window_points: int,
    window_length_ft: float,
    offset_ft: tuple[float, ...],
    offset_count: int,
    seed: int,
    pin_memory: bool,
) -> list[dict[str, torch.Tensor]]:
    """Materialize a deterministic validation set once on the CPU."""

    renderer = GpuGeologicalEncoderBatcher(
        typewells,
        bank,
        int(window_points),
        float(window_length_ft),
        "cpu",
        int(seed),
        offset_ft=tuple(offset_ft),
    )
    cached: list[dict[str, torch.Tensor]] = []
    for _ in range(max(1, int(batches))):
        batch = renderer.sample_encoder_batch(
            int(batch_size), offset_count=int(offset_count)
        )
        if pin_memory:
            batch = {name: value.pin_memory() for name, value in batch.items()}
        cached.append(batch)
    return cached


__all__ = [
    "CpuGeologicalBatchStream",
    "build_cached_geological_batches",
    "build_geological_batch_loader",
]
