"""Physical-MD patches for learned stratigraphic observation energy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from models.global_pf_curve_data import CachedGlobalCurveBankDataset


def _prediction_start(paths: np.ndarray) -> int:
    spread = np.max(paths, axis=0) - np.min(paths, axis=0)
    diverged = np.flatnonzero(spread > 1.0e-3)
    return int(diverged[0]) if len(diverged) else len(spread)


def _resample(values: np.ndarray, coordinate: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.interp(query, coordinate, values).astype(np.float32)


class StratigraphicEnergyPatchDataset(Dataset):
    """Sample direct-read positives and actual PF negatives on fixed MD support.

    ``true_tvt`` is training supervision only. It never becomes a model input:
    the returned tensor is simply its direct Typewell read, in the same units
    as every PF candidate read.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        *,
        patch_ft: float = 96.0,
        points: int = 128,
        negatives: int = 31,
        repeats: int = 4,
        seed: int = 20260726,
    ) -> None:
        self.base = CachedGlobalCurveBankDataset(
            manifest_path, split, shuffle_candidates=False, cache_wells=4
        )
        self.patch_ft = float(patch_ft)
        self.points = int(points)
        self.negatives = int(negatives)
        self.repeats = int(repeats)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base) * self.repeats

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        well_index = int(index) % len(self.base)
        sample = self.base[well_index]
        required = {"typewell_tvt", "typewell_gr", "true_tvt"}
        if not required.issubset(sample):
            raise RuntimeError("raw Typewell support and held-out TVT are required")
        valid = sample["candidate_valid"].numpy().astype(bool)
        paths = sample["candidate_tvt"].numpy()[valid]
        candidates = sample["candidates"][:, 0].numpy()[valid]
        md = sample["md"].numpy()
        observed = sample["horizontal"][0].numpy()
        start = _prediction_start(paths)
        if start >= len(md) - 2:
            raise RuntimeError("candidate bank has no prediction suffix")
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch + int(index))
        lower = float(md[start])
        upper = float(md[-1])
        center = rng.uniform(lower, upper)
        query = np.linspace(
            max(float(md[0]), center - self.patch_ft / 2.0),
            min(float(md[-1]), center + self.patch_ft / 2.0),
            self.points,
            dtype=np.float64,
        )
        horizontal = _resample(observed, md, query)
        candidate_reads = np.stack([_resample(row, md, query) for row in candidates])
        candidate_paths = np.stack([_resample(row, md, query) for row in paths])
        true_patch = _resample(sample["true_tvt"].numpy(), md, query)
        truth_read = np.interp(
            true_patch,
            sample["typewell_tvt"].numpy(),
            sample["typewell_gr"].numpy(),
        ).astype(np.float32)

        # This is deliberately a *local* supervision target. A curve that is
        # globally wrong can be the best explanation of this MD patch, and a
        # global oracle can be locally wrong. Using whole-well error here made
        # the previous loss contradictory.
        local_errors = np.sqrt(np.mean(np.square(candidate_paths - true_patch[None]), axis=1))

        # Retain the strongest real local aliases: half close in local TVT,
        # half random from the remaining PF support. The error is supervision
        # only and is never an input feature.
        count = min(self.negatives, len(candidate_reads))
        near_count = min(max(count // 2, 1), len(candidate_reads))
        near = np.argsort(local_errors)[:near_count]
        remaining = np.setdiff1d(np.arange(len(candidate_reads)), near, assume_unique=False)
        random_count = min(count - len(near), len(remaining))
        random = rng.choice(remaining, random_count, replace=False) if random_count else np.empty(0, dtype=np.int64)
        chosen = np.concatenate([near, random])
        reads = np.concatenate([truth_read[None], candidate_reads[chosen]], axis=0)
        return {
            "horizontal": torch.from_numpy(horizontal),
            "candidate_reads": torch.from_numpy(reads),
            # Supervision/evaluation only.  It is intentionally separate from
            # candidate_reads and never passed to the energy model.
            "candidate_error_ft": torch.from_numpy(
                np.concatenate([np.zeros(1, dtype=np.float32), local_errors[chosen].astype(np.float32)])
            ),
            "mask": torch.ones(self.points, dtype=torch.bool),
        }


__all__ = ["StratigraphicEnergyPatchDataset"]
