"""Real-well tensors for contextual Typewell matching.

Candidate construction is deliberately excluded from the Dataset. Workers load
only fixed-size 1D arrays; candidate ranking and physical patch sampling remain
vectorized Torch operations on the training device.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from models.canonical_signal_data import CanonicalSignalRealWellDataset


class ContextualMatcherRealWellDataset(Dataset):
    """Extend canonical denoising examples with physical matching supervision."""

    def __init__(
        self,
        paths: list[Path],
        n_md: int,
        n_tvt: int,
        visible_frac: float,
        repeats: int,
        generate_synthetic_variants: bool,
        seed: int,
        **augmentation_kwargs,
    ) -> None:
        self.base = CanonicalSignalRealWellDataset(
            paths=paths,
            n_md=n_md,
            n_tvt=n_tvt,
            visible_frac=visible_frac,
            repeats=repeats,
            generate_synthetic_variants=generate_synthetic_variants,
            seed=seed,
            **augmentation_kwargs,
        )

    @property
    def cases(self) -> list[dict[str, object]]:
        return self.base.cases

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = dict(self.base[index])
        case = self.base.cases[index % len(self.base.cases)]
        item.update(
            {
                "md": torch.from_numpy(np.asarray(case["md"], dtype=np.float32).copy()),
                "trajectory_xy": torch.from_numpy(
                    np.stack(
                        [
                            np.asarray(case["x"], dtype=np.float32),
                            np.asarray(case["y"], dtype=np.float32),
                        ],
                        axis=-1,
                    ).copy()
                ),
                "tvt_grid": torch.from_numpy(
                    np.asarray(case["tvt_grid"], dtype=np.float32).copy()
                ),
                "true_tvt": torch.from_numpy(
                    np.asarray(case["true_tvt"], dtype=np.float32).copy()
                ),
                "target_index": torch.from_numpy(
                    np.asarray(case["target_index"], dtype=np.float32).copy()
                ),
                "future_mask": torch.from_numpy(
                    np.asarray(case["future_mask"], dtype=np.float32).copy()
                ),
                "support_mask": torch.from_numpy(
                    np.asarray(case["support_mask"], dtype=np.float32).copy()
                ),
            }
        )
        return item


__all__ = ["ContextualMatcherRealWellDataset"]
