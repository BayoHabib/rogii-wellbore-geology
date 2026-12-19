"""Patch sampling for masked canonical-GR reconstruction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from models.canonical_signal_data import CanonicalSignalRealWellDataset


def collate_canonical_patches(
    samples: list[dict[str, torch.Tensor | str]],
) -> dict[str, torch.Tensor | list[str]]:
    """Pad variable-length Typewells while retaining an exact validity mask."""
    if not samples:
        raise ValueError("cannot collate an empty patch batch")
    maximum = max(int(sample["t_gr"].shape[-1]) for sample in samples)
    prepared = []
    for sample in samples:
        item = dict(sample)
        length = int(item["t_gr"].shape[-1])
        padding = maximum - length
        item["t_gr"] = F.pad(item["t_gr"], (0, padding))
        # Repeating the final coordinate keeps padding finite. The mask ensures
        # that neither the probability normalization nor a loss can use it.
        final_tvt = item["tvt_grid"][-1]
        item["tvt_grid"] = F.pad(item["tvt_grid"], (0, padding), value=float(final_tvt))
        item["typewell_mask"] = F.pad(
            torch.ones(length, dtype=torch.bool), (0, padding), value=False
        )
        prepared.append(item)
    return default_collate(prepared)


def normalize_xy_to_anchor(
    horizontal_xy: torch.Tensor,
    visible_mask: torch.Tensor,
    scale_ft: float,
) -> torch.Tensor:
    """Express XY in anchor-relative physical coordinates."""
    if horizontal_xy.ndim != 2 or horizontal_xy.shape[0] != 2:
        raise ValueError("horizontal_xy must have shape [2,N]")
    if visible_mask.ndim != 1 or visible_mask.shape[0] != horizontal_xy.shape[1]:
        raise ValueError("visible_mask must have shape [N] aligned with horizontal_xy")
    if scale_ft <= 0:
        raise ValueError("scale_ft must be positive")
    visible_indices = torch.nonzero(visible_mask > 0.5, as_tuple=False).flatten()
    if not len(visible_indices):
        raise ValueError("XY normalization requires at least one visible anchor sample")
    anchor_xy = horizontal_xy[:, visible_indices[-1]][:, None]
    return (horizontal_xy - anchor_xy) / float(scale_ft)


@dataclass(frozen=True)
class CanonicalMaskSamplingConfig:
    suffix_probability: float = 0.55
    block_probability: float = 0.25
    multiblock_probability: float = 0.15
    point_probability: float = 0.05
    minimum_hidden_width_ft: float = 200.0
    maximum_hidden_width_ft: float = 800.0

    def __post_init__(self) -> None:
        probabilities = (
            self.suffix_probability,
            self.block_probability,
            self.multiblock_probability,
            self.point_probability,
        )
        if any(value < 0 for value in probabilities):
            raise ValueError("mask probabilities must be non-negative")
        if not np.isclose(sum(probabilities), 1.0):
            raise ValueError("mask probabilities must sum to one")
        if self.minimum_hidden_width_ft <= 0:
            raise ValueError("minimum_hidden_width_ft must be positive")
        if self.maximum_hidden_width_ft < self.minimum_hidden_width_ft:
            raise ValueError("maximum_hidden_width_ft must be >= minimum_hidden_width_ft")


def _structured_mask(
    visible_mask: np.ndarray,
    md_grid: np.ndarray,
    core_mask: np.ndarray,
    rng: np.random.Generator,
    config: CanonicalMaskSamplingConfig,
) -> tuple[np.ndarray, str]:
    length = len(visible_mask)
    core_indices = np.flatnonzero(core_mask)
    if not len(core_indices):
        raise ValueError("core_mask must contain at least one point")
    core_left = float(md_grid[core_indices[0]])
    core_right = float(md_grid[core_indices[-1]])
    core_width = max(core_right - core_left, float(np.median(np.diff(md_grid))))
    step = max(float(np.median(np.diff(md_grid))), 1.0e-6)
    minimum_hidden_points = min(
        len(core_indices), max(1, int(np.ceil(config.minimum_hidden_width_ft / step)))
    )

    def ensure_minimum_hidden(available: np.ndarray) -> np.ndarray:
        hidden_count = int((~(available[core_indices] > 0.5)).sum())
        if hidden_count >= minimum_hidden_points:
            return available
        needed = minimum_hidden_points - hidden_count
        candidates = core_indices[available[core_indices] > 0.5]
        if len(candidates):
            chosen = rng.choice(candidates, size=min(needed, len(candidates)), replace=False)
            available[chosen] = 0.0
        return available
    draw = float(rng.random())
    thresholds = np.cumsum(
        [
            config.suffix_probability,
            config.block_probability,
            config.multiblock_probability,
            config.point_probability,
        ]
    )
    if draw < thresholds[0]:
        return visible_mask.astype(np.float32, copy=True), "suffix"

    available = np.ones(length, dtype=np.float32)
    if draw < thresholds[1]:
        hidden_width = float(
            rng.uniform(
                min(config.minimum_hidden_width_ft, core_width),
                min(config.maximum_hidden_width_ft, core_width) + 1.0e-6,
            )
        )
        hidden_start = float(rng.uniform(core_left, max(core_left, core_right - hidden_width)))
        hidden = (md_grid >= hidden_start) & (md_grid <= hidden_start + hidden_width) & core_mask
        available[hidden] = 0.0
        return ensure_minimum_hidden(available), "block"
    if draw < thresholds[2]:
        block_count = int(rng.integers(2, 4))
        for _ in range(block_count):
            minimum = min(0.5 * config.minimum_hidden_width_ft, core_width)
            maximum = min(0.5 * config.maximum_hidden_width_ft, 0.6 * core_width)
            hidden_width = float(rng.uniform(minimum, max(minimum, maximum) + 1.0e-6))
            hidden_start = float(rng.uniform(core_left, max(core_left, core_right - hidden_width)))
            hidden = (md_grid >= hidden_start) & (md_grid <= hidden_start + hidden_width) & core_mask
            available[hidden] = 0.0
        return ensure_minimum_hidden(available), "multiblock"

    hidden = rng.random(len(core_indices)) < 0.50
    if hidden.sum() < minimum_hidden_points:
        chosen = rng.choice(len(core_indices), size=minimum_hidden_points, replace=False)
        hidden[chosen] = True
    available[core_indices[hidden]] = 0.0
    return ensure_minimum_hidden(available), "point"


def build_physical_anchor(
    observed: torch.Tensor,
    target: torch.Tensor,
    visible_mask: torch.Tensor,
    md: np.ndarray,
    length: int,
    width_ft: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    visible_np = np.asarray(visible_mask.detach().cpu().tolist(), dtype=np.float32) > 0.5
    if not np.any(visible_np):
        zeros = observed.new_zeros(length)
        return zeros, zeros.clone(), zeros.clone()
    visible_end = float(md[np.flatnonzero(visible_np)[-1]])
    grid = np.linspace(visible_end - float(width_ft), visible_end, int(length), dtype=np.float32)
    valid = (grid >= float(md[0])) & (grid <= visible_end)
    observed_np = np.asarray(observed.detach().cpu().tolist(), dtype=np.float32)
    target_np = np.asarray(target.detach().cpu().tolist(), dtype=np.float32)
    anchor_observed = np.interp(grid, md, observed_np).astype(np.float32)
    anchor_target = np.interp(grid, md, target_np).astype(np.float32)
    return (
        torch.tensor(anchor_observed.tolist(), dtype=observed.dtype),
        torch.tensor(anchor_target.tolist(), dtype=target.dtype),
        torch.tensor(valid.astype(np.float32).tolist(), dtype=observed.dtype),
    )


class MaskedCanonicalPatchDataset(Dataset):
    """Extract fixed-size MD patches while retaining the complete Typewell."""

    def __init__(
        self,
        base: CanonicalSignalRealWellDataset,
        patch_length: int = 128,
        core_length: int = 64,
        anchor_length: int = 32,
        patch_width_ft: float = 1600.0,
        core_width_ft: float = 800.0,
        anchor_width_ft: float = 400.0,
        xy_scale_ft: float = 1600.0,
        training: bool = True,
        allow_synthetic_canonical_context: bool = False,
        mask_config: CanonicalMaskSamplingConfig | None = None,
        seed: int = 7319,
        fixed_patch_start_md: float | None = None,
    ) -> None:
        if patch_length <= 0 or core_length <= 0 or core_length > patch_length:
            raise ValueError("expected 0 < core_length <= patch_length")
        if (patch_length - core_length) % 2:
            raise ValueError("patch_length-core_length must be even")
        if anchor_length <= 0:
            raise ValueError("anchor_length must be positive")
        if patch_width_ft <= 0 or core_width_ft <= 0 or core_width_ft > patch_width_ft:
            raise ValueError("expected 0 < core_width_ft <= patch_width_ft")
        if anchor_width_ft <= 0:
            raise ValueError("anchor_width_ft must be positive")
        if xy_scale_ft <= 0:
            raise ValueError("xy_scale_ft must be positive")
        self.base = base
        self.patch_length = int(patch_length)
        self.core_length = int(core_length)
        self.anchor_length = int(anchor_length)
        self.patch_width_ft = float(patch_width_ft)
        self.core_width_ft = float(core_width_ft)
        self.anchor_width_ft = float(anchor_width_ft)
        self.xy_scale_ft = float(xy_scale_ft)
        self.training = bool(training)
        self.allow_synthetic_canonical_context = bool(
            allow_synthetic_canonical_context
        )
        self.mask_config = mask_config or CanonicalMaskSamplingConfig()
        self.seed = int(seed)
        self.fixed_patch_start_md = (
            None if fixed_patch_start_md is None else float(fixed_patch_start_md)
        )
        self.valid_case_indices = [
            index
            for index, case in enumerate(self.base.cases)
            if float(np.asarray(case["md"])[-1] - np.asarray(case["md"])[0])
            >= self.patch_width_ft
        ]
        self.excluded_short_wells = len(self.base.cases) - len(self.valid_case_indices)
        if not self.valid_case_indices:
            raise ValueError("no well is long enough for patch_width_ft")

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.valid_case_indices) * self.base.repeats

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        case_offset = index % len(self.valid_case_indices)
        repetition = index // len(self.valid_case_indices)
        base_case_index = self.valid_case_indices[case_offset]
        base_index = repetition * len(self.base.cases) + base_case_index
        sample = self.base[base_index]
        case = self.base.cases[base_case_index]
        observed = sample["h_gr"]
        target = sample["clean_gr"]
        visible = sample["visible_mask"]
        total_length = int(observed.shape[-1])
        original_md = np.asarray(case["md"], dtype=np.float32)
        if len(original_md) != total_length or np.any(np.diff(original_md) <= 0):
            raise ValueError("case MD must be strictly increasing and follow the signals")
        md_span = float(original_md[-1] - original_md[0])
        if self.patch_width_ft > md_span:
            raise ValueError("patch_width_ft exceeds the well MD span")
        rng = np.random.default_rng(
            self.seed + 1000003 * index + 1299721 * self.base.epoch.value
        )
        if self.fixed_patch_start_md is not None:
            patch_start_md = min(
                max(self.fixed_patch_start_md, float(original_md[0])),
                float(original_md[-1] - self.patch_width_ft),
            )
        elif self.training:
            valid_starts = np.flatnonzero(
                original_md <= original_md[-1] - self.patch_width_ft + 1.0e-6
            )
            patch_start_md = float(original_md[int(rng.choice(valid_starts))])
        else:
            visible_count = int((visible > 0.5).sum())
            visible_end = float(original_md[max(visible_count - 1, 0)])
            halo_width = 0.5 * (self.patch_width_ft - self.core_width_ft)
            patch_start_md = min(
                max(visible_end - halo_width, float(original_md[0])),
                float(original_md[-1] - self.patch_width_ft),
            )
        md_grid = np.linspace(
            patch_start_md,
            patch_start_md + self.patch_width_ft,
            self.patch_length,
            dtype=np.float32,
        )
        core_left = patch_start_md + 0.5 * (self.patch_width_ft - self.core_width_ft)
        core_right = core_left + self.core_width_ft
        core_mask = (md_grid >= core_left) & (md_grid <= core_right)
        observed_np = np.asarray(observed.detach().cpu().tolist(), dtype=np.float32)
        target_np = np.asarray(target.detach().cpu().tolist(), dtype=np.float32)
        visible_np = np.asarray(visible.detach().cpu().tolist(), dtype=np.float32)
        observed_patch = np.interp(md_grid, original_md, observed_np).astype(np.float32)
        raw_xy = np.stack(
            [
                np.asarray(case["x"], dtype=np.float32),
                np.asarray(case["y"], dtype=np.float32),
            ],
            axis=0,
        )
        visible_indices = np.flatnonzero(visible_np > 0.5)
        if not len(visible_indices):
            raise ValueError("XY normalization requires a visible anchor")
        normalized_xy = (
            raw_xy - raw_xy[:, visible_indices[-1]][:, None]
        ) / self.xy_scale_ft
        xy_patch = np.stack(
            [np.interp(md_grid, original_md, component) for component in normalized_xy],
            axis=0,
        ).astype(np.float32)
        visible_end_md = (
            float(original_md[np.flatnonzero(visible_np > 0.5)[-1]])
            if np.any(visible_np > 0.5) else float(original_md[0] - 1.0)
        )
        patch_visible = (md_grid <= visible_end_md).astype(np.float32)
        if self.training and self.allow_synthetic_canonical_context:
            availability, mask_mode = _structured_mask(
                patch_visible, md_grid, core_mask, rng, self.mask_config
            )
        else:
            availability = patch_visible
            mask_mode = "conditional" if self.training else "suffix"
        supervision = core_mask.astype(np.float32)
        hidden_core = supervision * (1.0 - availability)
        if hidden_core.sum() < 1 and self.allow_synthetic_canonical_context:
            availability[core_mask] = 0.0

        anchor_observed, anchor_target, anchor_mask = build_physical_anchor(
            observed,
            target,
            visible,
            original_md,
            self.anchor_length,
            self.anchor_width_ft,
        )
        sample_tvt = sample.get("true_tvt")
        sample_tvt_np = (
            np.asarray(sample_tvt.detach().cpu().tolist(), dtype=np.float32)
            if torch.is_tensor(sample_tvt)
            else np.asarray(case["true_tvt"], dtype=np.float32)
        )
        target_tvt_np = np.interp(md_grid, original_md, sample_tvt_np).astype(np.float32)
        target_tvt = torch.tensor(target_tvt_np.tolist(), dtype=torch.float32)
        sample_tvt_grid = sample.get("tvt_grid")
        tvt_grid_np = (
            np.asarray(sample_tvt_grid.detach().cpu().tolist(), dtype=np.float32)
            if torch.is_tensor(sample_tvt_grid)
            else np.asarray(case["tvt_grid"], dtype=np.float32)
        )
        # The canonical target was already read once from the native Typewell.
        # Sample it only along MD here; do not reconstruct it from a reduced
        # Typewell proxy a second time.
        target_patch_np = np.interp(md_grid, original_md, target_np).astype(np.float32)
        tvt_grid = torch.tensor(tvt_grid_np.tolist(), dtype=torch.float32)
        md = torch.tensor(md_grid.tolist(), dtype=torch.float32)
        availability_tensor = torch.tensor(availability.tolist(), dtype=torch.float32)
        target_patch = torch.tensor(target_patch_np.tolist(), dtype=target.dtype)
        return {
            "h_gr": torch.tensor(observed_patch.tolist(), dtype=observed.dtype),
            "h_xy": torch.tensor(xy_patch.tolist(), dtype=torch.float32),
            "clean_gr": target_patch,
            # This is a lower-resolution Typewell observation projected along
            # true TVT, not a clean horizontal GR measurement.
            "typewell_projected_gr": target_patch,
            "known_canonical_gr": target_patch * availability_tensor,
            "canonical_mask": availability_tensor,
            "supervision_region": torch.tensor(supervision.tolist(), dtype=torch.float32),
            "t_gr": sample["t_gr"].clone(),
            "typewell_mask": torch.ones_like(sample["t_gr"], dtype=torch.bool),
            "tvt_grid": tvt_grid,
            "true_tvt": target_tvt,
            "md": md,
            "anchor_h_gr": anchor_observed,
            "anchor_clean_gr": anchor_target,
            "anchor_mask": anchor_mask,
            "well_id": str(sample["well_id"]),
            "mask_mode": mask_mode,
            "visible_end_md": torch.tensor(visible_end_md, dtype=torch.float32),
            "patch_width_ft": torch.tensor(self.patch_width_ft, dtype=torch.float32),
            "core_width_ft": torch.tensor(self.core_width_ft, dtype=torch.float32),
            "source_id": sample["source_id"],
            "augmentation_family": str(sample.get("augmentation_family", "unknown")),
        }


__all__ = [
    "CanonicalMaskSamplingConfig",
    "MaskedCanonicalPatchDataset",
    "build_physical_anchor",
    "collate_canonical_patches",
    "normalize_xy_to_anchor",
]
