"""Paired real-well data for observed-to-canonical GR denoising."""
from __future__ import annotations

import multiprocessing as mp
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from experiments.evaluate_typewell_reconstruction_real import make_real_case
from experiments.run_anisotropic_unet_alignment import robust_z, smooth1d
from experiments.run_real_typewell_reconstruction_finetune import tool_augmentation


def _finite_unique_curve(
    coordinate: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(coordinate) & np.isfinite(values)
    if int(valid.sum()) < 2:
        raise ValueError("curve requires at least two finite samples")
    order = np.argsort(coordinate[valid], kind="stable")
    sorted_coordinate = np.asarray(coordinate[valid][order], dtype=np.float64)
    sorted_values = np.asarray(values[valid][order], dtype=np.float64)
    unique_coordinate, unique_index = np.unique(
        sorted_coordinate, return_index=True
    )
    return unique_coordinate, sorted_values[unique_index]


def _physical_grid(start: float, stop: float, step: float) -> np.ndarray:
    if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
        raise ValueError("physical grid requires finite increasing bounds")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("physical grid step must be positive")
    count = int(np.floor((stop - start) / step + 1.0e-8))
    grid = start + step * np.arange(count + 1, dtype=np.float64)
    if stop - grid[-1] > 1.0e-6 * max(1.0, abs(stop)):
        grid = np.concatenate([grid, np.asarray([stop], dtype=np.float64)])
    else:
        grid[-1] = stop
    return grid


def make_physical_real_case(
    path: Path,
    md_step_ft: float,
    tvt_step_ft: float,
    visible_frac: float,
) -> dict[str, np.ndarray | str | float]:
    """Load one well without coupling signal fidelity to model tensor sizes."""
    with np.load(path, allow_pickle=False) as archive:
        md_raw = np.asarray(archive["h_MD"], dtype=np.float64)
        h_gr_raw = np.asarray(archive["h_GR"], dtype=np.float64)
        h_x_raw = (
            np.asarray(archive["h_X"], dtype=np.float64)
            if "h_X" in archive.files
            else np.zeros_like(md_raw)
        )
        h_y_raw = (
            np.asarray(archive["h_Y"], dtype=np.float64)
            if "h_Y" in archive.files
            else np.zeros_like(md_raw)
        )
        h_tvt_true_raw = np.asarray(archive["h_TVT"], dtype=np.float64)
        h_tvt_input_raw = np.asarray(archive["h_TVT_input"], dtype=np.float64)
        visible_raw = (
            np.asarray(archive["h_visible_mask"], dtype=bool)
            & np.isfinite(h_tvt_input_raw)
        )
        t_tvt_raw = np.asarray(archive["t_TVT"], dtype=np.float64)
        t_gr_raw = np.asarray(archive["t_GR"], dtype=np.float64)
        well_id = str(archive["well_id"].item())

    finite_md = np.isfinite(md_raw)
    known = np.flatnonzero(visible_raw & finite_md)
    if len(known) < 2:
        raise ValueError("well has no usable visible TVT prefix")
    anchor_md = float(md_raw[known[-1]])
    end_md = float(np.nanmax(md_raw[finite_md]))
    future_span = end_md - anchor_md
    if not np.isfinite(future_span) or future_span <= 0.0:
        raise ValueError("well has no future interval after the anchor")
    prefix_span = future_span * visible_frac / max(1.0 - visible_frac, 1.0e-6)
    start_md = max(float(np.nanmin(md_raw[finite_md])), anchor_md - prefix_span)
    md_grid = _physical_grid(start_md, end_md, md_step_ft)

    h_md, h_gr_values = _finite_unique_curve(md_raw, h_gr_raw)
    h_x_md, h_x_values = _finite_unique_curve(md_raw, h_x_raw)
    h_y_md, h_y_values = _finite_unique_curve(md_raw, h_y_raw)
    h_tvt_md, h_tvt_values = _finite_unique_curve(md_raw, h_tvt_true_raw)
    h_gr = robust_z(np.interp(md_grid, h_md, h_gr_values)).astype(np.float32)
    h_x = np.interp(md_grid, h_x_md, h_x_values).astype(np.float32)
    h_y = np.interp(md_grid, h_y_md, h_y_values).astype(np.float32)
    true_tvt = np.interp(md_grid, h_tvt_md, h_tvt_values).astype(np.float32)

    typewell_tvt_native, typewell_gr_native = _finite_unique_curve(
        t_tvt_raw, t_gr_raw
    )
    if len(typewell_tvt_native) < 16:
        raise ValueError("well has no usable Typewell")
    normalized_typewell_native = robust_z(typewell_gr_native).astype(np.float32)
    tvt_grid = _physical_grid(
        float(typewell_tvt_native[0]),
        float(typewell_tvt_native[-1]),
        tvt_step_ft,
    )
    t_gr = np.interp(
        tvt_grid, typewell_tvt_native, normalized_typewell_native
    ).astype(np.float32)

    visible = md_grid <= anchor_md + 1.0e-6
    visible_md, visible_tvt_values = _finite_unique_curve(
        md_raw[visible_raw], h_tvt_input_raw[visible_raw]
    )
    visible_tvt = np.interp(md_grid, visible_md, visible_tvt_values)
    target_index = np.interp(
        true_tvt,
        tvt_grid,
        np.arange(len(tvt_grid), dtype=np.float64),
    ).astype(np.float32)
    visible_position = np.interp(
        visible_tvt,
        tvt_grid,
        np.arange(len(tvt_grid), dtype=np.float64),
    ).astype(np.float32)
    visible_position = np.clip(visible_position, 0.0, len(tvt_grid) - 1)
    visible_position[~visible] = 0.0
    in_support = (true_tvt >= tvt_grid[0]) & (true_tvt <= tvt_grid[-1])
    future = (~visible) & in_support
    if int(future.sum()) < max(8, int(np.ceil(0.05 * len(md_grid)))):
        raise ValueError("too few future samples lie inside Typewell support")

    # This is the sole Typewell-to-trajectory interpolation used for the
    # canonical target. It never passes through a fixed 384-bin proxy.
    oracle_gr = np.interp(true_tvt, tvt_grid, t_gr).astype(np.float32)
    return {
        "well_id": well_id,
        "md": md_grid.astype(np.float32),
        "h_gr": h_gr,
        "x": h_x,
        "y": h_y,
        "t_gr": t_gr,
        "tvt_grid": tvt_grid.astype(np.float32),
        "true_tvt": true_tvt,
        "target_index": target_index,
        "visible_position": visible_position,
        "visible_mask": visible.astype(np.float32),
        "future_mask": future,
        "support_mask": in_support,
        "oracle_gr": oracle_gr,
        "anchor_md": anchor_md,
        "md_step_ft": float(md_step_ft),
        "tvt_step_ft": float(tvt_step_ft),
    }


def split_real_well_fold(
    paths: list[Path], fold: int, n_folds: int
) -> tuple[list[Path], list[Path]]:
    ordered = sorted(paths, key=lambda path: path.stem)
    validation = [path for index, path in enumerate(ordered) if index % n_folds == fold]
    training = [path for index, path in enumerate(ordered) if index % n_folds != fold]
    return training, validation


def typewell_content_signature(path: Path, decimals: int = 6) -> str:
    """Return a stable identity for an NPZ Typewell curve."""
    with np.load(path, allow_pickle=False) as archive:
        tvt = np.asarray(archive["t_TVT"], dtype=np.float64)
        gr = np.asarray(archive["t_GR"], dtype=np.float64)
    valid = np.isfinite(tvt) & np.isfinite(gr)
    if not np.any(valid):
        raise ValueError(f"Typewell has no finite samples: {path}")
    order = np.argsort(tvt[valid], kind="stable")
    curve = np.column_stack((tvt[valid][order], gr[valid][order]))
    curve = np.ascontiguousarray(np.round(curve, decimals=decimals), dtype="<f8")
    return hashlib.sha1(curve.tobytes()).hexdigest()


def assign_typewell_grouped_folds(
    paths: list[Path], n_folds: int, seed: int
) -> dict[Path, int]:
    """Assign complete, exactly identical Typewell groups to balanced folds."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    groups: dict[str, list[Path]] = {}
    for path in sorted(paths):
        groups.setdefault(typewell_content_signature(path), []).append(path)
    rng = np.random.default_rng(seed)
    grouped_paths = list(groups.values())
    rng.shuffle(grouped_paths)
    grouped_paths.sort(key=len, reverse=True)
    loads = np.zeros(n_folds, dtype=np.int64)
    assignment: dict[Path, int] = {}
    for group in grouped_paths:
        fold = int(np.argmin(loads))
        for path in group:
            assignment[path] = fold
        loads[fold] += len(group)
    return assignment


def split_real_well_typewell_grouped_fold(
    paths: list[Path], fold: int, n_folds: int, seed: int
) -> tuple[list[Path], list[Path]]:
    """Split wells while forbidding exact Typewell identity across partitions."""
    if not 0 <= fold < n_folds:
        raise ValueError("fold must satisfy 0 <= fold < n_folds")
    assignment = assign_typewell_grouped_folds(paths, n_folds, seed)
    validation = [path for path in sorted(paths) if assignment[path] == fold]
    training = [path for path in sorted(paths) if assignment[path] != fold]
    return training, validation


def apply_geological_appearance(
    signal: np.ndarray,
    target_position: np.ndarray,
    n_tvt: int,
    rng: np.random.Generator,
    gain_std: float,
    offset_std: float,
) -> np.ndarray:
    """Apply smooth TVT-zoned gain and offset to an observation."""
    layer_count = int(rng.integers(2, 7))
    candidates = np.arange(12, max(13, n_tvt - 12))
    boundary_count = min(layer_count - 1, len(candidates))
    boundaries = np.sort(rng.choice(candidates, size=boundary_count, replace=False))
    tvt_index = np.searchsorted(boundaries, np.arange(n_tvt), side="right")
    gains = rng.normal(1.0, gain_std, boundary_count + 1)[tvt_index]
    offsets = rng.normal(0.0, offset_std, boundary_count + 1)[tvt_index]
    transition = rng.uniform(2.0, max(2.01, 0.02 * n_tvt))
    gains = smooth1d(gains.astype(np.float32), transition)
    offsets = smooth1d(offsets.astype(np.float32), transition)
    grid = np.arange(n_tvt, dtype=np.float32)
    local_gain = np.interp(target_position, grid, gains).astype(np.float32)
    local_offset = np.interp(target_position, grid, offsets).astype(np.float32)
    return (local_gain * signal + local_offset).astype(np.float32)


def augment_tvt_trajectory(
    true_tvt: np.ndarray,
    md: np.ndarray,
    visible_mask: np.ndarray,
    tvt_min: float,
    tvt_max: float,
    rng: np.random.Generator,
    scale_min: float = 0.82,
    scale_max: float = 1.18,
    translation_fraction: float = 0.08,
    residual_fraction: float = 0.05,
    residual_knots: int = 8,
    transition_fraction: float = 0.08,
) -> tuple[np.ndarray, dict[str, float]]:
    """Warp a complete TVT path while preserving its observed anchor prefix."""
    path = np.asarray(true_tvt, dtype=np.float64)
    coordinate = np.asarray(md, dtype=np.float64)
    visible = np.asarray(visible_mask, dtype=bool)
    if path.ndim != 1 or coordinate.shape != path.shape or visible.shape != path.shape:
        raise ValueError("true_tvt, md and visible_mask must be aligned 1D arrays")
    if len(path) < 8 or np.any(np.diff(coordinate) <= 0):
        raise ValueError("trajectory requires at least 8 strictly ordered MD samples")
    if not np.isfinite(path).all() or not tvt_max > tvt_min:
        raise ValueError("trajectory and Typewell support must be finite")
    known = np.flatnonzero(visible)
    if not len(known):
        raise ValueError("trajectory augmentation requires a visible anchor")
    anchor_index = int(known[-1])
    if anchor_index >= len(path) - 2:
        return path.astype(np.float32), {
            "path_scale": 1.0,
            "path_translation_ft": 0.0,
            "path_residual_amplitude_ft": 0.0,
            "path_bound_scale": 1.0,
        }

    span = float(tvt_max - tvt_min)
    anchor_tvt = float(path[anchor_index])
    future_coordinate = coordinate[anchor_index:] - coordinate[anchor_index]
    future_coordinate /= max(float(future_coordinate[-1]), 1.0e-6)
    transition = max(float(transition_fraction), 1.0e-3)
    blend_x = np.clip(future_coordinate / transition, 0.0, 1.0)
    blend = blend_x**3 * (10.0 - 15.0 * blend_x + 6.0 * blend_x**2)

    scale = float(rng.uniform(scale_min, scale_max))
    translation = float(rng.uniform(-translation_fraction, translation_fraction) * span)
    knot_count = max(4, int(residual_knots))
    knot_x = np.linspace(0.0, 1.0, knot_count)
    knot_y = rng.normal(0.0, 1.0, knot_count)
    knot_y[0] = 0.0
    residual = np.interp(future_coordinate, knot_x, knot_y)
    residual = smooth1d(residual.astype(np.float32), max(1.0, len(residual) / 45.0))
    residual -= residual[0]
    residual /= max(float(np.max(np.abs(residual))), 1.0e-6)
    residual_amplitude = float(rng.uniform(0.15, 1.0) * residual_fraction * span)
    residual *= residual_amplitude

    future_path = path[anchor_index:]
    delta = blend * (
        (scale - 1.0) * (future_path - anchor_tvt)
        + translation
        + residual
    )
    lower = float(tvt_min)
    upper = float(tvt_max)
    admissible = [1.0]
    positive = delta > 1.0e-12
    negative = delta < -1.0e-12
    if np.any(positive):
        admissible.append(float(np.min((upper - future_path[positive]) / delta[positive])))
    if np.any(negative):
        admissible.append(float(np.min((lower - future_path[negative]) / delta[negative])))
    bound_scale = float(np.clip(min(admissible), 0.0, 1.0))
    warped = path.copy()
    warped[anchor_index:] = future_path + bound_scale * delta
    warped[anchor_index:] = np.clip(warped[anchor_index:], lower, upper)
    warped[visible] = path[visible]
    return warped.astype(np.float32), {
        "path_scale": scale,
        "path_translation_ft": translation,
        "path_residual_amplitude_ft": residual_amplitude,
        "path_bound_scale": bound_scale,
    }


def apply_missing_intervals(
    signal: np.ndarray,
    rng: np.random.Generator,
    probability: float,
    maximum_blocks: int = 3,
    minimum_fraction: float = 0.005,
    maximum_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace missing tool intervals by interpolation and return their validity mask."""
    values = np.asarray(signal, dtype=np.float32).copy()
    valid = np.ones(len(values), dtype=np.float32)
    if len(values) < 8 or rng.random() >= probability:
        return values, valid
    block_count = int(rng.integers(1, max(2, int(maximum_blocks) + 1)))
    for _ in range(block_count):
        lower = max(2, int(np.ceil(minimum_fraction * len(values))))
        upper = max(lower + 1, int(np.ceil(maximum_fraction * len(values))) + 1)
        width = int(rng.integers(lower, min(upper, len(values) - 1)))
        start = int(rng.integers(0, max(1, len(values) - width + 1)))
        valid[start : start + width] = 0.0
    keep = valid > 0.5
    if int(keep.sum()) >= 2:
        values = np.interp(np.arange(len(values)), np.flatnonzero(keep), values[keep]).astype(np.float32)
    return values, valid


class CanonicalSignalRealWellDataset(Dataset):
    """Return real, real-augmented and clean-derived inputs for one fixed target."""

    def __init__(
        self,
        paths: list[Path],
        n_md: int,
        n_tvt: int,
        visible_frac: float,
        repeats: int,
        generate_synthetic_variants: bool,
        seed: int,
        real_augmented_probability: float = 0.50,
        real_tool_probability: float = 0.0,
        geological_probability: float = 0.70,
        layer_gain_std: float = 0.10,
        layer_offset_std: float = 0.15,
        tool_probability: float = 0.70,
        tool_blur_max: float = 3.0,
        tool_noise_max: float = 0.18,
        tool_drift_max: float = 0.12,
        tool_gap_probability: float = 0.25,
        trajectory_warp_probability: float = 0.0,
        trajectory_scale_min: float = 0.82,
        trajectory_scale_max: float = 1.18,
        trajectory_translation_fraction: float = 0.08,
        trajectory_residual_fraction: float = 0.05,
        trajectory_residual_knots: int = 8,
        trajectory_transition_fraction: float = 0.08,
        missing_probability: float = 0.0,
        missing_maximum_blocks: int = 3,
        md_step_ft: float | None = None,
        tvt_step_ft: float | None = None,
    ) -> None:
        self.n_tvt = int(n_tvt)
        self.md_step_ft = None if md_step_ft is None else float(md_step_ft)
        self.tvt_step_ft = None if tvt_step_ft is None else float(tvt_step_ft)
        if (self.md_step_ft is None) != (self.tvt_step_ft is None):
            raise ValueError("md_step_ft and tvt_step_ft must be provided together")
        self.repeats = max(1, int(repeats))
        self.generate_synthetic_variants = bool(generate_synthetic_variants)
        self.seed = int(seed)
        self.epoch = mp.Value("i", 0)
        self.real_augmented_probability = float(real_augmented_probability)
        self.real_tool_probability = float(real_tool_probability)
        self.geological_probability = float(geological_probability)
        self.layer_gain_std = float(layer_gain_std)
        self.layer_offset_std = float(layer_offset_std)
        self.tool_probability = float(tool_probability)
        self.tool_blur_max = float(tool_blur_max)
        self.tool_noise_max = float(tool_noise_max)
        self.tool_drift_max = float(tool_drift_max)
        self.tool_gap_probability = float(tool_gap_probability)
        self.trajectory_warp_probability = float(trajectory_warp_probability)
        self.trajectory_scale_min = float(trajectory_scale_min)
        self.trajectory_scale_max = float(trajectory_scale_max)
        self.trajectory_translation_fraction = float(trajectory_translation_fraction)
        self.trajectory_residual_fraction = float(trajectory_residual_fraction)
        self.trajectory_residual_knots = int(trajectory_residual_knots)
        self.trajectory_transition_fraction = float(trajectory_transition_fraction)
        self.missing_probability = float(missing_probability)
        self.missing_maximum_blocks = int(missing_maximum_blocks)
        self.cases: list[dict[str, object]] = []
        for path in paths:
            try:
                if self.md_step_ft is None:
                    case = make_real_case(path, n_md, n_tvt, visible_frac)
                else:
                    case = make_physical_real_case(
                        path,
                        self.md_step_ft,
                        self.tvt_step_ft,
                        visible_frac,
                    )
                self.cases.append(case)
            except (KeyError, ValueError):
                continue

    def set_epoch(self, epoch: int) -> None:
        self.epoch.value = int(epoch)

    def __len__(self) -> int:
        return len(self.cases) * self.repeats

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        case = self.cases[index % len(self.cases)]
        real_observed = np.asarray(case["h_gr"], dtype=np.float32).copy()
        target = np.asarray(case["oracle_gr"], dtype=np.float32).copy()
        target_position = np.asarray(case["target_index"], dtype=np.float32)
        target_tvt = np.asarray(case["true_tvt"], dtype=np.float32).copy()
        tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float32)
        repetition = index // len(self.cases)
        rng = np.random.default_rng(
            self.seed + 1000003 * index + 1299721 * self.epoch.value
        )
        source_id = 0
        input_valid_mask = np.ones_like(real_observed, dtype=np.float32)
        augmentation_family = "real"
        path_metadata = {
            "path_scale": 1.0,
            "path_translation_ft": 0.0,
            "path_residual_amplitude_ft": 0.0,
            "path_bound_scale": 1.0,
        }
        if self.generate_synthetic_variants and repetition > 0:
            use_trajectory_warp = rng.random() < self.trajectory_warp_probability
            if use_trajectory_warp:
                target_tvt, path_metadata = augment_tvt_trajectory(
                    target_tvt,
                    np.asarray(case["md"], dtype=np.float32),
                    np.asarray(case["visible_mask"], dtype=np.float32),
                    float(tvt_grid[0]),
                    float(tvt_grid[-1]),
                    rng,
                    scale_min=self.trajectory_scale_min,
                    scale_max=self.trajectory_scale_max,
                    translation_fraction=self.trajectory_translation_fraction,
                    residual_fraction=self.trajectory_residual_fraction,
                    residual_knots=self.trajectory_residual_knots,
                    transition_fraction=self.trajectory_transition_fraction,
                )
                target_position = np.interp(
                    target_tvt, tvt_grid, np.arange(len(tvt_grid))
                ).astype(np.float32)
                target_position = np.clip(target_position, 0.0, len(tvt_grid) - 1)
                target = np.interp(
                    target_tvt, tvt_grid, np.asarray(case["t_gr"], dtype=np.float32)
                ).astype(np.float32)
                observed = target.copy()
                source_id = 3
                augmentation_family = "trajectory-warp"
                if rng.random() < self.geological_probability:
                    observed = apply_geological_appearance(
                        observed,
                        target_position,
                        len(tvt_grid),
                        rng,
                        self.layer_gain_std,
                        self.layer_offset_std,
                    )
                if rng.random() < self.tool_probability:
                    observed = tool_augmentation(
                        observed,
                        rng,
                        self.tool_blur_max,
                        self.tool_noise_max,
                        self.tool_drift_max,
                        self.tool_gap_probability,
                    )
                observed, input_valid_mask = apply_missing_intervals(
                    observed,
                    rng,
                    self.missing_probability,
                    self.missing_maximum_blocks,
                )
            else:
                use_real_variant = rng.random() < self.real_augmented_probability
                observed = real_observed.copy() if use_real_variant else target.copy()
                source_id = 1 if use_real_variant else 2
                augmentation_family = "real-augmented" if use_real_variant else "clean-derived"
                if rng.random() < self.geological_probability:
                    observed = apply_geological_appearance(
                        observed,
                        target_position,
                        len(tvt_grid),
                        rng,
                        self.layer_gain_std,
                        self.layer_offset_std,
                    )
                selected_tool_probability = (
                    self.real_tool_probability if use_real_variant else self.tool_probability
                )
                if rng.random() < selected_tool_probability:
                    observed = tool_augmentation(
                        observed,
                        rng,
                        self.tool_blur_max,
                        self.tool_noise_max,
                        self.tool_drift_max,
                        self.tool_gap_probability,
                    )
        else:
            observed = real_observed
        return {
            "h_gr": torch.from_numpy(observed.copy()),
            "h_xy": torch.from_numpy(
                np.stack(
                    [
                        np.asarray(case["x"], dtype=np.float32),
                        np.asarray(case["y"], dtype=np.float32),
                    ],
                    axis=0,
                ).copy()
            ),
            "clean_gr": torch.from_numpy(target.copy()),
            "t_gr": torch.from_numpy(np.asarray(case["t_gr"], dtype=np.float32).copy()),
            "visible_position": torch.from_numpy(
                np.asarray(case["visible_position"], dtype=np.float32).copy()
            ),
            "visible_mask": torch.from_numpy(
                np.asarray(case["visible_mask"], dtype=np.float32).copy()
            ),
            "true_tvt": torch.from_numpy(target_tvt.copy()),
            "tvt_grid": torch.from_numpy(tvt_grid.copy()),
            "h_valid_mask": torch.from_numpy(input_valid_mask.copy()),
            "well_id": str(case["well_id"]),
            "source_id": torch.tensor(source_id, dtype=torch.int64),
            "augmentation_family": augmentation_family,
            **{
                key: torch.tensor(value, dtype=torch.float32)
                for key, value in path_metadata.items()
            },
        }


__all__ = [
    "CanonicalSignalRealWellDataset",
    "apply_missing_intervals",
    "assign_typewell_grouped_folds",
    "apply_geological_appearance",
    "augment_tvt_trajectory",
    "make_physical_real_case",
    "split_real_well_fold",
    "split_real_well_typewell_grouped_fold",
    "typewell_content_signature",
]
