"""Deterministic, dependency-light grouped splits for identical Typewells."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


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


__all__ = [
    "assign_typewell_grouped_folds",
    "split_real_well_typewell_grouped_fold",
    "typewell_content_signature",
]
