"""Branch-aware regression through a weighted top-k TVT candidate cloud."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TopKTrajectoryRegressionConfig:
    n_controls: int = 48
    sigma_ft: float = 4.0
    smoothness: float = 1.0
    curvature_delta_ft: float = 2.0
    visible_weight: float = 100.0
    confidence_floor: float = 0.15
    score_temperature: float = 1.0
    iterations: int = 12
    anneal_start: float = 1.5
    ridge: float = 1.0e-6
    starts: tuple[str, ...] = ("expected", "top1")


@dataclass
class TopKTrajectoryRegressionResult:
    path: np.ndarray
    responsibilities: np.ndarray
    objective: float
    start: str
    iterations: int


def linear_spline_basis(md: np.ndarray, n_controls: int) -> np.ndarray:
    """Return a piecewise-linear spline design matrix on the MD support."""
    md = np.asarray(md, dtype=np.float64)
    if md.ndim != 1 or len(md) < 2:
        raise ValueError("md must be a one-dimensional array with at least two samples")
    if not np.all(np.diff(md) > 0):
        raise ValueError("md must be strictly increasing")
    n_controls = int(np.clip(n_controls, 2, len(md)))
    control_md = np.linspace(md[0], md[-1], n_controls)
    right = np.searchsorted(control_md, md, side="right")
    right = np.clip(right, 1, n_controls - 1)
    left = right - 1
    span = np.maximum(control_md[right] - control_md[left], np.finfo(np.float64).eps)
    right_weight = (md - control_md[left]) / span
    basis = np.zeros((len(md), n_controls), dtype=np.float64)
    rows = np.arange(len(md))
    basis[rows, left] = 1.0 - right_weight
    basis[rows, right] = right_weight
    return basis


def second_difference_matrix(n_controls: int) -> np.ndarray:
    matrix = np.zeros((max(n_controls - 2, 0), n_controls), dtype=np.float64)
    if n_controls >= 3:
        rows = np.arange(n_controls - 2)
        matrix[rows, rows] = 1.0
        matrix[rows, rows + 1] = -2.0
        matrix[rows, rows + 2] = 1.0
    return matrix


def normalized_log_weights(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1.0e-6)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    return scaled - np.log(np.exp(scaled).sum(axis=-1, keepdims=True))


def responsibilities_for_path(
    path: np.ndarray,
    candidate_tvt: np.ndarray,
    log_weights: np.ndarray,
    sigma_ft: float,
) -> np.ndarray:
    sigma = max(float(sigma_ft), 1.0e-4)
    log_r = log_weights - 0.5 * ((candidate_tvt - path[:, None]) / sigma) ** 2
    log_r -= np.max(log_r, axis=-1, keepdims=True)
    responsibility = np.exp(log_r)
    responsibility /= np.maximum(responsibility.sum(axis=-1, keepdims=True), 1.0e-12)
    return responsibility


def solve_spline(
    basis: np.ndarray,
    target: np.ndarray,
    sample_weight: np.ndarray,
    previous_control: np.ndarray,
    difference: np.ndarray,
    config: TopKTrajectoryRegressionConfig,
) -> np.ndarray:
    weighted_basis = basis * sample_weight[:, None]
    system = basis.T @ weighted_basis
    rhs = basis.T @ (sample_weight * target)
    if len(difference):
        curvature = difference @ previous_control
        robust_weight = 1.0 / np.sqrt(
            curvature**2 + max(config.curvature_delta_ft, 1.0e-4) ** 2
        )
        system += config.smoothness * (difference.T @ (robust_weight[:, None] * difference))
    system.flat[:: system.shape[0] + 1] += config.ridge
    return np.linalg.solve(system, rhs)


def regression_objective(
    path: np.ndarray,
    control: np.ndarray,
    candidate_tvt: np.ndarray,
    log_weights: np.ndarray,
    visible_mask: np.ndarray,
    visible_tvt: np.ndarray,
    difference: np.ndarray,
    config: TopKTrajectoryRegressionConfig,
) -> float:
    sigma = max(config.sigma_ft, 1.0e-4)
    components = log_weights - 0.5 * ((candidate_tvt - path[:, None]) / sigma) ** 2
    maximum = np.max(components, axis=-1)
    log_likelihood = maximum + np.log(
        np.maximum(np.exp(components - maximum[:, None]).sum(axis=-1), 1.0e-12)
    )
    future = ~visible_mask
    objective = -float(log_likelihood[future].sum())
    if np.any(visible_mask):
        objective += 0.5 * config.visible_weight * float(
            np.square(path[visible_mask] - visible_tvt[visible_mask]).sum()
        )
    if len(difference):
        curvature = difference @ control
        delta = max(config.curvature_delta_ft, 1.0e-4)
        objective += config.smoothness * float(np.sqrt(curvature**2 + delta**2).sum())
    return objective


def fit_topk_trajectory(
    md: np.ndarray,
    candidate_tvt: np.ndarray,
    candidate_logits: np.ndarray,
    visible_mask: np.ndarray,
    visible_tvt: np.ndarray,
    config: TopKTrajectoryRegressionConfig | None = None,
) -> TopKTrajectoryRegressionResult:
    """Fit one continuous branch through a weighted TVT candidate cloud."""
    config = config or TopKTrajectoryRegressionConfig()
    md = np.asarray(md, dtype=np.float64)
    candidate_tvt = np.asarray(candidate_tvt, dtype=np.float64)
    candidate_logits = np.asarray(candidate_logits, dtype=np.float64)
    visible_mask = np.asarray(visible_mask, dtype=bool)
    visible_tvt = np.asarray(visible_tvt, dtype=np.float64)
    if candidate_tvt.shape != candidate_logits.shape or candidate_tvt.ndim != 2:
        raise ValueError("candidate_tvt and candidate_logits must have shape [N, K]")
    if len(md) != candidate_tvt.shape[0] or visible_mask.shape != md.shape:
        raise ValueError("all trajectory arrays must share their first dimension")
    if visible_tvt.shape != md.shape:
        raise ValueError("visible_tvt must have shape [N]")
    if not np.any(visible_mask):
        raise ValueError("at least one visible TVT sample is required")

    basis = linear_spline_basis(md, config.n_controls)
    difference = second_difference_matrix(basis.shape[1])
    log_weights = normalized_log_weights(candidate_logits, config.score_temperature)
    probabilities = np.exp(log_weights)
    initializations = {
        "expected": np.sum(probabilities * candidate_tvt, axis=-1),
        "top1": candidate_tvt[:, 0].copy(),
    }
    best: TopKTrajectoryRegressionResult | None = None
    for start in config.starts:
        if start not in initializations:
            raise ValueError(f"unknown initialization: {start}")
        initial = initializations[start].copy()
        initial[visible_mask] = visible_tvt[visible_mask]
        control = np.linalg.lstsq(basis, initial, rcond=None)[0]
        responsibility = responsibilities_for_path(
            basis @ control,
            candidate_tvt,
            log_weights,
            config.sigma_ft * config.anneal_start,
        )
        for iteration in range(config.iterations):
            fraction = iteration / max(config.iterations - 1, 1)
            sigma = config.sigma_ft * (
                config.anneal_start + fraction * (1.0 - config.anneal_start)
            )
            target = np.sum(responsibility * candidate_tvt, axis=-1)
            confidence = np.maximum(responsibility.max(axis=-1), config.confidence_floor)
            target[visible_mask] = visible_tvt[visible_mask]
            confidence[visible_mask] = config.visible_weight
            control = solve_spline(
                basis, target, confidence, control, difference, config
            )
            path = basis @ control
            responsibility = responsibilities_for_path(
                path, candidate_tvt, log_weights, sigma
            )
        path = basis @ control
        objective = regression_objective(
            path,
            control,
            candidate_tvt,
            log_weights,
            visible_mask,
            visible_tvt,
            difference,
            config,
        )
        result = TopKTrajectoryRegressionResult(
            path=path.astype(np.float32),
            responsibilities=responsibility.astype(np.float32),
            objective=objective,
            start=start,
            iterations=config.iterations,
        )
        if best is None or result.objective < best.objective:
            best = result
    assert best is not None
    return best
