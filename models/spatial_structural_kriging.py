"""Local anisotropic universal kriging for the structural coordinate A=TVT+Z."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VariogramModel:
    angle_deg: float
    anisotropy_ratio: float
    range_ft: float
    sill: float
    nugget: float
    typewell_rho: float = 0.25


@dataclass(frozen=True)
class KrigingResult:
    mean: np.ndarray
    variance: np.ndarray
    weights: np.ndarray


def anisotropic_coordinates(xy: np.ndarray, model: VariogramModel) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    angle = np.deg2rad(model.angle_deg)
    rotation = np.asarray([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    rotated = xy @ rotation.T
    rotated[:, 1] *= model.anisotropy_ratio
    return rotated


def pairwise_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    delta = left[:, None, :] - right[None, :, :]
    return np.sqrt(np.sum(delta * delta, axis=-1))


def typewell_factor(left: np.ndarray, right: np.ndarray, rho: float) -> np.ndarray:
    if np.asarray(left).ndim == 2 and np.asarray(right).ndim == 2:
        left = np.asarray(left, dtype=np.float64)
        right = np.asarray(right, dtype=np.float64)
        left = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1.0e-12)
        right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1.0e-12)
        similarity = np.clip(np.abs(left @ right.T), 0.0, 1.0)
        return float(rho) + (1.0 - float(rho)) * similarity
    left = np.asarray(left)[:, None]
    right = np.asarray(right)[None, :]
    return float(rho) + (1.0 - float(rho)) * (left == right)


def covariance(
    left_xy: np.ndarray,
    right_xy: np.ndarray,
    left_typewell: np.ndarray,
    right_typewell: np.ndarray,
    model: VariogramModel,
) -> np.ndarray:
    left = anisotropic_coordinates(left_xy, model)
    right = anisotropic_coordinates(right_xy, model)
    distance = pairwise_distance(left, right)
    spatial = model.sill * np.exp(-distance / max(model.range_ft, 1.0e-6))
    return spatial * typewell_factor(left_typewell, right_typewell, model.typewell_rho)


def trend_basis(xy: np.ndarray, order: int, center: np.ndarray, scale: float) -> np.ndarray:
    normalized = (np.asarray(xy, dtype=np.float64) - center[None]) / max(float(scale), 1.0)
    x, y = normalized[:, 0], normalized[:, 1]
    columns = [np.ones(len(normalized)), x, y]
    if order >= 2:
        columns.extend([x * x, x * y, y * y])
    return np.column_stack(columns)


def universal_kriging(
    obs_xy: np.ndarray,
    obs_value: np.ndarray,
    obs_typewell: np.ndarray,
    query_xy: np.ndarray,
    query_typewell: np.ndarray,
    model: VariogramModel,
    *,
    trend_order: int = 1,
    observation_noise: np.ndarray | None = None,
    ridge: float = 1.0e-8,
) -> KrigingResult:
    obs_xy = np.asarray(obs_xy, dtype=np.float64)
    query_xy = np.asarray(query_xy, dtype=np.float64)
    values = np.asarray(obs_value, dtype=np.float64)
    valid = np.isfinite(values) & np.all(np.isfinite(obs_xy), axis=1)
    obs_xy, values = obs_xy[valid], values[valid]
    obs_typewell = np.asarray(obs_typewell)[valid]
    if len(values) < 4:
        raise ValueError("universal kriging requires at least four observations")
    query_typewell = np.asarray(query_typewell)
    center = np.mean(obs_xy, axis=0)
    scale = max(float(np.sqrt(np.mean(np.sum((obs_xy - center) ** 2, axis=1)))), 1.0)
    f_obs = trend_basis(obs_xy, trend_order, center, scale)
    f_query = trend_basis(query_xy, trend_order, center, scale)
    if len(values) <= f_obs.shape[1]:
        raise ValueError("not enough observations for requested trend order")

    k_oo = covariance(obs_xy, obs_xy, obs_typewell, obs_typewell, model)
    noise = np.full(len(values), model.nugget, dtype=np.float64)
    if observation_noise is not None:
        noise = np.asarray(observation_noise, dtype=np.float64)[valid]
    k_oo[np.diag_indices_from(k_oo)] += np.maximum(noise, 0.0) + ridge
    k_qo = covariance(query_xy, obs_xy, query_typewell, obs_typewell, model)
    n, p = len(values), f_obs.shape[1]
    lhs = np.zeros((n + p, n + p), dtype=np.float64)
    lhs[:n, :n] = k_oo
    lhs[:n, n:] = f_obs
    lhs[n:, :n] = f_obs.T
    rhs = np.vstack([k_qo.T, f_query.T])
    try:
        solution = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        lhs[:n, :n] += np.eye(n) * max(ridge, 1.0e-6)
        solution = np.linalg.solve(lhs, rhs)
    weights = solution[:n].T
    lagrange = solution[n:].T
    prediction = weights @ values
    prior_variance = np.full(len(query_xy), model.sill, dtype=np.float64)
    variance = prior_variance - np.sum(weights * k_qo, axis=1) + np.sum(lagrange * f_query, axis=1)
    return KrigingResult(prediction, np.maximum(variance, 0.0), weights)


def zero_mean_kriging(
    obs_xy: np.ndarray,
    obs_value: np.ndarray,
    obs_typewell: np.ndarray,
    query_xy: np.ndarray,
    query_typewell: np.ndarray,
    model: VariogramModel,
    *,
    observation_noise: np.ndarray | None = None,
    obs_anchor_xy: np.ndarray | None = None,
    query_anchor_xy: np.ndarray | None = None,
    regional_range_ft: float = 0.0,
    ridge: float = 1.0e-8,
) -> KrigingResult:
    """Simple kriging of anchor-relative values with known zero mean."""
    obs_xy = np.asarray(obs_xy, dtype=np.float64)
    query_xy = np.asarray(query_xy, dtype=np.float64)
    values = np.asarray(obs_value, dtype=np.float64)
    valid = np.isfinite(values) & np.all(np.isfinite(obs_xy), axis=1)
    obs_xy, values = obs_xy[valid], values[valid]
    obs_typewell = np.asarray(obs_typewell)[valid]
    if len(values) < 3:
        raise ValueError("zero-mean kriging requires at least three observations")
    k_oo = covariance(obs_xy, obs_xy, obs_typewell, obs_typewell, model)
    if regional_range_ft > 0.0:
        if obs_anchor_xy is None or query_anchor_xy is None:
            raise ValueError("regional covariance requires observation and query anchor coordinates")
        obs_anchor_xy = np.asarray(obs_anchor_xy, dtype=np.float64)[valid]
        query_anchor_xy = np.asarray(query_anchor_xy, dtype=np.float64)
        k_oo *= np.exp(-pairwise_distance(obs_anchor_xy, obs_anchor_xy) / regional_range_ft)
    noise = np.full(len(values), model.nugget, dtype=np.float64)
    if observation_noise is not None:
        noise = np.asarray(observation_noise, dtype=np.float64)[valid]
    k_oo[np.diag_indices_from(k_oo)] += np.maximum(noise, 0.0) + ridge
    k_qo = covariance(query_xy, obs_xy, np.asarray(query_typewell), obs_typewell, model)
    if regional_range_ft > 0.0:
        k_qo *= np.exp(-pairwise_distance(query_anchor_xy, obs_anchor_xy) / regional_range_ft)
    try:
        chol = np.linalg.cholesky(k_oo)
        weights = np.linalg.solve(chol.T, np.linalg.solve(chol, k_qo.T)).T
    except np.linalg.LinAlgError:
        weights = np.linalg.solve(k_oo + np.eye(len(k_oo)) * max(ridge, 1.0e-6), k_qo.T).T
    prediction = weights @ values
    variance = model.sill - np.sum(weights * k_qo, axis=1)
    return KrigingResult(prediction, np.maximum(variance, 0.0), weights)


def fit_anisotropic_variogram(
    xy: np.ndarray,
    values: np.ndarray,
    well_codes: np.ndarray,
    *,
    seed: int = 0,
    maximum_pairs: int = 100_000,
    angles_deg: tuple[float, ...] = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0),
    ratios: tuple[float, ...] = (1.0, 2.0, 4.0),
    nugget_floor: float = 0.25,
    sill_floor: float = 1.0,
    typewell_rho: float = 0.25,
) -> VariogramModel:
    """Fit an exponential variogram by sampled cross-well pairwise WLS."""
    xy = np.asarray(xy, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    well_codes = np.asarray(well_codes)
    design = np.column_stack([np.ones(len(xy)), xy - np.mean(xy, axis=0)])
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - design @ coefficients
    rng = np.random.default_rng(seed)
    pair_i, pair_j = [], []
    attempts = 0
    target = min(maximum_pairs, max(1, len(xy) * 40))
    while len(pair_i) < target and attempts < target * 10:
        size = min(target - len(pair_i), 8192)
        left = rng.integers(0, len(xy), size=size)
        right = rng.integers(0, len(xy), size=size)
        keep = (left != right) & (well_codes[left] != well_codes[right])
        pair_i.extend(left[keep].tolist())
        pair_j.extend(right[keep].tolist())
        attempts += size
    i = np.asarray(pair_i[:target], dtype=int)
    j = np.asarray(pair_j[:target], dtype=int)
    if len(i) < 100:
        raise ValueError("insufficient cross-well pairs for variogram")
    semivariance = 0.5 * (residual[i] - residual[j]) ** 2
    residual_variance = max(float(np.var(residual)), sill_floor + nugget_floor)
    best: tuple[float, VariogramModel] | None = None
    for angle in angles_deg:
        for ratio in ratios:
            template = VariogramModel(angle, ratio, 1.0, 1.0, nugget_floor, typewell_rho)
            transformed = anisotropic_coordinates(xy, template)
            distance = np.linalg.norm(transformed[i] - transformed[j], axis=1)
            positive = distance[distance > 0]
            if not len(positive):
                continue
            edges = np.quantile(positive, np.linspace(0.0, 1.0, 25))
            bins = np.clip(np.searchsorted(edges, distance, side="right") - 1, 0, len(edges) - 2)
            binned_distance, binned_gamma, binned_weight = [], [], []
            for bin_index in range(len(edges) - 1):
                members = bins == bin_index
                if int(members.sum()) < 20:
                    continue
                binned_distance.append(float(np.median(distance[members])))
                binned_gamma.append(float(np.median(semivariance[members])))
                binned_weight.append(float(np.sqrt(members.sum())))
            if len(binned_distance) < 6:
                continue
            binned_distance = np.asarray(binned_distance)
            binned_gamma = np.asarray(binned_gamma)
            binned_weight = np.asarray(binned_weight)
            for quantile in (0.15, 0.30, 0.50):
                range_ft = max(float(np.quantile(positive, quantile)), 1.0)
                shape = 1.0 - np.exp(-binned_distance / range_ft)
                for nugget_fraction in (0.0, 0.05, 0.15, 0.30):
                    nugget = max(nugget_floor, nugget_fraction * residual_variance)
                    sill = max(sill_floor, residual_variance - nugget)
                    prediction = nugget + sill * shape
                    loss = float(np.average((prediction - binned_gamma) ** 2, weights=binned_weight))
                    candidate = VariogramModel(angle, ratio, range_ft, sill, nugget, typewell_rho)
                    if best is None or loss < best[0]:
                        best = (loss, candidate)
    if best is None:
        raise RuntimeError("variogram fitting failed")
    return best[1]


__all__ = [
    "KrigingResult", "VariogramModel", "fit_anisotropic_variogram",
    "universal_kriging", "zero_mean_kriging",
]
