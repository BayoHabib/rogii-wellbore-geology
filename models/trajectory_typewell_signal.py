"""Vectorized trajectory/typewell signal operators.

This module contains the first three synthetic-data operators:

1. continuous stratigraphic trajectory generation;
2. typewell interpolation on that trajectory;
3. finite-resolution tool response.

NumPy is always available. Torch is optional and provides batch/GPU variants
for the hot paths. The module does not add amplitude blending, lateral facies
or measurement noise; those belong to later synthetic-data stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

try:  # Torch remains optional for CPU-only audit environments.
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised only without torch installed.
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


FloatArray = NDArray[np.float64]
RegimeName = Literal["stable", "drift_up", "drift_down", "mixed", "oscillating", "plateau"]


@dataclass(frozen=True)
class RegimeSegment:
    start_md: float
    end_md: float
    regime: RegimeName
    start_rate: float
    end_rate: float


@dataclass(frozen=True)
class TrajectorySample:
    md: FloatArray
    velocity_tvt_per_md: FloatArray
    tvt: FloatArray
    regimes: tuple[RegimeSegment, ...]


@dataclass(frozen=True)
class Typewell:
    tvt: FloatArray
    gr: FloatArray


@dataclass(frozen=True)
class ToolKernel:
    offsets: FloatArray
    weights: FloatArray
    sigma_ft: float


@dataclass(frozen=True)
class VelocityMCMCResult:
    """Posterior samples for a smooth, low-dimensional velocity family."""

    profiles: FloatArray
    parameters: FloatArray
    acceptance_rate: float


@dataclass(frozen=True)
class LayerSegment:
    start_md: float
    end_md: float
    layer_id: int
    velocity_rate: float
    gr_offset: float
    gr_gain: float
    warp_offset: float


@dataclass(frozen=True)
class LayeredSignalSample:
    md: FloatArray
    layer_id: NDArray[np.int64]
    velocity_tvt_per_md: FloatArray
    tvt: FloatArray
    stratigraphic_warp: FloatArray
    gr_projected: FloatArray
    gr_h: FloatArray


@dataclass(frozen=True)
class LayeredMCMCResult:
    posterior_tvt_mean: FloatArray
    posterior_gr_mean: FloatArray
    parameter_samples: FloatArray
    acceptance_rate: float


@dataclass(frozen=True)
class LayeredTopologyMCMCResult:
    posterior_tvt_mean: FloatArray
    posterior_gr_mean: FloatArray
    layer_count_samples: NDArray[np.int64]
    topology_samples: tuple[tuple[LayerSegment, ...], ...]
    acceptance_rate: float


@dataclass(frozen=True)
class MCMCDiagnostics:
    acceptance_rate: float
    effective_sample_size: FloatArray
    r_hat: FloatArray
    posterior_predictive_rmse: float | None
    posterior_predictive_bias: float | None


def _require_1d(name: str, value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape={value.shape}")
    return value


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _validate_regular_md(md: FloatArray) -> np.ndarray:
    md = _require_1d("md", md)
    if len(md) < 8 or np.any(np.diff(md) <= 0):
        raise ValueError("md must contain at least 8 strictly increasing points")
    return md


def _gaussian_smooth_1d(signal: FloatArray, sigma_samples: float) -> FloatArray:
    signal = _require_1d("signal", signal)
    if sigma_samples <= 0:
        return signal.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(signal, radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def _correlated_noise(
    rng: np.random.Generator,
    n: int,
    step_ft: float,
    correlation_length_ft: float,
    sigma: float,
) -> FloatArray:
    if n < 1 or step_ft <= 0 or correlation_length_ft <= 0 or sigma < 0:
        raise ValueError("invalid correlated-noise parameters")
    rho = float(np.exp(-step_ft / correlation_length_ft))
    innovation = rng.normal(0.0, sigma * np.sqrt(max(1.0 - rho * rho, 1e-12)), n)
    result = np.empty(n, dtype=np.float64)
    result[0] = innovation[0]
    for i in range(1, n):
        result[i] = rho * result[i - 1] + innovation[i]
    return result


def sample_layer_segments(
    md: FloatArray,
    rng: np.random.Generator,
    min_thickness_ft: float = 850.0,
    max_thickness_ft: float = 1750.0,
    velocity_rate_scale: float = 0.012,
    gr_offset_scale: float = 3.0,
    gr_gain_scale: float = 0.035,
    warp_scale_ft: float = 4.0,
    n_layers: int | None = None,
) -> tuple[LayerSegment, ...]:
    """Sample variable-thickness geological layers over an MD interval."""
    md = _validate_regular_md(md)
    if min_thickness_ft <= 0 or max_thickness_ft < min_thickness_ft:
        raise ValueError("invalid layer thickness bounds")
    if n_layers is not None:
        if n_layers < 1 or (float(md[-1]) - float(md[0])) < n_layers * min_thickness_ft:
            raise ValueError("n_layers is incompatible with the MD interval")
        total = float(md[-1] - md[0])
        remaining = total - n_layers * min_thickness_ft
        raw = rng.dirichlet(np.ones(n_layers))
        thicknesses = min_thickness_ft + remaining * raw
        if np.any(thicknesses > max_thickness_ft):
            thicknesses = np.full(n_layers, total / n_layers)
        starts = float(md[0]) + np.r_[0.0, np.cumsum(thicknesses[:-1])]
        ends = float(md[0]) + np.cumsum(thicknesses)
    else:
        starts = None
        ends = None

    segments: list[LayerSegment] = []
    if n_layers is not None:
        iterator = zip(starts, ends)
    else:
        iterator = None
    start = float(md[0])
    layer_id = 0
    while (layer_id < n_layers if n_layers is not None else start < float(md[-1])):
        if n_layers is not None:
            start, end = next(iterator)
        else:
            end = min(float(md[-1]), start + float(rng.uniform(min_thickness_ft, max_thickness_ft)))
        segments.append(
            LayerSegment(
                start,
                end,
                layer_id,
                float(rng.normal(0.0, velocity_rate_scale)),
                float(rng.normal(0.0, gr_offset_scale)),
                float(1.0 + rng.normal(0.0, gr_gain_scale)),
                float(rng.normal(0.0, warp_scale_ft)),
            )
        )
        start = end
        layer_id += 1
    return tuple(segments)


def propose_layer_topology(
    segments: Sequence[LayerSegment],
    rng: np.random.Generator,
    move: Literal["shift", "split", "merge"] | None = None,
    min_thickness_ft: float = 300.0,
    max_shift_ft: float = 120.0,
) -> tuple[tuple[LayerSegment, ...], str]:
    """Propose a reversible layer-boundary move.

    This function only proposes topology and inherited layer parameters; the
    MCMC acceptance rule remains responsible for the posterior ratio.
    """
    segments = tuple(segments)
    if len(segments) < 1 or min_thickness_ft <= 0 or max_shift_ft <= 0:
        raise ValueError("invalid topology proposal inputs")
    allowed = ["shift"]
    if len(segments) >= 1:
        allowed.append("split")
    if len(segments) >= 2:
        allowed.append("merge")
    move = move or str(rng.choice(allowed))
    if move not in allowed:
        raise ValueError(f"move {move!r} is not available")

    if move == "shift":
        if len(segments) < 2:
            return segments, move
        boundary_index = int(rng.integers(1, len(segments)))
        boundary = segments[boundary_index].start_md
        lower = segments[boundary_index - 1].start_md + min_thickness_ft
        upper = segments[boundary_index].end_md - min_thickness_ft
        if upper <= lower:
            return segments, move
        new_boundary = float(np.clip(boundary + rng.uniform(-max_shift_ft, max_shift_ft), lower, upper))
        updated = list(segments)
        previous = updated[boundary_index - 1]
        current = updated[boundary_index]
        updated[boundary_index - 1] = LayerSegment(previous.start_md, new_boundary, previous.layer_id, previous.velocity_rate, previous.gr_offset, previous.gr_gain, previous.warp_offset)
        updated[boundary_index] = LayerSegment(new_boundary, current.end_md, current.layer_id, current.velocity_rate, current.gr_offset, current.gr_gain, current.warp_offset)
        return tuple(updated), move

    if move == "merge":
        index = int(rng.integers(0, len(segments) - 1))
        left, right = segments[index], segments[index + 1]
        left_weight = max(left.end_md - left.start_md, 1e-9)
        right_weight = max(right.end_md - right.start_md, 1e-9)
        total = left_weight + right_weight
        merged = LayerSegment(
            left.start_md,
            right.end_md,
            left.layer_id,
            (left.velocity_rate * left_weight + right.velocity_rate * right_weight) / total,
            (left.gr_offset * left_weight + right.gr_offset * right_weight) / total,
            (left.gr_gain * left_weight + right.gr_gain * right_weight) / total,
            (left.warp_offset * left_weight + right.warp_offset * right_weight) / total,
        )
        return tuple(segments[:index] + (merged,) + segments[index + 2 :]), move

    index = int(rng.integers(0, len(segments)))
    segment = segments[index]
    width = segment.end_md - segment.start_md
    if width < 2.0 * min_thickness_ft:
        return segments, move
    split = float(rng.uniform(segment.start_md + min_thickness_ft, segment.end_md - min_thickness_ft))
    perturb = lambda value, scale: float(value + rng.normal(0.0, scale))
    left = LayerSegment(segment.start_md, split, segment.layer_id, perturb(segment.velocity_rate, 0.002), perturb(segment.gr_offset, 0.5), perturb(segment.gr_gain, 0.008), perturb(segment.warp_offset, 1.0))
    right = LayerSegment(split, segment.end_md, segment.layer_id + 1, perturb(segment.velocity_rate, 0.002), perturb(segment.gr_offset, 0.5), perturb(segment.gr_gain, 0.008), perturb(segment.warp_offset, 1.0))
    return tuple(segments[:index] + (left, right) + segments[index + 1 :]), move


def _autocorrelation_1d(samples: FloatArray, max_lag: int | None = None) -> FloatArray:
    samples = _require_1d("samples", samples)
    centered = samples - np.mean(samples)
    variance = float(np.dot(centered, centered))
    if variance <= 0:
        return np.ones(1, dtype=np.float64)
    max_lag = max_lag or min(len(samples) - 1, 1000)
    return np.asarray([np.dot(centered[: len(samples) - lag], centered[lag:]) / variance for lag in range(max_lag + 1)], dtype=np.float64)


def effective_sample_size(samples: FloatArray) -> FloatArray:
    """Estimate per-parameter ESS from positive autocorrelation sums."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 4:
        raise ValueError("samples must have shape [draws, parameters] with >=4 draws")
    result = np.empty(samples.shape[1], dtype=np.float64)
    for j in range(samples.shape[1]):
        ac = _autocorrelation_1d(samples[:, j])
        positive = ac[1:][ac[1:] > 0.0]
        result[j] = samples.shape[0] / max(1.0 + 2.0 * float(np.sum(positive)), 1.0)
    return result


def gelman_r_hat(chains: FloatArray) -> FloatArray:
    """Compute split-free Gelman-Rubin R-hat for [chains, draws, parameters]."""
    chains = np.asarray(chains, dtype=np.float64)
    if chains.ndim != 3 or chains.shape[0] < 2 or chains.shape[1] < 4:
        raise ValueError("chains must have shape [>=2, >=4 draws, parameters]")
    n_chain, n_draw, _ = chains.shape
    means = np.mean(chains, axis=1)
    between = n_draw * np.var(means, axis=0, ddof=1)
    within = np.mean(np.var(chains, axis=1, ddof=1), axis=0)
    variance = ((n_draw - 1.0) * within + between) / n_draw
    return np.sqrt(np.maximum(variance, 0.0) / np.maximum(within, 1e-12))


def summarize_mcmc_diagnostics(
    chains: FloatArray,
    acceptance_rates: Sequence[float],
    observed: FloatArray | None = None,
    predictive: FloatArray | None = None,
) -> MCMCDiagnostics:
    """Summarize chain mixing and optional posterior predictive error."""
    chains = np.asarray(chains, dtype=np.float64)
    flattened = chains.reshape(-1, chains.shape[-1])
    rmse = bias = None
    if observed is not None and predictive is not None:
        observed = _require_1d("observed", observed)
        predictive = np.asarray(predictive, dtype=np.float64)
        mean_prediction = np.mean(predictive, axis=0)
        rmse = float(np.sqrt(np.mean((observed - mean_prediction) ** 2)))
        bias = float(np.mean(mean_prediction - observed))
    return MCMCDiagnostics(
        float(np.mean(acceptance_rates)),
        effective_sample_size(flattened),
        gelman_r_hat(chains),
        rmse,
        bias,
    )


def layer_ids_from_segments(
    md: FloatArray,
    segments: Sequence[LayerSegment],
) -> NDArray[np.int64]:
    """Return the layer index associated with each MD sample."""
    md = _validate_regular_md(md)
    if not segments:
        raise ValueError("segments cannot be empty")
    layer_id = np.full(len(md), -1, dtype=np.int64)
    for segment in segments:
        mask = (md >= segment.start_md) & (md <= segment.end_md)
        layer_id[mask] = segment.layer_id
    if np.any(layer_id < 0):
        raise ValueError("segments do not cover the complete MD interval")
    return layer_id


def generate_layer_velocity_profile(
    md: FloatArray,
    segments: Sequence[LayerSegment],
    rng: np.random.Generator,
    transition_width_ft: float = 160.0,
    correlated_noise_scale: float = 0.006,
    correlation_length_ft: float = 180.0,
    max_abs_velocity: float = 0.08,
) -> FloatArray:
    """Generate continuous dTVT/dMD with layer-dependent rates."""
    md = _validate_regular_md(md)
    if not segments or transition_width_ft <= 0 or max_abs_velocity <= 0:
        raise ValueError("invalid layer velocity parameters")
    velocity = np.full_like(md, segments[0].velocity_rate)
    for previous, current in zip(segments[:-1], segments[1:]):
        start = current.start_md - 0.5 * transition_width_ft
        blend = _smoothstep((md - start) / transition_width_ft)
        velocity += (current.velocity_rate - previous.velocity_rate) * blend
    step_ft = float(np.median(np.diff(md)))
    velocity += _correlated_noise(
        rng, len(md), step_ft, correlation_length_ft, correlated_noise_scale
    )
    return np.clip(velocity, -max_abs_velocity, max_abs_velocity)


def generate_layer_stratigraphic_warp(
    md: FloatArray,
    segments: Sequence[LayerSegment],
    transition_width_ft: float = 160.0,
    max_abs_warp_ft: float | None = None,
) -> FloatArray:
    """Generate a continuous layer-dependent stratigraphic offset."""
    md = _validate_regular_md(md)
    if not segments or transition_width_ft <= 0:
        raise ValueError("invalid layer warp parameters")
    warp = np.full_like(md, segments[0].warp_offset)
    for previous, current in zip(segments[:-1], segments[1:]):
        start = current.start_md - 0.5 * transition_width_ft
        blend = _smoothstep((md - start) / transition_width_ft)
        warp += (current.warp_offset - previous.warp_offset) * blend
    if max_abs_warp_ft is not None:
        if max_abs_warp_ft <= 0:
            raise ValueError("max_abs_warp_ft must be positive")
        warp = np.clip(warp, -max_abs_warp_ft, max_abs_warp_ft)
    return warp


def apply_layer_gr_transform(
    md: FloatArray,
    projected_gr: FloatArray,
    layer_id: NDArray[np.int64],
    segments: Sequence[LayerSegment],
    rng: np.random.Generator,
    correlated_noise_scale: float = 1.8,
    correlation_length_ft: float = 70.0,
    md_step_ft: float = 1.0,
) -> FloatArray:
    """Apply continuous layer-specific GR gain/offset and correlated geology."""
    md = _validate_regular_md(md)
    projected_gr = _require_1d("projected_gr", projected_gr)
    layer_id = np.asarray(layer_id, dtype=np.int64)
    if len(projected_gr) != len(layer_id) or not segments:
        raise ValueError("projected_gr, layer_id and segments are incompatible")
    offsets = np.asarray([segment.gr_offset for segment in segments], dtype=np.float64)
    gains = np.asarray([segment.gr_gain for segment in segments], dtype=np.float64)
    if np.any(layer_id < 0) or np.max(layer_id) >= len(segments):
        raise ValueError("layer_id contains an unknown segment")
    gain = np.full_like(md, gains[0])
    offset = np.full_like(md, offsets[0])
    for previous, current in zip(segments[:-1], segments[1:]):
        start = current.start_md - 0.5 * 160.0
        blend = _smoothstep((md - start) / 160.0)
        gain += (current.gr_gain - previous.gr_gain) * blend
        offset += (current.gr_offset - previous.gr_offset) * blend
    result = gain * projected_gr + offset
    result += _correlated_noise(
        rng, len(result), md_step_ft, correlation_length_ft, correlated_noise_scale
    )
    return result


def _blend_layer_values(
    md: FloatArray,
    segments: Sequence[LayerSegment],
    values: FloatArray,
    transition_width_ft: float,
) -> FloatArray:
    md = _validate_regular_md(md)
    values = _require_1d("values", values)
    if len(values) != len(segments) or transition_width_ft <= 0:
        raise ValueError("layer values and segments are incompatible")
    result = np.full_like(md, values[0])
    for previous, current, previous_value, current_value in zip(
        segments[:-1], segments[1:], values[:-1], values[1:]
    ):
        start = current.start_md - 0.5 * transition_width_ft
        blend = _smoothstep((md - start) / transition_width_ft)
        result += (current_value - previous_value) * blend
    return result


def _layered_forward_model(
    md: FloatArray,
    typewell: Typewell,
    segments: Sequence[LayerSegment],
    parameters: FloatArray,
    initial_tvt: float,
    top_tvt: float,
    bottom_tvt: float,
    velocity_noise: FloatArray,
    gr_noise: FloatArray,
    tool_kernel: ToolKernel,
    transition_width_ft: float,
    max_abs_velocity: float,
) -> tuple[FloatArray, FloatArray]:
    n_layers = len(segments)
    rates = parameters[:n_layers]
    warp_values = parameters[n_layers : 2 * n_layers]
    offsets = parameters[2 * n_layers : 3 * n_layers]
    gains = parameters[3 * n_layers : 4 * n_layers]
    velocity = _blend_layer_values(md, segments, rates, transition_width_ft)
    velocity = np.clip(velocity + velocity_noise, -max_abs_velocity, max_abs_velocity)
    tvt = integrate_tvt_path(md, velocity, initial_tvt)
    tvt = enforce_tvt_bounds(md, tvt, top_tvt, bottom_tvt, mode="reflect")
    warp = _blend_layer_values(md, segments, warp_values, transition_width_ft)
    projected = interpolate_typewell(tvt + warp, typewell, outside="clip")
    offset = _blend_layer_values(md, segments, offsets, transition_width_ft)
    gain = _blend_layer_values(md, segments, gains, transition_width_ft)
    latent_gr = gain * projected + offset + gr_noise
    return tvt, apply_tool_response(md, latent_gr, tool_kernel)


def sample_layered_signal_mcmc(
    md: FloatArray,
    observed_gr: FloatArray,
    typewell: Typewell,
    segments: Sequence[LayerSegment],
    rng: np.random.Generator,
    initial_tvt: float,
    top_tvt: float,
    bottom_tvt: float,
    tool_kernel: ToolKernel,
    n_samples: int = 32,
    burn_in: int = 300,
    thin: int = 10,
    observation_sigma: float = 3.0,
    transition_width_ft: float = 160.0,
    max_abs_velocity: float = 0.08,
) -> LayeredMCMCResult:
    """Jointly sample continuous layer, TVT-warp and GR parameters.

    Layer boundaries remain fixed in this first joint sampler. The latent
    noise fields are frozen during the chain, making each likelihood
    evaluation deterministic and keeping the MCMC target well-defined.
    """
    md = _validate_regular_md(md)
    observed_gr = _require_1d("observed_gr", observed_gr)
    if len(md) != len(observed_gr) or not segments:
        raise ValueError("md, observed_gr and segments are incompatible")
    if n_samples <= 0 or burn_in < 0 or thin <= 0 or observation_sigma <= 0:
        raise ValueError("invalid MCMC configuration")
    n_layers = len(segments)
    initial = np.concatenate(
        [
            np.asarray([segment.velocity_rate for segment in segments], dtype=np.float64),
            np.asarray([segment.warp_offset for segment in segments], dtype=np.float64),
            np.asarray([segment.gr_offset for segment in segments], dtype=np.float64),
            np.asarray([segment.gr_gain for segment in segments], dtype=np.float64),
        ]
    )
    step_ft = float(np.median(np.diff(md)))
    velocity_noise = _correlated_noise(rng, len(md), step_ft, 180.0, 0.002)
    gr_noise = _correlated_noise(rng, len(md), step_ft, 70.0, 0.8)
    valid = np.isfinite(observed_gr)
    if int(valid.sum()) < 8:
        raise ValueError("observed_gr must contain at least 8 finite samples")

    def log_posterior(parameters: FloatArray) -> float:
        try:
            _, predicted_gr = _layered_forward_model(
                md,
                typewell,
                segments,
                parameters,
                initial_tvt,
                top_tvt,
                bottom_tvt,
                velocity_noise,
                gr_noise,
                tool_kernel,
                transition_width_ft,
                max_abs_velocity,
            )
        except ValueError:
            return -np.inf
        residual = (observed_gr[valid] - predicted_gr[valid]) / observation_sigma
        prior = (
            np.sum((parameters[:n_layers] / 0.04) ** 2)
            + np.sum((parameters[n_layers : 2 * n_layers] / 8.0) ** 2)
            + np.sum((parameters[2 * n_layers : 3 * n_layers] / 8.0) ** 2)
            + np.sum(((parameters[3 * n_layers :] - 1.0) / 0.10) ** 2)
        )
        return float(-0.5 * np.mean(residual * residual) - 0.5 * prior / max(n_layers, 1))

    current = initial.copy()
    current_lp = log_posterior(current)
    proposal = np.concatenate(
        [
            np.full(n_layers, 0.003),
            np.full(n_layers, 0.35),
            np.full(n_layers, 0.25),
            np.full(n_layers, 0.008),
        ]
    )
    accepted = 0
    total = int(burn_in + n_samples * thin)
    parameter_samples: list[FloatArray] = []
    tvt_samples: list[FloatArray] = []
    gr_samples: list[FloatArray] = []
    for iteration in range(total):
        block = int(rng.integers(0, 4))
        candidate = current.copy()
        start = block * n_layers
        end = start + n_layers
        candidate[start:end] += rng.normal(0.0, proposal[start:end])
        candidate_lp = log_posterior(candidate)
        if np.log(rng.uniform()) < candidate_lp - current_lp:
            current, current_lp = candidate, candidate_lp
            accepted += 1
        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            tvt, gr = _layered_forward_model(
                md,
                typewell,
                segments,
                current,
                initial_tvt,
                top_tvt,
                bottom_tvt,
                velocity_noise,
                gr_noise,
                tool_kernel,
                transition_width_ft,
                max_abs_velocity,
            )
            parameter_samples.append(current.copy())
            tvt_samples.append(tvt)
            gr_samples.append(gr)
    return LayeredMCMCResult(
        np.mean(np.stack(tvt_samples), axis=0),
        np.mean(np.stack(gr_samples), axis=0),
        np.stack(parameter_samples),
        accepted / max(total, 1),
    )


def _layer_parameter_vector(segments: Sequence[LayerSegment]) -> FloatArray:
    return np.concatenate(
        [
            np.asarray([s.velocity_rate for s in segments], dtype=np.float64),
            np.asarray([s.warp_offset for s in segments], dtype=np.float64),
            np.asarray([s.gr_offset for s in segments], dtype=np.float64),
            np.asarray([s.gr_gain for s in segments], dtype=np.float64),
        ]
    )


def _topology_parameter_proposal(
    segments: Sequence[LayerSegment],
    parameters: FloatArray,
    rng: np.random.Generator,
    min_thickness_ft: float,
) -> tuple[tuple[LayerSegment, ...], FloatArray, str, float]:
    """Propose topology and matching parameters with an approximate RJ ratio."""
    segments = tuple(segments)
    n = len(segments)
    split_count = sum((s.end_md - s.start_md) >= 2.0 * min_thickness_ft for s in segments)
    merge_count = max(n - 1, 0)
    allowed = ["shift"] + (["split"] if split_count else []) + (["merge"] if merge_count else [])
    move = str(rng.choice(allowed))
    proposed, _ = propose_layer_topology(
        segments,
        rng,
        move=move,
        min_thickness_ft=min_thickness_ft,
    )
    if len(proposed) == n and move == "split":
        return segments, parameters.copy(), "noop", 0.0
    blocks = np.split(parameters, 4)
    if move == "shift":
        return proposed, parameters.copy(), move, 0.0
    if move == "merge":
        merge_index = next(
            i for i in range(n - 1)
            if proposed[i].start_md == segments[i].start_md
            and proposed[i].end_md == segments[i + 1].end_md
        )
        weights = np.asarray([segments[merge_index].end_md - segments[merge_index].start_md, segments[merge_index + 1].end_md - segments[merge_index + 1].start_md])
        weight_sum = weights.sum()
        new_blocks = []
        for block in blocks:
            merged = (block[merge_index] * weights[0] + block[merge_index + 1] * weights[1]) / weight_sum
            new_blocks.append(np.r_[block[:merge_index], merged, block[merge_index + 2 :]])
        reverse_split_count = sum((s.end_md - s.start_md) >= 2.0 * min_thickness_ft for s in proposed)
        # Split locations are treated as a discrete candidate set in this
        # first implementation; no continuous width density is applied.
        log_q_ratio = np.log(max(merge_count, 1)) - np.log(max(reverse_split_count, 1))
        return proposed, np.concatenate(new_blocks), move, float(log_q_ratio)

    split_index = next(
        i for i in range(n)
        if proposed[i].start_md == segments[i].start_md
        and proposed[i + 1].end_md == segments[i].end_md
    )
    new_blocks = []
    for block in blocks:
        value = block[split_index]
        new_blocks.append(np.r_[block[:split_index], value + rng.normal(0.0, 0.01), value + rng.normal(0.0, 0.01), block[split_index + 1 :]])
    reverse_merge_count = max(len(proposed) - 1, 1)
    log_q_ratio = np.log(max(split_count, 1)) - np.log(max(reverse_merge_count, 1))
    return proposed, np.concatenate(new_blocks), move, float(log_q_ratio)


def sample_layered_topology_mcmc(
    md: FloatArray,
    observed_gr: FloatArray,
    typewell: Typewell,
    segments: Sequence[LayerSegment],
    rng: np.random.Generator,
    initial_tvt: float,
    top_tvt: float,
    bottom_tvt: float,
    tool_kernel: ToolKernel,
    n_samples: int = 32,
    burn_in: int = 400,
    thin: int = 10,
    observation_sigma: float = 3.0,
    min_thickness_ft: float = 300.0,
    max_abs_velocity: float = 0.08,
    target_layer_count: float | None = None,
    layer_count_prior_sigma: float = 2.0,
) -> LayeredTopologyMCMCResult:
    """RJ-style MCMC with shift, split and merge topology proposals."""
    md = _validate_regular_md(md)
    observed_gr = _require_1d("observed_gr", observed_gr)
    if len(md) != len(observed_gr) or not segments:
        raise ValueError("md, observed_gr and segments are incompatible")
    if n_samples <= 0 or burn_in < 0 or thin <= 0 or observation_sigma <= 0 or layer_count_prior_sigma <= 0:
        raise ValueError("invalid topology MCMC configuration")
    current_segments = tuple(segments)
    current_parameters = _layer_parameter_vector(current_segments)
    step_ft = float(np.median(np.diff(md)))
    velocity_noise = _correlated_noise(rng, len(md), step_ft, 180.0, 0.002)
    gr_noise = _correlated_noise(rng, len(md), step_ft, 70.0, 0.8)
    valid = np.isfinite(observed_gr)

    def log_posterior(candidate_segments: Sequence[LayerSegment], candidate_parameters: FloatArray) -> float:
        _, predicted = _layered_forward_model(
            md, typewell, candidate_segments, candidate_parameters,
            initial_tvt, top_tvt, bottom_tvt, velocity_noise, gr_noise,
            tool_kernel, 160.0, max_abs_velocity,
        )
        residual = (observed_gr[valid] - predicted[valid]) / observation_sigma
        n = len(candidate_segments)
        blocks = np.split(candidate_parameters, 4)
        prior = (
            np.sum((blocks[0] / 0.04) ** 2)
            + np.sum((blocks[1] / 8.0) ** 2)
            + np.sum((blocks[2] / 8.0) ** 2)
            + np.sum(((blocks[3] - 1.0) / 0.10) ** 2)
        ) / max(n, 1)
        target_count = float(target_layer_count if target_layer_count is not None else len(segments))
        topology_prior = 0.5 * ((n - target_count) / layer_count_prior_sigma) ** 2 + 0.02 * n
        return float(-0.5 * np.mean(residual * residual) - 0.5 * prior - topology_prior)

    current_lp = log_posterior(current_segments, current_parameters)
    total = int(burn_in + n_samples * thin)
    accepted = 0
    tvt_samples: list[FloatArray] = []
    gr_samples: list[FloatArray] = []
    count_samples: list[int] = []
    topology_samples: list[tuple[LayerSegment, ...]] = []
    for iteration in range(total):
        proposed_segments, proposed_parameters, _, log_q_ratio = _topology_parameter_proposal(
            current_segments, current_parameters, rng, min_thickness_ft
        )
        proposed_lp = log_posterior(proposed_segments, proposed_parameters)
        if np.log(rng.uniform()) < proposed_lp - current_lp + log_q_ratio:
            current_segments, current_parameters, current_lp = proposed_segments, proposed_parameters, proposed_lp
            accepted += 1
        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            tvt, gr = _layered_forward_model(
                md, typewell, current_segments, current_parameters,
                initial_tvt, top_tvt, bottom_tvt, velocity_noise, gr_noise,
                tool_kernel, 160.0, max_abs_velocity,
            )
            tvt_samples.append(tvt)
            gr_samples.append(gr)
            count_samples.append(len(current_segments))
            topology_samples.append(current_segments)
    return LayeredTopologyMCMCResult(
        np.mean(np.stack(tvt_samples), axis=0),
        np.mean(np.stack(gr_samples), axis=0),
        np.asarray(count_samples, dtype=np.int64),
        tuple(topology_samples),
        accepted / max(total, 1),
    )


def estimate_velocity_profile(
    md: FloatArray,
    tvt: FloatArray,
    smooth_length_ft: float = 20.0,
) -> tuple[FloatArray, FloatArray]:
    """Estimate a robust ``dTVT/dMD`` profile on a regular MD grid.

    The TVT signal is first interpolated to the median MD spacing and smoothed
    before differentiation. This avoids treating sample-level TVT quantization
    as geological velocity.
    """
    md = _require_1d("md", md)
    tvt = _require_1d("tvt", tvt)
    if len(md) != len(tvt) or len(md) < 8:
        raise ValueError("md and tvt must have the same length >= 8")
    if smooth_length_ft <= 0:
        raise ValueError("smooth_length_ft must be positive")
    finite = np.isfinite(md) & np.isfinite(tvt)
    if int(finite.sum()) < 8:
        raise ValueError("at least 8 finite md/tvt samples are required")
    md, tvt = md[finite], tvt[finite]
    order = np.argsort(md)
    md, tvt = md[order], tvt[order]
    unique, keep = np.unique(md, return_index=True)
    md, tvt = unique, tvt[keep]
    if len(md) < 8 or np.any(np.diff(md) <= 0):
        raise ValueError("md must contain at least 8 unique increasing samples")
    step = float(np.median(np.diff(md)))
    regular_md = np.arange(md[0], md[-1] + 0.5 * step, step)
    regular_tvt = np.interp(regular_md, md, tvt)
    smooth_tvt = _gaussian_smooth_1d(regular_tvt, smooth_length_ft / step)
    velocity = np.gradient(smooth_tvt, regular_md)
    return regular_md, velocity


def summarize_velocity_profile(
    md: FloatArray,
    tvt: FloatArray,
    smooth_length_ft: float = 20.0,
) -> dict[str, float]:
    """Return robust velocity/acceleration statistics for one well."""
    regular_md, velocity = estimate_velocity_profile(md, tvt, smooth_length_ft)
    acceleration = np.gradient(velocity, regular_md)
    centered = velocity - np.mean(velocity)
    denom = float(np.dot(centered, centered))
    correlation_length = float(regular_md[-1] - regular_md[0])
    if denom > 0:
        max_lag = min(len(centered) - 1, max(2, int(1000.0 / np.median(np.diff(regular_md)))))
        for lag in range(1, max_lag + 1):
            corr = float(np.dot(centered[:-lag], centered[lag:]) / denom)
            if corr <= np.exp(-1.0):
                correlation_length = float(lag * np.median(np.diff(regular_md)))
                break
    sign_change = np.mean(velocity[:-1] * velocity[1:] < 0.0)
    return {
        "n_samples": float(len(regular_md)),
        "md_length_ft": float(regular_md[-1] - regular_md[0]),
        "tvt_range_ft": float(np.ptp(tvt[np.isfinite(tvt)])),
        "velocity_mean": float(np.mean(velocity)),
        "velocity_std": float(np.std(velocity)),
        "velocity_abs_p50": float(np.quantile(np.abs(velocity), 0.50)),
        "velocity_abs_p90": float(np.quantile(np.abs(velocity), 0.90)),
        "velocity_abs_p99": float(np.quantile(np.abs(velocity), 0.99)),
        "velocity_p05": float(np.quantile(velocity, 0.05)),
        "velocity_p95": float(np.quantile(velocity, 0.95)),
        "acceleration_abs_p95": float(np.quantile(np.abs(acceleration), 0.95)),
        "sign_change_rate": float(sign_change),
        "correlation_length_ft": correlation_length,
    }


def detect_velocity_change_points(
    md: FloatArray,
    tvt: FloatArray,
    smooth_length_ft: float = 40.0,
    min_spacing_ft: float = 300.0,
    score_quantile: float = 0.98,
) -> FloatArray:
    """Detect separated candidate layer boundaries from velocity changes."""
    md_regular, velocity = estimate_velocity_profile(md, tvt, smooth_length_ft)
    if min_spacing_ft <= 0 or not 0.5 < score_quantile < 1.0:
        raise ValueError("invalid change-point parameters")
    score = np.abs(np.gradient(velocity, md_regular))
    threshold = float(np.quantile(score, score_quantile))
    candidates = np.flatnonzero(score >= threshold)
    candidates = candidates[
        (md_regular[candidates] >= md_regular[0] + min_spacing_ft)
        & (md_regular[candidates] <= md_regular[-1] - min_spacing_ft)
    ]
    selected: list[int] = []
    for index in candidates[np.argsort(score[candidates])[::-1]]:
        if all(abs(md_regular[index] - md_regular[chosen]) >= min_spacing_ft for chosen in selected):
            selected.append(int(index))
    return np.asarray(sorted(md_regular[index] for index in selected), dtype=np.float64)


def aggregate_velocity_summaries(
    summaries: Sequence[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Aggregate per-well summaries into empirical percentile priors."""
    if not summaries:
        raise ValueError("summaries cannot be empty")
    keys = sorted(set().union(*(summary.keys() for summary in summaries)))
    result: dict[str, dict[str, float]] = {}
    for key in keys:
        values = []
        for summary in summaries:
            if key not in summary:
                continue
            try:
                values.append(float(summary[key]))
            except (TypeError, ValueError):
                continue
        values = np.asarray(values, dtype=np.float64)
        if len(values) == 0 or not np.isfinite(values).all():
            continue
        q10, q50, q90 = np.quantile(values, [0.10, 0.50, 0.90])
        result[key] = {"p10": float(q10), "p50": float(q50), "p90": float(q90)}
    result["n_wells"] = {"value": float(len(summaries))}
    return result


def sample_velocity_parameters_from_population_prior(
    population: Mapping[str, Mapping[str, float]],
    rng: np.random.Generator,
    max_abs_cap: float = 1.5,
) -> dict[str, float]:
    """Draw rich-generator scales from exported population quantiles.

    The cap is intentional: finite-difference TVT derivatives can contain
    residual acquisition artifacts, so empirical p99 is not accepted without
    a configurable physical ceiling.
    """
    if max_abs_cap <= 0:
        raise ValueError("max_abs_cap must be positive")

    def draw(key: str, fallback: float) -> float:
        record = population.get(key, {})
        p10 = float(record.get("p10", fallback))
        p90 = float(record.get("p90", fallback))
        low, high = sorted((p10, p90))
        return float(rng.uniform(low, high)) if high > low else float(fallback)

    abs_p90 = max(draw("velocity_abs_p90", 0.25), 1e-3)
    abs_p99 = max(draw("velocity_abs_p99", 0.75), abs_p90)
    correlation = max(draw("correlation_length_ft", 120.0), 4.0)
    return {
        "baseline_scale": 0.20 * abs_p90,
        "trend_scale": 0.30 * abs_p90,
        "oscillation_scale": 0.35 * abs_p90,
        "correlated_noise_scale": 0.12 * abs_p90,
        "correlation_length_ft": correlation,
        "max_abs_velocity": min(max_abs_cap, abs_p99),
    }


def sample_layer_count_from_population_prior(
    population: Mapping[str, Mapping[str, float]],
    rng: np.random.Generator,
) -> int:
    """Draw a discrete layer count from calibrated p10/p50/p90 summaries."""
    record = population.get("n_layers", {})
    p10 = max(1.0, float(record.get("p10", 1.0)))
    p50 = max(p10, float(record.get("p50", p10)))
    p90 = max(p50, float(record.get("p90", p50)))
    low, high = int(np.floor(p10)), int(np.ceil(p90))
    values = np.arange(low, high + 1, dtype=np.int64)
    scale = max((p90 - p10) / 2.0, 0.5)
    weights = np.exp(-0.5 * ((values - p50) / scale) ** 2)
    weights /= weights.sum()
    return int(rng.choice(values, p=weights))


def generate_rich_velocity_profile(
    md: FloatArray,
    rng: np.random.Generator,
    baseline_scale: float = 0.25,
    trend_scale: float = 0.35,
    oscillation_scale: float = 0.35,
    correlated_noise_scale: float = 0.10,
    correlation_length_ft: float = 120.0,
    event_count: int = 4,
    max_abs_velocity: float = 1.5,
) -> FloatArray:
    """Generate a richer continuous ``v(MD)=dTVT/dMD`` profile.

    The profile combines a low-order trend, multi-scale oscillations, smooth
    localized events and an OU-like correlated component. It is deliberately
    generated before TVT integration, so continuity is controlled in the
    physically meaningful derivative rather than by perturbing TVT samples.
    """
    md = _validate_regular_md(md)
    if correlation_length_ft <= 0 or event_count < 0 or max_abs_velocity <= 0:
        raise ValueError("invalid velocity-family parameters")
    u = (md - md[0]) / max(md[-1] - md[0], 1e-9)
    span = max(float(md[-1] - md[0]), 1e-9)
    baseline = float(rng.normal(0.0, baseline_scale))
    trend = float(rng.normal(0.0, trend_scale)) * (2.0 * u - 1.0)
    period1 = float(rng.uniform(0.12, 0.45) * span)
    period2 = float(rng.uniform(0.035, 0.16) * span)
    phase1, phase2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    harmonic = (
        float(rng.normal(0.0, oscillation_scale))
        * np.sin(2.0 * np.pi * (md - md[0]) / period1 + phase1)
        + 0.45
        * float(rng.normal(0.0, oscillation_scale))
        * np.sin(2.0 * np.pi * (md - md[0]) / period2 + phase2)
    )
    velocity = baseline + trend + harmonic

    # Smooth events represent ramps, local dip/crest changes and short
    # geosteering adjustments without introducing pointwise jumps.
    for _ in range(int(event_count)):
        center = float(rng.uniform(md[0], md[-1]))
        width = float(rng.uniform(0.015, 0.08) * span)
        amplitude = float(rng.normal(0.0, 0.55 * oscillation_scale))
        velocity += amplitude * np.exp(-0.5 * ((md - center) / max(width, 1e-9)) ** 2)

    # Correlated random walk, filtered by a physical correlation length.
    step = float(np.median(np.diff(md)))
    rho = float(np.exp(-step / correlation_length_ft))
    innovation = rng.normal(0.0, correlated_noise_scale * np.sqrt(max(1.0 - rho * rho, 1e-9)), len(md))
    correlated = np.empty(len(md), dtype=np.float64)
    correlated[0] = innovation[0]
    for i in range(1, len(md)):
        correlated[i] = rho * correlated[i - 1] + innovation[i]
    velocity += correlated
    return np.clip(velocity, -max_abs_velocity, max_abs_velocity)


def sample_rich_velocity_profiles_mcmc(
    md: FloatArray,
    reference_velocity: FloatArray,
    rng: np.random.Generator,
    n_samples: int = 16,
    burn_in: int = 300,
    thin: int = 10,
    proposal_scale: float = 0.08,
    observation_scale: float | None = None,
    max_abs_velocity: float = 1.5,
) -> VelocityMCMCResult:
    """Sample rich velocity profiles around an observed derivative.

    MCMC acts on a compact seven-parameter smooth family; it does not sample
    each MD point independently. This preserves continuity while allowing
    posterior variation around a real well's velocity signature.
    """
    md = _validate_regular_md(md)
    reference = _require_1d("reference_velocity", reference_velocity)
    if len(reference) != len(md) or n_samples <= 0 or burn_in < 0 or thin <= 0:
        raise ValueError("invalid MCMC inputs")
    if max_abs_velocity <= 0 or proposal_scale <= 0:
        raise ValueError("invalid MCMC scales")
    u = (md - md[0]) / max(float(md[-1] - md[0]), 1e-9)
    step = max(1, len(md) // 512)
    fit_u, fit_y = u[::step], np.clip(reference[::step], -max_abs_velocity, max_abs_velocity)
    scale = float(observation_scale or max(0.05, 0.15 * np.std(fit_y)))

    def design(theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        period1 = np.exp(theta[3])
        period2 = np.exp(theta[5])
        return (
            theta[0]
            + theta[1] * (2.0 * x - 1.0)
            + theta[2] * np.sin(2.0 * np.pi * (x * span) / period1 + theta[4])
            + theta[6] * np.sin(2.0 * np.pi * (x * span) / period2)
        )

    span = max(float(md[-1] - md[0]), 1.0)
    theta = np.array([np.mean(fit_y), 0.0, np.std(fit_y), np.log(max(0.12 * span, 2.0)), 0.0, np.log(max(0.04 * span, 1.0)), 0.5 * np.std(fit_y)], dtype=np.float64)
    proposal = np.array([0.04, 0.05, 0.05, 0.10, 0.15, 0.10, 0.05], dtype=np.float64) * proposal_scale / 0.08

    def log_prob(candidate: np.ndarray) -> float:
        if abs(candidate[0]) > max_abs_velocity or abs(candidate[1]) > 2.0 * max_abs_velocity:
            return -np.inf
        if not (np.log(8.0) <= candidate[3] <= np.log(2.0 * span) and np.log(4.0) <= candidate[5] <= np.log(1.5 * span)):
            return -np.inf
        pred = np.clip(design(candidate, fit_u), -max_abs_velocity, max_abs_velocity)
        residual = (fit_y - pred) / scale
        prior = 0.5 * np.sum((candidate[[0, 1, 2, 6]] / max_abs_velocity) ** 2)
        return float(-0.5 * np.mean(residual * residual) - prior)

    current_lp = log_prob(theta)
    samples: list[np.ndarray] = []
    accepted = 0
    total = int(burn_in + n_samples * thin)
    for iteration in range(total):
        candidate = theta + rng.normal(0.0, proposal)
        candidate_lp = log_prob(candidate)
        if np.log(rng.uniform()) < candidate_lp - current_lp:
            theta, current_lp = candidate, candidate_lp
            accepted += 1
        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            samples.append(theta.copy())
    parameters = np.stack(samples)
    profiles = np.stack([np.clip(design(p, u), -max_abs_velocity, max_abs_velocity) for p in parameters])
    return VelocityMCMCResult(profiles, parameters, accepted / max(total, 1))


def sample_calibrated_velocity_profiles_mcmc(
    md: FloatArray,
    reference_velocity: FloatArray,
    rng: np.random.Generator,
    n_samples: int = 16,
    burn_in: int = 500,
    thin: int = 10,
    smooth_length_ft: float = 20.0,
    min_period_ft: float = 40.0,
    max_period_ft: float | None = None,
    max_abs_velocity: float = 1.5,
) -> VelocityMCMCResult:
    """Calibrate a multi-scale continuous velocity family with MCMC.

    Compared with :func:`sample_rich_velocity_profiles_mcmc`, this version
    smooths the noisy finite-difference reference, constrains oscillation
    periods and includes localized radial-basis events. The posterior is
    regularized toward smooth coefficients, preventing the short-period
    artifacts seen in the first MCMC prototype.
    """
    md = _validate_regular_md(md)
    reference = _require_1d("reference_velocity", reference_velocity)
    if len(reference) != len(md) or n_samples <= 0 or burn_in < 0 or thin <= 0:
        raise ValueError("invalid calibrated MCMC inputs")
    if smooth_length_ft <= 0 or min_period_ft <= 0 or max_abs_velocity <= 0:
        raise ValueError("invalid calibrated MCMC scales")
    span = max(float(md[-1] - md[0]), 1.0)
    max_period = float(max_period_ft or min(0.75 * span, 1600.0))
    if max_period <= min_period_ft:
        raise ValueError("max_period_ft must exceed min_period_ft")

    # Smooth the finite-difference target before fitting the latent family.
    step = max(float(np.median(np.diff(md))), 1e-9)
    radius = max(1, int(np.ceil(3.0 * smooth_length_ft / step)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64) * step
    kernel = np.exp(-0.5 * (offsets / smooth_length_ft) ** 2)
    kernel /= kernel.sum()
    smoothed = np.convolve(np.pad(reference, radius, mode="reflect"), kernel, mode="valid")
    stride = max(1, len(md) // 512)
    x = (md - md[0]) / span
    fit_x, fit_y = x[::stride], np.clip(smoothed[::stride], -max_abs_velocity, max_abs_velocity)
    knots = np.linspace(0.05, 0.95, 8)
    event_width = max(0.025, smooth_length_ft / span)

    def design(theta: np.ndarray, coords: np.ndarray) -> np.ndarray:
        period1, period2 = np.exp(theta[3]), np.exp(theta[5])
        result = (
            theta[0]
            + theta[1] * (2.0 * coords - 1.0)
            + theta[2] * np.sin(2.0 * np.pi * coords * span / period1 + theta[4])
            + theta[6] * np.sin(2.0 * np.pi * coords * span / period2 + theta[7])
        )
        for j, knot in enumerate(knots):
            result += theta[8 + j] * np.exp(-0.5 * ((coords - knot) / event_width) ** 2)
        return result

    basis = np.column_stack([
        np.ones_like(fit_x),
        2.0 * fit_x - 1.0,
        np.sin(2.0 * np.pi * fit_x * span / (0.45 * span)),
        *[np.exp(-0.5 * ((fit_x - knot) / event_width) ** 2) for knot in knots],
    ])
    linear_fit = np.linalg.lstsq(basis, fit_y, rcond=None)[0]
    theta = np.zeros(16, dtype=np.float64)
    theta[0:2] = linear_fit[0:2]
    theta[2] = linear_fit[2]
    theta[3:8] = [np.log(min(0.45 * span, 0.75 * max_period)), 0.0, np.log(max(0.18 * span, min_period_ft * 1.05)), 0.0, 0.0]
    theta[8:] = linear_fit[3:]
    # Keep a non-zero posterior width; exact fitting would freeze the chain
    # on a finite-difference realization instead of representing uncertainty.
    noise_scale = max(0.25 * max_abs_velocity, 1.25 * np.std(fit_y - np.clip(design(theta, fit_x), -max_abs_velocity, max_abs_velocity)))
    proposal = np.full(16, 0.003, dtype=np.float64)
    proposal[[3, 5]] = 0.012
    proposal[[4, 7]] = 0.02

    def log_prob(candidate: np.ndarray) -> float:
        if abs(candidate[0]) > max_abs_velocity or abs(candidate[1]) > 2.0 * max_abs_velocity:
            return -np.inf
        if not (np.log(min_period_ft) <= candidate[3] <= np.log(max_period) and np.log(min_period_ft) <= candidate[5] <= np.log(max_period)):
            return -np.inf
        pred = np.clip(design(candidate, fit_x), -max_abs_velocity, max_abs_velocity)
        residual = (fit_y - pred) / noise_scale
        roughness_prior = np.sum(np.diff(candidate[8:]) ** 2) / (0.35 * max_abs_velocity) ** 2
        amplitude_prior = np.sum(candidate[2:] ** 2) / (2.0 * max_abs_velocity) ** 2
        return float(-0.5 * np.mean(residual * residual) - 0.5 * roughness_prior - 0.02 * amplitude_prior)

    current_lp = log_prob(theta)
    samples: list[np.ndarray] = []
    accepted = 0
    total = int(burn_in + n_samples * thin)
    for iteration in range(total):
        candidate = theta + rng.normal(0.0, proposal)
        candidate_lp = log_prob(candidate)
        if np.log(rng.uniform()) < candidate_lp - current_lp:
            theta, current_lp = candidate, candidate_lp
            accepted += 1
        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            samples.append(theta.copy())
    parameters = np.stack(samples)
    profiles = np.stack([np.clip(design(p, x), -max_abs_velocity, max_abs_velocity) for p in parameters])
    return VelocityMCMCResult(profiles, parameters, accepted / max(total, 1))


def sample_regime_segments(
    md: FloatArray,
    regimes: Sequence[RegimeName],
    rng: np.random.Generator,
    min_duration_ft: float,
    max_duration_ft: float,
    rate_scale: float = 0.02,
) -> tuple[RegimeSegment, ...]:
    """Sample contiguous regime segments over a sorted MD grid."""
    md = _require_1d("md", md)
    if len(md) < 2 or np.any(np.diff(md) <= 0):
        raise ValueError("md must contain at least two strictly increasing points")
    if not regimes:
        raise ValueError("regimes cannot be empty")
    if min_duration_ft <= 0 or max_duration_ft < min_duration_ft:
        raise ValueError("invalid regime duration bounds")

    out: list[RegimeSegment] = []
    start = float(md[0])
    end_md = float(md[-1])
    while start < end_md:
        duration = float(rng.uniform(min_duration_ft, max_duration_ft))
        end = min(end_md, start + duration)
        regime = regimes[len(out) % len(regimes)]
        sign = -1.0 if regime == "drift_down" else 1.0
        if regime in {"stable", "plateau"}:
            r0 = r1 = 0.0
        elif regime == "oscillating":
            r0 = float(rng.uniform(-rate_scale, rate_scale))
            r1 = -r0
        elif regime == "mixed":
            r0 = float(rng.uniform(-rate_scale, rate_scale))
            r1 = float(rng.uniform(-rate_scale, rate_scale))
        else:
            r0 = float(rng.uniform(0.5 * rate_scale, rate_scale)) * sign
            r1 = float(rng.uniform(0.5 * rate_scale, rate_scale)) * sign
        out.append(RegimeSegment(start, end, regime, r0, r1))
        start = end
    return tuple(out)


def generate_velocity_profile(
    md: FloatArray,
    segments: Sequence[RegimeSegment],
    transition_width_ft: float = 25.0,
    oscillation_period_ft: float = 150.0,
    oscillation_amplitude: float = 0.01,
) -> FloatArray:
    """Build a continuous dTVT/dMD profile from regime segments."""
    md = _require_1d("md", md)
    if transition_width_ft < 0 or oscillation_period_ft <= 0:
        raise ValueError("invalid transition or oscillation width")
    velocity = np.zeros_like(md)
    for i, segment in enumerate(segments):
        mask = (md >= segment.start_md) & (md <= segment.end_md)
        if not np.any(mask):
            continue
        u = md[mask]
        span = max(segment.end_md - segment.start_md, 1e-9)
        local = (u - segment.start_md) / span
        base = segment.start_rate + _smoothstep(local) * (segment.end_rate - segment.start_rate)
        if segment.regime == "oscillating":
            base = base + oscillation_amplitude * np.sin(2.0 * np.pi * (u - segment.start_md) / oscillation_period_ft)
        velocity[mask] = base

        # Blend segment boundaries so the velocity has no artificial jumps.
        if transition_width_ft > 0 and i > 0:
            left = (md >= segment.start_md - transition_width_ft) & (md < segment.start_md)
            if np.any(left):
                x = (md[left] - (segment.start_md - transition_width_ft)) / transition_width_ft
                w = _smoothstep(x)
                velocity[left] = (1.0 - w) * velocity[left] + w * segment.start_rate
    return velocity


def integrate_tvt_path(
    md: FloatArray,
    velocity_tvt_per_md: FloatArray,
    initial_tvt: float,
) -> FloatArray:
    """Integrate dTVT/dMD with a vectorized trapezoidal rule."""
    md = _require_1d("md", md)
    velocity = _require_1d("velocity_tvt_per_md", velocity_tvt_per_md)
    if len(md) != len(velocity) or len(md) < 2:
        raise ValueError("md and velocity must have the same length >= 2")
    if np.any(np.diff(md) <= 0):
        raise ValueError("md must be strictly increasing")
    increments = 0.5 * (velocity[1:] + velocity[:-1]) * np.diff(md)
    return float(initial_tvt) + np.r_[0.0, np.cumsum(increments)]


def enforce_tvt_bounds(
    md: FloatArray,
    tvt: FloatArray,
    top_tvt: float,
    bottom_tvt: float,
    mode: Literal["reflect", "soft_clip", "reject"] = "reflect",
) -> FloatArray:
    """Keep TVT inside a band without introducing discontinuous jumps."""
    del md  # Kept in the API for future slope-aware boundary handling.
    tvt = _require_1d("tvt", tvt).copy()
    lo, hi = sorted((float(top_tvt), float(bottom_tvt)))
    if hi <= lo:
        raise ValueError("bottom_tvt must differ from top_tvt")
    if mode == "reject":
        if np.any((tvt < lo) | (tvt > hi)):
            raise ValueError("trajectory leaves the TVT band")
        return tvt
    if mode == "soft_clip":
        scale = max((hi - lo) * 0.05, 1e-6)
        return lo + (hi - lo) * (1.0 / (1.0 + np.exp(-(tvt - lo) / scale)))
    if mode != "reflect":
        raise ValueError(f"unknown boundary mode: {mode}")
    width = hi - lo
    phase = np.mod(tvt - lo, 2.0 * width)
    return lo + np.where(phase <= width, phase, 2.0 * width - phase)


def validate_trajectory_continuity(
    md: FloatArray,
    tvt: FloatArray,
    velocity_tvt_per_md: FloatArray,
    max_velocity: float,
    max_acceleration: float,
    boundary_margin_ft: float = 0.0,
) -> dict[str, float | bool]:
    """Return numerical continuity and physical-bound checks."""
    md = _require_1d("md", md)
    tvt = _require_1d("tvt", tvt)
    velocity = _require_1d("velocity_tvt_per_md", velocity_tvt_per_md)
    if not (len(md) == len(tvt) == len(velocity)):
        raise ValueError("trajectory arrays must have equal lengths")
    acceleration = np.gradient(velocity, md)
    return {
        "finite": bool(np.isfinite(tvt).all() and np.isfinite(velocity).all()),
        "max_abs_velocity": float(np.max(np.abs(velocity))),
        "max_abs_acceleration": float(np.max(np.abs(acceleration))),
        "velocity_ok": bool(np.max(np.abs(velocity)) <= max_velocity),
        "acceleration_ok": bool(np.max(np.abs(acceleration)) <= max_acceleration),
        "max_tvt_jump": float(np.max(np.abs(np.diff(tvt)))),
        "boundary_margin_ft": float(boundary_margin_ft),
    }


def generate_trajectory(
    md: FloatArray,
    initial_tvt: float,
    top_tvt: float,
    bottom_tvt: float,
    regimes: Sequence[RegimeName],
    rng: np.random.Generator,
    min_duration_ft: float = 50.0,
    max_duration_ft: float = 500.0,
    transition_width_ft: float = 25.0,
    oscillation_period_ft: float = 150.0,
    boundary_mode: Literal["reflect", "soft_clip", "reject"] = "reflect",
) -> TrajectorySample:
    """Generate a continuous bounded TVT trajectory."""
    segments = sample_regime_segments(md, regimes, rng, min_duration_ft, max_duration_ft)
    velocity = generate_velocity_profile(
        md,
        segments,
        transition_width_ft=transition_width_ft,
        oscillation_period_ft=oscillation_period_ft,
    )
    tvt = integrate_tvt_path(md, velocity, initial_tvt)
    tvt = enforce_tvt_bounds(md, tvt, top_tvt, bottom_tvt, boundary_mode)
    return TrajectorySample(np.asarray(md), velocity, tvt, segments)


def validate_typewell(tvt: FloatArray, gr: FloatArray) -> Typewell:
    """Sort, filter and deduplicate a typewell."""
    tvt = _require_1d("tvt", tvt)
    gr = _require_1d("gr", gr)
    if len(tvt) != len(gr):
        raise ValueError("tvt and gr must have equal lengths")
    ok = np.isfinite(tvt) & np.isfinite(gr)
    if int(ok.sum()) < 2:
        raise ValueError("typewell needs at least two finite samples")
    order = np.argsort(tvt[ok])
    x, y = tvt[ok][order], gr[ok][order]
    unique, inverse = np.unique(x, return_inverse=True)
    if len(unique) == len(x):
        return Typewell(unique, y)
    sums = np.bincount(inverse, weights=y)
    counts = np.bincount(inverse)
    return Typewell(unique, sums / np.maximum(counts, 1))


def locate_typewell_interval(query_tvt: FloatArray, typewell_tvt: FloatArray) -> NDArray[np.int64]:
    """Return lower interpolation indices for sorted typewell TVT."""
    query_tvt = _require_1d("query_tvt", query_tvt)
    typewell_tvt = _require_1d("typewell_tvt", typewell_tvt)
    if len(typewell_tvt) < 2 or np.any(np.diff(typewell_tvt) <= 0):
        raise ValueError("typewell_tvt must be strictly increasing")
    return np.clip(np.searchsorted(typewell_tvt, query_tvt, side="right") - 1, 0, len(typewell_tvt) - 2)


def interpolate_typewell(
    query_tvt: FloatArray,
    typewell: Typewell,
    outside: Literal["nan", "clip", "reject"] = "nan",
) -> FloatArray:
    """Vectorized linear interpolation of GR_typewell(TVT)."""
    q = _require_1d("query_tvt", query_tvt)
    x, y = typewell.tvt, typewell.gr
    idx = locate_typewell_interval(np.clip(q, x[0], x[-1]), x)
    weight = (q - x[idx]) / (x[idx + 1] - x[idx])
    result = y[idx] + weight * (y[idx + 1] - y[idx])
    outside_mask = (q < x[0]) | (q > x[-1])
    if outside == "nan":
        result[outside_mask] = np.nan
    elif outside == "reject" and np.any(outside_mask):
        raise ValueError("query TVT is outside the typewell range")
    elif outside != "clip":
        raise ValueError(f"unknown outside mode: {outside}")
    return result


def resample_typewell(typewell: Typewell, step_tvt_ft: float = 0.5) -> Typewell:
    """Resample a typewell on a regular TVT grid."""
    if step_tvt_ft <= 0:
        raise ValueError("step_tvt_ft must be positive")
    grid = np.arange(typewell.tvt[0], typewell.tvt[-1] + 0.5 * step_tvt_ft, step_tvt_ft)
    return Typewell(grid, interpolate_typewell(grid, typewell, outside="clip"))


def project_typewell_on_trajectory(
    trajectory: TrajectorySample,
    typewell: Typewell,
    outside: Literal["nan", "clip", "reject"] = "nan",
) -> FloatArray:
    """Return GR_traj(MD) = GR_typewell(TVT(MD))."""
    return interpolate_typewell(trajectory.tvt, typewell, outside=outside)


def build_gaussian_tool_kernel(
    sigma_ft: float,
    sample_step_ft: float,
    radius_sigma: float = 3.0,
) -> ToolKernel:
    """Build a normalized Gaussian finite-resolution kernel."""
    if sigma_ft <= 0 or sample_step_ft <= 0 or radius_sigma <= 0:
        raise ValueError("sigma_ft, sample_step_ft and radius_sigma must be positive")
    radius = max(1, int(np.ceil(radius_sigma * sigma_ft / sample_step_ft)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64) * sample_step_ft
    weights = np.exp(-0.5 * (offsets / sigma_ft) ** 2)
    weights /= weights.sum()
    return ToolKernel(offsets, weights, float(sigma_ft))


def build_boxcar_tool_kernel(width_ft: float, sample_step_ft: float) -> ToolKernel:
    """Build a normalized boxcar finite-resolution kernel."""
    if width_ft <= 0 or sample_step_ft <= 0:
        raise ValueError("width_ft and sample_step_ft must be positive")
    radius = max(1, int(np.ceil(0.5 * width_ft / sample_step_ft)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64) * sample_step_ft
    return ToolKernel(offsets, np.full(len(offsets), 1.0 / len(offsets)), float(width_ft))


def apply_tool_response(
    md: FloatArray,
    signal: FloatArray,
    kernel: ToolKernel,
    boundary: Literal["reflect", "nearest"] = "reflect",
) -> FloatArray:
    """Apply a short 1-D tool kernel with NumPy."""
    md = _require_1d("md", md)
    signal = _require_1d("signal", signal)
    if len(md) != len(signal) or len(md) < len(kernel.weights):
        raise ValueError("md and signal length are incompatible with kernel")
    if np.any(np.diff(md) <= 0):
        raise ValueError("md must be strictly increasing")
    pad = len(kernel.weights) // 2
    if boundary == "reflect":
        padded = np.pad(signal, pad, mode="reflect")
    elif boundary == "nearest":
        padded = np.pad(signal, pad, mode="edge")
    else:
        raise ValueError(f"unknown boundary mode: {boundary}")
    return np.convolve(padded, kernel.weights, mode="valid")


def _require_torch() -> None:
    if torch is None:
        raise ImportError("Torch backend requested but torch is not installed")


def torch_device(device: str | object = "auto") -> "torch.device":
    """Resolve a Torch device, falling back to CPU."""
    _require_torch()
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def integrate_tvt_path_torch(
    md: "torch.Tensor",
    velocity_tvt_per_md: "torch.Tensor",
    initial_tvt: "torch.Tensor | float",
) -> "torch.Tensor":
    """Batch/vectorized trapezoidal TVT integration on CPU or GPU."""
    _require_torch()
    if md.ndim not in (1, 2) or velocity_tvt_per_md.ndim not in (1, 2):
        raise ValueError("md and velocity must be [N] or [B,N]")
    if md.ndim == 1:
        md = md.unsqueeze(0)
    if velocity_tvt_per_md.ndim == 1:
        velocity_tvt_per_md = velocity_tvt_per_md.unsqueeze(0)
    if md.shape != velocity_tvt_per_md.shape:
        if md.shape[0] == 1:
            md = md.expand_as(velocity_tvt_per_md)
        else:
            raise ValueError("md and velocity shapes are incompatible")
    increments = 0.5 * (velocity_tvt_per_md[..., 1:] + velocity_tvt_per_md[..., :-1]) * torch.diff(md, dim=-1)
    init = torch.as_tensor(initial_tvt, dtype=velocity_tvt_per_md.dtype, device=velocity_tvt_per_md.device)
    if init.ndim == 0:
        init = init.expand(velocity_tvt_per_md.shape[0])
    return torch.cat([init.reshape(-1, 1), init.reshape(-1, 1) + torch.cumsum(increments, dim=-1)], dim=-1)


def interpolate_typewell_torch(
    query_tvt: "torch.Tensor",
    typewell_tvt: "torch.Tensor",
    typewell_gr: "torch.Tensor",
    outside: Literal["nan", "clip", "reject"] = "nan",
) -> "torch.Tensor":
    """Vectorized linear interpolation for [N] or [B,N] tensors."""
    _require_torch()
    if query_tvt.ndim not in (1, 2) or typewell_tvt.ndim not in (1, 2):
        raise ValueError("query_tvt and typewell_tvt must be [N] or [B,N]")
    q = query_tvt if query_tvt.ndim == 2 else query_tvt.unsqueeze(0)
    x = typewell_tvt if typewell_tvt.ndim == 2 else typewell_tvt.unsqueeze(0)
    y = typewell_gr if typewell_gr.ndim == 2 else typewell_gr.unsqueeze(0)
    if x.shape != y.shape:
        raise ValueError("typewell_tvt and typewell_gr must have equal shapes")
    if x.shape[0] == 1 and q.shape[0] > 1:
        x, y = x.expand(q.shape[0], -1), y.expand(q.shape[0], -1)
    if x.shape[0] != q.shape[0]:
        raise ValueError("batch sizes are incompatible")
    x = x.contiguous()
    y = y.contiguous()
    q = q.contiguous()
    if torch.any(torch.diff(x, dim=-1) <= 0):
        raise ValueError("typewell_tvt must be strictly increasing")
    outside_mask = (q < x[:, :1]) | (q > x[:, -1:])
    if outside == "reject" and bool(outside_mask.any()):
        raise ValueError("query TVT is outside the typewell range")
    qc = q.clamp(min=x[:, :1], max=x[:, -1:])
    idx = torch.searchsorted(x, qc, right=True).clamp(1, x.shape[-1] - 1)
    lo = idx - 1
    x0 = torch.gather(x, -1, lo)
    x1 = torch.gather(x, -1, idx)
    y0 = torch.gather(y, -1, lo)
    y1 = torch.gather(y, -1, idx)
    result = y0 + (qc - x0) / (x1 - x0).clamp_min(torch.finfo(q.dtype).eps) * (y1 - y0)
    if outside == "nan":
        result = result.masked_fill(outside_mask, float("nan"))
    elif outside != "clip":
        raise ValueError(f"unknown outside mode: {outside}")
    return result if query_tvt.ndim == 2 else result.squeeze(0)


def build_gaussian_tool_kernel_torch(
    sigma_ft: float,
    sample_step_ft: float,
    radius_sigma: float = 3.0,
    device: str | object = "auto",
    dtype: "torch.dtype | None" = None,
) -> "torch.Tensor":
    """Return a normalized 1-D Torch kernel on the requested device."""
    _require_torch()
    dev = torch_device(device)
    dtype = dtype or torch.float32
    radius = max(1, int(np.ceil(radius_sigma * sigma_ft / sample_step_ft)))
    offsets = torch.arange(-radius, radius + 1, device=dev, dtype=dtype) * sample_step_ft
    weights = torch.exp(-0.5 * (offsets / sigma_ft).square())
    return weights / weights.sum()


def apply_tool_response_torch(
    signal: "torch.Tensor",
    kernel: "torch.Tensor",
    boundary: Literal["reflect", "nearest"] = "reflect",
) -> "torch.Tensor":
    """Apply one kernel to [N] or a batch [B,N] using vectorized conv1d."""
    _require_torch()
    if signal.ndim not in (1, 2) or kernel.ndim != 1 or len(kernel) % 2 != 1:
        raise ValueError("signal must be [N]/[B,N] and kernel must be odd [K]")
    squeeze = signal.ndim == 1
    x = signal.unsqueeze(0) if squeeze else signal
    pad = len(kernel) // 2
    mode = "reflect" if boundary == "reflect" and x.shape[-1] > pad else "replicate"
    x = F.pad(x.unsqueeze(1), (pad, pad), mode=mode)
    y = F.conv1d(x, kernel.to(device=x.device, dtype=x.dtype).view(1, 1, -1))[:, 0]
    return y.squeeze(0) if squeeze else y


def layered_forward_model_torch(
    md: "torch.Tensor",
    typewell_tvt: "torch.Tensor",
    typewell_gr: "torch.Tensor",
    segments: Sequence[LayerSegment],
    parameters: "torch.Tensor",
    initial_tvt: float | "torch.Tensor",
    top_tvt: float,
    bottom_tvt: float,
    kernel: "torch.Tensor",
    velocity_noise: "torch.Tensor | None" = None,
    gr_noise: "torch.Tensor | None" = None,
    transition_width_ft: float = 160.0,
    max_abs_velocity: float = 0.08,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Batch/GPU forward model for fixed-topology layered trajectories."""
    _require_torch()
    if md.ndim != 1 or parameters.ndim not in (1, 2) or not segments:
        raise ValueError("md must be [N], parameters [P] or [B,P], segments non-empty")
    if transition_width_ft <= 0 or max_abs_velocity <= 0:
        raise ValueError("invalid layered Torch forward parameters")
    squeeze = parameters.ndim == 1
    params = parameters.unsqueeze(0) if squeeze else parameters
    n_layers = len(segments)
    if params.shape[1] != 4 * n_layers:
        raise ValueError("parameter dimension must equal 4 * number of layers")
    md = md.to(device=params.device, dtype=params.dtype)
    typewell_tvt = typewell_tvt.to(device=params.device, dtype=params.dtype)
    typewell_gr = typewell_gr.to(device=params.device, dtype=params.dtype)
    batch, n = params.shape[0], md.shape[0]

    def blend(values: "torch.Tensor") -> "torch.Tensor":
        field = values[:, 0:1].expand(batch, n)
        for index in range(1, n_layers):
            start = segments[index].start_md - 0.5 * transition_width_ft
            x = ((md - start) / transition_width_ft).clamp(0.0, 1.0)
            weight = x * x * (3.0 - 2.0 * x)
            field = field + (values[:, index : index + 1] - values[:, index - 1 : index]) * weight
        return field

    velocity = blend(params[:, :n_layers])
    if velocity_noise is not None:
        velocity = velocity + velocity_noise.to(device=params.device, dtype=params.dtype).reshape(1, -1)
    velocity = velocity.clamp(-max_abs_velocity, max_abs_velocity)
    md_batch = md.unsqueeze(0).expand(batch, -1)
    tvt = integrate_tvt_path_torch(md_batch, velocity, initial_tvt)
    lo, hi = sorted((float(top_tvt), float(bottom_tvt)))
    width = hi - lo
    if width <= 0:
        raise ValueError("top_tvt and bottom_tvt must differ")
    phase = torch.remainder(tvt - lo, 2.0 * width)
    tvt = lo + torch.where(phase <= width, phase, 2.0 * width - phase)
    warp = blend(params[:, n_layers : 2 * n_layers])
    projected = interpolate_typewell_torch(tvt + warp, typewell_tvt, typewell_gr, outside="clip")
    offset = blend(params[:, 2 * n_layers : 3 * n_layers])
    gain = blend(params[:, 3 * n_layers : 4 * n_layers])
    latent = gain * projected + offset
    if gr_noise is not None:
        latent = latent + gr_noise.to(device=params.device, dtype=params.dtype).reshape(1, -1)
    result = apply_tool_response_torch(latent, kernel.to(device=params.device, dtype=params.dtype))
    return (tvt.squeeze(0), result.squeeze(0)) if squeeze else (tvt, result)


__all__ = [
    "FloatArray",
    "RegimeName",
    "RegimeSegment",
    "TrajectorySample",
    "Typewell",
    "ToolKernel",
    "VelocityMCMCResult",
    "LayerSegment",
    "LayeredSignalSample",
    "LayeredMCMCResult",
    "LayeredTopologyMCMCResult",
    "MCMCDiagnostics",
    "estimate_velocity_profile",
    "summarize_velocity_profile",
    "detect_velocity_change_points",
    "aggregate_velocity_summaries",
    "sample_velocity_parameters_from_population_prior",
    "sample_layer_count_from_population_prior",
    "sample_layer_segments",
    "propose_layer_topology",
    "effective_sample_size",
    "gelman_r_hat",
    "summarize_mcmc_diagnostics",
    "layer_ids_from_segments",
    "generate_layer_velocity_profile",
    "generate_layer_stratigraphic_warp",
    "apply_layer_gr_transform",
    "sample_layered_signal_mcmc",
    "sample_layered_topology_mcmc",
    "sample_regime_segments",
    "generate_velocity_profile",
    "generate_rich_velocity_profile",
    "sample_rich_velocity_profiles_mcmc",
    "sample_calibrated_velocity_profiles_mcmc",
    "integrate_tvt_path",
    "enforce_tvt_bounds",
    "validate_trajectory_continuity",
    "generate_trajectory",
    "validate_typewell",
    "locate_typewell_interval",
    "interpolate_typewell",
    "resample_typewell",
    "project_typewell_on_trajectory",
    "build_gaussian_tool_kernel",
    "build_boxcar_tool_kernel",
    "apply_tool_response",
    "torch_device",
    "integrate_tvt_path_torch",
    "interpolate_typewell_torch",
    "build_gaussian_tool_kernel_torch",
    "apply_tool_response_torch",
    "layered_forward_model_torch",
]
