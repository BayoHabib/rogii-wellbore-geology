"""Compact geological scenario banks for Typewell_TST pretraining.

Expensive posterior sampling is performed when a bank is built. DataLoader
workers only interpolate compact velocity/layer parameters and execute a fast
NumPy forward model.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

try:
    from scipy.ndimage import gaussian_filter1d as _scipy_gaussian_filter1d
    from scipy.signal import lfilter as _scipy_lfilter
except ImportError:  # pragma: no cover - NumPy fallback for lean environments.
    _scipy_gaussian_filter1d = None
    _scipy_lfilter = None

from models.trajectory_typewell_signal import (
    generate_rich_velocity_profile,
    sample_calibrated_velocity_profiles_mcmc,
    sample_velocity_parameters_from_population_prior,
)


FAMILY_NAMES = (
    "realistic",
    "drift",
    "plateau",
    "oscillating",
    "mixed",
    "boundary",
    "ambiguous",
    "large_drift",
    "stable",
    "layer_crossing",
    "layer_exit_return",
    "composed",
)
FAMILY_TO_ID = {name: index for index, name in enumerate(FAMILY_NAMES)}
DEFAULT_FAMILY_WEIGHTS = {
    "realistic": 0.10,
    "drift": 0.08,
    "plateau": 0.06,
    "oscillating": 0.08,
    "mixed": 0.14,
    "boundary": 0.09,
    "ambiguous": 0.10,
    "large_drift": 0.10,
    "stable": 0.07,
    "layer_crossing": 0.07,
    "layer_exit_return": 0.07,
    "composed": 0.14,
}


FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class ScenarioBank:
    seed: NDArray[np.int64]
    family_id: NDArray[np.int16]
    split: NDArray[np.int8]
    velocity_knots: FloatArray
    md_length_ft: FloatArray
    tvt_span_ft: FloatArray
    initial_fraction: FloatArray
    layer_count: NDArray[np.int16]
    layer_boundaries: FloatArray
    layer_gain: FloatArray
    layer_offset: FloatArray
    layer_warp_ft: FloatArray
    tool_sigma_ft: FloatArray
    noise_sigma: FloatArray
    noise_correlation_ft: FloatArray
    drift_sigma: FloatArray
    gain: FloatArray
    offset: FloatArray
    gap_probability: FloatArray
    mcmc_sampled: NDArray[np.int8]
    metadata: dict[str, object]

    def __len__(self) -> int:
        return int(self.seed.shape[0])

    def indices(self, split: str) -> NDArray[np.int64]:
        split_id = 0 if split == "train" else 1
        return np.flatnonzero(self.split == split_id).astype(np.int64)

    def validate(self) -> None:
        n = len(self)
        one_dimensional = (
            self.family_id,
            self.split,
            self.md_length_ft,
            self.tvt_span_ft,
            self.initial_fraction,
            self.layer_count,
            self.tool_sigma_ft,
            self.noise_sigma,
            self.noise_correlation_ft,
            self.drift_sigma,
            self.gain,
            self.offset,
            self.gap_probability,
            self.mcmc_sampled,
        )
        if any(value.shape != (n,) for value in one_dimensional):
            raise ValueError("scenario bank has inconsistent 1D fields")
        if any(value.shape[0] != n for value in (self.velocity_knots, self.layer_boundaries, self.layer_gain, self.layer_offset, self.layer_warp_ft)):
            raise ValueError("scenario bank has inconsistent matrix fields")
        if np.any((self.family_id < 0) | (self.family_id >= len(FAMILY_NAMES))):
            raise ValueError("unknown scenario family id")
        if np.any((self.split < 0) | (self.split > 1)):
            raise ValueError("scenario split must be train=0 or validation=1")
        if not np.isfinite(self.velocity_knots).all():
            raise ValueError("velocity knots must be finite")


def _population_value(population: Mapping[str, Mapping[str, float]], key: str, quantile: str, fallback: float) -> float:
    return float(population.get(key, {}).get(quantile, fallback))


def _smooth(values: NDArray[np.float64], sigma_samples: float) -> NDArray[np.float64]:
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    coordinate = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (coordinate / max(sigma_samples, 1.0e-6)) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(values, radius, mode="reflect"), kernel, mode="valid")


def _stable_velocity(
    md: NDArray[np.float64],
    mean_velocity: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Derivative of a narrow TVT band with persistent low oscillations."""
    span = max(float(md[-1] - md[0]), 1.0)
    del mean_velocity
    baseline = rng.uniform(-0.0015, 0.0015)
    phase_a, phase_b = rng.uniform(0.0, 2.0 * np.pi, size=2)
    period_a = rng.uniform(0.10, 0.24) * span
    period_b = rng.uniform(0.035, 0.09) * span
    amplitude_a = rng.uniform(1.5, 5.0)
    amplitude_b = rng.uniform(0.5, 2.0)
    coordinate = md - md[0]
    velocity = (
        baseline
        + (2.0 * np.pi * amplitude_a / period_a) * np.cos(2.0 * np.pi * coordinate / period_a + phase_a)
        + (2.0 * np.pi * amplitude_b / period_b) * np.cos(2.0 * np.pi * coordinate / period_b + phase_b)
    )
    noise = _smooth(
        rng.normal(0.0, 0.0008, len(md)),
        max(2.0, len(md) / 55.0),
    )
    return velocity + noise


def _crossing_velocity(
    md: NDArray[np.float64],
    mean_velocity: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Sign-stable slope used only to force a genuine layer traversal."""
    sign = float(rng.choice([-1.0, 1.0]))
    magnitude = rng.uniform(max(0.035, 0.35 * mean_velocity), max(0.08, mean_velocity))
    velocity = sign * magnitude + _micro_variation(md, rng, scale=0.08 * magnitude)
    if sign > 0:
        return np.maximum(velocity, 0.35 * magnitude)
    return np.minimum(velocity, -0.35 * magnitude)


def _micro_variation(
    md: NDArray[np.float64],
    rng: np.random.Generator,
    scale: float,
) -> NDArray[np.float64]:
    """Non-degenerate smooth variation added to otherwise simple regimes."""
    span = max(float(md[-1] - md[0]), 1.0)
    coordinate = md - md[0]
    phase_a, phase_b = rng.uniform(0.0, 2.0 * np.pi, size=2)
    signal = (
        0.68 * np.sin(2.0 * np.pi * coordinate / (rng.uniform(0.18, 0.55) * span) + phase_a)
        + 0.24 * np.sin(2.0 * np.pi * coordinate / (rng.uniform(0.05, 0.16) * span) + phase_b)
    )
    noise = _smooth(rng.normal(0.0, 1.0, len(md)), max(2.0, len(md) / 55.0))
    noise /= max(float(np.std(noise)), 1.0e-6)
    return float(scale) * (signal + 0.08 * noise)


def _is_global_semicircle_velocity(velocity: NDArray[np.float64]) -> bool:
    """Detect a well-scale near-linear sign reversal whose integral is a U arc."""
    velocity = np.asarray(velocity, dtype=np.float64)
    coordinate = np.linspace(-1.0, 1.0, len(velocity))
    fit = np.polyval(np.polyfit(coordinate, velocity, 1), coordinate)
    variance = float(np.sum(np.square(velocity - np.mean(velocity))))
    r_squared = 1.0 - float(np.sum(np.square(velocity - fit))) / max(variance, 1.0e-12)
    sign_changes = int(np.sum(np.signbit(velocity[1:]) != np.signbit(velocity[:-1])))
    crosses_zero = float(np.min(velocity)) < -0.01 and float(np.max(velocity)) > 0.01
    return bool(r_squared > 0.75 and crosses_zero and sign_changes <= 3)


def _has_dominant_broad_turn(velocity: NDArray[np.float64]) -> bool:
    """Reject a single sustained well-scale reversal even when it is nonlinear."""
    velocity = np.asarray(velocity, dtype=np.float64)

    def detect(values: NDArray[np.float64]) -> bool:
        smooth = _smooth(values, max(2.0, len(values) / 32.0))
        threshold = max(0.01, 0.08 * float(np.quantile(np.abs(smooth), 0.75)))
        sign = np.zeros(len(smooth), dtype=np.int8)
        sign[smooth > threshold] = 1
        sign[smooth < -threshold] = -1
        nonzero = np.flatnonzero(sign)
        if len(nonzero) < 0.75 * len(sign):
            return False
        filled = sign.copy()
        filled[: nonzero[0]] = sign[nonzero[0]]
        for index in range(nonzero[0] + 1, len(filled)):
            if filled[index] == 0:
                filled[index] = filled[index - 1]
        changes = np.flatnonzero(filled[1:] != filled[:-1]) + 1
        if len(changes) != 1:
            return False
        turn = int(changes[0])
        return bool(0.18 * len(filled) <= turn <= 0.82 * len(filled))

    if detect(velocity):
        return True
    if len(velocity) > 48:
        compressed = np.interp(
            np.linspace(0.0, 1.0, 48),
            np.linspace(0.0, 1.0, len(velocity)),
            velocity,
        )
        return detect(compressed)
    return False


def _atomic_regime_velocity(
    regime: str,
    md: NDArray[np.float64],
    mean_velocity: float,
    velocity_p90: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    span = max(float(md[-1] - md[0]), 1.0)
    x = (md - md[0]) / span
    if regime == "stable":
        return _stable_velocity(md, mean_velocity, rng)
    if regime == "plateau":
        noise = _smooth(rng.normal(0.0, 0.012, len(md)), max(2.0, len(md) / 40.0))
        return np.clip(noise, -0.04, 0.04)
    if regime == "drift":
        sign = float(rng.choice([-1.0, 1.0]))
        start = rng.uniform(0.15, 0.55) * max(mean_velocity, 0.08)
        end = rng.uniform(0.65, 1.45) * max(mean_velocity, 0.08)
        trend = sign * (start + (end - start) * (3.0 * np.square(x) - 2.0 * x**3))
        variation = _micro_variation(md, rng, scale=0.05 * max(abs(start), abs(end)))
        velocity = trend + variation
        return np.maximum(velocity, 0.02 * mean_velocity) if sign > 0 else np.minimum(velocity, -0.02 * mean_velocity)
    if regime == "large_drift":
        sign = float(rng.choice([-1.0, 1.0]))
        magnitude = rng.uniform(max(0.15, 0.5 * velocity_p90), max(0.25, velocity_p90))
        ramp = 0.30 + 0.70 / (1.0 + np.exp(-10.0 * (x - rng.uniform(0.25, 0.65))))
        return sign * magnitude * ramp + _micro_variation(md, rng, scale=0.025 * magnitude)
    if regime != "oscillating":
        raise ValueError(f"unknown atomic regime: {regime!r}")
    period_a = rng.uniform(0.18, 0.65) * span
    period_b = rng.uniform(0.06, 0.22) * span
    amplitude = rng.uniform(0.05, max(0.08, 0.45 * velocity_p90))
    return (
        amplitude * np.sin(2.0 * np.pi * md / period_a + rng.uniform(0.0, 2.0 * np.pi))
        + 0.35 * amplitude * np.sin(2.0 * np.pi * md / period_b + rng.uniform(0.0, 2.0 * np.pi))
    )


def _composite_velocity(
    md: NDArray[np.float64],
    mean_velocity: float,
    velocity_p90: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Compose continuous stable/drift/plateau/oscillating TVT regimes."""
    n_segments = int(rng.integers(3, 7))
    minimum = max(8, len(md) // 24)
    remaining = len(md) - n_segments * minimum
    proportions = rng.dirichlet(np.full(n_segments, 1.4))
    lengths = np.full(n_segments, minimum, dtype=np.int64)
    if remaining > 0:
        lengths += rng.multinomial(remaining, proportions)
    lengths[-1] += len(md) - int(lengths.sum())

    names = np.asarray(["stable", "plateau", "drift", "large_drift", "oscillating"])
    probability = np.asarray([0.30, 0.12, 0.28, 0.08, 0.22])
    regimes = rng.choice(names, size=n_segments, p=probability)
    regimes[int(rng.integers(0, n_segments))] = "stable"
    regimes[int(rng.integers(0, n_segments))] = rng.choice(["drift", "large_drift", "oscillating"])

    velocity = np.empty(len(md), dtype=np.float64)
    start = 0
    for regime, length in zip(regimes, lengths):
        end = start + int(length)
        velocity[start:end] = _atomic_regime_velocity(
            str(regime), md[start:end], mean_velocity, velocity_p90, rng
        )
        start = end
    # Smoothing dTVT/dMD makes the integrated TVT path C1 while retaining
    # regime interiors and sign changes.
    return _smooth(velocity, max(2.0, 0.010 * len(md)))


def _family_velocity(
    family: str,
    md: NDArray[np.float64],
    population: Mapping[str, Mapping[str, float]],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    span = float(md[-1] - md[0])
    x = (md - md[0]) / max(span, 1.0)
    mean_velocity = abs(_population_value(population, "velocity_mean", "p50", 0.10))
    velocity_p90 = abs(_population_value(population, "velocity_abs_p90", "p50", 0.25))
    if family in {"realistic", "ambiguous"}:
        config = sample_velocity_parameters_from_population_prior(population, rng, max_abs_cap=1.25)
        config["trend_scale"] = 0.0
        for _ in range(12):
            velocity = generate_rich_velocity_profile(md, rng, **config, event_count=int(rng.integers(2, 7)))
            if not _is_global_semicircle_velocity(velocity) and not _has_dominant_broad_turn(velocity):
                return velocity
        # Fall back to a composition of local regimes rather than retaining a
        # well-scale linear sign reversal.
        return _family_velocity("mixed", md, population, rng)
    if family == "boundary":
        return _atomic_regime_velocity("plateau", md, mean_velocity, velocity_p90, rng)
    if family == "layer_crossing":
        return _crossing_velocity(md, mean_velocity, rng)
    if family == "layer_exit_return":
        return _atomic_regime_velocity("plateau", md, mean_velocity, velocity_p90, rng)
    if family in {"mixed", "composed"}:
        for _ in range(12):
            velocity = _composite_velocity(md, mean_velocity, velocity_p90, rng)
            if not _is_global_semicircle_velocity(velocity) and not _has_dominant_broad_turn(velocity):
                return velocity
        return _atomic_regime_velocity("stable", md, mean_velocity, velocity_p90, rng)
    return _atomic_regime_velocity(family, md, mean_velocity, velocity_p90, rng)


def generate_scenario_bank(
    size: int,
    seed: int,
    population: Mapping[str, Mapping[str, float]],
    family_weights: Mapping[str, float] | None = None,
    knot_count: int = 48,
    max_layers: int = 6,
    validation_fraction: float = 0.20,
    mcmc_fraction: float = 0.20,
    mcmc_burn_in: int = 120,
    mcmc_thin: int = 5,
) -> ScenarioBank:
    if size < len(FAMILY_NAMES) or knot_count < 8 or max_layers < 1:
        raise ValueError("scenario bank is too small")
    if not 0.0 < validation_fraction < 1.0 or not 0.0 <= mcmc_fraction <= 1.0:
        raise ValueError("invalid bank fractions")
    weights = dict(DEFAULT_FAMILY_WEIGHTS if family_weights is None else family_weights)
    probability = np.asarray([max(float(weights.get(name, 0.0)), 0.0) for name in FAMILY_NAMES])
    if probability.sum() <= 0:
        raise ValueError("at least one family weight must be positive")
    probability /= probability.sum()
    master = np.random.default_rng(seed)
    family_id = master.choice(len(FAMILY_NAMES), size=size, p=probability).astype(np.int16)
    # Guarantee coverage in small smoke banks.
    family_id[: len(FAMILY_NAMES)] = np.arange(len(FAMILY_NAMES), dtype=np.int16)
    master.shuffle(family_id)

    scenario_seed = master.integers(0, np.iinfo(np.int64).max, size=size, dtype=np.int64)
    split = np.zeros(size, dtype=np.int8)
    for family in range(len(FAMILY_NAMES)):
        indices = np.flatnonzero(family_id == family)
        n_val = max(1, int(round(validation_fraction * len(indices)))) if len(indices) > 1 else 0
        split[indices[:n_val]] = 1

    velocity_knots = np.zeros((size, knot_count), dtype=np.float32)
    md_length = np.zeros(size, dtype=np.float32)
    tvt_span = np.zeros(size, dtype=np.float32)
    initial = np.zeros(size, dtype=np.float32)
    layer_count = np.zeros(size, dtype=np.int16)
    layer_boundaries = np.ones((size, max_layers - 1), dtype=np.float32)
    layer_gain = np.ones((size, max_layers), dtype=np.float32)
    layer_offset = np.zeros((size, max_layers), dtype=np.float32)
    layer_warp = np.zeros((size, max_layers), dtype=np.float32)
    tool_sigma = np.zeros(size, dtype=np.float32)
    noise_sigma = np.zeros(size, dtype=np.float32)
    noise_correlation = np.zeros(size, dtype=np.float32)
    drift_sigma = np.zeros(size, dtype=np.float32)
    gain = np.zeros(size, dtype=np.float32)
    offset = np.zeros(size, dtype=np.float32)
    gap_probability = np.zeros(size, dtype=np.float32)
    mcmc_sampled = np.zeros(size, dtype=np.int8)

    md_p10 = _population_value(population, "md_length_ft", "p10", 4500.0)
    md_p90 = _population_value(population, "md_length_ft", "p90", 8500.0)
    tvt_p10 = _population_value(population, "tvt_range_ft", "p10", 450.0)
    tvt_p90 = _population_value(population, "tvt_range_ft", "p90", 950.0)
    correlation_p10 = _population_value(population, "correlation_length_ft", "p10", 250.0)
    correlation_p90 = _population_value(population, "correlation_length_ft", "p90", 700.0)
    canonical_x = np.linspace(0.0, 1.0, 512)
    knot_x = np.linspace(0.0, 1.0, knot_count)

    for index in range(size):
        rng = np.random.default_rng(int(scenario_seed[index]))
        family = FAMILY_NAMES[int(family_id[index])]
        md_length[index] = rng.uniform(md_p10, md_p90)
        tvt_span[index] = rng.uniform(tvt_p10, tvt_p90)
        md = canonical_x * float(md_length[index])
        velocity = _family_velocity(family, md, population, rng)
        pre_mcmc_velocity = velocity.copy()
        if family in {"mixed", "composed", "oscillating"} and rng.random() < mcmc_fraction:
            try:
                posterior = sample_calibrated_velocity_profiles_mcmc(
                    md,
                    velocity,
                    rng,
                    n_samples=1,
                    burn_in=int(mcmc_burn_in),
                    thin=int(mcmc_thin),
                    smooth_length_ft=20.0,
                    min_period_ft=40.0,
                    max_abs_velocity=max(0.25, float(np.max(np.abs(velocity))) * 1.25),
                )
                candidate = posterior.profiles[0]
                if not _is_global_semicircle_velocity(candidate) and not _has_dominant_broad_turn(candidate):
                    velocity = candidate
                    mcmc_sampled[index] = 1
                else:
                    velocity = pre_mcmc_velocity
            except ValueError:
                pass
        velocity_knots[index] = np.interp(knot_x, canonical_x, velocity).astype(np.float32)

        initial[index] = rng.uniform(0.18, 0.82)
        n_layers = int(rng.integers(2, max_layers + 1))
        layer_count[index] = n_layers
        boundaries = np.sort(rng.uniform(0.08, 0.92, size=n_layers - 1)).astype(np.float32)
        layer_boundaries[index, : n_layers - 1] = boundaries
        layer_gain[index, :n_layers] = rng.normal(1.0, 0.06, n_layers)
        layer_offset[index, :n_layers] = rng.normal(0.0, 0.12, n_layers)
        layer_warp[index, :n_layers] = rng.normal(0.0, 2.5, n_layers)
        tool_sigma[index] = rng.uniform(0.7, 3.5)
        noise_sigma[index] = rng.uniform(0.04, 0.24 if family != "large_drift" else 0.32)
        noise_correlation[index] = rng.uniform(correlation_p10, correlation_p90)
        drift_sigma[index] = rng.uniform(0.02, 0.20)
        gain[index] = rng.uniform(0.72, 1.35)
        offset[index] = rng.uniform(-0.35, 0.35)
        gap_probability[index] = rng.uniform(0.0, 0.45)

    bank = ScenarioBank(
        scenario_seed,
        family_id,
        split,
        velocity_knots,
        md_length,
        tvt_span,
        initial,
        layer_count,
        layer_boundaries,
        layer_gain,
        layer_offset,
        layer_warp,
        tool_sigma,
        noise_sigma,
        noise_correlation,
        drift_sigma,
        gain,
        offset,
        gap_probability,
        mcmc_sampled,
        {
            "version": 5,
            "seed": int(seed),
            "family_names": list(FAMILY_NAMES),
            "family_weights": weights,
            "validation_fraction": float(validation_fraction),
            "mcmc_fraction": float(mcmc_fraction),
            "knot_count": int(knot_count),
            "max_layers": int(max_layers),
        },
    )
    bank.validate()
    return bank


def save_scenario_bank(bank: ScenarioBank, path: str | Path) -> None:
    bank.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: getattr(bank, name) for name in bank.__dataclass_fields__ if name != "metadata"}
    np.savez_compressed(path, **payload, metadata_json=np.asarray(json.dumps(bank.metadata)))


def load_scenario_bank(path: str | Path) -> ScenarioBank:
    with np.load(Path(path), allow_pickle=False) as payload:
        values = {name: payload[name] for name in ScenarioBank.__dataclass_fields__ if name != "metadata"}
        metadata = json.loads(str(payload["metadata_json"].item()))
    bank = ScenarioBank(**values, metadata=metadata)
    bank.validate()
    return bank


def _colored_noise(rng: np.random.Generator, length: int, rho: float, sigma: float) -> FloatArray:
    innovation_scale = sigma * np.sqrt(max(1.0 - rho * rho, 1.0e-8))
    innovation = rng.normal(0.0, innovation_scale, length)
    if _scipy_lfilter is not None:
        return _scipy_lfilter([1.0], [1.0, -float(rho)], innovation).astype(np.float32)
    result = np.empty(length, dtype=np.float32)
    result[0] = innovation[0]
    for index in range(1, length):
        result[index] = rho * result[index - 1] + innovation[index]
    return result


def _gaussian_filter(signal: FloatArray, sigma_samples: float) -> FloatArray:
    sigma_samples = max(float(sigma_samples), 0.5)
    if _scipy_gaussian_filter1d is not None:
        return _scipy_gaussian_filter1d(
            np.asarray(signal, dtype=np.float32), sigma_samples, mode="reflect", truncate=3.0
        ).astype(np.float32)
    radius = max(2, int(np.ceil(3.0 * sigma_samples)))
    coordinate = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (coordinate / sigma_samples) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(signal, radius, mode="reflect"), kernel, mode="valid").astype(np.float32)


def _place_path_in_support(
    cumulative_bins: NDArray[np.float64],
    initial_fraction: float,
    n_tvt: int,
    margin_fraction: float = 0.015,
) -> FloatArray:
    """Translate and, only when required, scale a path without reflection."""
    width = float(max(n_tvt - 1, 1))
    margin = max(1.0, margin_fraction * width)
    cumulative = np.asarray(cumulative_bins, dtype=np.float64)
    cumulative = cumulative - cumulative[0]
    path_span = float(np.max(cumulative) - np.min(cumulative))
    available = max(width - 2.0 * margin, 1.0)
    scale = min(1.0, available / max(path_span, 1.0e-9))
    scaled = scale * cumulative
    lower_offset = margin - float(np.min(scaled))
    upper_offset = width - margin - float(np.max(scaled))
    desired = float(initial_fraction) * width
    offset = float(np.clip(desired, lower_offset, upper_offset))
    return (offset + scaled).astype(np.float32)


def _place_crossing_at_boundary(
    cumulative_bins: NDArray[np.float64],
    boundary_fraction: float,
    crossing_index: int,
    n_tvt: int,
) -> FloatArray:
    """Place a sign-stable path through a selected TVT layer boundary."""
    width = float(max(n_tvt - 1, 1))
    margin = max(1.0, 0.015 * width)
    target = float(boundary_fraction) * width
    centered = np.asarray(cumulative_bins, dtype=np.float64) - float(cumulative_bins[crossing_index])
    low, high = margin, width - margin
    scale = 1.0
    positive = float(np.max(centered))
    negative = float(np.min(centered))
    if positive > 0:
        scale = min(scale, (high - target) / positive)
    if negative < 0:
        scale = min(scale, (target - low) / -negative)
    scale = max(min(scale, 1.0), 0.0)
    return (target + scale * centered).astype(np.float32)


def _short_scale_tvt_variation(
    rng: np.random.Generator,
    n_md: int,
    n_tvt: int,
    amplitude_limit: float | None = None,
    amplitude_scale: float = 1.0,
) -> FloatArray:
    """Generate non-zero local TVT variability at short MD wavelengths."""
    width = float(max(n_tvt - 1, 1))
    u = np.linspace(0.0, 1.0, n_md, dtype=np.float64)
    amplitude = rng.uniform(0.00050, 0.00200) * width * float(amplitude_scale)
    if amplitude_limit is not None:
        amplitude = min(amplitude, max(float(amplitude_limit), 0.0))
    slow = np.sin(
        2.0 * np.pi * u / rng.uniform(0.035, 0.085)
        + rng.uniform(0.0, 2.0 * np.pi)
    )
    fast = np.sin(
        2.0 * np.pi * u / rng.uniform(0.012, 0.032)
        + rng.uniform(0.0, 2.0 * np.pi)
    )
    modulation = 0.85 + 0.15 * np.sin(
        2.0 * np.pi * u / rng.uniform(0.18, 0.42)
        + rng.uniform(0.0, 2.0 * np.pi)
    )
    return (amplitude * modulation * (0.68 * slow + 0.32 * fast)).astype(np.float32)


def _add_supported_short_variation(
    path: FloatArray,
    rng: np.random.Generator,
    n_tvt: int,
    fixed_index: int | None = None,
    amplitude_scale: float = 1.0,
) -> FloatArray:
    """Add local variability without leaving support or moving a fixed crossing."""
    width = float(max(n_tvt - 1, 1))
    margin = max(1.0, 0.015 * width)
    local = _short_scale_tvt_variation(
        rng,
        len(path),
        n_tvt,
        amplitude_scale=amplitude_scale,
    ).astype(np.float64)
    if fixed_index is not None:
        local -= local[int(fixed_index)]
    base = np.asarray(path, dtype=np.float64)
    available = np.minimum(base - margin, width - margin - base)
    scale = np.minimum(1.0, np.maximum(available, 0.0) / np.maximum(np.abs(local), 1.0e-9))
    return (base + scale * local).astype(np.float32)


def _boundary_tracking_path(
    rng: np.random.Generator,
    boundary_fraction: float,
    n_md: int,
    n_tvt: int,
) -> FloatArray:
    """Approach, track and optionally leave a geological TVT boundary."""
    width = float(max(n_tvt - 1, 1))
    target = float(boundary_fraction) * width
    margin = max(1.0, 0.015 * width)
    u = np.linspace(0.0, 1.0, n_md)
    approach_end = float(rng.uniform(0.16, 0.32))
    departure_start = float(rng.uniform(0.68, 0.88))
    side = float(rng.choice([-1.0, 1.0]))
    room = target - margin if side < 0 else width - margin - target
    approach_amplitude = min(rng.uniform(0.035, 0.09) * width, 0.72 * max(room, 1.0))
    approach_phase = np.clip(u / approach_end, 0.0, 1.0)
    approach = side * approach_amplitude * (1.0 - approach_phase**2 * (3.0 - 2.0 * approach_phase))

    oscillation_amplitude = rng.uniform(0.004, 0.018) * width
    oscillation = oscillation_amplitude * (
        0.72 * np.sin(2.0 * np.pi * u / rng.uniform(0.10, 0.24) + rng.uniform(0.0, 2.0 * np.pi))
        + 0.28 * np.sin(2.0 * np.pi * u / rng.uniform(0.035, 0.09) + rng.uniform(0.0, 2.0 * np.pi))
    )
    tracking_window = np.clip((u - 0.65 * approach_end) / max(0.35 * approach_end, 1.0e-6), 0.0, 1.0)
    oscillation *= tracking_window**2 * (3.0 - 2.0 * tracking_window)

    departure = np.zeros(n_md, dtype=np.float64)
    if rng.random() < 0.55:
        departure_side = float(rng.choice([-1.0, 1.0]))
        departure_room = target - margin if departure_side < 0 else width - margin - target
        departure_amplitude = min(rng.uniform(0.025, 0.08) * width, 0.65 * max(departure_room, 1.0))
        departure_phase = np.clip((u - departure_start) / max(1.0 - departure_start, 1.0e-6), 0.0, 1.0)
        departure = departure_side * departure_amplitude * departure_phase**2 * (3.0 - 2.0 * departure_phase)
    local_limit = 0.08 * min(target - margin, width - margin - target)
    local_variation = _short_scale_tvt_variation(rng, n_md, n_tvt, local_limit)
    return np.clip(
        target + approach + oscillation + departure + local_variation,
        margin,
        width - margin,
    ).astype(np.float32)


def _layer_exit_return_path(
    rng: np.random.Generator,
    boundary_fractions: FloatArray,
    selected_index: int,
    n_md: int,
    n_tvt: int,
) -> FloatArray:
    """Leave one layer, dwell across its boundary, then return to origin layer."""
    width = float(max(n_tvt - 1, 1))
    boundaries = np.asarray(boundary_fractions, dtype=np.float64) * width
    target = float(boundaries[selected_index])
    margin = max(1.0, 0.015 * width)
    lower_neighbor = float(boundaries[selected_index - 1]) if selected_index > 0 else margin
    upper_neighbor = float(boundaries[selected_index + 1]) if selected_index + 1 < len(boundaries) else width - margin
    u = np.linspace(0.0, 1.0, n_md)
    origin_side = float(rng.choice([-1.0, 1.0]))
    origin_room = target - lower_neighbor if origin_side < 0 else upper_neighbor - target
    outside_room = upper_neighbor - target if origin_side < 0 else target - lower_neighbor
    inside_distance = min(rng.uniform(0.025, 0.07) * width, 0.42 * max(origin_room, 1.0))
    outside_distance = min(rng.uniform(0.025, 0.08) * width, 0.42 * max(outside_room, 1.0))

    exit_start = float(rng.uniform(0.12, 0.25))
    exit_end = exit_start + float(rng.uniform(0.10, 0.18))
    return_start = float(rng.uniform(max(exit_end + 0.18, 0.55), 0.72))
    return_end = min(0.92, return_start + float(rng.uniform(0.10, 0.18)))

    exit_phase = np.clip((u - exit_start) / max(exit_end - exit_start, 1.0e-6), 0.0, 1.0)
    return_phase = np.clip((u - return_start) / max(return_end - return_start, 1.0e-6), 0.0, 1.0)
    exit_weight = exit_phase**2 * (3.0 - 2.0 * exit_phase)
    return_weight = return_phase**2 * (3.0 - 2.0 * return_phase)
    excursion = exit_weight * (1.0 - return_weight)
    path = target + origin_side * inside_distance - origin_side * (inside_distance + outside_distance) * excursion

    oscillation_amplitude = min(
        rng.uniform(0.002, 0.006) * width,
        0.12 * min(origin_room, outside_room),
    )
    oscillation = oscillation_amplitude * (
        0.72 * np.sin(
            2.0 * np.pi * u / rng.uniform(0.055, 0.12)
            + rng.uniform(0.0, 2.0 * np.pi)
        )
        + 0.28 * np.sin(
            2.0 * np.pi * u / rng.uniform(0.015, 0.035)
            + rng.uniform(0.0, 2.0 * np.pi)
        )
    )
    # Oscillation vanishes around both crossings so each boundary is crossed
    # exactly once on exit and once on return.
    away_from_crossings = np.minimum(np.abs(u - 0.5 * (exit_start + exit_end)), np.abs(u - 0.5 * (return_start + return_end)))
    oscillation *= np.clip(away_from_crossings / 0.06, 0.0, 1.0)
    return np.clip(path + oscillation, margin, width - margin).astype(np.float32)


def render_scenario(
    bank: ScenarioBank,
    scenario_index: int,
    typewell_gr: FloatArray,
    n_md: int,
    augmentation_seed: int,
) -> dict[str, np.ndarray]:
    """Render one bank record into a supervised 1D training example."""
    bank.validate()
    index = int(scenario_index) % len(bank)
    rng = np.random.default_rng(int(augmentation_seed))
    typewell = np.asarray(typewell_gr, dtype=np.float32).copy()
    n_tvt = len(typewell)
    family_id = int(bank.family_id[index])
    family = FAMILY_NAMES[family_id]
    if family == "ambiguous" and n_tvt >= 48:
        width = int(rng.integers(max(12, n_tvt // 12), max(16, n_tvt // 5)))
        source = int(rng.integers(2, max(3, n_tvt // 2 - width)))
        target = int(rng.integers(max(n_tvt // 2, source + width), n_tvt - width - 1))
        typewell[target : target + width] = 0.96 * typewell[source : source + width] + 0.03

    md = np.linspace(0.0, float(bank.md_length_ft[index]), n_md, dtype=np.float64)
    velocity = np.interp(
        np.linspace(0.0, 1.0, n_md),
        np.linspace(0.0, 1.0, bank.velocity_knots.shape[1]),
        bank.velocity_knots[index],
    )
    tvt_step = float(bank.tvt_span_ft[index]) / max(n_tvt - 1, 1)
    increments = 0.5 * (velocity[1:] + velocity[:-1]) * np.diff(md) / max(tvt_step, 1.0e-6)
    n_layers = int(bank.layer_count[index])
    boundaries = bank.layer_boundaries[index, : max(0, n_layers - 1)]
    cumulative = np.r_[0.0, np.cumsum(increments)]
    if family == "boundary":
        selected_boundary = float(rng.choice(boundaries))
        path = _boundary_tracking_path(rng, selected_boundary, n_md, n_tvt)
    elif family == "layer_crossing":
        selected_boundary = float(rng.choice(boundaries))
        crossing_index = int(rng.integers(max(1, n_md // 5), max(2, 4 * n_md // 5)))
        path = _place_crossing_at_boundary(cumulative, selected_boundary, crossing_index, n_tvt)
        path = _add_supported_short_variation(path, rng, n_tvt, fixed_index=crossing_index)
    elif family == "layer_exit_return":
        selected_index = int(rng.integers(0, len(boundaries)))
        path = _layer_exit_return_path(rng, boundaries, selected_index, n_md, n_tvt)
    else:
        path = _place_path_in_support(cumulative, float(bank.initial_fraction[index]), n_tvt)
        amplitude_scale = {
            "stable": 0.25,
            "realistic": 0.40,
            "oscillating": 0.35,
            "mixed": 0.40,
            "ambiguous": 0.55,
        }.get(family, 1.0)
        path = _add_supported_short_variation(path, rng, n_tvt, amplitude_scale=amplitude_scale)
    width = float(max(n_tvt - 1, 1))
    clean = np.interp(path, np.arange(n_tvt), typewell).astype(np.float32)

    layer_index = np.searchsorted(boundaries, path / width, side="right")
    gains = bank.layer_gain[index, :n_layers][layer_index]
    offsets = bank.layer_offset[index, :n_layers][layer_index]
    warp_bins = bank.layer_warp_ft[index, :n_layers][layer_index] / max(tvt_step, 1.0e-6)
    transition_sigma = max(1.0, 0.008 * n_md)
    gains = _gaussian_filter(gains.astype(np.float32), transition_sigma)
    offsets = _gaussian_filter(offsets.astype(np.float32), transition_sigma)
    warp_bins = _gaussian_filter(warp_bins.astype(np.float32), transition_sigma)
    warped = np.interp(np.clip(path + warp_bins, 0, n_tvt - 1), np.arange(n_tvt), typewell).astype(np.float32)
    latent = gains * warped + offsets

    md_step = float(bank.md_length_ft[index]) / max(n_md - 1, 1)
    tool_sigma_samples = float(bank.tool_sigma_ft[index]) / max(md_step, 1.0e-6)
    observed = _gaussian_filter(latent.astype(np.float32), tool_sigma_samples)
    correlation_samples = float(bank.noise_correlation_ft[index]) / max(md_step, 1.0e-6)
    rho = float(np.exp(-1.0 / max(correlation_samples, 1.0)))
    observed = (
        float(bank.gain[index]) * observed
        + float(bank.offset[index])
        + _colored_noise(rng, n_md, rho, float(bank.noise_sigma[index]))
        + _colored_noise(rng, n_md, min(0.999, rho + 0.02), float(bank.drift_sigma[index]))
    )
    if rng.random() < float(bank.gap_probability[index]) and n_md >= 16:
        gap_width = int(rng.integers(max(3, n_md // 100), max(4, n_md // 25)))
        start = int(rng.integers(0, max(1, n_md - gap_width)))
        keep = np.ones(n_md, dtype=bool)
        keep[start : start + gap_width] = False
        observed = np.interp(np.arange(n_md), np.flatnonzero(keep), observed[keep])

    # Normalize only the observed domain; the typewell and clean target retain
    # their common scale so the differentiable readout remains meaningful.
    median = float(np.median(observed))
    mad = float(np.median(np.abs(observed - median)))
    scale = max(1.4826 * mad, float(np.std(observed)), 1.0e-6)
    observed = ((observed - median) / scale).astype(np.float32)
    boundary_mask = np.zeros(n_md, dtype=np.float32)
    boundary_distance = np.min(
        np.abs(path[:, None] - boundaries[None, :] * width),
        axis=1,
    )
    boundary_mask[boundary_distance <= max(1.0, 0.015 * width)] = 1.0
    return {
        "typewell_gr": typewell.astype(np.float32),
        "horizontal_gr": observed,
        "clean_gr": clean,
        "path": path,
        "boundary_mask": boundary_mask,
        "family_id": np.asarray(family_id, dtype=np.int64),
        "scenario_id": np.asarray(index, dtype=np.int64),
        "mcmc_sampled": np.asarray(int(bank.mcmc_sampled[index]), dtype=np.int64),
    }


def render_scenario_window(
    bank: ScenarioBank,
    scenario_index: int,
    typewell_gr: FloatArray,
    n_md: int,
    augmentation_seed: int,
    render_step_ft: float = 1.0,
    window_length_ft: float = 768.0,
) -> dict[str, np.ndarray]:
    """Render at physical resolution, then extract an anti-aliased MD window."""
    if n_md < 8 or render_step_ft <= 0.0 or window_length_ft <= 0.0:
        raise ValueError("invalid high-resolution window configuration")
    index = int(scenario_index) % len(bank)
    md_length = float(bank.md_length_ft[index])
    full_size = max(n_md, int(np.ceil(md_length / float(render_step_ft))) + 1)
    rendered = render_scenario(
        bank,
        index,
        typewell_gr,
        n_md=full_size,
        augmentation_seed=augmentation_seed,
    )
    full_md = np.linspace(0.0, md_length, full_size, dtype=np.float64)
    span = min(float(window_length_ft), md_length)
    rng = np.random.default_rng(int(augmentation_seed) ^ 0x5DEECE66D)
    family = FAMILY_NAMES[int(rendered["family_id"])]
    event_indices = np.flatnonzero(rendered["boundary_mask"] > 0.5)
    event_families = {"boundary", "layer_crossing", "layer_exit_return", "composed"}
    if family in event_families and len(event_indices):
        center = float(full_md[int(rng.choice(event_indices))])
        center += float(rng.uniform(-0.15, 0.15) * span)
        start = float(np.clip(center - 0.5 * span, 0.0, max(md_length - span, 0.0)))
    else:
        start = float(rng.uniform(0.0, max(md_length - span, 0.0))) if md_length > span else 0.0
    target_md = np.linspace(start, start + span, n_md, dtype=np.float64)
    target_step = span / max(n_md - 1, 1)
    source_step = md_length / max(full_size - 1, 1)
    anti_alias_sigma = max(0.5, 0.45 * target_step / max(source_step, 1.0e-6))
    filtered_observed = _gaussian_filter(rendered["horizontal_gr"], anti_alias_sigma)
    path = np.interp(target_md, full_md, rendered["path"]).astype(np.float32)
    typewell = rendered["typewell_gr"].astype(np.float32)
    clean = np.interp(path, np.arange(len(typewell)), typewell).astype(np.float32)
    observed = np.interp(target_md, full_md, filtered_observed).astype(np.float32)
    boundary = np.interp(target_md, full_md, rendered["boundary_mask"]).astype(np.float32)
    return {
        **rendered,
        "typewell_gr": typewell,
        "horizontal_gr": observed,
        "clean_gr": clean,
        "path": path,
        "boundary_mask": (boundary >= 0.5).astype(np.float32),
        "md_start_ft": np.asarray(start, dtype=np.float32),
        "md_end_ft": np.asarray(start + span, dtype=np.float32),
        "md_step_ft": np.asarray(target_step, dtype=np.float32),
        "render_step_ft": np.asarray(source_step, dtype=np.float32),
    }


__all__ = [
    "DEFAULT_FAMILY_WEIGHTS",
    "FAMILY_NAMES",
    "FAMILY_TO_ID",
    "ScenarioBank",
    "generate_scenario_bank",
    "load_scenario_bank",
    "render_scenario",
    "render_scenario_window",
    "save_scenario_bank",
]
