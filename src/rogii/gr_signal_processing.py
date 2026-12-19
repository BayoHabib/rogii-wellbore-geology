"""Signal-processing helpers for gamma-ray logs.

The functions in this module keep missingness explicit.  Continuous operators
operate on an interpolated signal, but callers should carry the original mask,
gap length and distance-to-observed arrays as reliability features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class ImputedSignal:
    raw: np.ndarray
    imputed: np.ndarray
    observed_mask: np.ndarray
    missing_mask: np.ndarray
    distance_to_observed: np.ndarray
    gap_len_at_sample: np.ndarray


def missing_run_arrays(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return start, stop-exclusive and length arrays for True runs."""

    x = np.asarray(mask, dtype=bool)
    if len(x) == 0:
        z = np.array([], dtype=int)
        return z, z, z
    padded = np.r_[False, x, False]
    change = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(change == 1)
    stops = np.flatnonzero(change == -1)
    lengths = stops - starts
    return starts.astype(int), stops.astype(int), lengths.astype(int)


def distance_to_observed(mask_missing: np.ndarray) -> np.ndarray:
    """Distance in samples to nearest observed point."""

    miss = np.asarray(mask_missing, dtype=bool)
    n = len(miss)
    obs = np.flatnonzero(~miss)
    if len(obs) == 0:
        return np.full(n, np.inf)
    idx = np.arange(n)
    right_pos = np.searchsorted(obs, idx, side="left")
    left = np.where(right_pos > 0, idx - obs[np.maximum(right_pos - 1, 0)], np.inf)
    right = np.where(right_pos < len(obs), obs[np.minimum(right_pos, len(obs) - 1)] - idx, np.inf)
    return np.minimum(left, right).astype(float)


def gap_len_at_samples(mask_missing: np.ndarray) -> np.ndarray:
    """Return the missing-run length at every missing sample, 0 at observed samples."""

    miss = np.asarray(mask_missing, dtype=bool)
    out = np.zeros(len(miss), dtype=int)
    starts, stops, lengths = missing_run_arrays(miss)
    for start, stop, length in zip(starts, stops, lengths):
        out[start:stop] = int(length)
    return out


def interpolate_internal(values: np.ndarray) -> ImputedSignal:
    """Linearly interpolate NaNs and return reliability arrays."""

    raw = np.asarray(values, dtype=float)
    observed = np.isfinite(raw)
    missing = ~observed
    imputed = raw.copy()
    idx = np.arange(len(raw))
    if observed.all():
        pass
    elif observed.any():
        imputed[missing] = np.interp(idx[missing], idx[observed], raw[observed])
    else:
        imputed[:] = 0.0
    return ImputedSignal(
        raw=raw,
        imputed=imputed.astype(float),
        observed_mask=observed,
        missing_mask=missing,
        distance_to_observed=distance_to_observed(missing),
        gap_len_at_sample=gap_len_at_samples(missing),
    )


def robust_zscore(values: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Robust median/MAD z-score."""

    x = np.asarray(values, dtype=float)
    out = np.full(len(x), np.nan, dtype=float)
    m = np.isfinite(x)
    if m.sum() < 3:
        return out
    med = float(np.nanmedian(x[m]))
    mad = float(np.nanmedian(np.abs(x[m] - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= eps:
        scale = float(np.nanstd(x[m]))
    if not np.isfinite(scale) or scale <= eps:
        return out
    out[m] = (x[m] - med) / scale
    return out


def derivative(values: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    """Finite derivative with optional coordinate array."""

    y = np.asarray(values, dtype=float)
    out = np.full(len(y), np.nan, dtype=float)
    if x is None:
        good = np.isfinite(y)
        if good.sum() < 3:
            return out
        idx = np.flatnonzero(good)
        out[idx] = np.gradient(y[idx])
        return out
    xx = np.asarray(x, dtype=float)
    good = np.isfinite(y) & np.isfinite(xx)
    if good.sum() < 3:
        return out
    idx = np.flatnonzero(good)
    out[idx] = np.gradient(y[idx], xx[idx])
    return out


def low_high_split(values: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian low-frequency component and high-frequency residual."""

    x = np.asarray(values, dtype=float)
    low = gaussian_filter1d(x, sigma=float(sigma), mode="nearest")
    return low, x - low


def multiscale_boundary_score(values: np.ndarray, sigmas: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0)) -> dict[str, np.ndarray]:
    """Return normalized multiscale first/second Gaussian derivative scores."""

    x = robust_zscore(np.asarray(values, dtype=float))
    x = np.where(np.isfinite(x), x, 0.0)
    out: dict[str, np.ndarray] = {}
    first_scores = []
    second_scores = []
    for sigma in sigmas:
        first = np.abs(gaussian_filter1d(x, sigma=float(sigma), order=1, mode="nearest"))
        second = np.abs(gaussian_filter1d(x, sigma=float(sigma), order=2, mode="nearest"))
        # Scale compensation makes scores from larger sigma less suppressed.
        first = first * sigma
        second = second * sigma * sigma
        out[f"boundary_d1_sigma_{sigma:g}"] = first
        out[f"boundary_d2_sigma_{sigma:g}"] = second
        first_scores.append(first)
        second_scores.append(second)
    out["boundary_d1_max"] = np.nanmax(np.vstack(first_scores), axis=0)
    out["boundary_d2_max"] = np.nanmax(np.vstack(second_scores), axis=0)
    return out


def rolling_mean_std(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Centered rolling mean/std using convolution."""

    x = np.asarray(values, dtype=float)
    w = int(window)
    if w <= 1:
        return x.copy(), np.zeros(len(x), dtype=float)
    kernel = np.ones(w, dtype=float)
    count = np.convolve(np.ones(len(x), dtype=float), kernel, mode="same")
    sx = np.convolve(x, kernel, mode="same")
    sx2 = np.convolve(x * x, kernel, mode="same")
    mean = sx / np.maximum(count, 1.0)
    var = sx2 / np.maximum(count, 1.0) - mean * mean
    return mean, np.sqrt(np.maximum(var, 0.0))


def spectral_band_fractions(values: np.ndarray, bands: tuple[tuple[float, float], ...] = ((0.0, 0.05), (0.05, 0.15), (0.15, 0.50))) -> dict[str, float]:
    """FFT magnitude-energy fractions over normalized frequency bands."""

    x = np.asarray(values, dtype=float)
    if len(x) < 8:
        return {f"spectral_band_{i}_frac": float("nan") for i in range(len(bands))}
    z = robust_zscore(x)
    z = np.where(np.isfinite(z), z, 0.0)
    spec = np.abs(np.fft.rfft(z)) ** 2
    freq = np.fft.rfftfreq(len(z), d=1.0)
    # Ignore DC for shape/texture fractions.
    spec[0] = 0.0
    total = float(np.sum(spec))
    out = {}
    for i, (lo, hi) in enumerate(bands):
        m = (freq >= lo) & (freq < hi)
        out[f"spectral_band_{i}_lo"] = float(lo)
        out[f"spectral_band_{i}_hi"] = float(hi)
        out[f"spectral_band_{i}_frac"] = float(np.sum(spec[m]) / total) if total > 1e-12 else float("nan")
    return out


def autocorr_lag(values: np.ndarray, lag: int) -> float:
    """Autocorrelation at a fixed lag."""

    x = np.asarray(values, dtype=float)
    l = int(lag)
    if len(x) <= l + 3:
        return float("nan")
    a = x[:-l]
    b = x[l:]
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def summarize_signal(values: np.ndarray, md: np.ndarray | None = None) -> dict[str, float]:
    """Compact signal summary for an imputed GR curve."""

    x = np.asarray(values, dtype=float)
    dz = derivative(x, md)
    low20, high20 = low_high_split(x, sigma=20.0)
    boundary = multiscale_boundary_score(x)
    out = {
        "gr_mean": float(np.nanmean(x)),
        "gr_std": float(np.nanstd(x)),
        "gr_p01": float(np.nanpercentile(x, 1)),
        "gr_p50": float(np.nanpercentile(x, 50)),
        "gr_p99": float(np.nanpercentile(x, 99)),
        "dgr_abs_p50": float(np.nanpercentile(np.abs(dz), 50)),
        "dgr_abs_p95": float(np.nanpercentile(np.abs(dz), 95)),
        "dgr_abs_p99": float(np.nanpercentile(np.abs(dz), 99)),
        "low20_std": float(np.nanstd(low20)),
        "high20_std": float(np.nanstd(high20)),
        "high20_to_total_std": float(np.nanstd(high20) / max(np.nanstd(x), 1e-9)),
        "boundary_d1_p95": float(np.nanpercentile(boundary["boundary_d1_max"], 95)),
        "boundary_d2_p95": float(np.nanpercentile(boundary["boundary_d2_max"], 95)),
        "autocorr_lag1": autocorr_lag(x, 1),
        "autocorr_lag10": autocorr_lag(x, 10),
        "autocorr_lag50": autocorr_lag(x, 50),
    }
    out.update(spectral_band_fractions(x))
    return out
