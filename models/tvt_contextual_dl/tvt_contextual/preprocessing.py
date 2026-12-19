from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from .data import WellBatch, validate_scope


DEFAULT_AMP_WINDOWS: tuple[float, ...] = (80.0, 160.0, 320.0, 640.0)


def _fill_finite(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(axis) & np.isfinite(values)
    if ok.sum() == 0:
        return np.zeros(len(axis), dtype=np.float32)
    if ok.sum() == 1:
        return np.full(len(axis), float(values[ok][0]), dtype=np.float32)
    order = np.argsort(axis[ok])
    xp = axis[ok][order]
    fp = values[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-9]
    xp = xp[keep]
    fp = fp[keep]
    return np.interp(axis, xp, fp, left=fp[0], right=fp[-1]).astype(np.float32)


def _rows_for_axis(axis: np.ndarray, width: float) -> int:
    axis = np.asarray(axis, dtype=float)
    d = np.diff(axis[np.isfinite(axis)])
    d = d[np.isfinite(d) & (d > 0)]
    step = max(float(np.nanmedian(d)), 1e-6) if len(d) else 1.0
    rows = max(3, int(round(float(width) / step)))
    if rows % 2 == 0:
        rows += 1
    return rows


def _rolling_mean(values: np.ndarray, rows: int) -> np.ndarray:
    import pandas as pd

    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return (
        pd.Series(values)
        .rolling(rows, center=True, min_periods=max(2, rows // 5))
        .mean()
        .bfill()
        .ffill()
        .to_numpy(np.float32)
    )


def _rolling_quantile(values: np.ndarray, rows: int, q: float) -> np.ndarray:
    import pandas as pd

    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return (
        pd.Series(values)
        .rolling(rows, center=True, min_periods=max(2, rows // 5))
        .quantile(float(q))
        .bfill()
        .ffill()
        .to_numpy(np.float32)
    )


def _gradient(values: np.ndarray, axis: np.ndarray) -> np.ndarray:
    if len(values) < 3:
        return np.zeros(len(values), dtype=np.float32)
    return np.gradient(values, axis).astype(np.float32)


def robust_channel_zscore(features: np.ndarray) -> np.ndarray:
    """Standardise chaque canal sans utiliser de cible TVT."""
    x = np.asarray(features, dtype=np.float32)
    med = np.nanmedian(x, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=1, keepdims=True)
    scale = np.maximum(1.4826 * mad, 1e-3)
    return ((x - med) / scale).astype(np.float32)


def gr_context_feature_names(amp_windows: Sequence[float] = DEFAULT_AMP_WINDOWS) -> list[str]:
    names = ["gr_raw", "gr_smooth"]
    for w in amp_windows:
        key = int(w)
        names += [f"amp_{key}", f"amp_slope_{key}", f"band_center_{key}"]
    return names


def build_gr_context_features(
    axis: Sequence[float],
    gr: Sequence[float],
    amp_windows: Sequence[float] = DEFAULT_AMP_WINDOWS,
    smooth_width: float = 32.0,
    q_low: float = 0.10,
    q_high: float = 0.90,
    standardize: bool = True,
) -> np.ndarray:
    """Construit les canaux GR observables: brut, lissÃ©, amplitude et centre."""
    axis_arr = np.asarray(axis, dtype=np.float32)
    gr_arr = _fill_finite(axis_arr, np.asarray(gr, dtype=np.float32))
    smooth = _rolling_mean(gr_arr, _rows_for_axis(axis_arr, smooth_width))
    channels: list[np.ndarray] = [gr_arr, smooth]
    for width in amp_windows:
        rows = _rows_for_axis(axis_arr, float(width))
        low = _rolling_quantile(smooth, rows, q_low)
        high = _rolling_quantile(smooth, rows, q_high)
        amp = high - low
        center = 0.5 * (high + low)
        channels += [amp, _gradient(amp, axis_arr), center]
    features = np.stack(channels, axis=0).astype(np.float32)
    if standardize:
        features = robust_channel_zscore(features)
    return features


def resample_typewell_uniform(
    tvt_type: Sequence[float],
    gr_type: Sequence[float],
    step: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample le typewell sur une grille TVT uniforme.

    L'interpolation linéaire évite d'inventer des oscillations entre points.
    """
    tvt = np.asarray(tvt_type, dtype=float)
    gr = np.asarray(gr_type, dtype=float)
    if tvt.ndim != 1 or gr.ndim != 1 or tvt.size != gr.size:
        raise ValueError("tvt_type et gr_type doivent être 1D et de même taille.")
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    unique_tvt, unique_indices = np.unique(tvt, return_index=True)
    gr = gr[unique_indices]
    tvt = unique_tvt
    if tvt.size < 3 or np.any(np.diff(tvt) <= 0):
        raise ValueError("Le typewell doit contenir au moins 3 TVT distincts.")

    if step is None:
        step = float(np.median(np.diff(tvt)))
    if step <= 0:
        raise ValueError("step doit être positif.")

    grid = np.arange(tvt[0], tvt[-1] + 0.5 * step, step)
    values = np.interp(grid, tvt, gr)
    return grid.astype(np.float32), values.astype(np.float32)


def build_single_well_batch(
    md: Sequence[float],
    x: Sequence[float],
    y: Sequence[float],
    z: Sequence[float],
    gr_h: Sequence[float],
    tvt_input: Sequence[float],
    anchor_index: int,
    tvt_type: Sequence[float],
    gr_type: Sequence[float],
    type_step: Optional[float] = None,
    include_gr_context_features: bool = False,
    amp_windows: Sequence[float] = DEFAULT_AMP_WINDOWS,
    gr_context_smooth_width: float = 32.0,
    gr_context_q_low: float = 0.10,
    gr_context_q_high: float = 0.90,
    device: str | torch.device = "cpu",
) -> WellBatch:
    """Construit un batch B=1 et masque strictement le futur TVT."""
    torch_device = torch.device(device)

    def _float_tensor(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values.tolist(), dtype=torch.float32, device=torch_device)

    def _bool_tensor(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values.tolist(), dtype=torch.bool, device=torch_device)

    arrays = [
        np.asarray(v, dtype=np.float32)
        for v in (md, x, y, z, gr_h, tvt_input)
    ]
    n = arrays[0].size
    if any(v.ndim != 1 or v.size != n for v in arrays):
        raise ValueError("Les séries horizontales doivent être 1D et alignées.")
    if not (0 <= anchor_index < n - 1):
        raise ValueError("anchor_index doit laisser un suffixe à prédire.")

    tvt_grid, gr_grid = resample_typewell_uniform(
        tvt_type, gr_type, step=type_step
    )
    mask = np.arange(n) <= anchor_index
    visible = np.where(mask, arrays[5], np.nan).astype(np.float32)

    gr_h_features = None
    gr_type_features = None
    if include_gr_context_features:
        gr_h_features = build_gr_context_features(
            axis=arrays[0],
            gr=arrays[4],
            amp_windows=amp_windows,
            smooth_width=gr_context_smooth_width,
            q_low=gr_context_q_low,
            q_high=gr_context_q_high,
        )
        gr_type_features = build_gr_context_features(
            axis=tvt_grid,
            gr=gr_grid,
            amp_windows=amp_windows,
            smooth_width=gr_context_smooth_width,
            q_low=gr_context_q_low,
            q_high=gr_context_q_high,
        )

    batch = WellBatch(
        md=_float_tensor(arrays[0])[None, :],
        xyz=_float_tensor(np.stack(arrays[1:4], axis=-1))[None, :, :],
        gr_h=_float_tensor(arrays[4])[None, :],
        tvt_visible=_float_tensor(visible)[None, :],
        observed_mask=_bool_tensor(mask)[None, :],
        tvt_type=_float_tensor(tvt_grid)[None, :],
        gr_type=_float_tensor(gr_grid)[None, :],
        gr_h_features=None
        if gr_h_features is None
        else _float_tensor(gr_h_features)[None, :, :],
        gr_type_features=None
        if gr_type_features is None
        else _float_tensor(gr_type_features)[None, :, :],
    )
    validate_scope(batch)
    return batch
