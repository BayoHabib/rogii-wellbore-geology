"""Anchor baselines for TVT path prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .config import CFG


def _last_known_index(known_mask: np.ndarray) -> int:
    idx = np.flatnonzero(known_mask)
    if len(idx) == 0:
        raise ValueError("known_mask has no known TVT rows")
    return int(idx[-1])


def _known_tvt(df: pd.DataFrame) -> np.ndarray:
    if "TVT_input" in df.columns:
        tvt = df["TVT_input"].to_numpy(float).copy()
        if "TVT" in df.columns:
            missing = ~np.isfinite(tvt)
            tvt[missing] = df["TVT"].to_numpy(float)[missing]
        return tvt
    return df["TVT"].to_numpy(float)


def build_anchor_const(df: pd.DataFrame, known_mask: np.ndarray) -> np.ndarray:
    """Constant continuation from last known TVT."""

    tvt = _known_tvt(df)
    last = _last_known_index(known_mask)
    return np.full(len(df), float(tvt[last]), dtype=float)


def estimate_local_slope(
    md: np.ndarray,
    tvt: np.ndarray,
    known_mask: np.ndarray,
    window: int,
) -> float:
    """Estimate robust local TVT/MD slope from the last known rows."""

    idx = np.flatnonzero(known_mask & np.isfinite(md) & np.isfinite(tvt))
    if len(idx) < 2:
        return 0.0
    idx = idx[-int(window) :]
    if len(idx) < 2 or np.nanstd(md[idx]) <= 1e-9:
        return 0.0
    x = md[idx].reshape(-1, 1)
    y = tvt[idx]
    return float(LinearRegression().fit(x, y).coef_[0])


def build_anchor_slope(
    df: pd.DataFrame,
    known_mask: np.ndarray,
    window: int,
) -> np.ndarray:
    """Extrapolate TVT from the last known point using a local slope."""

    md = df["MD"].to_numpy(float)
    tvt = _known_tvt(df)
    last = _last_known_index(known_mask)
    slope = estimate_local_slope(md, tvt, known_mask, window)
    return float(tvt[last]) + slope * (md - float(md[last]))


def build_anchor_z_follow(df: pd.DataFrame, known_mask: np.ndarray) -> np.ndarray:
    """Hold structural datum TVT+Z constant: TVT_i = TVT_last - (Z_i-Z_last)."""

    tvt = _known_tvt(df)
    z = df["Z"].to_numpy(float)
    last = _last_known_index(known_mask)
    return float(tvt[last]) - (z - float(z[last]))


def estimate_surface_offset(
    df: pd.DataFrame,
    known_mask: np.ndarray,
    surface_col: str,
) -> float:
    """Estimate C_w = median(TVT + Z - surface) from known rows."""

    tvt = _known_tvt(df)
    z = df["Z"].to_numpy(float)
    surface = df[surface_col].to_numpy(float)
    valid = known_mask & np.isfinite(tvt) & np.isfinite(z) & np.isfinite(surface)
    if not valid.any():
        return float("nan")
    return float(np.nanmedian(tvt[valid] + z[valid] - surface[valid]))


def build_surface_anchor(
    df: pd.DataFrame,
    known_mask: np.ndarray,
    surface_col: str,
) -> np.ndarray:
    """Predict TVT from one surface and the known-section offset."""

    c_w = estimate_surface_offset(df, known_mask, surface_col)
    if not np.isfinite(c_w):
        return np.full(len(df), np.nan, dtype=float)
    return df[surface_col].to_numpy(float) - df["Z"].to_numpy(float) + c_w


def build_all_anchors(df: pd.DataFrame, known_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Build all mandatory anchors available for a horizontal well."""

    anchors: dict[str, np.ndarray] = {
        "anchor_const": build_anchor_const(df, known_mask),
        "anchor_slope_25": build_anchor_slope(df, known_mask, 25),
        "anchor_slope_50": build_anchor_slope(df, known_mask, 50),
        "anchor_slope_100": build_anchor_slope(df, known_mask, 100),
        "anchor_slope_200": build_anchor_slope(df, known_mask, 200),
        "anchor_z_follow": build_anchor_z_follow(df, known_mask),
    }
    for col in CFG.SURFACE_COLS:
        if col in df.columns and "Z" in df.columns:
            anchors[f"anchor_surface_{col}"] = build_surface_anchor(df, known_mask, col)
    return anchors

