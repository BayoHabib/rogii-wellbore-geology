"""Metrics used by the ROGII experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error with finite-value filtering."""

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((yp[mask] - yt[mask]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error with finite-value filtering."""

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(yp[mask] - yt[mask])))


def per_well_rmse(df: pd.DataFrame, y_col: str, pred_col: str) -> pd.DataFrame:
    """Compute per-well RMSE from a line-level prediction table."""

    rows = []
    for well_id, g in df.groupby("well_id", sort=True):
        rows.append(
            {
                "well_id": well_id,
                "n_rows": int(len(g)),
                "rmse": rmse(g[y_col].to_numpy(), g[pred_col].to_numpy()),
                "mae": mae(g[y_col].to_numpy(), g[pred_col].to_numpy()),
            }
        )
    return pd.DataFrame(rows)

