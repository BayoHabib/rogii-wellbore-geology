"""Cross-validation helpers for local artificial cuts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_artificial_cut_masks(
    df: pd.DataFrame,
    cut_fracs: tuple[float, ...] = (0.6, 0.7, 0.8),
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Build known/eval masks by hiding the suffix after each cut fraction."""

    n = len(df)
    out: list[tuple[float, np.ndarray, np.ndarray]] = []
    has_tvt = df["TVT"].notna().to_numpy() if "TVT" in df.columns else np.zeros(n, dtype=bool)
    for frac in cut_fracs:
        cut = int(np.floor(n * frac))
        cut = min(max(cut, 1), n)
        known_mask = np.zeros(n, dtype=bool)
        eval_mask = np.zeros(n, dtype=bool)
        known_mask[:cut] = has_tvt[:cut]
        eval_mask[cut:] = has_tvt[cut:]
        if known_mask.any() and eval_mask.any():
            out.append((float(frac), known_mask, eval_mask))
    return out

