# -*- coding: ascii -*-
"""Leak-safe LOCAL information map of the horizontal GR for matching.

w(MD) in [0,1] answers, per position, "can this interval reliably pin the
GR<->typewell correspondence?" -- HIGH where the GR is distinctive and
non-repetitive, LOW where it is flat or repeats at the field spacing (the
+-k*Delta ambiguity source, per the E1 verdict).

Computed from the horizontal GR alone (+ the repeat spacing Delta): no
truth, no candidate, no bank statistics -> compatible with the pure
per-curve scorer (bank-invariant) and available at inference.

  salience(i)       : local dispersion of GR (flat interval -> ~0)
  repetitiveness(i) : local self-correlation at lag Delta (repeats -> ~1)
  w(i) = salience_norm(i) * (1 - repetitiveness_pos(i))

A distinctive, non-repeating marker (rupture, unique bed) -> w near 1; a
flat or cyclic interval -> w near 0.
"""

from __future__ import annotations

import numpy as np


def _rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    win = max(int(win) | 1, 3)
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    c = np.cumsum(np.insert(xp, 0, 0.0))
    return (c[win:] - c[:-win]) / win


def local_informativeness(md: np.ndarray, gr: np.ndarray, delta_ft: float,
                          window_ft: float = 48.0,
                          salience_floor_pct: float = 20.0) -> np.ndarray:
    """Per-position matching informativeness in [0,1] on the md grid.

    md, gr: 1-D, md strictly increasing. delta_ft: repeat spacing (ft).
    """
    md = np.asarray(md, dtype=np.float64)
    gr = np.asarray(gr, dtype=np.float64)
    n = len(gr)
    if n < 8:
        return np.ones(n, dtype=np.float32)
    finite = np.isfinite(gr)
    g = np.where(finite, gr, np.nanmedian(gr[finite]) if finite.any() else 0.0)
    step = float(np.median(np.diff(md)))
    win = max(int(round(window_ft / max(step, 1e-6))) | 1, 5)

    # --- salience: local dispersion, normalized ---
    mu = _rolling_mean(g, win)
    var = np.clip(_rolling_mean(g * g, win) - mu * mu, 0.0, None)
    sd = np.sqrt(var)
    hi = np.percentile(sd, 95.0)
    lo = np.percentile(sd, salience_floor_pct)
    salience = np.clip((sd - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    # --- repetitiveness: local self-correlation at lag Delta ---
    lag = int(round(float(delta_ft) / max(step, 1e-6)))
    lag = int(np.clip(lag, 2, max(n // 3, 3)))
    z = (g - mu) / np.clip(sd, 1e-6, None)
    zc = z - z.mean()
    prod = zc * np.roll(zc, -lag)
    prod[-lag:] = 0.0
    rep = _rolling_mean(prod, win)                 # local correlation at Delta
    rep_pos = np.clip(rep, 0.0, 1.0)               # only repetition penalizes

    w = salience * (1.0 - rep_pos)
    w = np.where(finite, w, 0.0)                   # out-of-log carries no info
    # gentle floor so no interval is fully ignored, then scale to [0,1]
    w = 0.05 + 0.95 * w
    return w.astype(np.float32)


__all__ = ["local_informativeness"]
