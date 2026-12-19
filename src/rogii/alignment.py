"""Explicit stratigraphic alignment utilities."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def add_anchor_prior(
    score_matrix: np.ndarray,
    tvt_grid: np.ndarray,
    anchor: np.ndarray,
    sigma_geo: float,
    gr_weight: float = 1.0,
) -> np.ndarray:
    """Add a Gaussian geological anchor prior to a GR score matrix.

    Parameters
    ----------
    score_matrix:
        GR compatibility scores, shape [n_rows, n_states].
    tvt_grid:
        TVT state values, shape [n_states].
    anchor:
        Anchor TVT per horizontal row, shape [n_rows].
    sigma_geo:
        Standard deviation of the anchor prior in ft.
    gr_weight:
        Multiplicative weight applied to GR scores.
    """

    scores = np.asarray(score_matrix, dtype=np.float32)
    grid = np.asarray(tvt_grid, dtype=np.float32)
    anc = np.asarray(anchor, dtype=np.float32)
    sigma = max(float(sigma_geo), 1e-6)
    geo = -0.5 * ((grid[None, :] - anc[:, None]) / sigma) ** 2
    return (float(gr_weight) * scores + geo).astype(np.float32)


def _allowed_state_ranges(tvt_grid: np.ndarray, max_step: float) -> tuple[np.ndarray, np.ndarray]:
    grid = np.asarray(tvt_grid, dtype=float)
    left = np.searchsorted(grid, grid - float(max_step), side="left")
    right = np.searchsorted(grid, grid + float(max_step), side="right")
    return left.astype(np.int32), right.astype(np.int32)


def viterbi_decode(
    score_matrix: np.ndarray,
    tvt_grid: np.ndarray,
    max_step: float,
    transition_penalty: float,
) -> np.ndarray:
    """Decode the best TVT path with hard max-step and jump penalty.

    This implementation avoids building a dense [S,S] transition matrix. For
    each current state it only scans previous states within `max_step`.
    """

    scores = np.asarray(score_matrix, dtype=np.float32)
    grid = np.asarray(tvt_grid, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("score_matrix must have shape [n_rows, n_states]")
    n_rows, n_states = scores.shape
    if len(grid) != n_states:
        raise ValueError("tvt_grid length must match score_matrix states")
    if n_rows == 0:
        return np.empty(0, dtype=float)

    diffs = np.diff(grid.astype(float))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    grid_step = float(np.nanmedian(diffs)) if len(diffs) else 1.0
    half_window = max(1, int(np.ceil(float(max_step) / max(grid_step, 1e-6))) + 2)
    win_size = 2 * half_window + 1

    delta = scores[0].astype(np.float32).copy()
    back = np.zeros((n_rows, n_states), dtype=np.int32)
    penalty = float(transition_penalty)
    state_idx = np.arange(n_states, dtype=np.int32)

    for i in range(1, n_rows):
        prev = delta
        prev_pad = np.pad(prev, (half_window, half_window), mode="constant", constant_values=-np.inf)
        grid_pad = np.pad(grid, (half_window, half_window), mode="edge")
        idx_pad = np.pad(state_idx, (half_window, half_window), mode="constant", constant_values=-1)

        prev_win = sliding_window_view(prev_pad, win_size)[:n_states]
        grid_win = sliding_window_view(grid_pad, win_size)[:n_states]
        idx_win = sliding_window_view(idx_pad, win_size)[:n_states]

        jump = np.abs(grid_win - grid[:, None])
        trans = prev_win - penalty * jump
        trans[(idx_win < 0) | (jump > float(max_step))] = -np.inf

        best_local = np.argmax(trans, axis=1)
        best_score = trans[np.arange(n_states), best_local]
        best_prev = idx_win[np.arange(n_states), best_local]
        best_prev = np.where(best_prev >= 0, best_prev, state_idx)
        new_delta = scores[i] + best_score.astype(np.float32)
        bp = back[i]
        bp[:] = best_prev.astype(np.int32)
        delta = new_delta

    states = np.zeros(n_rows, dtype=np.int32)
    states[-1] = int(np.argmax(delta))
    for i in range(n_rows - 1, 0, -1):
        states[i - 1] = back[i, states[i]]
    return grid[states].astype(float)


def pointwise_argmax(score_matrix: np.ndarray, tvt_grid: np.ndarray) -> np.ndarray:
    """Pointwise best TVT state without sequential constraints."""

    idx = np.asarray(score_matrix).argmax(axis=1)
    return np.asarray(tvt_grid, dtype=float)[idx]
