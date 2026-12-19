"""Vectorized GR horizontal/typewell scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def interpolate_nans(values: np.ndarray) -> np.ndarray:
    """Linearly fill NaNs; fallback to zeros if the whole signal is missing."""

    x = np.asarray(values, dtype=float)
    out = x.copy()
    idx = np.arange(len(out))
    good = np.isfinite(out)
    if good.all():
        return out
    if not good.any():
        return np.zeros_like(out, dtype=float)
    out[~good] = np.interp(idx[~good], idx[good], out[good])
    return out


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation robust to NaNs, constants, and short windows."""

    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    m = np.isfinite(aa) & np.isfinite(bb)
    if m.sum() < 3:
        return 0.0
    aa = aa[m] - np.mean(aa[m])
    bb = bb[m] - np.mean(bb[m])
    den = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    if den <= 1e-12:
        return 0.0
    return float(np.sum(aa * bb) / den)


def extract_centered_window(arr: np.ndarray, center: int, radius: int) -> np.ndarray:
    """Extract a clipped centered window."""

    x = np.asarray(arr)
    left = max(0, int(center) - int(radius))
    right = min(len(x), int(center) + int(radius) + 1)
    return x[left:right]


def resample_window_to_length(window: np.ndarray, target_len: int) -> np.ndarray:
    """Resample a one-dimensional window to a fixed length."""

    w = interpolate_nans(np.asarray(window, dtype=float))
    if len(w) == 0:
        return np.zeros(int(target_len), dtype=float)
    if len(w) == int(target_len):
        return w.astype(float)
    old = np.linspace(0.0, 1.0, len(w))
    new = np.linspace(0.0, 1.0, int(target_len))
    return np.interp(new, old, w).astype(float)


def make_centered_window_matrix(
    values: np.ndarray,
    radius: int,
    target_len: int,
) -> np.ndarray:
    """Return clipped, resampled centered windows for every row.

    This is vectorized by sampling offsets around every center and clipping at
    boundaries. NaNs are interpolated once before window extraction.
    """

    x = interpolate_nans(np.asarray(values, dtype=float))
    n = len(x)
    if n == 0:
        return np.empty((0, int(target_len)), dtype=np.float32)

    offsets = np.linspace(-float(radius), float(radius), int(target_len))
    centers = np.arange(n, dtype=float)[:, None]
    pos = np.clip(centers + offsets[None, :], 0.0, float(n - 1))

    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    alpha = (pos - lo).astype(np.float32)
    mat = (1.0 - alpha) * x[lo] + alpha * x[hi]
    return mat.astype(np.float32)


def normalize_windows(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Mean-center and L2-normalize each row for Pearson dot products."""

    x = np.asarray(mat, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(x * x, axis=1, keepdims=True))
    return np.divide(x, np.maximum(norm, eps), out=np.zeros_like(x), where=norm > eps)


def compute_gr_score_matrix(
    horizontal_gr: np.ndarray,
    typewell_gr: np.ndarray,
    radius_h: int,
    radius_t: int | None = None,
    target_len: int = 101,
) -> np.ndarray:
    """Return a Pearson-like score matrix [n_horizontal, n_typewell].

    The implementation creates normalized local-window embeddings and computes
    all pairwise correlations with one matrix multiplication.
    """

    rt = int(radius_h if radius_t is None else radius_t)
    h = make_centered_window_matrix(horizontal_gr, int(radius_h), int(target_len))
    t = make_centered_window_matrix(typewell_gr, rt, int(target_len))
    hn = normalize_windows(h)
    tn = normalize_windows(t)
    return (hn @ tn.T).astype(np.float32)


def softmax_stable(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Stable row-wise softmax."""

    z = np.asarray(x, dtype=np.float32) / max(float(temperature), 1e-6)
    z = z - np.nanmax(z, axis=1, keepdims=True)
    ez = np.exp(z)
    den = np.sum(ez, axis=1, keepdims=True)
    return np.divide(ez, den, out=np.zeros_like(ez), where=den > 0)


def score_matrix_entropy(score_matrix: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    """Entropy over TVT states for each horizontal row."""

    p = softmax_stable(score_matrix, temperature=temperature)
    return -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)


def topk_tvt_modes(
    score_matrix: np.ndarray,
    tvt_grid: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k TVT values and scores for each horizontal row."""

    scores = np.asarray(score_matrix)
    kk = min(int(k), scores.shape[1])
    part = np.argpartition(scores, kth=scores.shape[1] - kk, axis=1)[:, -kk:]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(part_scores, axis=1)[:, ::-1]
    idx = np.take_along_axis(part, order, axis=1)
    top_scores = np.take_along_axis(scores, idx, axis=1)
    top_tvt = np.asarray(tvt_grid, dtype=float)[idx]
    return top_tvt, top_scores


def aliasing_flags(
    entropy: np.ndarray,
    margin: np.ndarray,
    entropy_thr: float,
    margin_thr: float,
) -> np.ndarray:
    """Flag rows with high ambiguity."""

    return (np.asarray(entropy) >= float(entropy_thr)) | (np.asarray(margin) <= float(margin_thr))


def plot_score_matrix(
    score_matrix: np.ndarray,
    md: np.ndarray,
    tvt_grid: np.ndarray,
    out_path: Path,
    title: str,
    pred_tvt: np.ndarray | None = None,
    true_tvt: np.ndarray | None = None,
    max_pixels: int = 1200,
) -> None:
    """Save a compact heatmap diagnostic."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.asarray(score_matrix)
    row_step = max(1, int(np.ceil(mat.shape[0] / max_pixels)))
    col_step = max(1, int(np.ceil(mat.shape[1] / max_pixels)))
    view = mat[::row_step, ::col_step].T
    md_view = np.asarray(md)[::row_step]
    tvt_view = np.asarray(tvt_grid)[::col_step]

    fig, ax = plt.subplots(figsize=(12, 6))
    extent = [float(md_view[0]), float(md_view[-1]), float(tvt_view[0]), float(tvt_view[-1])]
    im = ax.imshow(view, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    fig.colorbar(im, ax=ax, label="GR window score")
    if pred_tvt is not None:
        ax.plot(np.asarray(md), np.asarray(pred_tvt), color="white", lw=1.0, label="top1 GR")
    if true_tvt is not None:
        ax.plot(np.asarray(md), np.asarray(true_tvt), color="red", lw=1.0, alpha=0.8, label="true TVT")
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT grid")
    ax.set_title(title)
    if pred_tvt is not None or true_tvt is not None:
        ax.legend(loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

