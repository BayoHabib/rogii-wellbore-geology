"""Diagnostics for GR/typewell identifiability."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .gr_scoring import aliasing_flags, score_matrix_entropy, topk_tvt_modes
from .metrics import rmse


def identifiability_arrays(
    score_matrix: np.ndarray,
    tvt_grid: np.ndarray,
    true_tvt: np.ndarray | None = None,
    anchor: np.ndarray | None = None,
    temperature: float = 0.25,
    k: int = 5,
) -> dict[str, np.ndarray]:
    """Compute row-level identifiability arrays from a score matrix."""

    top_tvt, top_scores = topk_tvt_modes(score_matrix, tvt_grid, k=k)
    entropy = score_matrix_entropy(score_matrix, temperature=temperature)
    margin = top_scores[:, 0] - top_scores[:, 1] if top_scores.shape[1] > 1 else np.full(len(entropy), np.nan)

    out: dict[str, np.ndarray] = {
        "top_tvt": top_tvt,
        "top_scores": top_scores,
        "entropy": entropy,
        "margin": margin,
    }
    if true_tvt is not None:
        out["distance_top1_to_true"] = np.abs(top_tvt[:, 0] - np.asarray(true_tvt, dtype=float))
    if anchor is not None:
        out["distance_top1_to_anchor"] = np.abs(top_tvt[:, 0] - np.asarray(anchor, dtype=float))
    return out


def summarize_identifiability(
    score_matrix: np.ndarray,
    tvt_grid: np.ndarray,
    anchor: np.ndarray,
    true_tvt: np.ndarray,
    viterbi_tvt: np.ndarray,
    temperature: float = 0.25,
    entropy_thr_quantile: float = 0.75,
    margin_thr_quantile: float = 0.25,
) -> dict:
    """Summarize identifiability diagnostics for one well/cut/config."""

    arrays = identifiability_arrays(
        score_matrix,
        tvt_grid=tvt_grid,
        true_tvt=true_tvt,
        anchor=anchor,
        temperature=temperature,
        k=5,
    )
    entropy = arrays["entropy"]
    margin = arrays["margin"]
    entropy_thr = float(np.nanquantile(entropy, entropy_thr_quantile))
    margin_thr = float(np.nanquantile(margin, margin_thr_quantile))
    flags = aliasing_flags(entropy, margin, entropy_thr=entropy_thr, margin_thr=margin_thr)

    top1 = arrays["top_tvt"][:, 0]
    anchor_rmse = rmse(true_tvt, anchor)
    viterbi_rmse = rmse(true_tvt, viterbi_tvt)
    top1_rmse = rmse(true_tvt, top1)

    return {
        "anchor_rmse": anchor_rmse,
        "viterbi_rmse": viterbi_rmse,
        "top1_rmse": top1_rmse,
        "mean_entropy": float(np.nanmean(entropy)),
        "median_entropy": float(np.nanmedian(entropy)),
        "mean_margin": float(np.nanmean(margin)),
        "median_margin": float(np.nanmedian(margin)),
        "entropy_thr": entropy_thr,
        "margin_thr": margin_thr,
        "aliasing_rate": float(np.nanmean(flags)),
        "top1_mae_to_true": float(np.nanmean(arrays["distance_top1_to_true"])),
        "top1_median_abs_to_true": float(np.nanmedian(arrays["distance_top1_to_true"])),
        "top1_p90_abs_to_true": float(np.nanpercentile(arrays["distance_top1_to_true"], 90)),
        "top1_mae_to_anchor": float(np.nanmean(arrays["distance_top1_to_anchor"])),
        "viterbi_beats_anchor": bool(viterbi_rmse < anchor_rmse),
        "viterbi_gain_vs_anchor": float(anchor_rmse - viterbi_rmse),
    }


def plot_identifiability(
    md: np.ndarray,
    true_tvt: np.ndarray,
    anchor: np.ndarray,
    viterbi_tvt: np.ndarray,
    top_tvt: np.ndarray,
    entropy: np.ndarray,
    margin: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    """Save path + ambiguity diagnostics for one well."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax = axes[0]
    ax.plot(md, true_tvt, color="black", lw=1.2, label="true TVT")
    ax.plot(md, anchor, color="tab:blue", lw=1.0, label="anchor")
    ax.plot(md, viterbi_tvt, color="tab:orange", lw=1.0, label="viterbi")
    ax.scatter(md[:: max(1, len(md) // 300)], top_tvt[:: max(1, len(md) // 300), 0], s=4, color="tab:green", alpha=0.4, label="GR top1")
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")
    ax.set_title(title)

    axes[1].plot(md, entropy, color="tab:red", lw=1.0)
    axes[1].set_ylabel("entropy")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(md, margin, color="tab:purple", lw=1.0)
    axes[2].set_ylabel("top1-top2 margin")
    axes[2].set_xlabel("MD")
    axes[2].grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

