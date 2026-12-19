"""Two-state HMM regime detector (stable vs unstable) from GR-only features.

The per-window discriminability of the stable/unstable regime from GR is capped
at AUC ~0.86 (an information limit: even gradient boosting on rich features,
including typewell-readability, does not beat it). But the regime is a PERSISTENT
latent state, so pooling the weak per-window evidence over the sequence lifts it
(a fixed 192 ft moving average already reaches ~0.91). This module replaces the
fixed average with a supervised two-state HMM: it learns the emission of the
per-window criterion under each regime and the transition dynamics, then returns
the forward-backward posterior P(unstable | whole GR sequence) per window.

Everything is inference-safe: features come from observed GR_h and the Typewell
amplitude only, never from the future TVT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def hf_ratio(md: np.ndarray, sig: np.ndarray) -> float:
    """High-frequency content of a GR window, normalised by its total variation."""
    step = float(np.median(np.diff(md))) if md.size > 1 else 1.0
    width = max(3, int(round(4.0 / max(step, 1.0e-6))))
    width += width % 2 == 0
    smooth = np.convolve(sig, np.ones(width) / width, mode="same")
    margin = width // 2
    valid = np.isfinite(sig) & np.isfinite(smooth)
    if margin:
        valid[:margin] = False
        valid[-margin:] = False
    if valid.sum() < 5:
        return float("nan")
    centered = sig[valid] - sig[valid].mean()
    residual = sig[valid] - smooth[valid]
    return float(np.sqrt(np.mean(residual**2)) / max(np.sqrt(np.mean(centered**2)), 1.0e-6))


def window_features(
    md: np.ndarray,
    gr: np.ndarray,
    future_mask: np.ndarray,
    typewell_std: float,
    *,
    win_ft: float = 64.0,
    stride_ft: float = 32.0,
    min_points: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window GR features over the future (blind) region.

    Returns ``(centers_md, features)`` with features = [amplitude_ratio, hf].
    Amplitude is the window GR std over the Typewell GR std. Inference-safe.
    """
    typewell_std = float(typewell_std) or 1.0
    lo_idx = np.flatnonzero(future_mask)
    centers: list[float] = []
    feats: list[tuple[float, float]] = []
    if lo_idx.size < 2:
        return np.zeros(0), np.zeros((0, 2))
    lo, hi = md[lo_idx[0]], md[lo_idx[-1]]
    start = lo
    while start + win_ft <= hi:
        m = (md >= start) & (md < start + win_ft) & future_mask
        start += stride_ft
        if m.sum() < min_points:
            continue
        g = gr[m]
        if np.isfinite(g).sum() < min_points:
            continue
        centers.append(float(md[m].mean()))
        feats.append((float(np.nanstd(g)) / typewell_std, hf_ratio(md[m], g)))
    return np.asarray(centers), np.asarray(feats, dtype=float).reshape(-1, 2)


@dataclass
class GRRegimeHMM:
    """Supervised two-state (0=stable, 1=unstable) Gaussian-emission HMM.

    The 1-D emission variable is the standardised criterion
    ``crit = z(amplitude_ratio) - z(hf)`` (higher = unstable). Emission means and
    variances, the 2x2 transition matrix and the prior are estimated by MLE from
    labelled train wells; the posterior is obtained by scaled forward-backward.
    """

    r_mean: float = 0.0
    r_std: float = 1.0
    hf_mean: float = 0.0
    hf_std: float = 1.0
    mu: np.ndarray = None  # emission means [2]
    sigma: np.ndarray = None  # emission stds [2]
    trans: np.ndarray = None  # [2,2]
    prior: np.ndarray = None  # [2]

    def _crit(self, features: np.ndarray) -> np.ndarray:
        r = (features[:, 0] - self.r_mean) / (self.r_std or 1.0)
        hf = (features[:, 1] - self.hf_mean) / (self.hf_std or 1.0)
        return r - hf

    def fit(self, features_per_well: list[np.ndarray], labels_per_well: list[np.ndarray]) -> "GRRegimeHMM":
        all_feat = np.concatenate([f for f in features_per_well if len(f)], axis=0)
        self.r_mean, self.r_std = float(all_feat[:, 0].mean()), float(all_feat[:, 0].std() or 1.0)
        self.hf_mean, self.hf_std = float(all_feat[:, 1].mean()), float(all_feat[:, 1].std() or 1.0)

        crit_all, lab_all = [], []
        trans = np.ones((2, 2))  # Laplace smoothing
        prior = np.ones(2)
        for feat, lab in zip(features_per_well, labels_per_well):
            if not len(feat):
                continue
            crit = self._crit(feat)
            crit_all.append(crit)
            lab_all.append(lab)
            labelled = np.flatnonzero(lab >= 0)
            if labelled.size:
                prior[int(lab[labelled[0]])] += 1
            for a, b in zip(labelled[:-1], labelled[1:]):
                trans[int(lab[a]), int(lab[b])] += 1
        crit_all = np.concatenate(crit_all)
        lab_all = np.concatenate(lab_all)
        self.mu = np.array([crit_all[lab_all == s].mean() for s in (0, 1)])
        self.sigma = np.array([max(crit_all[lab_all == s].std(), 1.0e-3) for s in (0, 1)])
        self.trans = trans / trans.sum(axis=1, keepdims=True)
        self.prior = prior / prior.sum()
        return self

    def _emission(self, crit: np.ndarray) -> np.ndarray:
        z = (crit[:, None] - self.mu[None, :]) / self.sigma[None, :]
        return np.exp(-0.5 * z * z) / (self.sigma[None, :] * np.sqrt(2.0 * np.pi)) + 1.0e-12

    def posterior(self, features: np.ndarray) -> np.ndarray:
        """P(unstable | whole GR sequence) per window, via scaled forward-backward."""
        if not len(features):
            return np.zeros(0)
        crit = self._crit(features)
        emis = self._emission(crit)
        n = crit.shape[0]
        alpha = np.zeros((n, 2))
        scale = np.zeros(n)
        alpha[0] = self.prior * emis[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= scale[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ self.trans) * emis[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= scale[t]
        beta = np.zeros((n, 2))
        beta[-1] = 1.0
        for t in range(n - 2, -1, -1):
            beta[t] = (self.trans @ (emis[t + 1] * beta[t + 1])) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        return gamma[:, 1]


__all__ = ["GRRegimeHMM", "window_features", "hf_ratio"]
