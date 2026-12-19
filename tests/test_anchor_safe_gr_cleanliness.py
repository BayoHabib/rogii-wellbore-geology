import numpy as np

from experiments.audit_anchor_safe_gr_cleanliness import (
    copy_metrics,
    spectral_entropy,
    typewell_digest,
)


def test_copy_metrics_detect_repeated_visible_motif():
    x = np.linspace(0.0, 8.0 * np.pi, 512, dtype=np.float64)
    visible = np.sin(x[:256]) + 0.2 * np.cos(3.0 * x[:256])
    signal = np.concatenate([visible, visible])
    metrics = copy_metrics(signal, 255, 41, 10, 32, 32)
    assert metrics["copy_direct_corr_median"] > 0.95
    assert metrics["copy_coverage_corr_0p9"] > 0.90


def test_spectral_entropy_separates_tone_from_white_noise():
    generator = np.random.default_rng(7)
    x = np.linspace(0.0, 20.0 * np.pi, 1024)
    assert spectral_entropy(np.sin(x)) < spectral_entropy(generator.normal(size=1024))


def test_typewell_digest_is_content_sensitive_and_deterministic():
    tvt = np.arange(10, dtype=np.float32)
    gr = np.sin(tvt)
    assert typewell_digest(tvt, gr) == typewell_digest(tvt.copy(), gr.copy())
    changed = gr.copy()
    changed[3] += 0.01
    assert typewell_digest(tvt, gr) != typewell_digest(tvt, changed)
