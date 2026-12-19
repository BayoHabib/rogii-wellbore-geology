from __future__ import annotations

import numpy as np

from models.topk_trajectory_regression import (
    TopKTrajectoryRegressionConfig,
    fit_topk_trajectory,
    linear_spline_basis,
)


def test_linear_spline_basis_is_partition_of_unity() -> None:
    md = np.linspace(1000.0, 2000.0, 101)
    basis = linear_spline_basis(md, 12)
    assert basis.shape == (101, 12)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(basis[0], np.eye(12)[0], atol=1.0e-12)
    np.testing.assert_allclose(basis[-1], np.eye(12)[-1], atol=1.0e-12)


def test_em_regression_selects_visible_continuous_branch() -> None:
    rng = np.random.default_rng(7)
    n_samples = 240
    md = np.linspace(0.0, 2400.0, n_samples)
    true = 100.0 + 3.0 * np.sin(np.linspace(0.0, 3.0 * np.pi, n_samples))
    parallel = true + 24.0
    candidates = np.stack(
        [
            parallel + rng.normal(0.0, 0.3, n_samples),
            true + rng.normal(0.0, 0.3, n_samples),
            true - 18.0 + rng.normal(0.0, 0.5, n_samples),
        ],
        axis=1,
    )
    logits = np.tile(np.array([0.0, -0.08, -1.5]), (n_samples, 1))
    visible = np.zeros(n_samples, dtype=bool)
    visible[:24] = True
    logits[visible, 0] = -3.0
    logits[visible, 1] = 0.0
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    expected = np.sum(probability * candidates, axis=1)

    result = fit_topk_trajectory(
        md,
        candidates,
        logits,
        visible,
        true,
        TopKTrajectoryRegressionConfig(
            n_controls=40,
            sigma_ft=2.0,
            smoothness=20.0,
            curvature_delta_ft=1.0,
            iterations=15,
        ),
    )

    future = ~visible
    expected_rmse = float(np.sqrt(np.mean((expected[future] - true[future]) ** 2)))
    regression_rmse = float(np.sqrt(np.mean((result.path[future] - true[future]) ** 2)))
    assert regression_rmse < 1.0
    assert regression_rmse < expected_rmse * 0.2

