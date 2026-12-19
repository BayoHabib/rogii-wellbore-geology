import numpy as np
import torch

from models.inference_safe_gr_likelihood import (
    apply_visible_gr_transfer,
    fit_visible_gr_transfer,
    fit_visible_gr_transfer_gaussian_cv,
    visible_transfer_log_likelihood_ratio,
)


def test_visible_transfer_recovers_a_simple_observation_operator() -> None:
    points = 400
    axis = np.linspace(0.0, 20.0, points)
    projected = np.sin(axis) + 0.25 * np.sin(3.0 * axis)
    kernel = np.ones(7) / 7.0
    observed = 1.7 * np.convolve(projected, kernel, mode="same") + 12.0
    visible = np.arange(points) < 220
    model = fit_visible_gr_transfer(projected, observed, visible, sample_step_ft=1.0)
    fitted = apply_visible_gr_transfer(torch.tensor(projected).float(), model)[0].numpy()
    identity_error = np.mean(np.square(projected[visible] - observed[visible]))
    fitted_error = np.mean(np.square(fitted[visible] - observed[visible]))
    assert fitted_error < 0.05 * identity_error


def test_likelihood_prefers_the_signal_generated_by_the_observation_model() -> None:
    points = 320
    axis = np.linspace(0.0, 16.0, points).astype(np.float32)
    reference = np.sin(axis + 0.4)
    correct = np.sin(axis)
    observed = 1.4 * correct + 7.0
    visible = np.arange(points) < 160
    # Visible paths are known and therefore identical for all candidates.
    correct[:160] = reference[:160]
    observed[:160] = 1.4 * reference[:160] + 7.0
    model = fit_visible_gr_transfer(reference, observed, visible, sample_step_ft=1.0)
    candidates = np.stack([reference, correct, np.sin(axis + 0.9)])
    tvt_reference = np.linspace(100.0, 110.0, points).astype(np.float32)
    tvt = np.stack([tvt_reference, tvt_reference + 1.0, tvt_reference + 4.0])
    result = visible_transfer_log_likelihood_ratio(
        torch.tensor(observed),
        torch.tensor(candidates),
        torch.tensor(reference),
        160,
        model,
        torch.tensor(tvt),
        torch.tensor(tvt_reference),
        torch.full((points,), 5.0),
    )
    assert result["transfer_data_gain"][1] > result["transfer_data_gain"][0]
    torch.testing.assert_close(
        result["transfer_data_gain"][0], torch.tensor(0.0), atol=1.0e-5, rtol=0.0
    )


def test_gaussian_cv_selects_a_physical_smoothing_operator() -> None:
    points = 500
    rng = np.random.default_rng(7)
    projected = rng.normal(size=points)
    kernel = np.exp(-0.5 * np.square(np.arange(-6, 7) / 2.0))
    kernel /= kernel.sum()
    observed = 2.0 * np.convolve(projected, kernel, mode="same") + 5.0
    visible = np.arange(points) < 350
    model = fit_visible_gr_transfer_gaussian_cv(
        projected, observed, visible, sample_step_ft=1.0,
        blur_candidates_ft=(0.0, 1.0, 2.0, 4.0),
    )
    assert model.operator_name == "gaussian_cv"
    assert model.blur_ft == 2.0
    assert np.all(model.kernel >= 0.0)
