import torch

from models.reference_relative_curve_energy import reference_relative_curve_energy


def test_reference_is_zero_and_better_signal_has_positive_gain() -> None:
    points = 256
    axis = torch.linspace(0.0, 8.0, points)
    observed = torch.sin(axis)
    reference_signal = torch.sin(axis + 0.35)
    candidates = torch.stack([reference_signal, observed, torch.sin(axis + 0.8)])
    reference_tvt = torch.linspace(100.0, 110.0, points)
    candidate_tvt = torch.stack(
        [reference_tvt, reference_tvt + 1.0, reference_tvt + 3.0]
    )
    result = reference_relative_curve_energy(
        observed,
        candidates,
        reference_signal,
        candidate_tvt,
        reference_tvt,
        torch.full((points,), 4.0),
        sample_step_ft=1.0,
        signal_scale=1.0,
    )
    reference = int(result["reference_index"])
    assert reference == 0
    torch.testing.assert_close(result["signal_score"][reference], torch.tensor(0.0))
    torch.testing.assert_close(result["residual_lcb"][reference], torch.tensor(0.0))
    assert result["residual_gain"][1] > result["residual_gain"][0]
    assert result["structural_cost"][0] == 0.0


def test_invalid_shapes_are_rejected() -> None:
    observed = torch.zeros(16)
    try:
        reference_relative_curve_energy(
            observed,
            torch.zeros(2, 16),
            torch.zeros(16),
            torch.zeros(2, 15),
            torch.zeros(16),
            torch.ones(16),
            sample_step_ft=1.0,
            signal_scale=1.0,
        )
    except ValueError as error:
        assert "share shape" in str(error)
    else:
        raise AssertionError("shape mismatch should fail")
