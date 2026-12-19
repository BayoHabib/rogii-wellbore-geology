import torch

from models.ordered_event_curve_energy import ordered_event_curve_energy


def test_ordered_event_score_prefers_same_ordered_signal() -> None:
    x = torch.linspace(0.0, 12.0, 256)
    observed = torch.sin(x) + 0.15 * torch.sin(3.0 * x)
    reference = torch.sin(x + 0.35)
    candidates = torch.stack([reference, observed, torch.sin(x + 1.0)])
    result = ordered_event_curve_energy(observed, candidates, reference, 1.0)
    assert int(result["reference_index"]) == 0
    assert result["event_score"][1] > result["event_score"][0]


def test_ordered_event_shapes_are_checked() -> None:
    try:
        ordered_event_curve_energy(torch.zeros(16), torch.zeros(2, 15), torch.zeros(16), 1.0)
    except ValueError as error:
        assert "share" in str(error)
    else:
        raise AssertionError("shape mismatch should fail")
