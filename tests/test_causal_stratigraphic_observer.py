import torch

from models.causal_stratigraphic_observer import (
    CausalStratigraphicObserver,
    CausalStratigraphicObserverConfig,
)


def test_causal_observer_has_no_future_signal_leakage() -> None:
    torch.manual_seed(17)
    model = CausalStratigraphicObserver(
        CausalStratigraphicObserverConfig(channels=16, blocks=2, return_lags_ft=(2, 4))
    ).eval()
    horizontal = torch.randn(2, 48)
    reads = torch.randn(2, 3, 48)
    tvt = torch.cumsum(torch.randn(2, 3, 48) * 0.1, dim=-1)
    baseline = model(horizontal, reads, tvt)["local_energy"]
    horizontal[:, 32:] = torch.randn_like(horizontal[:, 32:])
    reads[:, :, 32:] = torch.randn_like(reads[:, :, 32:])
    tvt[:, :, 32:] = torch.randn_like(tvt[:, :, 32:])
    perturbed = model(horizontal, reads, tvt)["local_energy"]
    assert torch.allclose(baseline[:, :, :32], perturbed[:, :, :32], atol=1.0e-6, rtol=1.0e-6)


def test_causal_observer_exposes_return_evidence() -> None:
    model = CausalStratigraphicObserver(
        CausalStratigraphicObserverConfig(channels=16, blocks=2, return_lags_ft=(2,))
    )
    output = model(torch.randn(1, 24), torch.randn(1, 4, 24), torch.randn(1, 4, 24))
    assert output["local_energy"].shape == (1, 4, 24)
    assert output["return_evidence"].shape == (1, 4, 24)
    assert torch.isfinite(output["local_energy"]).all()


def test_causal_observer_supports_backward_with_multiple_return_lags() -> None:
    model = CausalStratigraphicObserver(
        CausalStratigraphicObserverConfig(channels=16, blocks=2, return_lags_ft=(2, 4, 8))
    )
    output = model(torch.randn(2, 24), torch.randn(2, 3, 24), torch.randn(2, 3, 24))
    output["local_energy"].mean().backward()
    assert model.return_scale.grad is not None
