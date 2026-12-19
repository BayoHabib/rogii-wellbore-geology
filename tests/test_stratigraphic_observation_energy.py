import torch

from models.stratigraphic_observation_energy import (
    StratigraphicObservationEnergy,
    StratigraphicObservationEnergyConfig,
    stratigraphic_energy_loss,
)


def test_observation_energy_scores_candidate_list_without_tvt_features() -> None:
    torch.manual_seed(7)
    model = StratigraphicObservationEnergy(
        StratigraphicObservationEnergyConfig(channels=16, dilated_blocks=2)
    )
    horizontal = torch.randn(3, 96)
    candidates = torch.randn(3, 5, 96)
    mask = torch.ones(3, 96, dtype=torch.bool)
    output = model(horizontal, candidates, mask)
    loss, metrics = stratigraphic_energy_loss(output)
    loss.backward()
    assert output["energy"].shape == (3, 5)
    assert output["local_energy"].shape == (3, 5, 96)
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["loss_listwise"])
    assert model.horizontal_encoder.stem.weight.grad is not None
    assert model.typewell_encoder.stem.weight.grad is not None


def test_observation_energy_rejects_tvt_shaped_input() -> None:
    model = StratigraphicObservationEnergy(
        StratigraphicObservationEnergyConfig(channels=16, dilated_blocks=2)
    )
    try:
        model(torch.randn(2, 2, 32), torch.randn(2, 4, 32))
    except ValueError as error:
        assert "horizontal" in str(error)
    else:
        raise AssertionError("non-GR horizontal input must be rejected")


def test_operational_loss_targets_pf_oracle_not_direct_read() -> None:
    output = {"energy": torch.tensor([[0.50, 0.60, 0.20, 0.40]], requires_grad=True)}
    errors = torch.tensor([[0.0, 8.0, 1.0, 4.0]])
    loss, metrics = stratigraphic_energy_loss(output, candidate_error_ft=errors)
    loss.backward()
    assert float(metrics["top1"]) == 1.0
    assert float(metrics["loss_direct_auxiliary"]) > 0.0
    assert output["energy"].grad is not None
