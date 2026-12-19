from __future__ import annotations

import torch

from models.reference_calibrated_typewell_model import (
    ReferenceCalibratedTypewellConfig,
    ReferenceCalibratedTypewellModel,
    sample_typewell,
)


def _model() -> ReferenceCalibratedTypewellModel:
    torch.manual_seed(7)
    return ReferenceCalibratedTypewellModel(
        ReferenceCalibratedTypewellConfig(
            denoiser_channels=(8, 16, 32),
            degradation_dim=16,
            degradation_local_channels=4,
            embedding_dim=8,
            embedding_hidden=8,
            appearance_kernel_size=5,
            visible_sigma_bins=0.75,
        )
    )


def _inputs(batch: int = 2, n_md: int = 48, n_tvt: int = 64):
    torch.manual_seed(11)
    horizontal = torch.randn(batch, 1, n_md)
    typewell = torch.randn(batch, 1, n_tvt)
    visible_mask = torch.zeros(batch, n_md)
    visible_mask[:, :8] = 1.0
    visible_position = torch.zeros(batch, n_md)
    visible_position[:, :8] = torch.linspace(2.0, 7.0, 8)
    return horizontal, typewell, visible_position, visible_mask


def test_sample_typewell_is_linear_and_differentiable():
    typewell = torch.tensor([[[0.0, 2.0, 6.0, 12.0]]], requires_grad=True)
    position = torch.tensor([[0.5, 1.5, 2.25]], requires_grad=True)
    sampled = sample_typewell(typewell, position)
    torch.testing.assert_close(sampled, torch.tensor([[[1.0, 4.0, 7.5]]]))
    sampled.sum().backward()
    assert typewell.grad is not None and torch.isfinite(typewell.grad).all()
    assert position.grad is not None and torch.isfinite(position.grad).all()


def test_model_outputs_have_expected_shapes_and_physical_constraints():
    model = _model().eval()
    horizontal, typewell, visible_position, visible_mask = _inputs()
    with torch.no_grad():
        output = model(horizontal, typewell, visible_position, visible_mask)
    assert output["denoised_gr"].shape == horizontal.shape
    assert output["denoising_log_variance"].shape == horizontal.shape
    assert output["position_logits"].shape == (2, 48, 64)
    assert output["canonical_readout"].shape == horizontal.shape
    assert output["reconstructed_observation"].shape == horizontal.shape
    torch.testing.assert_close(
        output["position_probabilities"].sum(dim=-1),
        torch.ones(2, 48),
        atol=1.0e-5,
        rtol=1.0e-5,
    )
    assert torch.all(output["appearance_kernel"] > 0)
    torch.testing.assert_close(
        output["appearance_kernel"].sum(dim=-1),
        torch.ones(2),
        atol=1.0e-6,
        rtol=1.0e-6,
    )
    assert torch.isfinite(output["position_entropy"]).all()
    assert torch.isfinite(output["position_variance"]).all()


def test_denoiser_is_near_identity_at_initialization():
    model = _model().eval()
    horizontal, typewell, visible_position, visible_mask = _inputs()
    with torch.no_grad():
        denoised = model(horizontal, typewell, visible_position, visible_mask)["denoised_gr"]
    assert torch.sqrt(torch.mean((denoised - horizontal).square())) < 0.02


def test_future_typewell_changes_do_not_leak_into_denoiser():
    model = _model().eval()
    horizontal, typewell, visible_position, visible_mask = _inputs()
    changed = typewell.clone()
    changed[:, :, 16:] += 50.0 * torch.randn_like(changed[:, :, 16:])
    with torch.no_grad():
        original_clean = model(horizontal, typewell, visible_position, visible_mask)["denoised_gr"]
        changed_clean = model(horizontal, changed, visible_position, visible_mask)["denoised_gr"]
    torch.testing.assert_close(original_clean, changed_clean, atol=1.0e-6, rtol=1.0e-6)


def test_future_horizontal_changes_do_not_change_visible_degradation_code():
    model = _model().eval()
    horizontal, typewell, visible_position, visible_mask = _inputs()
    changed = horizontal.clone()
    changed[:, :, 8:] += 25.0 * torch.randn_like(changed[:, :, 8:])
    with torch.no_grad():
        original = model(horizontal, typewell, visible_position, visible_mask)
        perturbed = model(changed, typewell, visible_position, visible_mask)
    torch.testing.assert_close(
        original["degradation_global"],
        perturbed["degradation_global"],
        atol=1.0e-6,
        rtol=1.0e-6,
    )
    torch.testing.assert_close(
        original["degradation_local"],
        perturbed["degradation_local"],
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_visible_rows_are_centered_on_known_positions():
    model = _model().eval()
    horizontal, typewell, visible_position, visible_mask = _inputs()
    with torch.no_grad():
        output = model(horizontal, typewell, visible_position, visible_mask)
    visible_argmax = output["position_logits"][:, :8].argmax(dim=-1)
    expected = visible_position[:, :8].round().long()
    torch.testing.assert_close(visible_argmax, expected)


def test_joint_model_backpropagates_through_all_major_branches():
    model = _model().train()
    horizontal, typewell, visible_position, visible_mask = _inputs()
    output = model(horizontal, typewell, visible_position, visible_mask)
    loss = (
        output["denoised_gr"].square().mean()
        + 0.1 * output["denoising_log_variance"].square().mean()
        + output["position_logits"][:, 8:].square().mean()
        + output["reconstructed_observation"].square().mean()
    )
    loss.backward()
    branches = {
        "degradation": model.degradation_encoder,
        "denoiser": model.denoiser,
        "horizontal_encoder": model.horizontal_encoder,
        "typewell_encoder": model.typewell_encoder,
        "appearance": model.appearance_model,
    }
    for name, branch in branches.items():
        gradients = [parameter.grad for parameter in branch.parameters() if parameter.grad is not None]
        assert gradients, f"no gradients for {name}"
        assert all(torch.isfinite(gradient).all() for gradient in gradients)


if __name__ == "__main__":
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
    print("reference-calibrated typewell model tests passed")
