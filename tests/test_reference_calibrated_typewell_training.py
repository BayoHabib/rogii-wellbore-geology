from __future__ import annotations

import torch

from models.reference_calibrated_typewell_model import (
    ReferenceCalibratedTypewellConfig,
    ReferenceCalibratedTypewellModel,
)
from models.reference_calibrated_typewell_training import (
    TrainingPhase,
    build_phase_optimizer,
    compute_phase_losses,
    continuous_position_cross_entropy,
    forward_training_phase,
    symmetric_transition_loss,
)


def _model() -> ReferenceCalibratedTypewellModel:
    return ReferenceCalibratedTypewellModel(
        ReferenceCalibratedTypewellConfig(
            denoiser_channels=(8, 16, 32),
            degradation_dim=16,
            degradation_local_channels=4,
            embedding_dim=8,
            embedding_hidden=8,
            appearance_kernel_size=5,
        )
    )


def _batch(batch_size: int = 2, n_md: int = 32, n_tvt: int = 40) -> dict[str, torch.Tensor]:
    torch.manual_seed(17)
    path = torch.stack([torch.linspace(4.2, 27.7, n_md), torch.linspace(25.4, 8.1, n_md)])
    typewell = torch.randn(batch_size, n_tvt)
    lower = path.floor().long()
    upper = (lower + 1).clamp_max(n_tvt - 1)
    fraction = path - lower.float()
    clean = (1.0 - fraction) * typewell.gather(1, lower) + fraction * typewell.gather(1, upper)
    visible = torch.zeros(batch_size, n_md)
    visible[:, :8] = 1.0
    return {
        "h_gr": clean + 0.05 * torch.randn_like(clean),
        "t_gr": typewell,
        "clean_gr": clean,
        "path": path,
        "visible_mask": visible,
    }


def test_continuous_position_cross_entropy_uses_linear_two_bin_target():
    logits = torch.full((1, 1, 5), -20.0)
    logits[0, 0, 1] = torch.log(torch.tensor(0.75))
    logits[0, 0, 2] = torch.log(torch.tensor(0.25))
    loss = continuous_position_cross_entropy(logits, torch.tensor([[1.25]]))
    expected = -(0.75 * torch.log(torch.tensor(0.75)) + 0.25 * torch.log(torch.tensor(0.25)))
    torch.testing.assert_close(loss, expected, atol=1.0e-5, rtol=1.0e-5)


def test_symmetric_transition_accepts_equal_positive_and_negative_steps():
    probabilities = torch.zeros(2, 4, 12)
    probabilities[0, torch.arange(4), torch.tensor([3, 4, 5, 6])] = 1.0
    probabilities[1, torch.arange(4), torch.tensor([8, 7, 6, 5])] = 1.0
    losses = []
    for row in probabilities:
        losses.append(symmetric_transition_loss(row[None], None, 3, 1.0, 2.0, 0.1))
    torch.testing.assert_close(losses[0], losses[1], atol=1.0e-6, rtol=1.0e-6)


def test_phase_optimizer_freezes_the_expected_blocks_and_scales_joint_lr():
    model = _model()
    optimizer = build_phase_optimizer(model, TrainingPhase.MATCHER, 1.0e-3)
    assert not any(parameter.requires_grad for parameter in model.denoiser.parameters())
    assert all(parameter.requires_grad for parameter in model.horizontal_encoder.parameters())
    assert len(optimizer.param_groups) == 1

    optimizer = build_phase_optimizer(model, TrainingPhase.JOINT, 1.0e-3)
    rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert rates == {"primary": 1.0e-3, "physical": 1.0e-4}


def test_all_training_phases_produce_finite_losses_and_gradients():
    batch = _batch()
    for phase in TrainingPhase:
        model = _model().train()
        optimizer = build_phase_optimizer(model, phase, 1.0e-3)
        optimizer.zero_grad(set_to_none=True)
        output = forward_training_phase(model, batch, phase)
        losses = compute_phase_losses(output, batch, phase)
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        assert gradients and all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)


if __name__ == "__main__":
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
    print("reference-calibrated training tests passed")
