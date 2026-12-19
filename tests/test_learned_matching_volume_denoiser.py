from __future__ import annotations

import torch

from models.learned_matching_volume_denoiser import (
    GroupedCorrelationVolume,
    LearnedMatchingVolumeDenoiser,
    LearnedVolumeDenoiserConfig,
    VolumeDenoiserLossConfig,
    volume_denoiser_objective,
)
from models.typewell_matching_image import build_matching_image_torch


def _signals(batch: int = 2, n_md: int = 32, n_tvt: int = 40):
    tvt_axis = torch.linspace(0.0, 5.0, n_tvt)
    typewell = torch.stack(
        [torch.sin(tvt_axis + 0.2 * row) + 0.2 * torch.sin(4.0 * tvt_axis) for row in range(batch)]
    )
    md_axis = torch.linspace(0.0, 1.0, n_md)
    path = torch.stack(
        [12.0 + 10.0 * md_axis + 1.5 * torch.sin(5.0 * md_axis + row) for row in range(batch)]
    )
    left = path.floor().long().clamp(0, n_tvt - 2)
    alpha = path - left.float()
    clean = typewell.gather(1, left) * (1.0 - alpha) + typewell.gather(1, left + 1) * alpha
    observed = 1.15 * clean + 0.10 * torch.sin(13.0 * md_axis)[None]
    visible = torch.zeros(batch, n_md)
    visible[:, :4] = 1.0
    return observed, clean, typewell, path, visible


def _model() -> LearnedMatchingVolumeDenoiser:
    return LearnedMatchingVolumeDenoiser(
        LearnedVolumeDenoiserConfig(
            signal_dim=8,
            correlation_groups=2,
            deterministic_dim=4,
            base_channels=4,
            latent_channels=3,
            dropout=0.0,
        )
    )


def test_grouped_correlation_has_bounded_shape_and_gradients() -> None:
    correlation = GroupedCorrelationVolume(feature_dim=8, groups=2)
    horizontal = torch.randn(2, 8, 17, requires_grad=True)
    typewell = torch.randn(2, 8, 23, requires_grad=True)
    output = correlation(horizontal, typewell)
    assert output.shape == (2, 2, 17, 23)
    output.square().mean().backward()
    assert horizontal.grad is not None
    assert typewell.grad is not None


def test_denoiser_preserves_structural_channels_exactly() -> None:
    observed, _, typewell, path, visible = _signals()
    image = build_matching_image_torch(observed, typewell, path, visible)
    output = _model()(observed, typewell, path, visible, image)
    assert output["cleaned_matching_image"].shape == image.shape
    assert output["learned_correlation"].shape == (2, 2, 32, 40)
    assert output["latent_volume"].shape == (2, 3, 32, 40)
    torch.testing.assert_close(output["cleaned_matching_image"][:, 12:], image[:, 12:])


def test_isolated_volume_objective_backpropagates_to_signal_encoders() -> None:
    observed, clean, typewell, path, visible = _signals()
    noisy_image = build_matching_image_torch(observed, typewell, path, visible)
    clean_image = build_matching_image_torch(clean, typewell, path, visible)
    model = _model()
    output = model(observed, typewell, path, visible, noisy_image)
    identity = model(clean, typewell, path, visible, clean_image)
    loss, parts = volume_denoiser_objective(
        output,
        clean_image,
        VolumeDenoiserLossConfig(),
        identity_output=identity,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.correction_head.weight.grad is not None
    assert model.horizontal_encoder.stem[0].weight.grad is not None
    assert model.typewell_encoder.stem[0].weight.grad is not None


def test_clean_input_starts_near_identity() -> None:
    _, clean, typewell, path, visible = _signals(batch=1)
    image = build_matching_image_torch(clean, typewell, path, visible)
    output = _model()(clean, typewell, path, visible, image)
    initial_error = (output["cleaned_appearance"] - image[:, :12]).abs().mean()
    assert initial_error < 0.02
