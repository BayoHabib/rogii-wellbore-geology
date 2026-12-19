from __future__ import annotations

import torch
from torch import nn

from models.coarse_to_fine_typewell_matcher import (
    CoarseToFineConfig,
    CoarseToFineLossConfig,
    CoarseToFineTypewellMatcher,
    coarse_to_fine_objective,
    gather_local_candidate_patches,
    interpolate_typewell,
    sparse_physical_position_loss,
)
from models.probabilistic_typewell_reconstruction import physical_soft_position_loss


class DummyBackbone(nn.Module):
    def __init__(self, input_channels: int, feature_channels: int) -> None:
        super().__init__()
        self.features = nn.Conv2d(input_channels, feature_channels, 1)
        self.head = nn.Conv2d(feature_channels, 1, 1)

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        features = self.features(x)
        logits = self.head(features).squeeze(1)
        if return_activations:
            return logits, {"dec1": features}
        return logits


def test_sparse_physical_loss_matches_dense_target() -> None:
    torch.manual_seed(2)
    logits = torch.randn(2, 7, 31)
    logp = torch.log_softmax(logits, dim=-1)
    grid = torch.stack([torch.linspace(-20.0, 40.0, 31), torch.linspace(5.0, 80.0, 31)])
    target = torch.stack([torch.linspace(-12.0, 32.0, 7), torch.linspace(9.0, 73.0, 7)])
    weights = torch.ones_like(target)
    dense = physical_soft_position_loss(logp, target, grid, weights, sigma_ft=1.5, radius_ft=4.5)
    sparse = sparse_physical_position_loss(logp, target, grid, weights, sigma_ft=1.5, radius_ft=4.5)
    torch.testing.assert_close(sparse, dense, atol=1.0e-6, rtol=1.0e-6)


def test_local_patch_gather_preserves_candidate_centres() -> None:
    feature = torch.arange(1 * 2 * 3 * 9, dtype=torch.float32).reshape(1, 2, 3, 9)
    logits = torch.arange(27, dtype=torch.float32).reshape(1, 3, 9)
    indices = torch.tensor([[[2, 6], [3, 7], [1, 5]]])
    patch = gather_local_candidate_patches(feature, logits, indices, radius_bins=1)
    assert patch.shape == (1, 3, 2, 3, 3)
    torch.testing.assert_close(patch[0, 1, 0, 1, -1], logits[0, 1, 3])
    torch.testing.assert_close(patch[0, 2, 1, 1, 0], feature[0, 0, 2, 5])


def test_model_shapes_visible_constraint_and_backward() -> None:
    torch.manual_seed(7)
    batch, n_md, n_tvt = 2, 24, 32
    cfg = CoarseToFineConfig(
        feature_channels=8,
        top_k=4,
        nms_radius_ft=2.0,
        local_radius_bins=1,
        fine_hidden=24,
        candidate_dim=16,
        candidate_heads=4,
        decoder_dim=24,
        decoder_layers=3,
        dropout=0.0,
    )
    model = CoarseToFineTypewellMatcher(DummyBackbone(5, 8), cfg)
    image = torch.randn(batch, 5, n_md, n_tvt)
    grid = torch.stack([torch.linspace(100.0, 162.0, n_tvt), torch.linspace(-10.0, 83.0, n_tvt)])
    target = torch.stack([torch.linspace(110.0, 150.0, n_md), torch.linspace(3.0, 70.0, n_md)])
    visible = torch.zeros(batch, n_md)
    visible[:, :3] = 1.0
    output = model(image, grid, visible_mask=visible, visible_tvt=target)
    assert output["refined_tvt"].shape == (batch, n_md, cfg.top_k)
    assert output["joint_logits"].shape == (batch, n_md, cfg.top_k)
    torch.testing.assert_close(output["predicted_tvt"][:, :3], target[:, :3])
    assert torch.all(output["candidate_valid"][:, :, 0])
    spacing = (grid[:, -1] - grid[:, 0]) / (n_tvt - 1)
    assert torch.all(output["delta_tvt"].abs() <= 2.0 * spacing[:, None, None] + 1.0e-5)

    typewell = torch.randn(batch, n_tvt)
    clean = interpolate_typewell(typewell, grid, target)
    loss, parts = coarse_to_fine_objective(
        output,
        target,
        grid,
        typewell,
        clean,
        visible,
        CoarseToFineLossConfig(),
    )
    assert torch.isfinite(loss)
    assert set(parts) == {
        "coarse_loss",
        "coarse_readout_loss",
        "fine_loss",
        "confidence_loss",
        "joint_nll",
        "readout_loss",
        "reconstructed_signal",
    }
    loss.backward()
    assert model.refiner.network[0].weight.grad is not None
    assert model.decoder.score[-1].weight.grad is not None


def test_typewell_interpolation_is_exact_for_linear_signal() -> None:
    grid = torch.stack([torch.linspace(-5.0, 5.0, 11), torch.linspace(10.0, 30.0, 11)])
    signal = 3.0 * grid - 2.0
    positions = torch.tensor([[[-4.5, 0.25], [2.0, 4.75]], [[11.0, 15.5], [22.0, 29.0]]])
    actual = interpolate_typewell(signal, grid, positions)
    torch.testing.assert_close(actual, 3.0 * positions - 2.0)
