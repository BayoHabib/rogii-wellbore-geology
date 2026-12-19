import torch

from models.probabilistic_typewell_reconstruction import (
    ReconstructionLossConfig,
    distribution_readout,
    physical_soft_position_loss,
    reconstruction_objective,
    signal_mixture_nll,
    sparse_soft_position_loss,
    supervision_weights,
)
from models.typewell_matching_image import build_matching_image_torch


def test_distribution_readout_matches_selected_typewell_values():
    typewell = torch.tensor([[0.0, 2.0, -1.0, 4.0]])
    logits = torch.full((1, 3, 4), -30.0)
    logits[0, 0, 1] = 30.0
    logits[0, 1, 3] = 30.0
    logits[0, 2, 2] = 30.0

    probabilities, reconstructed = distribution_readout(logits, typewell)

    assert probabilities.shape == (1, 3, 4)
    assert torch.allclose(reconstructed, torch.tensor([[2.0, 4.0, -1.0]]), atol=1.0e-5)


def test_future_only_objective_has_no_visible_row_gradient():
    torch.manual_seed(7)
    logits = torch.randn(1, 8, 12, requires_grad=True)
    typewell = torch.linspace(-1.0, 1.0, 12).unsqueeze(0)
    path = torch.linspace(2.0, 9.0, 8).unsqueeze(0)
    clean = torch.nn.functional.grid_sample(
        typewell[:, None, None],
        torch.stack(
            [2.0 * path / 11.0 - 1.0, torch.zeros_like(path)],
            dim=-1,
        )[:, None],
        align_corners=True,
    )[:, 0, 0]
    visible = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.float32)

    loss, _, predictions = reconstruction_objective(
        logits,
        typewell,
        clean,
        path,
        visible,
        ReconstructionLossConfig(
            position_weight=0.0,
            multiscale_weight=0.0,
            visible_weight=0.0,
        ),
    )
    loss.backward()

    assert torch.equal(predictions["supervision_weights"], 1.0 - visible)
    assert torch.allclose(logits.grad[:, :3], torch.zeros_like(logits.grad[:, :3]))
    assert logits.grad[:, 3:].abs().sum() > 0


def test_chunked_mixture_nll_matches_vectorized_result():
    torch.manual_seed(11)
    logits = torch.randn(2, 7, 19)
    logp = torch.log_softmax(logits, dim=-1)
    typewell = torch.randn(2, 19)
    clean = torch.randn(2, 7)
    weights = torch.ones(2, 7)

    dense = signal_mixture_nll(logp, typewell, clean, weights, sigma=0.3, chunk_size=0)
    chunked = signal_mixture_nll(logp, typewell, clean, weights, sigma=0.3, chunk_size=5)

    assert torch.allclose(dense, chunked, atol=1.0e-6)


def test_sparse_position_target_prefers_correct_local_distribution():
    target = torch.tensor([[5.25, 7.75]])
    weights = supervision_weights(torch.zeros_like(target))
    correct_logits = -0.5 * (
        (torch.arange(12, dtype=torch.float32)[None, None, :] - target[..., None]) / 1.2
    ).square()
    wrong_logits = torch.flip(correct_logits, dims=[-1])

    correct = sparse_soft_position_loss(
        torch.log_softmax(correct_logits, dim=-1), target, weights, sigma_bins=1.2, radius_bins=4
    )
    wrong = sparse_soft_position_loss(
        torch.log_softmax(wrong_logits, dim=-1), target, weights, sigma_bins=1.2, radius_bins=4
    )

    assert correct < wrong


def test_physical_position_target_prefers_correct_location_on_different_grids():
    target = torch.tensor([[104.0]])
    weights = torch.ones_like(target)
    grid_fine = torch.tensor([[100.0, 102.0, 104.0, 106.0, 108.0]])
    grid_coarse = torch.tensor([[96.0, 100.0, 104.0, 108.0, 112.0]])
    correct = torch.tensor([[[-8.0, -2.0, 4.0, -2.0, -8.0]]])
    wrong = torch.tensor([[[4.0, -2.0, -8.0, -2.0, -8.0]]])

    for grid in (grid_fine, grid_coarse):
        correct_loss = physical_soft_position_loss(
            torch.log_softmax(correct, dim=-1), target, grid, weights, sigma_ft=1.5, radius_ft=4.5
        )
        wrong_loss = physical_soft_position_loss(
            torch.log_softmax(wrong, dim=-1), target, grid, weights, sigma_ft=1.5, radius_ft=4.5
        )
        assert correct_loss < wrong_loss


def test_on_device_matching_image_cannot_see_hidden_path():
    torch.manual_seed(17)
    horizontal = torch.randn(2, 24)
    typewell = torch.randn(2, 32)
    visible = torch.zeros(2, 24)
    visible[:, :5] = 1.0
    path_a = torch.linspace(3.0, 20.0, 24).expand(2, -1).clone()
    path_b = path_a.clone()
    path_b[:, 5:] = torch.flip(path_b[:, 5:], dims=[-1]) + 7.0

    image_a = build_matching_image_torch(horizontal, typewell, path_a, visible)
    image_b = build_matching_image_torch(horizontal, typewell, path_b, visible)

    assert image_a.shape == (2, 16, 24, 32)
    assert torch.isfinite(image_a).all()
    assert torch.equal(image_a, image_b)
