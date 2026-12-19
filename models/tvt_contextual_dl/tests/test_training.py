import torch

from tvt_contextual.model import ContextualTVTModel
from tvt_contextual.synthetic import make_synthetic_batch
from tvt_contextual.training import compute_supervised_losses


def test_training_losses_are_finite_and_target_is_external():
    torch.manual_seed(11)
    batch, tvt_true, _ = make_synthetic_batch(
        batch_size=1,
        n_horizontal=36,
        n_type=71,
        anchor_index=9,
    )
    model = ContextualTVTModel(
        feature_dim=8,
        context_dim=8,
        matching_window=5,
        corridor_max_velocity=0.5,
    )
    speeds = torch.tensor([-0.5, -0.25, 0.0, 0.25, 0.5])
    output = compute_supervised_losses(
        model, batch, tvt_true, speeds
    )
    assert torch.isfinite(output.total_loss)
    assert output.expected_tvt.shape == tvt_true.shape
    assert output.expected_speed.shape == tvt_true.shape
    assert all(torch.isfinite(v) for v in output.losses.values())
