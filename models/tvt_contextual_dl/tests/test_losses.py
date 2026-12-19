import torch

from tvt_contextual.losses import (
    kinematic_consistency_loss,
    local_state_cross_entropy,
    masked_huber_loss,
)


def test_masked_huber_ignores_prefix():
    prediction = torch.tensor([[0.0, 100.0, 3.0]])
    target = torch.tensor([[10.0, 2.0, 3.0]])
    mask = torch.tensor([[False, False, True]])
    loss = masked_huber_loss(prediction, target, mask)
    assert loss.item() == 0.0


def test_local_state_cross_entropy_is_small_for_correct_state():
    scores = torch.full((1, 2, 3, 2), -5.0)
    true_j = torch.tensor([[1, 2]])
    true_k = torch.tensor([[0, 1]])
    scores[0, 0, 1, 0] = 8.0
    scores[0, 1, 2, 1] = 8.0
    mask = torch.ones(1, 2, dtype=torch.bool)
    loss = local_state_cross_entropy(scores, true_j, true_k, mask)
    assert loss.item() < 1e-4


def test_kinematic_loss_zero_for_consistent_path():
    md = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    speed = torch.tensor([[0.5, 0.5, -0.5, -0.5]])
    tvt = torch.tensor([[1.0, 1.5, 2.0, 1.5]])
    mask = torch.ones_like(md, dtype=torch.bool)
    loss = kinematic_consistency_loss(tvt, speed, md, mask)
    assert loss.item() < 1e-8
