import torch

from tvt_contextual.matching import (
    SpeedConditionedMatcher,
    sample_uniform_sequence,
)


def test_uniform_sampler_recovers_linear_function():
    grid = torch.linspace(-5.0, 5.0, 101)[None, :]
    features = torch.stack(
        [grid, 2.0 * grid + 1.0],
        dim=1,
    )
    query = torch.tensor(
        [[[-4.75, -1.25], [0.0, 3.40]]],
        dtype=torch.float32,
    )
    sampled, valid = sample_uniform_sequence(features, grid, query)
    assert torch.all(valid)
    assert torch.allclose(sampled[:, 0], query, atol=1e-5)
    assert torch.allclose(sampled[:, 1], 2.0 * query + 1.0, atol=1e-5)


def test_speed_conditioned_matcher_prefers_correct_scale():
    grid = torch.linspace(-5.0, 5.0, 201)[None, :]
    type_features = torch.cat(
        [
            torch.sin(2.3 * grid)[:, None, :],
            torch.cos(3.7 * grid + 0.2)[:, None, :],
            torch.sin(5.1 * grid - 0.4)[:, None, :],
        ],
        dim=1,
    )
    md = torch.arange(11, dtype=torch.float32)[None, :]
    center_tvt = 0.5
    true_speed = 0.20
    path = center_tvt + true_speed * (md - 5.0)
    horizontal, valid = sample_uniform_sequence(
        type_features, grid, path
    )
    assert torch.all(valid)

    speeds = torch.tensor([-0.20, 0.0, 0.20, 0.40])
    matcher = SpeedConditionedMatcher(
        window=11,
        temperature=0.2,
        learnable_affine=False,
    )
    scores, _ = matcher(
        horizontal,
        type_features,
        md,
        grid,
        speeds,
    )
    center_j = int(torch.argmin((grid[0] - center_tvt).abs()))
    local = scores[0, 5, center_j]
    assert int(torch.argmax(local)) == 2
