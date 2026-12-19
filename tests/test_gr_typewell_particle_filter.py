import torch

from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig
from models.gr_typewell_particle_filter import (
    ParticleFilterConfig,
    build_candidate_features_torch,
    interpolate_typewell_windows_torch,
    run_gr_typewell_particle_filter,
    systematic_resample,
)


def test_typewell_window_interpolation_is_linear():
    axis = torch.linspace(0.0, 10.0, 11)
    values = 2.0 * axis + 1.0
    centers = torch.tensor([2.0, 5.0])
    offsets = torch.tensor([-0.5, 0.0, 0.5])
    windows, valid = interpolate_typewell_windows_torch(centers, axis, values, offsets)
    expected = 2.0 * (centers[:, None] + offsets[None, :]) + 1.0
    torch.testing.assert_close(windows, expected)
    assert valid.all()


def test_candidate_features_torch_shape_and_anchor_columns():
    tvt = torch.tensor([100.0, 110.0, 90.0, 140.0])
    sim = torch.tensor([0.1, 0.5, 0.2, 0.0])
    features = build_candidate_features_torch(tvt, torch.tensor(105.0), sim)
    assert features.shape == (4, 12)
    torch.testing.assert_close(features[:, 2], (tvt - 105.0) / 100.0)
    torch.testing.assert_close(features[:, 3], (tvt - 105.0).abs() / 100.0)
    assert torch.isfinite(features).all()


def test_systematic_resample_returns_valid_indices():
    weights = torch.tensor([0.05, 0.15, 0.30, 0.50])
    idx = systematic_resample(weights)
    assert idx.shape == (4,)
    assert int(idx.min()) >= 0
    assert int(idx.max()) < 4


def test_particle_filter_smoke_cpu_with_small_matcher():
    torch.manual_seed(12)
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=1,
            candidate_channels=1,
            trajectory_dim=0,
            candidate_feature_dim=12,
            hidden=16,
            embedding_dim=12,
            kernels=(3,),
            pair_hidden=16,
            candidate_context_layers=0,
            local_rerank_hidden=0,
            local_rerank_weight=0.0,
        )
    )
    type_axis = torch.linspace(0.0, 200.0, 401)
    type_gr = torch.sin(type_axis / 8.0)
    true_tvt = torch.linspace(80.0, 84.0, 6)
    offsets = torch.linspace(-8.0, 8.0, 17)
    query_windows, _ = interpolate_typewell_windows_torch(true_tvt, type_axis, type_gr, offsets)
    result = run_gr_typewell_particle_filter(
        model,
        query_windows,
        type_axis,
        type_gr,
        md=torch.arange(6, dtype=torch.float32) * 10.0,
        anchor_tvt=torch.full((6,), 80.0),
        cfg=ParticleFilterConfig(
            n_particles=32,
            sigma_init_x=5.0,
            sigma_x=0.5,
            sigma_v=0.01,
            window_half_width_tvt=8.0,
            max_candidates_per_forward=16,
            store_particles=True,
        ),
        device="cpu",
    )
    assert result.tvt_estimate.shape == (6,)
    assert result.ess.shape == (6,)
    assert result.particles is not None and result.particles.shape == (6, 32)
    assert torch.isfinite(result.tvt_estimate).all()
    assert torch.isfinite(result.final_weights).all()
    torch.testing.assert_close(result.final_weights.sum(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)
