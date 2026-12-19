import torch

from tvt_contextual.decoder import StructuredViterbiDecoder
from tvt_contextual.data import WellBatch
from tvt_contextual.model import ContextualTVTModel
from tvt_contextual.synthetic import make_synthetic_batch


def test_end_to_end_local_potentials_match_scope_shapes():
    torch.manual_seed(4)
    batch, tvt_true, _ = make_synthetic_batch(
        batch_size=1,
        n_horizontal=40,
        n_type=81,
        anchor_index=10,
    )
    speed_grid = torch.tensor([-0.5, -0.25, 0.0, 0.25, 0.5])
    model = ContextualTVTModel(
        feature_dim=12,
        context_dim=12,
        matching_window=7,
    )
    local = model.local_potentials(batch, speed_grid)

    assert local.scores.shape == (1, 40, 81, 5)
    assert local.horizontal_features.shape == (1, 12, 40)
    assert local.type_features.shape == (1, 12, 81)
    assert local.anchor_context.shape == (1, 12)
    assert local.geometry_logits.shape == (1, 40, 3)
    assert local.corridor_mask.shape == (1, 40, 81)
    assert tvt_true.shape == (1, 40)


def test_decode_preserves_visible_prefix_and_returns_finite_suffix():
    torch.manual_seed(5)
    batch, _, _ = make_synthetic_batch(
        batch_size=1,
        n_horizontal=36,
        n_type=71,
        anchor_index=9,
    )
    speed_grid = torch.tensor([-0.5, -0.25, 0.0, 0.25, 0.5])
    model = ContextualTVTModel(
        feature_dim=8,
        context_dim=8,
        matching_window=5,
        corridor_max_velocity=0.5,
    )
    decoder = StructuredViterbiDecoder(
        kinematic_weight=15.0,
        acceleration_weight=0.2,
        predecessor_radius=1,
    )
    decoded, blended, local = model.decode(batch, speed_grid, decoder)
    mask = batch.observed_mask.bool()

    assert torch.allclose(blended[mask], batch.tvt_visible[mask])
    assert torch.all(torch.isfinite(blended[~mask]))
    assert decoded.tvt_path.shape == batch.md.shape


def test_model_accepts_explicit_gr_context_channels():
    torch.manual_seed(6)
    batch, _, _ = make_synthetic_batch(
        batch_size=1,
        n_horizontal=32,
        n_type=65,
        anchor_index=8,
    )
    gr_h_features = torch.stack(
        [
            batch.gr_h,
            batch.gr_h - batch.gr_h.mean(dim=1, keepdim=True),
            torch.gradient(batch.gr_h, dim=1)[0],
        ],
        dim=1,
    )
    gr_type_features = torch.stack(
        [
            batch.gr_type,
            batch.gr_type - batch.gr_type.mean(dim=1, keepdim=True),
            torch.gradient(batch.gr_type, dim=1)[0],
        ],
        dim=1,
    )
    feature_batch = WellBatch(
        md=batch.md,
        xyz=batch.xyz,
        gr_h=batch.gr_h,
        tvt_visible=batch.tvt_visible,
        observed_mask=batch.observed_mask,
        tvt_type=batch.tvt_type,
        gr_type=batch.gr_type,
        gr_h_features=gr_h_features,
        gr_type_features=gr_type_features,
    )
    speed_grid = torch.tensor([-0.25, 0.0, 0.25])
    model = ContextualTVTModel(
        feature_dim=8,
        context_dim=8,
        matching_window=5,
        gr_input_channels=3,
    )

    local = model.local_potentials(feature_batch, speed_grid)

    assert local.scores.shape == (1, 32, 65, 3)
    assert local.horizontal_features.shape == (1, 8, 32)
    assert local.type_features.shape == (1, 8, 65)
