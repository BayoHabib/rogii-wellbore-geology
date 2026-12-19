import torch

from models.history_guided_tvt_particle_filter import (
    HistoryGuidedTVTPFConfig,
    run_history_guided_tvt_particle_filter,
)
from models.segment_typewell_particle_filter import interpolate_typewell_path


def _case(stable: bool = False):
    md = torch.arange(121, dtype=torch.float32) * 2.0
    z = -0.025 * md + 0.2 * torch.sin(md / 35.0)
    if stable:
        true_tvt = torch.full_like(md, 150.0)
    else:
        true_tvt = 150.0 + torch.round((0.035 * md + 0.7 * torch.sin(md / 30.0)))
    typewell_tvt = torch.arange(100.0, 201.0)
    typewell_gr = (
        torch.sin(typewell_tvt / 2.3)
        + 0.45 * torch.cos(typewell_tvt / 5.7)
        + 0.20 * torch.sin(typewell_tvt / 1.1)
    )
    horizontal_gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    visible = md <= 64.0
    input_tvt = torch.where(visible, true_tvt, torch.nan)
    return md, z, horizontal_gr, typewell_tvt, typewell_gr, true_tvt, input_tvt, visible


def test_history_pf_states_lie_on_one_foot_tvt_grid():
    md, z, gr, tw_tvt, tw_gr, _, input_tvt, visible = _case()
    result = run_history_guided_tvt_particle_filter(
        md,
        z,
        gr,
        tw_tvt,
        tw_gr,
        input_tvt,
        visible,
        cfg=HistoryGuidedTVTPFConfig(n_particles=256, tvt_grid_step_ft=1.0),
        device="cpu",
        generator=torch.Generator().manual_seed(123),
    )
    anchor = input_tvt[visible][-1]
    future = ~visible
    grid_coordinate = (result.tvt_map[future] - anchor) / 1.0
    torch.testing.assert_close(grid_coordinate, torch.round(grid_coordinate), atol=1.0e-6, rtol=0.0)
    assert torch.isfinite(result.history_best_ncc).all()
    assert result.history_best_ncc.numel() == int(future.sum())


def test_history_pf_preserves_exact_stable_anchor_candidate():
    md, z, gr, tw_tvt, tw_gr, true_tvt, input_tvt, visible = _case(stable=True)
    result = run_history_guided_tvt_particle_filter(
        md,
        z,
        gr,
        tw_tvt,
        tw_gr,
        input_tvt,
        visible,
        cfg=HistoryGuidedTVTPFConfig(n_particles=256, tvt_grid_step_ft=1.0),
        device="cpu",
        generator=torch.Generator().manual_seed(321),
    )
    torch.testing.assert_close(result.tvt_map, true_tvt, atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(result.final_weights.sum(), torch.tensor(1.0), atol=1.0e-6, rtol=0.0)
