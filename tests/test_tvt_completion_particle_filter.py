import torch

from models.segment_typewell_particle_filter import interpolate_typewell_path
from models.tvt_completion_particle_filter import (
    TVTCompletionPFConfig,
    run_tvt_completion_particle_filter,
)


def _synthetic_case():
    md = torch.arange(0.0, 241.0, 2.0)
    typewell_tvt = torch.arange(100.0, 201.0, 0.25)
    typewell_gr = (
        torch.sin(typewell_tvt / 2.3)
        + 0.45 * torch.cos(typewell_tvt / 5.7)
        + 0.20 * torch.sin(typewell_tvt / 1.1)
    )
    visible = md <= 40.0
    true_tvt = 150.0 + md / 80.0
    horizontal_gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    input_tvt = torch.where(visible, true_tvt, torch.nan)
    return md, horizontal_gr, typewell_tvt, typewell_gr, true_tvt, input_tvt, visible


def test_each_completion_has_exact_one_foot_tvt_displacement():
    md, gr, tw_tvt, tw_gr, _, input_tvt, visible = _synthetic_case()
    result = run_tvt_completion_particle_filter(
        md,
        gr,
        tw_tvt,
        tw_gr,
        input_tvt,
        visible,
        cfg=TVTCompletionPFConfig(
            beam_width=8,
            completion_lengths_md_ft=(40.0, 80.0),
            completion_shapes=("linear",),
            maximum_completion_steps=16,
        ),
        device="cpu",
    )
    path = result.tvt_estimate
    for start, end, direction in zip(
        result.completion_start_index,
        result.completion_end_index,
        result.completion_direction,
    ):
        if int(direction) == 0:
            continue
        displacement = path[int(end)] - path[int(start)]
        expected = direction.to(path.dtype)
        torch.testing.assert_close(displacement, expected, atol=1.0e-5, rtol=0.0)


def test_completion_search_returns_finite_complete_path_and_trace():
    md, gr, tw_tvt, tw_gr, true_tvt, input_tvt, visible = _synthetic_case()
    result = run_tvt_completion_particle_filter(
        md,
        gr,
        tw_tvt,
        tw_gr,
        input_tvt,
        visible,
        cfg=TVTCompletionPFConfig(
            beam_width=16,
            completion_lengths_md_ft=(40.0, 80.0, 120.0),
            maximum_completion_steps=16,
        ),
        device="cpu",
    )
    assert torch.isfinite(result.tvt_estimate).all()
    assert result.completion_start_index.numel() > 0
    assert int(result.completion_end_index[-1]) == md.numel() - 1
    torch.testing.assert_close(result.tvt_estimate[visible], true_tvt[visible])
    assert result.evaluated_candidates > 0
    assert 1 <= result.candidate_tvt.shape[0] <= 32
    assert result.candidate_tvt.shape[1] == md.numel()
    assert result.candidate_score.shape[0] == result.candidate_tvt.shape[0]
    assert torch.all(result.candidate_score[:-1] >= result.candidate_score[1:])
    assert int(result.retained_mode_count.max()) >= 2
    anchor = input_tvt[visible][-1]
    stable_distance = (result.candidate_tvt[:, ~visible] - anchor).abs().amax(dim=1)
    assert bool((stable_distance < 1.0e-6).any())
