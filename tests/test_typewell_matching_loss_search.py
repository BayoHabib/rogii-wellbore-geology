import torch

from models.segment_typewell_particle_filter import interpolate_typewell_path
from models.typewell_matching_loss_search import (
    fit_fixed_visible_normalization,
    fit_fixed_domain_normalization,
    fuse_dual_observation_scores,
    select_anchor_constrained_candidate,
    score_fixed_visible_huber_paths,
    score_fixed_visible_huber_paths_by_segment,
    score_multiscale_transition_paths,
)


def test_fixed_visible_huber_prefers_true_path_under_gain_and_offset_difference():
    md = torch.arange(161, dtype=torch.float32)
    true_tvt = 100.0 + 0.04 * md + 0.8 * torch.sin(md / 25.0)
    typewell_tvt = torch.linspace(90.0, 120.0, 1201)
    typewell_gr = torch.sin(typewell_tvt / 2.7) + 0.3 * torch.cos(typewell_tvt / 0.9)
    projected, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    observed = 2.2 * projected + 4.0
    visible = md <= 60.0
    normalization = fit_fixed_visible_normalization(
        observed[visible], projected[visible], md[visible], smoothing_ft=4.0
    )
    paths = torch.stack([true_tvt, true_tvt + 4.0, true_tvt - 7.0])
    score = score_fixed_visible_huber_paths(
        paths,
        md,
        observed,
        typewell_tvt,
        typewell_gr,
        normalization,
        huber_delta=0.5,
    )
    assert int(score.argmax()) == 0
    segment_score = score_fixed_visible_huber_paths_by_segment(
        paths,
        md,
        observed,
        typewell_tvt,
        typewell_gr,
        normalization,
        segment_ft=40.0,
    )
    assert segment_score.shape == (3, 5)
    assert torch.all(segment_score[0] >= segment_score[1])


def test_normalization_is_fixed_and_not_refit_per_candidate():
    md = torch.arange(64, dtype=torch.float32)
    observed = torch.sin(md / 7.0)
    projected = observed.clone()
    normalization = fit_fixed_visible_normalization(observed, projected, md)
    assert normalization.observed_scale > 0.0
    assert normalization.projected_scale > 0.0
    assert normalization.observed_center == normalization.projected_center


def test_domain_normalization_uses_independent_physical_axes():
    observed_axis = torch.arange(100, dtype=torch.float32) * 2.0
    projected_axis = torch.arange(200, dtype=torch.float32) * 0.5
    observed = torch.sin(observed_axis / 20.0)
    projected = 3.0 * torch.cos(projected_axis / 12.0) + 4.0
    normalization = fit_fixed_domain_normalization(
        observed, observed_axis, projected, projected_axis
    )
    assert normalization.observed_scale > 0.1
    assert normalization.projected_scale > normalization.observed_scale


def test_multiscale_transition_prefers_true_morphology_under_gain_offset_and_noise():
    generator = torch.Generator().manual_seed(19)
    md = torch.arange(257, dtype=torch.float32)
    true_tvt = 80.0 + 0.055 * md + 0.9 * torch.sin(md / 31.0)
    typewell_tvt = torch.linspace(70.0, 110.0, 2001)
    typewell_gr = (
        torch.sin(typewell_tvt / 2.4)
        + 0.35 * torch.cos(typewell_tvt / 0.73)
        + 0.15 * torch.sin(typewell_tvt / 0.21)
    )
    projected, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    observed = 1.8 * projected + 3.2 + 0.08 * torch.randn(md.shape, generator=generator)
    visible = md <= 72.0
    normalization = fit_fixed_visible_normalization(
        observed[visible], projected[visible], md[visible], smoothing_ft=4.0
    )
    paths = torch.stack(
        [true_tvt, true_tvt + 5.0, true_tvt - 8.0, torch.full_like(true_tvt, true_tvt[0])]
    )
    score = score_multiscale_transition_paths(
        paths, md, observed, typewell_tvt, typewell_gr, normalization
    )
    assert int(score.argmax()) == 0


def test_dual_fusion_uses_visible_reliability_and_exposes_disagreement():
    raw = torch.tensor([0.9, 0.5, 0.1])
    reconstructed = torch.tensor([0.2, 0.6, 0.8])
    fusion = fuse_dual_observation_scores(
        raw,
        reconstructed,
        raw_visible_error=0.25,
        reconstructed_visible_error=1.0,
    )
    assert fusion.raw_weight == 0.8
    assert fusion.reconstructed_weight == 0.2
    assert int(fusion.score.argmax()) == 0
    assert fusion.agreement[0] < fusion.agreement[1]


def test_anchor_constraint_preserves_easy_anchor_and_allows_hard_correction():
    easy_stable = torch.tensor([0.7, 0.9, 1.0])
    hard_stable = torch.tensor([1.0, 0.8, 0.2])
    stable = select_anchor_constrained_candidate(
        easy_stable, hard_stable, anchor_index=2
    )
    assert stable.selected_index == 2
    assert int(stable.admissible_mask.sum()) == 1

    easy_dynamic = torch.tensor([0.8, 0.6, 0.2])
    hard_dynamic = torch.tensor([0.4, 1.0, 0.1])
    dynamic = select_anchor_constrained_candidate(
        easy_dynamic, hard_dynamic, anchor_index=2
    )
    assert dynamic.selected_index == 1
