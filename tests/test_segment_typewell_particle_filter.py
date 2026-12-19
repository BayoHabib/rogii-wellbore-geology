import torch

from models.segment_typewell_particle_filter import (
    SegmentParticleFilterConfig,
    _apply_anchor_autocorrelation_prior,
    _adaptive_segment_end_indices,
    _combine_pf_score_with_bounded_neural_residual,
    _region_sufficient_statistics,
    _score_denoiser_latent_paths,
    _two_region_ncc,
    directional_gr_self_reference,
    estimate_visible_structural_rate,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
    score_projected_segment_components,
)
from models.segment_typewell_particle_filter import (
    _score_projected_segments,
    _segment_end_indices,
)


def test_score_component_recomposition_is_exact():
    generator = torch.Generator().manual_seed(81)
    observed_previous = torch.tensor(0.25)
    observed = torch.randn(31, generator=generator)
    projected_previous = torch.randn(7, generator=generator)
    projected = torch.randn(7, 31, generator=generator)
    valid = torch.ones_like(projected, dtype=torch.bool)
    cfg = SegmentParticleFilterConfig(
        matching_scales_ft=(4.0, 12.0, 28.0),
        matching_scale_weights=(0.2, 0.5, 0.3),
    )
    components = score_projected_segment_components(
        observed_previous,
        observed,
        projected_previous,
        projected,
        valid,
        2.0,
        cfg,
    )
    expected = (components["combined"] * components["scale_weights"][None]).sum(dim=1)
    actual = _score_projected_segments(
        observed_previous,
        observed,
        projected_previous,
        projected,
        valid,
        2.0,
        cfg,
    )
    torch.testing.assert_close(actual, expected)


def test_two_region_ncc_uses_visible_anchor_and_complete_prediction_history():
    anchor_observed = torch.tensor([0.0, 1.0, -0.5, 0.8])
    anchor_projected = anchor_observed[None, :]
    anchor_stats = _region_sufficient_statistics(
        anchor_observed, anchor_projected, torch.ones_like(anchor_projected, dtype=torch.bool)
    )
    prediction_observed = torch.tensor([0.3, -1.0, 0.7, 1.2, -0.2])
    prediction_projected = torch.stack(
        (prediction_observed, torch.flip(prediction_observed, dims=[0]))
    )
    prediction_stats = _region_sufficient_statistics(
        prediction_observed,
        prediction_projected,
        torch.ones_like(prediction_projected, dtype=torch.bool),
    )
    score = _two_region_ncc(anchor_stats, prediction_stats, anchor_mass=0.3)
    assert int(torch.argmax(score)) == 0
    torch.testing.assert_close(score[0], torch.tensor(1.0), atol=1.0e-6, rtol=0.0)


def test_adaptive_segments_use_short_windows_for_informative_gr():
    md = torch.arange(0.0, 161.0)
    gr = torch.sin(md / 1.7) + 0.4 * torch.cos(md / 0.9)
    bounds = _adaptive_segment_end_indices(
        md, gr, anchor_index=0, lengths_ft=(16.0, 32.0, 64.0), information_threshold=0.2
    )
    assert bounds[0] == (0, 16)
    assert max(end - start for start, end in bounds[:-1]) <= 16


def test_adaptive_segments_expand_locally_flat_gr():
    md = torch.arange(0.0, 161.0)
    gr = torch.zeros_like(md)
    gr[100:] = torch.sin(md[100:] / 2.0)
    bounds = _adaptive_segment_end_indices(
        md, gr, anchor_index=0, lengths_ft=(16.0, 32.0, 64.0), information_threshold=0.2
    )
    assert bounds[0] == (0, 64)


def test_raw_gr_rmse_is_reported_in_signal_units():
    cfg = SegmentParticleFilterConfig(
        matching_scales_ft=(1.0,),
        matching_scale_weights=(1.0,),
        event_weight=0.0,
    )
    observed = torch.tensor([1.0, 2.0, 3.0])
    projected = torch.tensor([[2.0, 3.0, 4.0], [1.0, 2.0, 3.0]])
    components = score_projected_segment_components(
        torch.tensor(0.0),
        observed,
        torch.tensor([1.0, 0.0]),
        projected,
        torch.ones_like(projected, dtype=torch.bool),
        1.0,
        cfg,
    )
    torch.testing.assert_close(
        components["raw_gr_rmse"][:, 0], torch.tensor([1.0, 0.0])
    )


def test_affine_huber_absorbs_positive_gain_and_offset():
    cfg = SegmentParticleFilterConfig(
        matching_scales_ft=(1.0,),
        matching_scale_weights=(1.0,),
        event_weight=0.0,
        affine_huber_weight=1.0,
    )
    observed = torch.tensor([1.0, 2.0, 3.0, 4.0])
    projected = torch.tensor([[10.0, 12.0, 14.0, 16.0]])
    components = score_projected_segment_components(
        torch.tensor(0.0),
        observed,
        torch.tensor([8.0]),
        projected,
        torch.ones_like(projected, dtype=torch.bool),
        1.0,
        cfg,
    )
    torch.testing.assert_close(
        components["affine_huber"][:, 0], torch.zeros(1), atol=1.0e-6, rtol=1.0e-6
    )


def test_anchor_autocorrelation_prior_is_bounded_and_favors_anchor():
    score = torch.tensor([0.40, 0.60, 0.70])
    paths = torch.tensor([[100.0, 100.0], [105.0, 105.0], [120.0, 120.0]])
    cfg = SegmentParticleFilterConfig(
        anchor_autocorrelation_prior_weight=0.5,
        anchor_autocorrelation_threshold=0.7,
        anchor_autocorrelation_full=0.9,
        anchor_deviation_scale_ft=5.0,
        anchor_matching_floor=0.25,
    )
    adjusted, confidence = _apply_anchor_autocorrelation_prior(
        score, paths, torch.tensor(100.0), torch.tensor(0.9), cfg
    )
    torch.testing.assert_close(confidence, torch.tensor(1.0))
    assert int(torch.argmax(adjusted)) == 0
    low, low_confidence = _apply_anchor_autocorrelation_prior(
        score, paths, torch.tensor(100.0), torch.tensor(0.5), cfg
    )
    torch.testing.assert_close(low, score)
    torch.testing.assert_close(low_confidence, torch.tensor(0.0))


def test_denoiser_latent_score_prefers_path_following_probability_ridge():
    tvt_axis = torch.linspace(100.0, 120.0, 41)
    target = torch.tensor([104.0, 106.0, 108.0, 110.0])
    logits = -0.5 * ((tvt_axis[None, :] - target[:, None]) / 0.75).square()
    log_probabilities = torch.log_softmax(logits, dim=-1)
    paths = torch.stack((target, target + 5.0, target - 3.0))
    scores = _score_denoiser_latent_paths(paths, log_probabilities, tvt_axis)
    assert int(torch.argmax(scores)) == 0
    assert float(scores[0]) > float(scores[1])
    assert float(scores[0]) > float(scores[2])


def test_uniform_denoiser_latent_does_not_change_particle_ranking():
    tvt_axis = torch.linspace(0.0, 10.0, 11)
    log_probabilities = torch.full((3, 11), -torch.log(torch.tensor(11.0)))
    paths = torch.tensor([[1.0, 2.0, 3.0], [6.0, 7.0, 8.0]])
    scores = _score_denoiser_latent_paths(paths, log_probabilities, tvt_axis)
    torch.testing.assert_close(scores, torch.zeros_like(scores), atol=1.0e-6, rtol=0.0)


def test_bounded_neural_residual_only_changes_pf_tie_candidates():
    base = torch.tensor([0.90, 0.88, 0.70, 0.10])
    candidate_index = torch.tensor([0, 1, 2])
    neural = torch.tensor([-10.0, 10.0, 100.0])
    combined = _combine_pf_score_with_bounded_neural_residual(
        base,
        neural,
        candidate_index,
        weight=1.0,
        base_margin=0.05,
        residual_clip=0.01,
    )
    assert abs(float(combined[0] - base[0])) <= 0.010001
    assert abs(float(combined[1] - base[1])) <= 0.010001
    torch.testing.assert_close(combined[2:], base[2:])
    assert int(torch.argmax(combined)) == 0


def test_interpolate_typewell_path_handles_matrix_queries():
    axis = torch.linspace(0.0, 20.0, 41)
    values = 3.0 * axis - 2.0
    query = torch.tensor([[1.25, 4.5], [8.0, 18.75]])
    sampled, valid = interpolate_typewell_path(query, axis, values)
    torch.testing.assert_close(sampled, 3.0 * query - 2.0)
    assert valid.all()


def test_visible_structural_rate_uses_u_not_tvt_alone():
    md = torch.arange(20, dtype=torch.float32) * 2.0
    z = -0.04 * md
    tvt = 100.0 + 0.07 * md
    visible = torch.ones(20, dtype=torch.bool)
    rate = estimate_visible_structural_rate(md, z, tvt, visible)
    torch.testing.assert_close(rate, torch.tensor(0.03), atol=1.0e-5, rtol=1.0e-5)


def test_directional_self_reference_recovers_reversed_branch():
    md = torch.arange(130, dtype=torch.float32) * 2.0
    first = torch.sin(torch.arange(40, dtype=torch.float32) / 3.1) + 0.3 * torch.cos(
        torch.arange(40, dtype=torch.float32) / 1.7
    )
    gr = torch.zeros(130)
    gr[10:50] = first
    gr[80:120] = torch.flip(first, dims=[0])
    z = torch.zeros(130)
    z[10:50] = -torch.arange(40, dtype=torch.float32)
    z[50:80] = z[49]
    z[80:120] = z[79] + torch.arange(40, dtype=torch.float32)
    z[120:] = z[119]
    accepted_tvt = torch.full((130,), torch.nan)
    accepted_tvt[10:50] = 200.0 + torch.arange(40, dtype=torch.float32)
    cfg = SegmentParticleFilterConfig(
        matching_scales_ft=(2.0, 6.0),
        matching_scale_weights=(0.5, 0.5),
        self_correlation_history_ft=300.0,
        self_correlation_minimum_gap_ft=20.0,
        self_correlation_stride_ft=2.0,
        self_correlation_minimum_z_excursion_ft=1.0,
    )
    match = directional_gr_self_reference(md, z, gr, accepted_tvt, 79, 119, cfg)
    assert match is not None
    assert int(match["direction"]) == -1
    assert float(match["reverse_correlation"]) > 0.99
    assert float(match["reverse_correlation"]) > float(match["forward_correlation"])
    torch.testing.assert_close(
        match["reference_tvt"], torch.flip(accepted_tvt[10:50], dims=[0])
    )


def test_segment_particle_filter_recovers_synthetic_path_better_than_anchor():
    torch.manual_seed(17)
    md = torch.arange(161, dtype=torch.float32) * 2.0
    z = -0.025 * md + 0.8 * torch.sin(md / 90.0)
    true_u = 150.0 + 0.035 * md + 1.2 * torch.sin(md / 75.0)
    true_tvt = true_u - z
    typewell_tvt = torch.linspace(100.0, 240.0, 1401)
    typewell_gr = (
        torch.sin(typewell_tvt / 3.7)
        + 0.55 * torch.sin(typewell_tvt / 11.0 + 0.4)
        + 0.25 * torch.cos(typewell_tvt / 1.9)
    )
    horizontal_gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    horizontal_gr = horizontal_gr + 0.03 * torch.randn_like(horizontal_gr)
    visible_mask = md <= 80.0
    visible_tvt = torch.where(visible_mask, true_tvt, torch.nan)
    generator = torch.Generator(device="cpu").manual_seed(123)
    result = run_segment_typewell_particle_filter(
        md,
        z,
        horizontal_gr,
        typewell_tvt,
        typewell_gr,
        visible_tvt,
        visible_mask,
        cfg=SegmentParticleFilterConfig(
            n_particles=512,
            segment_length_ft=48.0,
            initial_rate_sigma=0.02,
            rate_noise=0.012,
            curvature_noise=0.008,
            jump_probability=0.04,
            likelihood_scale=7.0,
        ),
        device="cpu",
        generator=generator,
    )
    future = ~visible_mask
    prediction = result.tvt_estimate[future]
    anchor = true_tvt[visible_mask][-1]
    pf_rmse = torch.sqrt(torch.mean((prediction - true_tvt[future]) ** 2))
    anchor_rmse = torch.sqrt(torch.mean((anchor - true_tvt[future]) ** 2))
    assert torch.isfinite(prediction).all()
    assert pf_rmse < anchor_rmse
    assert result.segment_ess.numel() > 1
    torch.testing.assert_close(result.final_weights.sum(), torch.tensor(1.0), atol=1.0e-5, rtol=1.0e-5)
    assert result.segment_particle_paths is not None
    assert result.segment_particle_scores is not None
    assert result.segment_parent_indices is not None
    assert len(result.segment_particle_paths) == result.segment_ess.numel()
    assert result.segment_particle_paths[0].shape[0] == 512


def _spatial_prior_case():
    md = torch.arange(129, dtype=torch.float32) * 2.0
    z = -0.02 * md
    true_tvt = 120.0 + 0.035 * md + 1.5 * torch.sin(md / 70.0)
    typewell_tvt = torch.linspace(90.0, 180.0, 1801)
    typewell_gr = torch.sin(typewell_tvt / 3.2) + 0.4 * torch.cos(typewell_tvt / 8.7)
    gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    visible = md <= 64.0
    tvt_input = torch.where(visible, true_tvt, torch.nan)
    prior = true_tvt + 0.6 * torch.sin((md - md[visible][-1]).clamp_min(0.0) / 90.0)
    prior[visible] = true_tvt[visible]
    return md, z, gr, typewell_tvt, typewell_gr, tvt_input, visible, true_tvt, prior


def test_external_spatial_prior_is_an_exact_reserved_candidate():
    case = _spatial_prior_case()
    cfg = SegmentParticleFilterConfig(
        n_particles=64,
        segment_length_ft=48.0,
        external_prior_weight=0.2,
        include_external_prior_candidate=True,
    )
    result = run_segment_typewell_particle_filter(
        *case[:7],
        cfg=cfg,
        device="cpu",
        generator=torch.Generator().manual_seed(91),
        external_prior_tvt=case[8],
        external_prior_sigma_tvt=torch.full_like(case[8], 3.0),
    )
    assert result.segment_particle_paths is not None
    for path, start, end in zip(
        result.segment_particle_paths,
        result.segment_start_index,
        result.segment_end_index,
    ):
        index = torch.arange(int(start) + 1, int(end) + 1)
        # Particle zero is the anchor hold; particle one is the exact prior.
        torch.testing.assert_close(path[1], case[8][index], atol=1.0e-5, rtol=1.0e-5)


def test_external_prior_options_do_not_change_legacy_mode_without_prior():
    case = _spatial_prior_case()
    common = dict(n_particles=64, segment_length_ft=48.0, store_segment_particles=False)
    first = run_segment_typewell_particle_filter(
        *case[:7], cfg=SegmentParticleFilterConfig(**common), device="cpu",
        generator=torch.Generator().manual_seed(311),
    )
    second = run_segment_typewell_particle_filter(
        *case[:7],
        cfg=SegmentParticleFilterConfig(
            **common, external_prior_weight=10.0, external_prior_max_residual_ft=0.5
        ),
        device="cpu",
        generator=torch.Generator().manual_seed(311),
    )
    torch.testing.assert_close(first.tvt_map, second.tvt_map, equal_nan=True)
    torch.testing.assert_close(first.final_weights, second.final_weights)


def test_external_prior_sigma_requires_a_prior_path():
    case = _spatial_prior_case()
    with __import__("pytest").raises(ValueError, match="external_prior_tvt is required"):
        run_segment_typewell_particle_filter(
            *case[:7],
            cfg=SegmentParticleFilterConfig(n_particles=32),
            device="cpu",
            external_prior_sigma_tvt=torch.ones_like(case[0]),
        )


def test_dual_ncc_pf_reports_finite_local_and_global_diagnostics():
    md = torch.arange(97, dtype=torch.float32) * 2.0
    z = -0.02 * md
    true_tvt = 140.0 + 0.04 * md + 0.4 * torch.sin(md / 25.0)
    typewell_tvt = torch.linspace(100.0, 200.0, 1001)
    typewell_gr = torch.sin(typewell_tvt / 2.9) + 0.35 * torch.cos(typewell_tvt / 8.0)
    horizontal_gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    visible_mask = md <= 64.0
    visible_tvt = torch.where(visible_mask, true_tvt, torch.nan)
    result = run_segment_typewell_particle_filter(
        md,
        z,
        horizontal_gr,
        typewell_tvt,
        typewell_gr,
        visible_tvt,
        visible_mask,
        cfg=SegmentParticleFilterConfig(
            n_particles=96,
            adaptive_segment_lengths_ft=(16.0, 32.0),
            local_matching_weight=0.65,
            global_ncc_weight=0.35,
            global_context_before_anchor_ft=48.0,
            global_anchor_mass=0.30,
        ),
        device="cpu",
        generator=torch.Generator().manual_seed(818),
    )
    assert torch.isfinite(result.segment_local_best_score).all()
    assert torch.isfinite(result.segment_global_best_ncc).all()
    assert bool((result.segment_global_best_ncc >= -1.0).all())
    assert bool((result.segment_global_best_ncc <= 1.0).all())
    segment_span = md[result.segment_end_index] - md[result.segment_start_index]
    assert float(segment_span.max()) <= 32.0


def test_overlapping_segments_advance_by_stride_without_duplicate_output():
    md = torch.arange(0.0, 321.0)
    bounds = _segment_end_indices(md, 0, length_ft=128.0, overlap_ft=64.0)
    assert bounds[:4] == [(0, 128), (128, 192), (192, 256), (256, 320)]

    z = -0.03 * md
    true_tvt = 150.0 + 0.01 * md
    typewell_tvt = torch.linspace(100.0, 220.0, 1201)
    typewell_gr = torch.sin(typewell_tvt / 3.1) + 0.3 * torch.cos(typewell_tvt / 8.0)
    horizontal_gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    visible_mask = md <= 64.0
    visible_tvt = torch.where(visible_mask, true_tvt, torch.nan)
    result = run_segment_typewell_particle_filter(
        md,
        z,
        horizontal_gr,
        typewell_tvt,
        typewell_gr,
        visible_tvt,
        visible_mask,
        cfg=SegmentParticleFilterConfig(
            n_particles=32,
            segment_length_ft=128.0,
            segment_overlap_ft=64.0,
        ),
        device="cpu",
        generator=torch.Generator().manual_seed(91),
    )
    assert torch.isfinite(result.tvt_map).all()
    assert len(result.tvt_map) == len(md)
    assert torch.all(result.segment_context_start_index <= result.segment_start_index)
    assert bool((result.segment_context_start_index[1:] < result.segment_start_index[1:]).all())


def test_anchor_candidate_survives_resampling_as_complete_path():
    md = torch.arange(121, dtype=torch.float32) * 2.0
    z = -0.03 * md + 0.5 * torch.sin(md / 30.0)
    true_tvt = torch.full_like(md, 150.0)
    typewell_tvt = torch.linspace(100.0, 200.0, 1001)
    typewell_gr = torch.sin(typewell_tvt / 2.7) + 0.4 * torch.cos(typewell_tvt / 7.0)
    horizontal_gr, _ = interpolate_typewell_path(true_tvt, typewell_tvt, typewell_gr)
    visible_mask = md <= 40.0
    visible_tvt = torch.where(visible_mask, true_tvt, torch.nan)
    result = run_segment_typewell_particle_filter(
        md,
        z,
        horizontal_gr,
        typewell_tvt,
        typewell_gr,
        visible_tvt,
        visible_mask,
        cfg=SegmentParticleFilterConfig(
            n_particles=64,
            segment_length_ft=32.0,
            include_anchor_candidate=True,
            initial_u_sigma_ft=8.0,
            initial_rate_sigma=0.10,
            rate_noise=0.08,
            curvature_noise=0.05,
            jump_probability=0.5,
            likelihood_scale=12.0,
            ess_threshold=0.99,
        ),
        device="cpu",
        generator=torch.Generator().manual_seed(71),
    )
    torch.testing.assert_close(
        result.tvt_map[~visible_mask],
        true_tvt[~visible_mask],
        atol=1.0e-5,
        rtol=0.0,
    )
