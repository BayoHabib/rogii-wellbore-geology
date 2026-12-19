import torch
import numpy as np

from experiments.run_typewell_path_mcmc_real import calibrate_typewell_on_visible

from models.segment_typewell_particle_filter import (
    SegmentParticleFilterConfig,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import (
    TypewellPathMCMCConfig,
    reconstruct_pf_lineages,
    sample_typewell_path_level_set,
    score_typewell_paths,
)


def _synthetic_case():
    md = torch.arange(81, dtype=torch.float32) * 2.0
    z = -0.025 * md
    true_u = 150.0 + 0.025 * md + 0.8 * torch.sin(md / 45.0)
    true_tvt = true_u - z
    tw_tvt = torch.linspace(120.0, 200.0, 1601)
    tw_gr = (
        torch.sin(tw_tvt / 2.9)
        + 0.5 * torch.sin(tw_tvt / 8.3 + 0.2)
        + 0.2 * torch.cos(tw_tvt / 1.7)
    )
    clean, _ = interpolate_typewell_path(true_tvt, tw_tvt, tw_gr)
    visible = md <= 32.0
    tvt_input = torch.where(visible, true_tvt, torch.nan)
    return md, z, true_tvt, tw_tvt, tw_gr, clean, visible, tvt_input


def test_visible_scale_calibration_recovers_fixed_gain_and_offset():
    tvt_axis = np.linspace(0.0, 20.0, 201, dtype=np.float32)
    typewell_gr = np.sin(tvt_axis / 2.5).astype(np.float32)
    input_tvt = np.linspace(2.0, 18.0, 81, dtype=np.float32)
    visible = np.arange(input_tvt.size) < 60
    clean = np.interp(input_tvt, tvt_axis, typewell_gr)
    target = (2.5 * clean + 7.0).astype(np.float32)
    target[11] += 20.0
    case = {
        "visible": visible,
        "input_tvt": np.where(visible, input_tvt, np.nan),
        "typewell_tvt": tvt_axis,
    }
    calibrated, report = calibrate_typewell_on_visible(case, target, typewell_gr)
    assert abs(report["gain"] - 2.5) < 0.05
    assert abs(report["offset"] - 7.0) < 0.05
    np.testing.assert_allclose(calibrated, 2.5 * typewell_gr + 7.0, atol=0.06)


def test_complete_pf_lineages_have_expected_shape_and_scores():
    md, z, _, tw_tvt, tw_gr, clean, visible, tvt_input = _synthetic_case()
    pf = run_segment_typewell_particle_filter(
        md, z, clean, tw_tvt, tw_gr, tvt_input, visible,
        cfg=SegmentParticleFilterConfig(
            n_particles=32,
            segment_length_ft=32.0,
            store_segment_particles=True,
        ),
        device="cpu",
        generator=torch.Generator().manual_seed(4),
    )
    anchor = tvt_input[visible][-1]
    paths, scores = reconstruct_pf_lineages(pf, anchor)
    assert paths.shape == (32, int((~visible).sum()) + 1)
    assert scores.shape == (32,)
    torch.testing.assert_close(paths[:, 0], anchor.expand(32))
    assert torch.isfinite(paths).all()
    assert torch.isfinite(scores).all()


def test_complete_pf_lineages_support_overlapping_scoring_windows():
    md, z, _, tw_tvt, tw_gr, clean, visible, tvt_input = _synthetic_case()
    pf = run_segment_typewell_particle_filter(
        md, z, clean, tw_tvt, tw_gr, tvt_input, visible,
        cfg=SegmentParticleFilterConfig(
            n_particles=32,
            segment_length_ft=32.0,
            segment_overlap_ft=16.0,
            store_segment_particles=True,
        ),
        device="cpu",
        generator=torch.Generator().manual_seed(14),
    )
    paths, scores = reconstruct_pf_lineages(pf, tvt_input[visible][-1])
    assert paths.shape == (32, int((~visible).sum()) + 1)
    assert torch.isfinite(paths).all()
    assert torch.isfinite(scores).all()


def test_matching_score_prefers_true_typewell_projection():
    md, _, true_tvt, tw_tvt, tw_gr, clean, _, _ = _synthetic_case()
    paths = torch.stack((true_tvt, true_tvt + 7.0, true_tvt - 11.0))
    scores = score_typewell_paths(
        paths,
        md,
        clean,
        tw_tvt,
        tw_gr,
        pf_config=SegmentParticleFilterConfig(segment_length_ft=48.0),
        batch_size=2,
    )
    assert int(torch.argmax(scores)) == 0
    assert float(scores[0]) > float(scores[1])
    assert float(scores[0]) > float(scores[2])


def test_mcmc_returns_distinct_high_quality_curves_cpu():
    md, z, true_tvt, tw_tvt, tw_gr, clean, _, _ = _synthetic_case()
    generator = torch.Generator().manual_seed(18)
    initial = true_tvt[None] + 1.5 * torch.randn(48, 1, generator=generator)
    phase = torch.linspace(0.0, 1.0, md.numel())
    initial = initial + 1.0 * torch.randn(48, 1, generator=generator) * phase[None]
    config = TypewellPathMCMCConfig(
        n_curves=12,
        n_chains=32,
        burn_in=2,
        iterations=12,
        thin=1,
        temperature=0.06,
        quality_band=0.20,
        proposal_amplitudes_ft=(0.2, 0.5),
        proposal_knot_counts=(5, 9),
        maximum_abs_structural_rate=0.30,
        minimum_descriptor_distance_ft=0.001,
        descriptor_points=16,
        score_batch_size=16,
    )
    result = sample_typewell_path_level_set(
        initial,
        md,
        z,
        clean,
        tw_tvt,
        tw_gr,
        pf_config=SegmentParticleFilterConfig(segment_length_ft=48.0),
        config=config,
        device="cpu",
        generator=torch.Generator().manual_seed(19),
    )
    assert result.paths.shape[0] == 12
    assert result.paths.shape[1] == md.numel()
    assert torch.all(result.matching_scores >= result.quality_threshold - 1.0e-6)
    distance = torch.pdist(result.descriptors) / result.descriptors.shape[1] ** 0.5
    assert float(distance.min()) >= 0.001 - 1.0e-6
    assert 0.0 < result.acceptance_rate <= 1.0


def test_mcmc_respects_a_separate_matching_score_constraint():
    md, z, true_tvt, tw_tvt, tw_gr, clean, _, _ = _synthetic_case()
    generator = torch.Generator().manual_seed(28)
    initial = true_tvt[None] + 2.0 * torch.randn(32, 1, generator=generator)
    primary = SegmentParticleFilterConfig(
        segment_length_ft=48.0,
        ncc_weight=0.0,
        derivative_ncc_weight=0.0,
        robust_l1_weight=0.0,
        raw_gr_rmse_weight=1.0,
    )
    constraint = SegmentParticleFilterConfig(segment_length_ft=48.0)
    config = TypewellPathMCMCConfig(
        n_curves=6,
        n_chains=16,
        burn_in=1,
        iterations=8,
        thin=1,
        quality_band=0.3,
        constraint_score_band=0.15,
        proposal_amplitudes_ft=(0.2, 0.5),
        proposal_knot_counts=(5,),
        maximum_abs_structural_rate=0.30,
        minimum_descriptor_distance_ft=0.001,
        score_batch_size=16,
    )
    result = sample_typewell_path_level_set(
        initial,
        md,
        z,
        clean,
        tw_tvt,
        tw_gr,
        pf_config=primary,
        constraint_pf_config=constraint,
        config=config,
        device="cpu",
        generator=torch.Generator().manual_seed(29),
    )
    constraint_scores = score_typewell_paths(
        result.paths,
        md,
        clean,
        tw_tvt,
        tw_gr,
        pf_config=constraint,
        batch_size=16,
    )
    assert result.constraint_score_threshold is not None
    assert torch.all(constraint_scores >= result.constraint_score_threshold - 1.0e-6)
