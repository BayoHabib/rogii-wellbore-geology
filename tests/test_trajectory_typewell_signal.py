import numpy as np
import pytest

from models.trajectory_typewell_signal import (
    Typewell,
    apply_tool_response,
    apply_tool_response_torch,
    build_gaussian_tool_kernel,
    build_gaussian_tool_kernel_torch,
    aggregate_velocity_summaries,
    estimate_velocity_profile,
    generate_trajectory,
    integrate_tvt_path,
    integrate_tvt_path_torch,
    interpolate_typewell,
    interpolate_typewell_torch,
    apply_layer_gr_transform,
    sample_layered_signal_mcmc,
    propose_layer_topology,
    effective_sample_size,
    gelman_r_hat,
    layered_forward_model_torch,
    summarize_mcmc_diagnostics,
    generate_layer_stratigraphic_warp,
    generate_layer_velocity_profile,
    layer_ids_from_segments,
    sample_layer_segments,
    summarize_velocity_profile,
    sample_velocity_parameters_from_population_prior,
    validate_trajectory_continuity,
)


def test_trajectory_is_continuous_and_bounded() -> None:
    md = np.arange(0.0, 500.0, 1.0)
    sample = generate_trajectory(
        md,
        initial_tvt=50.0,
        top_tvt=0.0,
        bottom_tvt=100.0,
        regimes=("stable", "drift_up", "plateau", "oscillating"),
        rng=np.random.default_rng(7),
    )
    assert sample.tvt.shape == md.shape
    assert np.isfinite(sample.tvt).all()
    assert np.min(sample.tvt) >= 0.0
    assert np.max(sample.tvt) <= 100.0
    report = validate_trajectory_continuity(md, sample.tvt, sample.velocity_tvt_per_md, 1.0, 1.0)
    assert report["finite"]
    assert report["max_tvt_jump"] < 2.0


def test_numpy_typewell_interpolation_and_tool_response() -> None:
    x = np.arange(0.0, 10.0, 0.5)
    typewell = Typewell(x, 2.0 * x + 1.0)
    query = np.array([0.5, 1.25, 8.75])
    np.testing.assert_allclose(interpolate_typewell(query, typewell), 2.0 * query + 1.0)
    kernel = build_gaussian_tool_kernel(2.0, 1.0)
    signal = np.zeros(101)
    signal[50] = 1.0
    filtered = apply_tool_response(np.arange(101, dtype=float), signal, kernel)
    assert filtered.shape == signal.shape
    assert np.isclose(filtered.sum(), 1.0, atol=1e-6)


def test_torch_matches_numpy_when_available() -> None:
    torch = pytest.importorskip("torch")
    md = torch.arange(0.0, 20.0)
    velocity = torch.ones(2, 20) * torch.tensor([[0.1], [-0.05]])
    initial = torch.tensor([10.0, 20.0])
    actual = integrate_tvt_path_torch(md, velocity, initial)
    expected = np.stack(
        [integrate_tvt_path(np.arange(20.0), np.full(20, 0.1), 10.0), integrate_tvt_path(np.arange(20.0), np.full(20, -0.05), 20.0)]
    )
    np.testing.assert_allclose(np.asarray(actual.cpu().tolist()), expected, atol=1e-6)

    tq = torch.tensor([[0.5, 1.25, 8.75], [2.0, 4.0, 6.0]])
    tx = torch.arange(0.0, 10.0, 0.5)
    ty = 2.0 * tx + 1.0
    got = interpolate_typewell_torch(tq, tx, ty)
    np.testing.assert_allclose(
        np.asarray(got.cpu().tolist()),
        np.asarray([[2.0 * 0.5 + 1.0, 2.0 * 1.25 + 1.0, 2.0 * 8.75 + 1.0], [5.0, 9.0, 13.0]]),
        atol=1e-6,
    )

    kernel = build_gaussian_tool_kernel_torch(2.0, 1.0, device="cpu")
    signal = torch.zeros(2, 101)
    signal[:, 50] = 1.0
    filtered = apply_tool_response_torch(signal, kernel)
    np.testing.assert_allclose(np.asarray(filtered.sum(dim=-1).tolist()), np.ones(2), atol=1e-6)


def test_robust_velocity_calibration_is_finite() -> None:
    md = np.arange(0.0, 500.0, 1.0)
    tvt = 20.0 + 0.02 * md + 0.00002 * md**2
    regular_md, velocity = estimate_velocity_profile(md, tvt, smooth_length_ft=12.0)
    assert regular_md.shape == velocity.shape
    assert np.isfinite(velocity).all()
    summary = summarize_velocity_profile(md, tvt, smooth_length_ft=12.0)
    assert summary["velocity_p95"] > summary["velocity_p05"]
    population = aggregate_velocity_summaries([summary, summary])
    assert population["n_wells"]["value"] == 2.0
    assert population["velocity_abs_p90"]["p50"] >= 0.0


def test_population_prior_draw_respects_cap() -> None:
    population = {
        "velocity_abs_p90": {"p10": 0.2, "p90": 0.4},
        "velocity_abs_p99": {"p10": 1.0, "p90": 2.0},
        "correlation_length_ft": {"p10": 100.0, "p90": 200.0},
    }
    config = sample_velocity_parameters_from_population_prior(
        population, np.random.default_rng(4), max_abs_cap=1.25
    )
    assert 0.2 <= config["baseline_scale"] / 0.20 <= 0.4
    assert config["max_abs_velocity"] <= 1.25
    assert 100.0 <= config["correlation_length_ft"] <= 200.0


def test_layer_model_is_continuous_and_reproducible() -> None:
    md = np.arange(0.0, 4000.0, 1.0)
    segments_a = sample_layer_segments(md, np.random.default_rng(8))
    segments_b = sample_layer_segments(md, np.random.default_rng(8))
    assert segments_a == segments_b
    layer_id = layer_ids_from_segments(md, segments_a)
    velocity = generate_layer_velocity_profile(md, segments_a, np.random.default_rng(9))
    warp = generate_layer_stratigraphic_warp(md, segments_a)
    gr = apply_layer_gr_transform(
        md,
        np.full(len(md), 80.0),
        layer_id,
        segments_a,
        np.random.default_rng(10),
    )
    assert np.isfinite(velocity).all()
    assert np.isfinite(warp).all()
    assert np.isfinite(gr).all()
    assert np.max(np.abs(np.diff(velocity))) < 0.1
    assert np.unique(layer_id).size == len(segments_a)


def test_layered_joint_mcmc_returns_finite_posterior() -> None:
    md = np.arange(0.0, 600.0, 1.0)
    typewell = Typewell(np.arange(0.0, 101.0), np.linspace(40.0, 120.0, 101))
    segments = sample_layer_segments(
        md,
        np.random.default_rng(11),
        min_thickness_ft=180.0,
        max_thickness_ft=260.0,
        velocity_rate_scale=0.003,
    )
    velocity = generate_layer_velocity_profile(
        md, segments, np.random.default_rng(12), max_abs_velocity=0.02
    )
    tvt = integrate_tvt_path(md, velocity, 50.0)
    projected = interpolate_typewell(tvt, typewell, outside="clip")
    layer_id = layer_ids_from_segments(md, segments)
    latent = apply_layer_gr_transform(
        md, projected, layer_id, segments, np.random.default_rng(13), correlated_noise_scale=0.0
    )
    observed = apply_tool_response(md, latent, build_gaussian_tool_kernel(2.0, 1.0))
    result = sample_layered_signal_mcmc(
        md,
        observed,
        typewell,
        segments,
        np.random.default_rng(14),
        initial_tvt=50.0,
        top_tvt=0.0,
        bottom_tvt=100.0,
        tool_kernel=build_gaussian_tool_kernel(2.0, 1.0),
        n_samples=3,
        burn_in=10,
        thin=2,
        max_abs_velocity=0.02,
    )
    assert result.parameter_samples.shape[0] == 3
    assert result.posterior_tvt_mean.shape == md.shape
    assert np.isfinite(result.posterior_gr_mean).all()


def test_topology_moves_and_mcmc_diagnostics() -> None:
    md = np.arange(0.0, 1200.0, 1.0)
    segments = sample_layer_segments(
        md,
        np.random.default_rng(21),
        min_thickness_ft=250.0,
        max_thickness_ft=450.0,
    )
    for move in ("shift", "split", "merge"):
        proposed, used_move = propose_layer_topology(
            segments, np.random.default_rng(22), move=move, min_thickness_ft=100.0
        )
        assert used_move == move
        assert proposed[0].start_md == segments[0].start_md
        assert proposed[-1].end_md == segments[-1].end_md
    chains = np.stack([
        np.random.default_rng(seed).normal(size=(30, 3))
        for seed in (1, 2, 3)
    ])
    ess = effective_sample_size(chains.reshape(-1, 3))
    rhat = gelman_r_hat(chains)
    diagnostics = summarize_mcmc_diagnostics(chains, [0.25, 0.30, 0.28])
    assert np.isfinite(ess).all()
    assert np.isfinite(rhat).all()
    assert diagnostics.acceptance_rate == np.mean([0.25, 0.30, 0.28])


def test_layered_forward_torch_batch() -> None:
    torch = pytest.importorskip("torch")
    md_np = np.arange(0.0, 300.0, 1.0)
    segments = sample_layer_segments(
        md_np,
        np.random.default_rng(31),
        min_thickness_ft=100.0,
        max_thickness_ft=160.0,
    )
    n_layers = len(segments)
    params = torch.zeros(2, 4 * n_layers)
    params[:, 3 * n_layers :] = 1.0
    kernel = build_gaussian_tool_kernel_torch(2.0, 1.0, device="cpu")
    tvt, gr = layered_forward_model_torch(
        torch.tensor(md_np),
        torch.linspace(0.0, 100.0, 101),
        torch.linspace(40.0, 120.0, 101),
        segments,
        params,
        initial_tvt=50.0,
        top_tvt=0.0,
        bottom_tvt=100.0,
        kernel=kernel,
    )
    assert tvt.shape == (2, len(md_np))
    assert gr.shape == (2, len(md_np))
    assert torch.isfinite(tvt).all()
    assert torch.isfinite(gr).all()
