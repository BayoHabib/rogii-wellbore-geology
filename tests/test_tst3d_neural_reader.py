import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from models.tst3d_neural_reader import (
    TST3DLearnedMatcher,
    TST3DLearnedMatcherConfig,
    TST3DForwardModelReader,
    TST3DForwardReaderConfig,
    linear_sample_typewell,
)


def test_forward_model_reader_recovers_known_affine_structural_correction():
    torch.manual_seed(101)
    lt, points = 220, 64
    x = torch.linspace(0, 1, lt)
    typewell = (
        0.4 * torch.sin(8 * torch.pi * x)
        + 0.2 * torch.sin(23 * torch.pi * x + 0.4)
        + torch.exp(-0.5 * ((x - 0.58) / 0.025).square())
    )[None, None, :]

    geometry = torch.linspace(45, 160, points)[None, :]
    centered = torch.linspace(-1.0, 1.0, points)
    true_offset = 8.0
    true_rate = 0.5
    true_path = geometry + true_offset + true_rate * centered[None, :] * float(points - 1)
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    horizontal = horizontal + 0.015 * torch.randn_like(horizontal)

    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=(-8.0, 0.0, 8.0, 16.0),
            residual_rates=(-0.5, 0.0, 0.5, 1.0),
            evidence_temperature=0.05,
            geometry_prior_sigma_bins=200.0,
        )
    )
    out = model(horizontal, typewell, geometry)

    baseline_rmse = torch.sqrt((geometry - true_path).square().mean())
    best_rmse = torch.sqrt((out["best_index"] - true_path).square().mean())
    expected_rmse = torch.sqrt((out["expected_index"] - true_path).square().mean())
    assert best_rmse < 1.0
    assert expected_rmse < baseline_rmse * 0.35
    assert int(out["hypothesis_logits"].argmax(dim=-1)[0]) == 10


def test_forward_model_reader_preserves_ambiguity_for_flat_gr():
    lt, points = 96, 32
    typewell = torch.ones(1, 1, lt)
    horizontal = torch.ones(1, points)
    geometry = torch.linspace(20, 70, points)[None, :]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=(-8.0, 0.0, 8.0),
            residual_rates=(-0.5, 0.0, 0.5),
            geometry_prior_sigma_bins=1.0e6,
        )
    )

    out = model(horizontal, typewell, geometry)
    entropy = out["hypothesis_entropy"][0]
    max_entropy = torch.log(torch.tensor(float(out["hypothesis_logits"].shape[-1])))
    assert entropy > max_entropy - 1.0e-3
    assert torch.allclose(
        out["hypothesis_probability"],
        torch.full_like(out["hypothesis_probability"], 1.0 / out["hypothesis_probability"].shape[-1]),
        atol=1.0e-4,
    )


def test_forward_model_reader_accepts_single_typewell_for_batched_horizontal_crops():
    torch.manual_seed(102)
    lt, points = 80, 24
    typewell = torch.randn(1, 1, lt)
    geometry = torch.stack([torch.linspace(10, 45, points), torch.linspace(20, 60, points)])
    true_path = geometry + torch.tensor([[4.0], [-4.0]])
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(offsets=(-4.0, 0.0, 4.0), residual_rates=(0.0,))
    )

    out = model(horizontal, typewell, geometry)
    assert out["candidate_index"].shape == (2, 3, points)
    assert out["best_index"].shape == (2, points)
    assert torch.isfinite(out["hypothesis_logits"]).all()


def test_primitive_score_recovers_path_under_gr_gain_and_offset_shift():
    torch.manual_seed(103)
    lt, points = 180, 72
    x = torch.linspace(0, 1, lt)
    typewell = (
        0.6 * torch.sin(7 * torch.pi * x)
        + 0.25 * torch.sin(19 * torch.pi * x + 0.7)
        + 0.5 * torch.exp(-0.5 * ((x - 0.35) / 0.035).square())
    )[None, None, :]
    geometry = torch.linspace(35, 135, points)[None, :]
    centered = torch.linspace(-1.0, 1.0, points)
    true_path = geometry - 8.0 - 0.25 * centered[None, :] * float(points - 1)
    horizontal_clean = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    horizontal_shifted = 1.7 * horizontal_clean + 4.0

    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=(-16.0, -8.0, 0.0, 8.0),
            residual_rates=(-0.5, -0.25, 0.0, 0.25),
            score_mode="primitive",
            evidence_temperature=0.05,
            geometry_prior_sigma_bins=200.0,
        )
    )
    out = model(horizontal_shifted, typewell, geometry)
    best_rmse = torch.sqrt((out["best_index"] - true_path).square().mean())
    assert best_rmse < 1.0


def test_forward_reader_recovers_quadratic_candidate():
    torch.manual_seed(106)
    lt, points = 220, 48
    x = torch.linspace(0, 1, lt)
    typewell = (torch.sin(11 * torch.pi * x) + 0.4 * torch.sin(29 * torch.pi * x + 0.2))[None, None, :]
    geometry = torch.linspace(55, 145, points)[None, :]
    centered = torch.linspace(-1.0, 1.0, points)
    bowl = centered.square() - centered.square().mean()
    true_path = geometry + 0.5 * bowl[None, :] * float(points - 1)
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=(0.0,),
            residual_rates=(0.0,),
            trajectory_family="quadratic",
            curvatures=(-0.5, 0.0, 0.5),
            geometry_prior_sigma_bins=1.0e6,
        )
    )

    out = model(horizontal, typewell, geometry)
    assert torch.sqrt((out["best_index"] - true_path).square().mean()) < 1.0


def test_global_candidate_reference_ignores_geometry_path():
    points = 16
    lt = 101
    geometry_a = torch.linspace(10, 30, points)[None, :]
    geometry_b = torch.linspace(70, 90, points)[None, :]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            candidate_reference_mode="global",
            global_start_fractions=(0.2, 0.4),
            global_end_fractions=(0.6,),
            offsets=(0.0,),
            residual_rates=(0.0,),
        )
    )

    candidates_a = model.candidate_trajectories(geometry_a, lt)
    candidates_b = model.candidate_trajectories(geometry_b, lt)

    assert candidates_a.shape == (1, 2, points)
    assert torch.allclose(candidates_a, candidates_b)
    assert torch.isclose(candidates_a[0, 0, 0], torch.tensor(20.0))
    assert torch.isclose(candidates_a[0, 0, -1], torch.tensor(60.0))


def test_forward_reader_recovers_piecewise_candidate():
    torch.manual_seed(107)
    lt, points = 220, 48
    x = torch.linspace(0, 1, lt)
    typewell = (torch.sin(9 * torch.pi * x) + 0.35 * torch.sin(25 * torch.pi * x + 0.4))[None, None, :]
    geometry = torch.linspace(55, 145, points)[None, :]
    centered = torch.linspace(-1.0, 1.0, points)
    after = ((centered - 0.0) / 1.0).clamp_min(0.0)
    true_path = geometry + 0.5 * after[None, :] * float(points - 1)
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=(0.0,),
            residual_rates=(0.0,),
            trajectory_family="piecewise",
            break_positions=(0.0,),
            post_rate_deltas=(0.0, 0.5),
            rupture_jumps=(0.0,),
            geometry_prior_sigma_bins=1.0e6,
        )
    )

    out = model(horizontal, typewell, geometry)
    assert torch.sqrt((out["best_index"] - true_path).square().mean()) < 1.0


def test_forward_reader_recovers_spline_candidate():
    torch.manual_seed(108)
    lt, points = 220, 48
    x = torch.linspace(0, 1, lt)
    typewell = (torch.sin(10 * torch.pi * x) + 0.3 * torch.sin(31 * torch.pi * x + 0.7))[None, None, :]
    geometry = torch.linspace(55, 145, points)[None, :]
    centered = torch.linspace(-1.0, 1.0, points)
    left_alpha = (centered + 1.0).clamp(0.0, 1.0)
    right_alpha = centered.clamp(0.0, 1.0)
    residual = torch.where(centered <= 0.0, (1.0 - left_alpha) * -12.0, right_alpha * 12.0)
    true_path = geometry + residual[None, :]
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            trajectory_family="spline",
            spline_knot_values=(-12.0, 0.0, 12.0),
            geometry_prior_sigma_bins=1.0e6,
        )
    )

    out = model(horizontal, typewell, geometry)
    assert torch.sqrt((out["best_index"] - true_path).square().mean()) < 1.0


def test_forward_reader_recovers_oscillatory_candidate():
    torch.manual_seed(109)
    lt, points = 220, 48
    x = torch.linspace(0, 1, lt)
    typewell = (torch.sin(12 * torch.pi * x) + 0.25 * torch.sin(33 * torch.pi * x + 0.3))[None, None, :]
    geometry = torch.linspace(55, 145, points)[None, :]
    centered = torch.linspace(-1.0, 1.0, points)
    taper = torch.sin(torch.pi * (centered + 1.0) / 2.0).clamp_min(0.0)
    residual = 8.0 * torch.sin(torch.pi * (centered + 1.0)) * taper
    true_path = geometry + residual[None, :]
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=(0.0,),
            residual_rates=(0.0,),
            trajectory_family="oscillatory",
            oscillation_amplitudes=(0.0, 8.0),
            oscillation_frequencies=(1.0,),
            oscillation_phases=(0.0,),
            geometry_prior_sigma_bins=1.0e6,
        )
    )

    out = model(horizontal, typewell, geometry)
    assert torch.sqrt((out["best_index"] - true_path).square().mean()) < 1.0


def test_learned_matcher_outputs_candidate_logits_and_backpropagates():
    torch.manual_seed(104)
    lt, points = 96, 32
    typewell = torch.randn(1, 1, lt)
    geometry = torch.stack([torch.linspace(15, 55, points), torch.linspace(25, 70, points)])
    true_path = geometry + torch.tensor([[8.0], [-8.0]])
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DLearnedMatcher(
        TST3DLearnedMatcherConfig(
            offsets=(-8.0, 0.0, 8.0),
            residual_rates=(0.0,),
            scorer_hidden=16,
            fixed_score_weight=0.0,
        )
    )

    out = model(horizontal, typewell, geometry)
    target = torch.tensor([2, 0])
    loss = torch.nn.functional.cross_entropy(out["hypothesis_logits"], target)
    loss.backward()

    assert out["hypothesis_logits"].shape == (2, 3)
    assert out["expected_index"].shape == (2, points)
    first_conv = model.scorer.net[0]
    assert first_conv.weight.grad is not None
    assert torch.isfinite(first_conv.weight.grad).all()


def test_geological_sequence_matcher_outputs_candidate_logits_and_backpropagates():
    torch.manual_seed(105)
    lt, points = 128, 40
    x = torch.linspace(0, 1, lt)
    typewell = (
        0.5 * torch.sin(8 * torch.pi * x)
        + 0.15 * torch.sin(21 * torch.pi * x + 0.3)
        + torch.exp(-0.5 * ((x - 0.52) / 0.035).square())
    )[None, None, :]
    geometry = torch.stack([torch.linspace(25, 90, points), torch.linspace(35, 105, points)])
    true_path = geometry + torch.tensor([[8.0], [-8.0]])
    horizontal = linear_sample_typewell(typewell, true_path[:, None, :])[:, 0]
    model = TST3DLearnedMatcher(
        TST3DLearnedMatcherConfig(
            offsets=(-8.0, 0.0, 8.0),
            residual_rates=(0.0,),
            scorer_hidden=16,
            fixed_score_weight=0.0,
            matcher_kind="geological",
        )
    )

    out = model(horizontal, typewell, geometry)
    target = torch.tensor([2, 0])
    loss = torch.nn.functional.cross_entropy(out["hypothesis_logits"], target)
    loss.backward()

    assert out["hypothesis_logits"].shape == (2, 3)
    assert out["expected_index"].shape == (2, points)
    first_conv = model.scorer.encoder.stem[0]
    assert first_conv.weight.grad is not None
    assert torch.isfinite(first_conv.weight.grad).all()
