import numpy as np
import torch

from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.global_pf_curve_data import (
    CachedGlobalCurveBankDataset,
    FLAT_ALIAS_CANDIDATE,
    MICRO_OFFSET_CANDIDATE,
    PF_CANDIDATE,
    TRUTH_CANDIDATE,
    build_global_curve_bank,
    collate_global_curve_banks,
    flattened_pf_alias_paths,
    curve_mode_descriptors,
    select_mode_diverse_curve_indices,
    select_nested_diverse_curve_indices,
)
from models.global_pf_curve_ranker import (
    GlobalCurveRankerConfig,
    GlobalPFCurveRanker,
    anchor_relative_angle_energy,
    angle_tiebreak_scores,
    global_curve_ranking_loss,
)


def _model() -> GlobalPFCurveRanker:
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(
            hidden_channels=16,
            embedding_channels=8,
            expansion=2,
            context_scales_ft=(8.0, 24.0),
            dropout=0.0,
        )
    )
    return GlobalPFCurveRanker(
        encoder,
        GlobalCurveRankerConfig(
            hidden_channels=16,
            global_tokens=8,
            tcn_layers=2,
            set_attention_heads=4,
            set_attention_layers=1,
            dropout=0.0,
        ),
    )


def _batch(batch_size: int = 2, candidates: int = 6, length: int = 48):
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    candidate_mask = mask[:, None].expand(-1, candidates, -1).clone()
    md = torch.linspace(0.0, 200.0, length)[None].expand(batch_size, -1).clone()
    candidate_tvt = 100.0 + torch.randn(batch_size, candidates, length).cumsum(-1) * 0.1
    return {
        "horizontal": torch.randn(batch_size, 2, length),
        "candidates": torch.randn(batch_size, candidates, 2, length),
        "mask": mask,
        "candidate_mask": candidate_mask,
        "candidate_tvt": candidate_tvt,
        "candidate_valid": torch.ones(batch_size, candidates, dtype=torch.bool),
        "md": md,
        "candidate_error_ft": torch.tensor(
            [[0.0, 0.5, 2.0, 5.0, 12.0, 30.0], [4.0, 1.0, 0.5, 7.0, 15.0, 25.0]]
        ),
    }


def test_global_curve_ranker_shapes_loss_and_backward():
    torch.manual_seed(7)
    model = _model()
    batch = _batch()
    output = model(batch)
    assert output["score"].shape == (2, 6)
    assert output["token_attention"].shape == (2, 6, 8)
    torch.testing.assert_close(output["probability"].sum(dim=1), torch.ones(2))
    torch.testing.assert_close(
        output["token_attention"].sum(dim=-1), torch.ones(2, 6), atol=1.0e-5, rtol=1.0e-5
    )
    loss, metrics = global_curve_ranking_loss(batch, output)
    assert torch.isfinite(loss)
    assert "top5_recall_5ft" in metrics
    assert torch.isfinite(metrics["selected_mse_ft2"])
    assert torch.isfinite(metrics["oracle_mse_ft2"])
    assert torch.isfinite(metrics["top5_diameter_rmse_ft"])
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_top64_objective_prefers_physical_shortlist_and_reports_homogeneity():
    errors = torch.arange(80, dtype=torch.float32)[None]
    batch = {
        "candidate_error_ft": errors,
        "candidate_valid": torch.ones_like(errors, dtype=torch.bool),
    }
    correct_score = (-errors).clone().requires_grad_(True)
    reversed_score = errors.clone().requires_grad_(True)
    correct_loss, correct_metrics = global_curve_ranking_loss(
        batch,
        {
            "score": correct_score,
            "confidence": torch.ones(1),
        },
    )
    reversed_loss, reversed_metrics = global_curve_ranking_loss(
        batch,
        {
            "score": reversed_score,
            "confidence": torch.ones(1),
        },
    )
    assert float(correct_loss) < float(reversed_loss)
    assert float(correct_metrics["top64_recall_5ft"]) == 1.0
    assert float(reversed_metrics["top64_recall_5ft"]) == 0.0
    assert float(correct_metrics["top64_precision_5ft"]) == 6.0 / 64.0
    assert float(reversed_metrics["top64_precision_5ft"]) == 0.0
    assert float(correct_metrics["bank_top64_precision_ceiling_5ft"]) == 6.0 / 64.0
    assert float(correct_metrics["top64_q90_error_ft"]) < float(
        reversed_metrics["top64_q90_error_ft"]
    )
    correct_loss.backward()
    assert torch.isfinite(correct_score.grad).all()


def test_global_curve_ranker_is_candidate_permutation_equivariant():
    torch.manual_seed(11)
    model = _model().eval()
    batch = _batch(batch_size=1)
    order = torch.tensor([3, 0, 5, 1, 4, 2])
    with torch.no_grad():
        reference = model(batch)["score"]
        permuted_batch = dict(batch)
        for key in (
            "candidates",
            "candidate_mask",
            "candidate_tvt",
            "candidate_valid",
            "candidate_error_ft",
        ):
            permuted_batch[key] = batch[key][:, order]
        permuted = model(permuted_batch)["score"]
    torch.testing.assert_close(permuted, reference[:, order], atol=2.0e-5, rtol=2.0e-5)


def test_global_curve_ranker_ignores_padded_candidates():
    torch.manual_seed(19)
    model = _model().eval()
    batch = _batch(batch_size=1)
    batch["candidate_valid"][:, -1] = False
    batch["candidate_mask"][:, -1] = False
    with torch.no_grad():
        output = model(batch)
    assert float(output["score"][0, -1]) == -1.0e4
    assert float(output["probability"][0, -1]) == 0.0
    assert torch.isfinite(output["score"][0, :-1]).all()


def test_anchor_angle_energy_uses_physical_md_and_ignores_translation():
    md = torch.arange(0.0, 257.0)[None]
    flat = torch.full_like(md, 100.0)
    rising = 100.0 + 0.1 * md
    paths = torch.stack([flat, rising], dim=1)
    mask = torch.ones_like(paths, dtype=torch.bool)
    energy = anchor_relative_angle_energy(paths, md, mask)
    translated = anchor_relative_angle_energy(paths + 500.0, md, mask)
    torch.testing.assert_close(energy, translated)
    assert float(energy[0, 0]) == 0.0
    assert float(energy[0, 1]) > 5.0


def test_angle_tiebreak_only_operates_inside_neural_shortlist():
    score = torch.tensor([[10.0, 9.0, 8.0, 7.0]])
    angle = torch.tensor([[3.0, 1.0, 2.0, 0.0]])
    valid = torch.ones_like(score, dtype=torch.bool)
    selection = angle_tiebreak_scores(score, angle, valid, shortlist=3)
    assert int(selection.argmax(dim=1)[0]) == 1
    assert float(selection[0, 3]) == -1.0e4
    mixed_precision = angle_tiebreak_scores(
        score.to(torch.bfloat16), angle.float(), valid, shortlist=3
    )
    assert mixed_precision.dtype == torch.bfloat16
    assert int(mixed_precision.argmax(dim=1)[0]) == 1


def test_build_and_collate_global_curve_banks():
    md = np.linspace(0.0, 300.0, 101)
    typewell_tvt = np.linspace(-50.0, 50.0, 401)
    typewell_gr = 60.0 + 15.0 * np.sin(typewell_tvt / 5.0)
    truth = 3.0 + 0.02 * md
    candidates = np.stack([truth, truth + 1.0, truth - 5.0])
    observed = np.interp(truth, typewell_tvt, typewell_gr)
    first = build_global_curve_bank(
        md=md,
        observed_gr=observed,
        candidate_tvt=candidates,
        typewell_tvt=typewell_tvt,
        typewell_gr=typewell_gr,
        true_tvt=truth,
        candidate_kind=np.asarray(
            [TRUTH_CANDIDATE, MICRO_OFFSET_CANDIDATE, PF_CANDIDATE]
        ),
        max_points=64,
    )
    second = build_global_curve_bank(
        md=md[:80],
        observed_gr=observed[:80],
        candidate_tvt=candidates[:2, :80],
        typewell_tvt=typewell_tvt,
        typewell_gr=typewell_gr,
        true_tvt=truth[:80],
        candidate_kind=np.asarray([TRUTH_CANDIDATE, PF_CANDIDATE]),
        max_points=48,
    )
    batch = collate_global_curve_banks([first, second])
    assert batch["horizontal"].shape == (2, 2, 64)
    assert batch["candidates"].shape == (2, 3, 2, 64)
    assert batch["candidate_valid"].tolist() == [[True, True, True], [True, True, False]]
    assert batch["candidate_kind"].tolist() == [
        [TRUTH_CANDIDATE, MICRO_OFFSET_CANDIDATE, PF_CANDIDATE],
        [TRUTH_CANDIDATE, PF_CANDIDATE, -1],
    ]
    torch.testing.assert_close(batch["candidate_error_ft"][0, :3], torch.tensor([0.0, 1.0, 5.0]))


def test_flat_aliases_are_anchored_and_dynamic_bank_can_exclude_truth():
    points = 80
    coordinate = np.linspace(0.0, 1.0, points, dtype=np.float32)
    paths = np.stack([100.0 + scale * coordinate for scale in range(1, 33)])
    scores = np.linspace(-2.0, 2.0, len(paths), dtype=np.float32)
    aliases = flattened_pf_alias_paths(paths, scores, 6, seed=17)
    assert aliases.shape == (6, points)
    np.testing.assert_allclose(aliases[:, 0], 100.0)
    assert np.std(aliases[:, -1]) > 0.0

    dataset = object.__new__(CachedGlobalCurveBankDataset)
    dataset.candidate_count = 16
    dataset.truth_probability = 0.0
    dataset.micro_offset_probability = 0.0
    dataset.flat_aliases = 3
    kinds = torch.tensor(
        [TRUTH_CANDIDATE]
        + [MICRO_OFFSET_CANDIDATE] * 8
        + [FLAT_ALIAS_CANDIDATE] * 6
        + [PF_CANDIDATE] * 32
    )
    sample = {
        "candidates": torch.zeros(len(kinds), 2, points),
        "candidate_kind": kinds,
        "candidate_prior_score": torch.cat(
            [torch.full((15,), float("nan")), torch.arange(32, dtype=torch.float32)]
        ),
    }
    selected = dataset._sample_indices(sample)
    selected_kinds = kinds[selected]
    assert len(selected) == 16
    assert not bool((selected_kinds == TRUTH_CANDIDATE).any())
    assert not bool((selected_kinds == MICRO_OFFSET_CANDIDATE).any())
    assert int((selected_kinds == FLAT_ALIAS_CANDIDATE).sum()) == 3
    assert int((selected_kinds == PF_CANDIDATE).sum()) == 13


def test_dynamic_bank_contains_pf_teacher_neighbours_and_signal_aliases():
    dataset = object.__new__(CachedGlobalCurveBankDataset)
    dataset.candidate_count = 32
    dataset.truth_probability = 0.0
    dataset.micro_offset_probability = 0.0
    dataset.flat_aliases = 0
    dataset.near_pf_fraction = 0.25
    dataset.signal_alias_fraction = 0.25
    dataset.signal_alias_gap_ft = 5.0
    candidates = torch.full((100, 2, 32), 5.0)
    candidates[:, 1] = 1.0
    candidates[90, 0] = 0.0  # excellent GR match, deliberately wrong TVT
    sample = {
        "horizontal": torch.stack([torch.zeros(32), torch.ones(32)]),
        "mask": torch.ones(32, dtype=torch.bool),
        "candidates": candidates,
        "candidate_mask": torch.ones(100, 32, dtype=torch.bool),
        "candidate_kind": torch.full((100,), PF_CANDIDATE),
        "candidate_error_ft": torch.arange(100, dtype=torch.float32),
        "candidate_prior_score": torch.arange(100, dtype=torch.float32),
    }
    selected = dataset._sample_indices(sample)
    assert len(selected) == 32
    assert 0 in selected  # operational PF teacher
    assert set(range(8)).issubset(set(selected.tolist()))
    assert 90 in selected  # hard signal alias


def test_nested_curve_selection_preserves_prefixes_and_diversity():
    coordinate = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    paths = np.stack(
        [100.0 + index * coordinate + 0.2 * np.sin((index + 1) * coordinate) for index in range(40)]
    )
    scores = np.linspace(-1.0, 1.0, len(paths), dtype=np.float32)
    order16 = select_nested_diverse_curve_indices(paths, scores, 16)
    order32 = select_nested_diverse_curve_indices(paths, scores, 32)
    np.testing.assert_array_equal(order16, order32[:16])
    assert len(np.unique(order32)) == 32
    assert int(np.argmax(scores)) == int(order32[0])


def test_mode_diverse_selection_is_nested_and_preserves_distinct_paths():
    points = 96
    anchor = 23
    coordinate = np.linspace(0.0, 1.0, points - anchor, dtype=np.float32)
    visible = np.full(anchor, 100.0, dtype=np.float32)
    paths = []
    for offset in (-12.0, -6.0, 0.0, 6.0, 12.0):
        for curvature in (-1.0, 0.0, 1.0):
            future = 100.0 + offset * coordinate + curvature * coordinate**2
            paths.append(np.concatenate([visible, future]))
    paths = np.asarray(paths, dtype=np.float32)
    scores = np.linspace(-2.0, 2.0, len(paths), dtype=np.float32)
    order8 = select_mode_diverse_curve_indices(
        paths, scores, 8, anchor_index=anchor, mode_bin_ft=2.0
    )
    order12 = select_mode_diverse_curve_indices(
        paths, scores, 12, anchor_index=anchor, mode_bin_ft=2.0
    )
    np.testing.assert_array_equal(order8, order12[:8])
    assert int(order12[0]) == int(np.argmax(scores))
    assert len(np.unique(order12)) == 12
    descriptors = curve_mode_descriptors(paths[order8], anchor_index=anchor)
    assert float(np.ptp(descriptors[:, -1])) >= 18.0
