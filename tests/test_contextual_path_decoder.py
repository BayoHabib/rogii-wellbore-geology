from __future__ import annotations

import torch

from models.contextual_path_decoder import (
    ContextualPathDecoder,
    ContextualPathDecoderConfig,
    ContextualPathLossConfig,
    contextual_path_objective,
)


def make_inputs():
    torch.manual_seed(7)
    batch, steps, candidates, rates, embedding = 2, 6, 5, 3, 8
    candidate_tvt = torch.arange(candidates, dtype=torch.float32)[None, None, :].expand(batch, steps, -1) * 5.0
    return {
        "horizontal_embedding": torch.randn(batch, steps, embedding),
        "typewell_embedding": torch.randn(batch, steps, candidates, rates, embedding),
        "rate_logits": torch.randn(batch, steps, candidates, rates),
        "local_logits": torch.randn(batch, steps, candidates),
        "candidate_tvt": candidate_tvt,
        "candidate_rates": torch.randn(batch, steps, candidates, rates) * 0.05,
        "candidate_valid": torch.ones(batch, steps, candidates, dtype=torch.bool),
        "md": torch.arange(steps, dtype=torch.float32)[None, :].expand(batch, -1) * 10.0,
        "teacher_index": torch.full((batch, steps), 2, dtype=torch.long),
    }


def make_model() -> ContextualPathDecoder:
    return ContextualPathDecoder(
        ContextualPathDecoderConfig(
            matcher_embedding_dim=8,
            token_dim=16,
            set_slots=2,
            temporal_dim=16,
            temporal_layers=1,
            temporal_heads=4,
            temporal_ff_dim=32,
            decoder_hidden_dim=16,
            dropout=0.0,
            max_refinement_ft=5.0,
        )
    )


def make_physical_model() -> ContextualPathDecoder:
    return ContextualPathDecoder(
        ContextualPathDecoderConfig(
            matcher_embedding_dim=8,
            token_dim=16,
            set_slots=2,
            temporal_dim=16,
            temporal_layers=1,
            temporal_heads=4,
            temporal_ff_dim=32,
            decoder_hidden_dim=16,
            dropout=0.0,
            physical_candidate_attention=True,
            physical_path_transition=True,
            physical_neighbor_offsets=(-1, 1),
            physical_edge_hidden_dim=16,
        )
    )


def test_teacher_forced_joint_decoder_shapes_and_backward() -> None:
    inputs = make_inputs()
    model = make_model()
    output = model(**inputs)
    assert output["logits"].shape == inputs["candidate_tvt"].shape
    assert output["fine_offset"].shape == inputs["candidate_tvt"].shape
    target = torch.full(inputs["candidate_tvt"].shape[:2], 10.0)
    loss, parts = contextual_path_objective(
        output,
        inputs["candidate_tvt"],
        target,
        torch.ones_like(target, dtype=torch.bool),
        inputs["candidate_valid"],
        ContextualPathLossConfig(tolerance_ft=2.0),
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.candidate_encoder.slot_queries.grad is not None
    assert model.path_query.weight.grad is not None
    assert model.refinement_head[-1].weight.grad is not None


def test_beam_search_honors_visible_indices_and_bounds_refinement() -> None:
    inputs = make_inputs()
    model = make_model().eval()
    visible = torch.zeros(inputs["teacher_index"].shape, dtype=torch.bool)
    visible[:, :2] = True
    result = model.beam_search(
        inputs["horizontal_embedding"],
        inputs["typewell_embedding"],
        inputs["rate_logits"],
        inputs["local_logits"],
        inputs["candidate_tvt"],
        inputs["candidate_rates"],
        inputs["candidate_valid"],
        inputs["md"],
        inputs["teacher_index"],
        visible,
        beam_width=3,
    )
    assert result["path_index"].shape == inputs["teacher_index"].shape
    assert torch.equal(result["path_index"][:, :2], inputs["teacher_index"][:, :2])
    assert torch.all((result["refined_tvt"] - result["path_tvt"]).abs() <= 5.0 + 1.0e-5)


def test_scheduled_rollout_adds_transition_loss_and_backward() -> None:
    inputs = make_inputs()
    model = make_model()
    visible = torch.zeros(inputs["teacher_index"].shape, dtype=torch.bool)
    visible[:, :2] = True
    output = model.scheduled_forward(
        inputs["horizontal_embedding"],
        inputs["typewell_embedding"],
        inputs["rate_logits"],
        inputs["local_logits"],
        inputs["candidate_tvt"],
        inputs["candidate_rates"],
        inputs["candidate_valid"],
        inputs["md"],
        inputs["teacher_index"],
        visible,
        teacher_probability=0.5,
    )
    target = torch.full(inputs["candidate_tvt"].shape[:2], 10.0)
    loss, parts = contextual_path_objective(
        output,
        inputs["candidate_tvt"],
        target,
        torch.ones_like(target, dtype=torch.bool),
        inputs["candidate_valid"],
        ContextualPathLossConfig(tolerance_ft=2.0, transition_weight=0.1),
    )
    assert parts["transition_loss"] >= 0.0
    loss.backward()
    assert model.decoder.weight_hh_l0.grad is not None


def test_physical_candidate_attention_uses_relative_xy_and_backward() -> None:
    inputs = make_inputs()
    xy = torch.stack(
        [inputs["md"], 0.25 * inputs["md"]], dim=-1
    )
    model = make_physical_model().eval()
    output = model(**inputs, trajectory_xy=xy)
    shifted = model(**inputs, trajectory_xy=xy + torch.tensor([10000.0, -5000.0]))
    torch.testing.assert_close(output["logits"], shifted["logits"], rtol=1.0e-5, atol=1.0e-5)
    output["logits"].sum().backward()
    assert model.physical_attention.edge_score[-1].weight.grad is not None
    assert model.physical_transition.learned_score[-1].weight.grad is not None


def test_physical_path_transition_penalizes_rate_incompatible_jump() -> None:
    model = make_physical_model()
    transition = model.physical_transition
    assert transition is not None
    for parameter in transition.learned_score.parameters():
        torch.nn.init.zeros_(parameter)
    score = transition(
        candidate_tvt=torch.tensor([[1.0, 51.0]]),
        previous_tvt=torch.tensor([0.0]),
        previous_rates=torch.tensor([[0.10, 0.11, 0.09]]),
        previous_slope=torch.tensor([0.0]),
        slope_valid=torch.tensor([False]),
        corner_logit=torch.tensor([-10.0]),
        delta_md=torch.tensor([10.0]),
        delta_xy=torch.tensor([[10.0, 0.0]]),
    )
    assert score[0, 0] > score[0, 1]


def test_corner_gate_allows_a_rate_compatible_slope_change() -> None:
    model = make_physical_model()
    transition = model.physical_transition
    assert transition is not None
    for parameter in transition.learned_score.parameters():
        torch.nn.init.zeros_(parameter)
    common = dict(
        candidate_tvt=torch.tensor([[10.0]]),
        previous_tvt=torch.tensor([0.0]),
        previous_rates=torch.tensor([[1.0, 0.9, 1.1]]),
        previous_slope=torch.tensor([0.0]),
        slope_valid=torch.tensor([True]),
        delta_md=torch.tensor([10.0]),
        delta_xy=torch.tensor([[10.0, 0.0]]),
    )
    continuation = transition(**common, corner_logit=torch.tensor([-10.0]))
    corner = transition(**common, corner_logit=torch.tensor([10.0]))
    assert corner[0, 0] > continuation[0, 0]
