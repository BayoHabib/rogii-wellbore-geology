from __future__ import annotations

import torch

from models.contextual_typewell_matcher import (
    ContextualMatcherLossConfig,
    ContextualTypewellMatcher,
    ContextualTypewellMatcherConfig,
    contextual_matcher_objective,
)


def make_model() -> ContextualTypewellMatcher:
    return ContextualTypewellMatcher(
        ContextualTypewellMatcherConfig(
            horizontal_channels=3,
            patch_size=9,
            hidden_channels=8,
            embedding_dim=16,
            scalar_hidden=8,
        )
    )


def test_contextual_matcher_shapes_and_backward() -> None:
    batch, steps, candidates, width = 2, 5, 4, 9
    model = make_model()
    output = model(
        horizontal_patch=torch.randn(batch, steps, 3, width),
        typewell_patch=torch.randn(batch, steps, candidates, width),
        scalar_mismatch=torch.rand(batch, steps, candidates),
        patch_cost=torch.rand(batch, steps, candidates),
        candidate_rate=torch.randn(batch, steps, candidates) * 0.05,
        horizontal_valid=torch.ones(batch, steps, width, dtype=torch.bool),
        typewell_valid=torch.ones(batch, steps, candidates, width, dtype=torch.bool),
    )
    assert output["logits"].shape == (batch, steps, candidates)
    candidate_tvt = torch.tensor([0.0, 10.0, 20.0, 30.0])[None, None].expand(batch, steps, -1)
    target_tvt = torch.full((batch, steps), 10.0)
    loss, parts = contextual_matcher_objective(
        output,
        candidate_tvt,
        target_tvt,
        torch.ones(batch, steps, dtype=torch.bool),
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.horizontal_encoder.project.weight.grad is not None
    assert model.typewell_encoder.project.weight.grad is not None


def test_physical_mass_loss_rewards_the_correct_candidate() -> None:
    candidate_tvt = torch.tensor([[[0.0, 10.0, 20.0]]])
    target_tvt = torch.tensor([[10.0]])
    valid = torch.ones_like(candidate_tvt, dtype=torch.bool)
    good = {"logits": torch.tensor([[[0.0, 5.0, 0.0]]]), "valid_candidate": valid}
    bad = {"logits": torch.tensor([[[5.0, 0.0, 0.0]]]), "valid_candidate": valid}
    mask = torch.ones(1, 1, dtype=torch.bool)
    config = ContextualMatcherLossConfig(tolerance_ft=2.0, hard_weight=0.25)
    good_loss, good_parts = contextual_matcher_objective(
        good, candidate_tvt, target_tvt, mask, config
    )
    bad_loss, bad_parts = contextual_matcher_objective(
        bad, candidate_tvt, target_tvt, mask, config
    )
    assert good_loss < bad_loss
    assert good_parts["positive_mass"] > bad_parts["positive_mass"]


def test_contextual_matcher_marginalizes_multiple_rates() -> None:
    batch, steps, candidates, rates, width = 2, 4, 3, 3, 9
    model = make_model()
    output = model(
        horizontal_patch=torch.randn(batch, steps, 3, width),
        typewell_patch=torch.randn(batch, steps, candidates, rates, width),
        scalar_mismatch=torch.rand(batch, steps, candidates),
        patch_cost=torch.rand(batch, steps, candidates, rates),
        candidate_rate=torch.randn(batch, steps, candidates, rates) * 0.05,
        horizontal_valid=torch.ones(batch, steps, width, dtype=torch.bool),
        typewell_valid=torch.ones(batch, steps, candidates, rates, width, dtype=torch.bool),
    )
    assert output["logits"].shape == (batch, steps, candidates)
    assert output["rate_logits"].shape == (batch, steps, candidates, rates)
    output["logits"].sum().backward()
    assert model.typewell_encoder.project.weight.grad is not None
