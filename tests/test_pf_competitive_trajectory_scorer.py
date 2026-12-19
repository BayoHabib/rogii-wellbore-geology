import torch

from models.geological_signal_encoder import GeologicalSignalEncoder, GeologicalSignalEncoderConfig
from models.pf_competitive_trajectory_scorer import (
    PFCompetitiveTrajectoryScorer,
    PFSignalMatcherConfig,
    PFSignalSetMatcher,
    pf_competitive_loss,
    pf_signal_matcher_loss,
)


def test_competitive_scorer_shapes_and_backward():
    torch.manual_seed(3)
    batch_size, candidates, length = 2, 5, 64
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(
            hidden_channels=24,
            embedding_channels=12,
            expansion=2,
            context_scales_ft=(8.0, 24.0),
        )
    )
    model = PFCompetitiveTrajectoryScorer(encoder, hidden_channels=24)
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    anchor_indicator = torch.zeros(batch_size, candidates, dtype=torch.bool)
    anchor_indicator[:, 1] = True
    candidate_tvt = 100.0 + torch.randn(batch_size, candidates, length).cumsum(-1)
    batch = {
        "horizontal": torch.randn(batch_size, 2, length),
        "candidates": torch.randn(batch_size, candidates, 2, length),
        "mask": mask,
        "candidate_mask": mask[:, None].expand(-1, candidates, -1),
        "candidate_tvt": candidate_tvt,
        "anchor_tvt": torch.full((batch_size,), 100.0),
        "physical_score": torch.randn(batch_size, candidates),
        "autocorrelation": torch.tensor([0.2, 0.9]),
        "anchor_indicator": anchor_indicator,
        "candidate_error_ft": torch.tensor(
            [[0.0, 2.0, 4.0, 8.0, 12.0], [3.0, 0.5, 5.0, 9.0, 15.0]]
        ),
    }
    output = model(batch)
    assert output["score"].shape == (batch_size, candidates)
    assert output["local_score"].shape == (batch_size, candidates, length)
    loss, metrics = pf_competitive_loss(batch, output)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert 0.0 <= float(metrics["top1_accuracy"]) <= 1.0


def test_anchor_target_uses_physical_error_not_candidate_identity():
    score = torch.tensor([[0.0, 2.0, -1.0]], requires_grad=True)
    batch = {
        "candidate_error_ft": torch.tensor([[4.0, 1.0, 8.0]]),
        "anchor_indicator": torch.tensor([[True, False, False]]),
        "physical_score": torch.tensor([[0.1, 0.8, -0.2]]),
    }
    loss, metrics = pf_competitive_loss(batch, {"score": score})
    assert torch.isfinite(loss)
    assert float(metrics["anchor_accuracy"]) == 1.0
    loss.backward()


def test_signal_set_matcher_is_candidate_permutation_equivariant():
    torch.manual_seed(13)
    batch_size, candidates, length = 2, 6, 48
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(
            hidden_channels=24,
            embedding_channels=12,
            expansion=2,
            context_scales_ft=(8.0, 24.0),
            dropout=0.0,
        )
    )
    model = PFSignalSetMatcher(
        encoder,
        PFSignalMatcherConfig(
            hidden_channels=24,
            set_attention_heads=4,
            set_attention_layers=1,
            dropout=0.0,
        ),
    ).eval()
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    batch = {
        "horizontal": torch.randn(batch_size, 2, length),
        "candidates": torch.randn(batch_size, candidates, 2, length),
        "mask": mask,
        "candidate_mask": mask[:, None].expand(-1, candidates, -1),
        "candidate_error_ft": torch.rand(batch_size, candidates) * 20.0,
        "physical_score": torch.randn(batch_size, candidates),
    }
    order = torch.tensor([3, 0, 5, 1, 4, 2])
    with torch.no_grad():
        reference = model(batch)["score"]
        permuted_batch = dict(batch)
        permuted_batch["candidates"] = batch["candidates"][:, order]
        permuted_batch["candidate_mask"] = batch["candidate_mask"][:, order]
        permuted = model(permuted_batch)["score"]
    torch.testing.assert_close(permuted, reference[:, order], atol=1.0e-5, rtol=1.0e-5)


def test_signal_set_matcher_soft_listwise_loss_backward():
    torch.manual_seed(17)
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(
            hidden_channels=16,
            embedding_channels=8,
            expansion=2,
            context_scales_ft=(8.0, 24.0),
        )
    )
    model = PFSignalSetMatcher(
        encoder,
        PFSignalMatcherConfig(
            hidden_channels=16,
            set_attention_heads=4,
            set_attention_layers=1,
        ),
    )
    mask = torch.ones(2, 32, dtype=torch.bool)
    batch = {
        "horizontal": torch.randn(2, 2, 32),
        "candidates": torch.randn(2, 5, 2, 32),
        "mask": mask,
        "candidate_mask": mask[:, None].expand(-1, 5, -1),
        "candidate_error_ft": torch.tensor(
            [[0.0, 1.0, 4.0, 9.0, 15.0], [3.0, 0.5, 5.0, 8.0, 12.0]]
        ),
        "physical_score": torch.randn(2, 5),
    }
    output = model(batch)
    loss, metrics = pf_signal_matcher_loss(batch, output)
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["selected_rmse_ft"])
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
