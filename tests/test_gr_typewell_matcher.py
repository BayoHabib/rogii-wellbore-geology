import torch

from models.gr_typewell_matcher import (
    GRTypewellMatcher,
    MatcherConfig,
    matcher_loss,
)


def test_matcher_supports_multi_candidate_windows_and_masks():
    torch.manual_seed(4)
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=4,
            candidate_channels=3,
            trajectory_dim=8,
            candidate_feature_dim=12,
            hidden=32,
            embedding_dim=24,
            kernels=(5, 9),
            pair_hidden=32,
            candidate_context_layers=1,
            candidate_context_heads=4,
            local_rerank_hidden=16,
            local_rerank_weight=0.5,
            anchor_aware_score=True,
            anchor_aware_hidden=12,
        )
    )
    query = torch.randn(3, 4, 64)
    candidates = torch.randn(3, 5, 3, 64)
    query_mask = torch.ones(3, 64, dtype=torch.bool)
    candidate_mask = torch.ones(3, 5, 64, dtype=torch.bool)
    candidate_valid = torch.tensor(
        [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool
    )
    outputs = model(
        query,
        candidates,
        query_mask,
        candidate_mask,
        candidate_valid,
        trajectory=torch.randn(3, 8),
        candidate_features=torch.randn(3, 5, 12),
    )
    assert outputs["query_embedding"].shape == (3, 24)
    assert outputs["candidate_embeddings"].shape == (3, 5, 24)
    assert outputs["retrieval_logits"].shape == (3, 5)
    assert outputs["global_score"].shape == (3, 5)
    assert outputs["local_score"].shape == (3, 5)
    assert outputs["anchor_bias"].shape == (3, 5)
    assert outputs["anchor_local_gate"].shape == (3, 5)
    assert outputs["score_logits"].shape == (3, 5)
    assert outputs["delta_tvt"].shape == (3, 5)
    assert torch.isfinite(outputs["score_logits"][candidate_valid]).all()
    assert torch.allclose(outputs["anchor_bias"][candidate_valid], torch.zeros_like(outputs["anchor_bias"][candidate_valid]))
    assert torch.allclose(outputs["anchor_local_gate"][candidate_valid], torch.ones_like(outputs["anchor_local_gate"][candidate_valid]))


def test_matcher_loss_backpropagates_all_heads():
    torch.manual_seed(5)
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=2,
            candidate_channels=2,
            trajectory_dim=8,
            candidate_feature_dim=12,
            hidden=32,
            embedding_dim=16,
            kernels=(5, 9),
            pair_hidden=24,
            candidate_context_layers=1,
            candidate_context_heads=4,
            local_rerank_hidden=16,
            local_rerank_weight=0.5,
            anchor_aware_score=True,
            anchor_aware_hidden=12,
        )
    )
    outputs = model(
        torch.randn(4, 2, 48),
        torch.randn(4, 3, 2, 48),
        trajectory=torch.randn(4, 8),
        candidate_features=torch.randn(4, 3, 12),
    )
    losses = matcher_loss(
        outputs,
        target_index=torch.tensor([0, 1, 2, 0]),
        delta_target=torch.tensor([1.0, -2.0, 3.0, 0.5]),
        labels=torch.tensor(
            [
                [0.8, 0.1, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.1, 0.8],
                [0.6, 0.2, 0.2],
            ]
        ),
        candidate_tvt=torch.randn(4, 3),
        true_tvt=torch.randn(4),
        loss_candidate_mask=torch.tensor(
            [
                [1, 1, 0],
                [1, 1, 0],
                [0, 1, 1],
                [1, 0, 1],
            ],
            dtype=torch.bool,
        ),
        local_pairwise_weight=0.20,
        near_tvt_radius_ft=16.0,
        sign_target=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        sign_valid=torch.tensor([1, 1, 1, 0], dtype=torch.bool),
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)


def test_anchor_aware_score_requires_tvt_anchor_candidate_features():
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=1,
            candidate_channels=1,
            trajectory_dim=0,
            candidate_feature_dim=12,
            hidden=16,
            embedding_dim=12,
            kernels=(5,),
            pair_hidden=16,
            candidate_context_layers=0,
            local_rerank_hidden=8,
            local_rerank_weight=0.25,
            anchor_aware_score=True,
            anchor_aware_hidden=8,
        )
    )
    query = torch.randn(2, 1, 32)
    candidates = torch.randn(2, 4, 1, 32)
    features = torch.zeros(2, 4, 12)
    features[..., 2] = torch.tensor([[-0.2, 0.0, 0.2, 0.8], [-0.5, 0.1, 0.4, 1.0]])
    features[..., 3] = features[..., 2].abs()
    out = model(query, candidates, candidate_features=features)
    expected = out["global_score"] + float(model.cfg.local_rerank_weight) * out["local_score"]
    assert torch.allclose(out["score_logits"], expected)
    assert torch.allclose(out["anchor_bias"], torch.zeros_like(out["anchor_bias"]))
    assert torch.allclose(out["anchor_local_gate"], torch.ones_like(out["anchor_local_gate"]))
