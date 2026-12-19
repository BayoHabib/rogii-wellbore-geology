import torch

from models.dense_contextual_typewell_matcher import (
    DenseContextualLossConfig,
    DenseContextualMatcherConfig,
    DenseContextualTypewellMatcher,
    dense_contextual_objective,
)


def _batch(batch=2, n_md=32, n_tvt=40):
    torch.manual_seed(7)
    md = torch.linspace(10000.0, 11200.0, n_md)[None].expand(batch, -1)
    tvt = torch.linspace(12000.0, 12120.0, n_tvt)[None].expand(batch, -1)
    true = 12030.0 + 12.0 * torch.sin(torch.linspace(0, 4, n_md))[None].expand(batch, -1)
    typewell = torch.sin(torch.linspace(0, 12, n_tvt))[None].expand(batch, -1)
    horizontal = torch.sin(torch.linspace(0, 8, n_md))[None].expand(batch, -1)
    denoised = 0.8 * horizontal
    distance = (tvt[:, None] - true[:, :, None]).abs()
    probability = torch.softmax(-distance / 4.0, dim=-1)
    xy = torch.stack(
        [
            torch.linspace(0, 900, n_md),
            100 * torch.sin(torch.linspace(0, 3, n_md)),
        ],
        dim=-1,
    )[None].expand(batch, -1, -1)
    visible = torch.zeros(batch, n_md)
    visible[:, :4] = 1
    future = ~visible.bool()
    return horizontal, denoised, typewell, probability, md, tvt, xy, visible, true, future


def _model():
    return DenseContextualTypewellMatcher(
        DenseContextualMatcherConfig(
            signal_hidden=16,
            embedding_dim=16,
            correlation_groups=4,
            interaction_channels=3,
            context_channels=16,
            context_blocks=3,
            transition_hidden=16,
            dropout=0.0,
        )
    )


def test_dense_contextual_matcher_shapes_and_backward():
    values = _batch()
    model = _model()
    output = model(*values[:8])
    assert output["local_logits"].shape == (2, 32, 40)
    assert output["contextual_logits"].shape == (2, 32, 40)
    loss, parts = dense_contextual_objective(
        model,
        output["contextual_logits"],
        values[2],
        values[5],
        values[8],
        values[4],
        values[6],
        values[9],
        DenseContextualLossConfig(transition_k=8, transition_stride=2),
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.horizontal_encoder.stem[0].weight.grad is not None
    assert model.typewell_encoder.stem[0].weight.grad is not None
    assert model.context_head.weight.grad is not None
    assert model.transition[0].weight.grad is not None


def test_contextual_residual_is_identity_at_initialization():
    values = _batch(batch=1)
    model = _model().eval()
    output = model(*values[:8])
    torch.testing.assert_close(output["contextual_logits"], output["local_logits"])


def test_contextual_residual_can_be_bounded():
    values = _batch(batch=1)
    model = DenseContextualTypewellMatcher(
        DenseContextualMatcherConfig(
            signal_hidden=16,
            embedding_dim=16,
            correlation_groups=4,
            interaction_channels=3,
            context_channels=16,
            context_blocks=2,
            transition_hidden=16,
            dropout=0.0,
            context_residual_limit=0.75,
        )
    ).eval()
    with torch.no_grad():
        model.context_head.weight.fill_(20.0)
        model.context_head.bias.fill_(20.0)
    output = model(*values[:8])
    residual = output["contextual_logits"] - output["local_logits"]
    assert residual.abs().amax() <= 0.75001


def test_better_physical_logits_reduce_position_and_recall_loss():
    values = _batch(batch=1)
    model = _model()
    distance = (values[5][:, None] - values[8][:, :, None]).abs()
    good = -distance
    bad = distance
    config = DenseContextualLossConfig(
        alias_weight=0.0, transition_weight=0.0
    )
    good_loss, good_parts = dense_contextual_objective(
        model, good, values[2], values[5], values[8], values[4], values[6], values[9],
        config, include_transition=False,
    )
    bad_loss, bad_parts = dense_contextual_objective(
        model, bad, values[2], values[5], values[8], values[4], values[6], values[9],
        config, include_transition=False,
    )
    assert good_loss < bad_loss
    assert good_parts["positive_mass"] > bad_parts["positive_mass"]


def test_hard_negative_and_preservation_losses_target_context_ranking():
    values = _batch(batch=1)
    model = _model()
    distance = (values[5][:, None] - values[8][:, :, None]).abs()
    reference = -distance
    corrupted = reference.clone()
    corrupted = corrupted + 12.0 * (distance >= 20.0)
    config = DenseContextualLossConfig(
        position_weight=0.0,
        recall_weight=0.0,
        alias_weight=0.0,
        transition_weight=0.0,
        hard_negative_weight=1.0,
        hard_negative_k=8,
        preservation_weight=0.1,
    )
    good_loss, good_parts = dense_contextual_objective(
        model, reference, values[2], values[5], values[8], values[4], values[6],
        values[9], config, include_transition=False, reference_logits=reference,
    )
    bad_loss, bad_parts = dense_contextual_objective(
        model, corrupted, values[2], values[5], values[8], values[4], values[6],
        values[9], config, include_transition=False, reference_logits=reference,
    )
    assert bad_loss > good_loss
    assert bad_parts["hard_negative_loss"] > good_parts["hard_negative_loss"]
    assert bad_parts["preservation_loss"] > good_parts["preservation_loss"]
