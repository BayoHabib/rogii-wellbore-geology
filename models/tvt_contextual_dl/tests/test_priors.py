import torch

from tvt_contextual.priors import (
    GeometrySignPrior,
    TransitionCueHead,
    add_geometry_sign_prior,
    add_transition_width_prior,
)
from tvt_contextual.synthetic import make_synthetic_batch


def test_geometry_prior_outputs_valid_distribution():
    batch, _, _ = make_synthetic_batch(batch_size=2)
    prior = GeometrySignPrior(hidden_channels=10)
    logits = prior(batch.md, batch.xyz)
    probabilities = logits.softmax(dim=-1)
    assert logits.shape == (2, batch.n_horizontal, 3)
    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones_like(probabilities[..., 0]),
        atol=1e-6,
    )


def test_transition_head_width_is_positive():
    head = TransitionCueHead(feature_dim=12, minimum_width=0.1)
    output = head(torch.randn(2, 12, 27))
    assert output["transition_width"].shape == (2, 27)
    assert torch.all(output["transition_width"] >= 0.1)
    assert torch.all((output["confidence"] >= 0) & (output["confidence"] <= 1))


def test_priors_preserve_score_shape():
    scores = torch.zeros(2, 13, 17, 5)
    geometry_logits = torch.randn(2, 13, 3)
    speeds = torch.tensor([-0.4, -0.2, 0.0, 0.2, 0.4])
    cues = {
        "boundary_logit": torch.randn(2, 13),
        "transition_width": torch.rand(2, 13) + 0.2,
        "confidence": torch.rand(2, 13),
    }
    out = add_geometry_sign_prior(scores, geometry_logits, speeds, 0.3)
    out = add_transition_width_prior(out, cues, speeds, 0.25, 0.1)
    assert out.shape == scores.shape
    assert torch.all(torch.isfinite(out))
