import torch

from tvt_contextual.gating import (
    ConservativeRetractionGate,
    blend_with_anchor,
    posterior_diagnostics,
)


def test_gate_retracts_more_under_high_uncertainty():
    gate = ConservativeRetractionGate(learnable=False)
    low_uncertainty = gate(
        entropy=torch.tensor([[0.1]]),
        margin=torch.tensor([[2.0]]),
        geometry_agreement=torch.tensor([[0.9]]),
        boundary_confidence=torch.tensor([[0.8]]),
    )
    high_uncertainty = gate(
        entropy=torch.tensor([[0.95]]),
        margin=torch.tensor([[0.05]]),
        geometry_agreement=torch.tensor([[0.2]]),
        boundary_confidence=torch.tensor([[0.1]]),
    )
    assert low_uncertainty.item() > high_uncertainty.item()


def test_blending_returns_anchor_when_alpha_zero():
    structured = torch.tensor([[1.0, 2.0, 3.0]])
    anchor = torch.tensor([10.0])
    alpha = torch.zeros_like(structured)
    result = blend_with_anchor(structured, anchor, alpha)
    assert torch.allclose(result, torch.full_like(structured, 10.0))


def test_posterior_diagnostics_detect_ambiguous_scores():
    ambiguous = torch.zeros(1, 2, 3, 2)
    confident = ambiguous.clone()
    confident[0, :, 1, 0] = 10.0
    d_amb = posterior_diagnostics(ambiguous)
    d_conf = posterior_diagnostics(confident)
    assert torch.all(d_amb["entropy"] > d_conf["entropy"])
    assert torch.all(d_amb["margin"] < d_conf["margin"])
