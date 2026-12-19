from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def posterior_diagnostics(scores: Tensor) -> dict[str, Tensor]:
    """Entropie normalisée et marge top-1/top-2 des potentiels locaux."""
    if scores.ndim != 4:
        raise ValueError("scores doit être [B,N,M,K].")
    b, n, m, k = scores.shape
    flat = scores.reshape(b, n, m * k)
    probabilities = torch.softmax(flat, dim=-1)
    log_probabilities = torch.log_softmax(flat, dim=-1)
    entropy = -(probabilities * log_probabilities).sum(dim=-1)
    entropy = entropy / max(math.log(m * k), 1e-6)
    top2 = torch.topk(flat, k=2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    return {
        "entropy": entropy,
        "margin": margin,
        "probabilities": probabilities,
    }


class ConservativeRetractionGate(nn.Module):
    """Gate monotone: forte ambiguïté => retrait vers H0.

    Les signes des coefficients sont imposés:
    - l'entropie réduit alpha;
    - la marge, l'accord géométrique et la confiance frontière augmentent alpha.
    """

    def __init__(self, learnable: bool = True) -> None:
        super().__init__()
        values = {
            "bias": -1.0,
            "entropy": 2.0,
            "margin": 1.0,
            "agreement": 1.0,
            "boundary": 0.5,
        }
        if learnable:
            self.bias = nn.Parameter(torch.tensor(values["bias"]))
            self.raw_entropy = nn.Parameter(torch.tensor(values["entropy"]).log())
            self.raw_margin = nn.Parameter(torch.tensor(values["margin"]).log())
            self.raw_agreement = nn.Parameter(torch.tensor(values["agreement"]).log())
            self.raw_boundary = nn.Parameter(torch.tensor(values["boundary"]).log())
        else:
            self.register_buffer("bias", torch.tensor(values["bias"]))
            self.register_buffer("raw_entropy", torch.tensor(values["entropy"]).log())
            self.register_buffer("raw_margin", torch.tensor(values["margin"]).log())
            self.register_buffer("raw_agreement", torch.tensor(values["agreement"]).log())
            self.register_buffer("raw_boundary", torch.tensor(values["boundary"]).log())

    def forward(
        self,
        entropy: Tensor,
        margin: Tensor,
        geometry_agreement: Tensor,
        boundary_confidence: Tensor,
    ) -> Tensor:
        w_entropy = F.softplus(self.raw_entropy)
        w_margin = F.softplus(self.raw_margin)
        w_agreement = F.softplus(self.raw_agreement)
        w_boundary = F.softplus(self.raw_boundary)
        logit = (
            self.bias
            - w_entropy * entropy
            + w_margin * margin
            + w_agreement * geometry_agreement
            + w_boundary * boundary_confidence
        )
        return torch.sigmoid(logit)


def blend_with_anchor(
    structured_tvt: Tensor,
    anchor_tvt: Tensor,
    alpha: Tensor,
) -> Tensor:
    if structured_tvt.shape != alpha.shape:
        raise ValueError("structured_tvt et alpha doivent avoir la même forme.")
    return (
        (1.0 - alpha) * anchor_tvt[:, None]
        + alpha * structured_tvt
    )
