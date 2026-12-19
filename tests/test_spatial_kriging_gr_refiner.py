from __future__ import annotations

import torch

from models.spatial_kriging_gr_refiner import (
    SpatialGRRefinementConfig,
    refine_spatial_kriging_path,
)
from models.typewell_matching_loss_search import fit_fixed_visible_normalization


def test_refiner_is_differentiable_and_keeps_anchor_fixed() -> None:
    md = torch.linspace(0.0, 1024.0, 257)
    typewell_tvt = torch.linspace(-100.0, 200.0, 1201)
    typewell_gr = (
        torch.sin(typewell_tvt / 5.0)
        + 0.45 * torch.sin(typewell_tvt / 13.0)
        + 0.2 * torch.cos(typewell_tvt / 2.7)
    )
    truth = 20.0 + 0.025 * md + 3.0 * torch.sin(md / 210.0)
    observed = torch.from_numpy(
        __import__("numpy").interp(truth.numpy(), typewell_tvt.numpy(), typewell_gr.numpy())
    ).float()
    initial = truth + 3.0 * (md / md[-1])
    normalization = fit_fixed_visible_normalization(
        observed[:64], observed[:64], md[:64], smoothing_ft=4.0
    )
    result = refine_spatial_kriging_path(
        md,
        observed,
        typewell_tvt,
        typewell_gr,
        initial,
        torch.full_like(md, 5.0),
        normalization,
        anchor_md=0.0,
        config=SpatialGRRefinementConfig(
            knot_spacing_ft=256.0,
            max_delta_ft=6.0,
            spatial_weight=0.02,
            slope_weight=0.0,
            curvature_weight=0.0,
            steps=80,
            learning_rate=0.08,
        ),
    )
    assert torch.isfinite(result.tvt).all()
    assert abs(float(result.delta[0])) < 1.0e-6
    assert result.final_score > result.initial_score
    assert torch.sqrt(torch.mean((result.tvt - truth).square())) < torch.sqrt(
        torch.mean((initial - truth).square())
    )
