from __future__ import annotations

import torch

from models.contextual_typewell_candidates import (
    alias_negative_mask,
    chunked_patch_rerank,
    horizontal_physical_patches,
    physical_positive_mask,
    sample_uniform_grid,
    scalar_topk_candidates,
    selected_multi_rate_typewell_patches,
    warped_typewell_patches,
)


def test_uniform_sampling_is_linear_and_reports_support() -> None:
    grid = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    values = 2.0 * grid
    query = torch.tensor([[-1.0, 0.5, 2.25, 4.0]])
    sampled, valid = sample_uniform_grid(values, grid, query)
    torch.testing.assert_close(sampled, torch.tensor([[0.0, 1.0, 4.5, 6.0]]))
    assert valid.tolist() == [[False, True, True, False]]


def test_scalar_candidates_keep_the_best_gr_matches() -> None:
    signal = torch.tensor([[0.1, 1.9]])
    typewell = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    tvt = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    result = scalar_topk_candidates(signal, typewell, tvt, top_k=2)
    assert result["candidate_index"].tolist() == [[[0, 1], [2, 1]]]
    torch.testing.assert_close(
        result["candidate_tvt"], torch.tensor([[[10.0, 20.0], [30.0, 20.0]]])
    )


def test_physical_horizontal_and_warped_typewell_patches() -> None:
    md = torch.tensor([[0.0, 10.0, 20.0, 30.0]])
    horizontal = torch.stack([md, 2.0 * md], dim=1)
    offsets = torch.tensor([-5.0, 0.0, 5.0])
    patches, valid = horizontal_physical_patches(horizontal, md, offsets)
    assert patches.shape == (1, 4, 2, 3)
    torch.testing.assert_close(patches[0, 1, 0], torch.tensor([5.0, 10.0, 15.0]))
    assert valid[0, 1].all()

    tvt_grid = torch.tensor([[0.0, 10.0, 20.0, 30.0]])
    typewell = 0.5 * tvt_grid
    candidate = torch.tensor([[[10.0]]])
    rates = torch.tensor([0.0, 1.0])
    warped, support = warped_typewell_patches(
        typewell, tvt_grid, candidate, rates, offsets
    )
    assert warped.shape == (1, 1, 1, 2, 3)
    torch.testing.assert_close(warped[0, 0, 0, 0], torch.tensor([5.0, 5.0, 5.0]))
    torch.testing.assert_close(warped[0, 0, 0, 1], torch.tensor([2.5, 5.0, 7.5]))
    assert support.all()


def test_positive_and_alias_masks_are_physical() -> None:
    candidate_tvt = torch.tensor([[[98.0, 101.0, 140.0]]])
    candidate_gr = torch.tensor([[[0.9, 1.0, 1.02]]])
    target_tvt = torch.tensor([[100.0]])
    target_gr = torch.tensor([[1.0]])
    positive = physical_positive_mask(candidate_tvt, target_tvt, tolerance_ft=2.0)
    alias = alias_negative_mask(
        candidate_tvt,
        candidate_gr,
        target_tvt,
        target_gr,
        gr_tolerance=0.05,
        tvt_exclusion_ft=5.0,
    )
    assert positive.tolist() == [[[True, True, False]]]
    assert alias.tolist() == [[[False, False, True]]]


def test_chunked_patch_rerank_separates_equal_center_gr_by_context() -> None:
    signal = torch.tensor([[1.0, 0.0, 0.0]])
    md = torch.tensor([[0.0, 1.0, 2.0]])
    tvt_grid = torch.arange(7, dtype=torch.float32)[None]
    typewell = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0]])
    candidate_tvt = torch.tensor([[[2.0, 4.0], [2.0, 4.0], [2.0, 4.0]]])
    candidates = {
        "candidate_tvt": candidate_tvt,
        "candidate_gr": torch.zeros_like(candidate_tvt),
        "scalar_mismatch": torch.zeros_like(candidate_tvt),
        "candidate_index": candidate_tvt.long(),
    }
    result = chunked_patch_rerank(
        signal,
        md,
        typewell,
        tvt_grid,
        candidates,
        rate_bank=torch.tensor([1.0]),
        offsets_ft=torch.tensor([-1.0, 0.0, 1.0]),
        keep_k=1,
        candidate_chunk_size=1,
        derivative_weight=0.25,
    )
    torch.testing.assert_close(result["candidate_tvt"][0, 1], torch.tensor([2.0]))


def test_multi_rate_rerank_retains_ordered_rate_costs_and_samples() -> None:
    signal = torch.tensor([[0.0, 1.0, 2.0]])
    md = torch.tensor([[0.0, 1.0, 2.0]])
    tvt_grid = torch.arange(7, dtype=torch.float32)[None]
    typewell = tvt_grid.clone()
    candidate_tvt = torch.full((1, 3, 1), 3.0)
    candidates = {
        "candidate_tvt": candidate_tvt,
        "candidate_gr": torch.full_like(candidate_tvt, 3.0),
        "scalar_mismatch": torch.zeros_like(candidate_tvt),
        "candidate_index": candidate_tvt.long(),
    }
    result = chunked_patch_rerank(
        signal,
        md,
        typewell,
        tvt_grid,
        candidates,
        rate_bank=torch.tensor([-1.0, 0.0, 1.0]),
        offsets_ft=torch.tensor([-1.0, 0.0, 1.0]),
        keep_k=1,
        rates_per_candidate=2,
    )
    assert result["candidate_rates"].shape == (1, 3, 1, 2)
    assert torch.all(result["candidate_rate_costs"][..., 0] <= result["candidate_rate_costs"][..., 1])
    patches, valid = selected_multi_rate_typewell_patches(
        typewell,
        tvt_grid,
        result["candidate_tvt"],
        result["candidate_rates"],
        torch.tensor([-1.0, 0.0, 1.0]),
    )
    assert patches.shape == (1, 3, 1, 2, 3)
    assert valid.shape == patches.shape
