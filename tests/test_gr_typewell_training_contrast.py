import torch

from experiments.train_gr_typewell_matcher import build_smart_contrast_mask


def test_smart_contrast_mask_keeps_target_and_distinct_hard_negatives():
    score = torch.tensor(
        [
            [0.1, 2.0, 0.3, 0.4, 0.5],
            [1.5, 0.2, 0.1, 1.4, 0.0],
        ],
        dtype=torch.float32,
    )
    target_index = torch.tensor([0, 2])
    candidate_tvt = torch.tensor(
        [
            [100.0, 170.0, 101.0, 130.0, 90.0],
            [300.0, 260.0, 250.0, 251.0, 400.0],
        ],
        dtype=torch.float32,
    )
    true_tvt = torch.tensor([100.0, 250.0], dtype=torch.float32)
    raw_gr_similarity = torch.tensor(
        [
            [0.0, 0.1, 0.2, 0.9, 0.3],
            [0.1, 0.8, 0.0, 0.2, 0.7],
        ],
        dtype=torch.float32,
    )
    candidate_valid = torch.ones_like(score, dtype=torch.bool)

    mask = build_smart_contrast_mask(
        score=score,
        target_index=target_index,
        candidate_tvt=candidate_tvt,
        true_tvt=true_tvt,
        raw_gr_similarity=raw_gr_similarity,
        candidate_valid=candidate_valid,
        model_hard_topk=1,
        tvt_near_topk=1,
        gr_hard_topk=1,
    )

    assert mask[0, 0]  # target
    assert mask[0, 1]  # highest false model score
    assert mask[0, 2]  # closest false TVT
    assert mask[0, 3]  # highest false GR similarity
    assert mask[1, 2]  # target
    assert mask[1, 0]  # highest false model score
    assert mask[1, 3]  # closest false TVT
    assert mask[1, 1]  # highest false GR similarity


def test_smart_contrast_mask_respects_candidate_validity():
    score = torch.tensor([[0.1, 2.0, 3.0]], dtype=torch.float32)
    target_index = torch.tensor([0])
    candidate_tvt = torch.tensor([[100.0, 101.0, 102.0]], dtype=torch.float32)
    true_tvt = torch.tensor([100.0], dtype=torch.float32)
    raw_gr_similarity = torch.tensor([[0.0, 0.9, 1.0]], dtype=torch.float32)
    candidate_valid = torch.tensor([[True, True, False]])

    mask = build_smart_contrast_mask(
        score=score,
        target_index=target_index,
        candidate_tvt=candidate_tvt,
        true_tvt=true_tvt,
        raw_gr_similarity=raw_gr_similarity,
        candidate_valid=candidate_valid,
        model_hard_topk=2,
        tvt_near_topk=2,
        gr_hard_topk=2,
    )

    assert mask.tolist() == [[True, True, False]]
