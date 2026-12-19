import torch

from experiments.train_tst3d_learned_matcher_npz import (
    SequentialCenterSampler,
    balanced_loss_candidate_mask,
    masked_soft_candidate_target,
    multi_positive_ranking_loss,
    negative_candidate_mask,
    negative_probability_mass,
    positive_candidate_mask,
    positive_probability_loss,
)


def test_positive_mask_keeps_all_plausible_candidates():
    distance = torch.tensor([[1.0, 3.0, 6.0, 30.0], [7.0, 9.0, 12.0, 40.0]])

    mask = positive_candidate_mask(distance, radius_bins=5.0)

    assert mask.tolist() == [
        [True, True, False, False],
        [True, False, False, False],
    ]


def test_negative_mask_prefers_far_candidates_but_excludes_positives():
    distance = torch.tensor([[1.0, 3.0, 6.0, 30.0], [7.0, 9.0, 12.0, 18.0]])
    positives = positive_candidate_mask(distance, radius_bins=5.0)

    negatives = negative_candidate_mask(distance, positives, radius_bins=25.0)

    assert negatives.tolist() == [
        [False, False, False, True],
        [False, True, True, True],
    ]


def test_multi_positive_ranking_loss_penalizes_hard_negative_above_positive():
    distance = torch.tensor([[2.0, 4.0, 18.0, 35.0]])
    positives = positive_candidate_mask(distance, radius_bins=5.0)
    negatives = negative_candidate_mask(distance, positives, radius_bins=10.0)
    good_logits = torch.tensor([[3.0, 2.5, 0.0, -1.0]])
    bad_logits = torch.tensor([[0.0, -0.5, 1.0, 3.0]])

    good = multi_positive_ranking_loss(good_logits, positives, negatives, margin=1.0, hard_negative_topk=2)
    bad = multi_positive_ranking_loss(bad_logits, positives, negatives, margin=1.0, hard_negative_topk=2)

    assert bad > good


def test_probability_mass_losses_reward_plausible_candidates():
    distance = torch.tensor([[2.0, 4.0, 18.0, 35.0]])
    positives = positive_candidate_mask(distance, radius_bins=5.0)
    negatives = negative_candidate_mask(distance, positives, radius_bins=10.0)
    good_logits = torch.tensor([[3.0, 2.5, 0.0, -1.0]])
    bad_logits = torch.tensor([[0.0, -0.5, 1.0, 3.0]])

    assert positive_probability_loss(good_logits, positives) < positive_probability_loss(bad_logits, positives)
    assert negative_probability_mass(good_logits, negatives) < negative_probability_mass(bad_logits, negatives)


def test_balanced_loss_candidate_mask_keeps_positives_and_selects_compact_negatives():
    distance = torch.tensor([[2.0, 4.0, 12.0, 30.0, 40.0, 50.0]])
    logits = torch.tensor([[0.0, -0.1, 4.0, 3.0, 2.0, 1.0]])
    candidate_index = torch.tensor([[[10.0], [12.0], [0.0], [11.0], [30.0], [60.0]]])
    geometry_index = torch.tensor([[10.0]])
    positives = positive_candidate_mask(distance, radius_bins=5.0)
    negatives = negative_candidate_mask(distance, positives, radius_bins=25.0)

    selected = balanced_loss_candidate_mask(
        logits,
        candidate_index,
        geometry_index,
        distance,
        positives,
        negatives,
        hard_negative_count=1,
        anchor_negative_count=1,
    )

    assert selected[0, 0]
    assert selected[0, 1]
    assert selected[0, 3]
    assert selected.sum().item() == 3


def test_masked_soft_target_renormalizes_inside_selected_pack():
    distance = torch.tensor([[1.0, 4.0, 20.0, 40.0]])
    selected = torch.tensor([[True, True, False, True]])

    target = masked_soft_candidate_target(distance, selected, sigma_bins=5.0, uniform_floor=0.0)

    assert torch.allclose(target.sum(dim=-1), torch.ones(1))
    assert target[0, 2] == 0
    assert target[0, 0] > target[0, 3]


def test_sequential_center_sampler_walks_eval_centers_in_order():
    cache = {
        10: {"eval_indices": torch.tensor([2, 4, 6, 8, 10])},
        20: {"eval_indices": torch.tensor([1, 3, 5])},
    }
    sampler = SequentialCenterSampler(cache, [10, 20], batch_size=2, center_stride=1)

    well, centers, epoch = sampler.next()
    assert well == 10
    assert epoch == 0
    assert centers.tolist() == [2, 4]

    well, centers, epoch = sampler.next()
    assert well == 10
    assert epoch == 0
    assert centers.tolist() == [6, 8]

    well, centers, epoch = sampler.next()
    assert well == 10
    assert epoch == 0
    assert centers.tolist() == [10]

    well, centers, epoch = sampler.next()
    assert well == 20
    assert epoch == 0
    assert centers.tolist() == [1, 3]

    well, centers, epoch = sampler.next()
    assert well == 20
    assert epoch == 0
    assert centers.tolist() == [5]

    well, centers, epoch = sampler.next()
    assert well == 10
    assert epoch == 1
    assert centers.tolist() == [2, 4]
