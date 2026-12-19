import torch

from tvt_contextual.decoder import StructuredViterbiDecoder
from tvt_contextual.synthetic import make_reversal_score_volume


def test_viterbi_recovers_non_monotone_reversal():
    (
        scores,
        tvt_grid,
        speed_grid,
        md,
        anchor_index,
        anchor_tvt,
        true_path_j,
    ) = make_reversal_score_volume()

    decoder = StructuredViterbiDecoder(
        kinematic_weight=25.0,
        acceleration_weight=0.2,
        static_speed_weight=0.0,
        predecessor_radius=0,
    )
    result = decoder.decode_one(
        scores=scores,
        tvt_grid=tvt_grid,
        speed_grid=speed_grid,
        md=md,
        anchor_index=anchor_index,
        anchor_tvt=anchor_tvt,
    )

    assert torch.equal(
        result.tvt_indices[anchor_index + 1 :],
        true_path_j[anchor_index + 1 :],
    )
    delta = torch.diff(result.tvt_path[anchor_index:])
    assert torch.any(delta > 0)
    assert torch.any(delta < 0)


def test_viterbi_stays_anchored_before_prediction_start():
    (
        scores,
        tvt_grid,
        speed_grid,
        md,
        anchor_index,
        anchor_tvt,
        _,
    ) = make_reversal_score_volume()
    decoder = StructuredViterbiDecoder(predecessor_radius=0)
    result = decoder.decode_one(
        scores,
        tvt_grid,
        speed_grid,
        md,
        anchor_index,
        anchor_tvt,
    )
    assert torch.all(
        result.tvt_path[: anchor_index + 1]
        == result.tvt_path[anchor_index]
    )
