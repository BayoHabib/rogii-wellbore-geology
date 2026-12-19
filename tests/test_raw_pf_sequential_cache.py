import torch

from models.raw_pf_sequential_cache import (
    RAW_PF_SEQUENTIAL_CACHE_FORMAT,
    build_raw_pf_sequential_payload,
    select_segment_particle_indices,
)


def test_particle_selection_preserves_requested_count_and_quality_leader() -> None:
    paths = torch.stack([torch.linspace(0.0, float(index), 8) for index in range(12)])
    scores = torch.arange(12, dtype=torch.float32)
    selected = select_segment_particle_indices(paths, scores, retain_count=6)
    assert selected.numel() == 6
    assert int(torch.argmax(scores)) in selected.tolist()


def test_native_cache_preserves_segment_sample_count() -> None:
    md = torch.arange(11, dtype=torch.float32)
    paths = (torch.randn(5, 4), torch.randn(5, 6))
    payload = build_raw_pf_sequential_payload(
        well_id="example", md=md, horizontal_gr=torch.randn(11), input_tvt=torch.randn(11),
        visible_mask=torch.tensor([True] * 2 + [False] * 9), true_tvt=torch.randn(11),
        typewell_tvt=torch.arange(20, dtype=torch.float32), typewell_gr=torch.randn(20),
        segment_starts=torch.tensor([1, 5]), segment_context_starts=torch.tensor([0, 1]),
        segment_ends=torch.tensor([5, 11]), segment_paths=paths,
        segment_scores=(torch.randn(5), torch.randn(5)),
        segment_parents=(torch.arange(5), torch.arange(5)), retain_particles=0,
    )
    assert payload["format"] == RAW_PF_SEQUENTIAL_CACHE_FORMAT
    assert payload["raw"]["md"].numel() == 11
    assert payload["segments"][0]["particle_tvt"].shape == (5, 4)
    assert payload["segments"][1]["particle_tvt"].shape == (5, 6)
