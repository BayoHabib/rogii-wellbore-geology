from pathlib import Path

import torch

from models.raw_pf_sequential_cache import build_raw_pf_sequential_payload
from models.raw_pf_sequential_data import RawPFSequentialSegmentDataset


def test_native_dataset_does_not_resample_patch(tmp_path: Path) -> None:
    payload = build_raw_pf_sequential_payload(
        well_id="one", md=torch.arange(21, dtype=torch.float32), horizontal_gr=torch.arange(21, dtype=torch.float32),
        input_tvt=torch.zeros(21), visible_mask=torch.tensor([True] * 2 + [False] * 19),
        true_tvt=torch.arange(21, dtype=torch.float32), typewell_tvt=torch.arange(40, dtype=torch.float32),
        typewell_gr=torch.arange(40, dtype=torch.float32), segment_starts=torch.tensor([1]),
        segment_context_starts=torch.tensor([0]), segment_ends=torch.tensor([21]),
        segment_paths=(torch.stack([torch.arange(2, 22, dtype=torch.float32), torch.arange(3, 23, dtype=torch.float32)]),),
        segment_scores=(torch.tensor([1.0, 0.0]),), segment_parents=(torch.tensor([0, 1]),),
    )
    torch.save(payload, tmp_path / "one.pt")
    (tmp_path / "manifest.json").write_text('{"wells":[{"file":"one.pt","split":"train"}]}')
    data = RawPFSequentialSegmentDataset(tmp_path / "manifest.json", "train", patch_points=12, candidates=2)
    item = data[0]
    assert item["horizontal"].shape == (12,)
    assert item["candidate_tvt"].shape == (2, 12)
    # The crop may start anywhere in the segment, but its values must remain
    # native PF samples: no interpolation or resampling was applied.
    torch.testing.assert_close(
        torch.diff(item["candidate_tvt"][0]), torch.ones(11, dtype=torch.float32)
    )
