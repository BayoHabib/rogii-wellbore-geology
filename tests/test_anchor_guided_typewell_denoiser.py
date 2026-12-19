from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.anchor_guided_typewell_denoiser import (
    AnchorAugmentationConfig,
    AnchorRecord,
    AnchorSourceDataset,
    DenoisingSource,
    MatchingReadoutDenoiser,
    MatchingReadoutLossConfig,
    estimate_anchor_affine,
    matching_readout_objective,
    make_anchor_record,
    materialize_denoising_batch,
    warp_tvt_path,
)
from experiments.run_anisotropic_unet_alignment import AnisotropicUNetAligner


def _record() -> AnchorRecord:
    typewell = np.sin(np.linspace(0.0, 6.0, 96)).astype(np.float32)
    position = np.linspace(22.0, 35.0, 40).astype(np.float32)
    canonical = np.interp(position, np.arange(len(typewell)), typewell).astype(np.float32)
    observed = 1.3 * canonical - 0.2 + 0.04 * np.sin(np.linspace(0.0, 8.0, 40)).astype(np.float32)
    return AnchorRecord("well-a", typewell, observed, canonical)


def _path_bank() -> np.ndarray:
    coordinate = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    return np.stack(
        [
            40.0 + 3.0 * np.sin(2.0 * np.pi * coordinate),
            48.0 + 8.0 * coordinate + 1.5 * np.sin(4.0 * np.pi * coordinate),
        ]
    ).astype(np.float32)


def _batch(source: DenoisingSource, batch_size: int = 2) -> dict[str, torch.Tensor]:
    dataset = AnchorSourceDataset(
        [_record()], _path_bank(), source, samples_per_epoch=batch_size, anchor_width=48
    )
    return next(iter(DataLoader(dataset, batch_size=batch_size)))


def test_make_anchor_record_uses_only_visible_samples() -> None:
    typewell = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    horizontal = np.arange(10, dtype=np.float32)
    path = np.linspace(2.0, 20.0, 10, dtype=np.float32)
    visible = np.zeros(10, dtype=bool)
    visible[:4] = True
    record = make_anchor_record("visible", horizontal, typewell, path, visible)
    assert len(record.observed_anchor) == 4
    np.testing.assert_array_equal(record.observed_anchor, horizontal[:4])


def test_anchor_affine_recovers_gain_and_offset() -> None:
    canonical = torch.linspace(-1.0, 1.0, 24)[None]
    observed = 1.4 * canonical - 0.3
    gain, offset, residual = estimate_anchor_affine(observed, canonical, torch.tensor([24]))
    torch.testing.assert_close(gain, torch.tensor([1.4]), atol=1.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(offset, torch.tensor([-0.3]), atol=1.0e-5, rtol=1.0e-5)
    assert residual.abs().max() < 1.0e-5


def test_warped_paths_are_bounded_and_continuous() -> None:
    path = torch.tensor(_path_bank().tolist())
    warped, metadata = warp_tvt_path(
        path,
        n_tvt=96,
        config=AnchorAugmentationConfig(),
        generator=torch.Generator().manual_seed(4),
    )
    assert warped.shape == path.shape
    assert torch.all((warped >= 0.0) & (warped <= 95.0))
    assert warped.diff(dim=-1).abs().max() < 5.0
    assert metadata["path_scale"].shape == (2,)


def test_dataset_exposes_path_and_regime_without_materializing_noise() -> None:
    dataset = AnchorSourceDataset(
        [_record()],
        _path_bank(),
        DenoisingSource.TYPEWELL_SYNTHETIC,
        samples_per_epoch=2,
        path_regime_ids=[3, 5],
    )
    example = dataset[0]
    assert int(example["regime_id"]) in {3, 5}
    assert "h_gr" not in example
    assert "clean_gr" not in example


def test_materialization_keeps_identity_exact_and_sources_labeled() -> None:
    identity = materialize_denoising_batch(
        _batch(DenoisingSource.IDENTITY),
        AnchorAugmentationConfig(),
        torch.Generator().manual_seed(8),
    )
    torch.testing.assert_close(identity["h_gr"], identity["clean_gr"])
    assert torch.all(identity["source_id"] == int(DenoisingSource.IDENTITY))
    assert torch.all(identity["visible_canonical"][:, identity["visible_mask"][0] == 0] == 0)

    transfer = materialize_denoising_batch(
        _batch(DenoisingSource.ANCHOR_TRANSFER),
        AnchorAugmentationConfig(),
        torch.Generator().manual_seed(9),
    )
    assert transfer["h_gr"].shape == transfer["clean_gr"].shape == (2, 64)
    assert torch.mean((transfer["h_gr"] - transfer["clean_gr"]).abs()) > 0.01
    assert torch.isfinite(transfer["h_gr"]).all()

    replica = materialize_denoising_batch(
        _batch(DenoisingSource.ANCHOR_REPLICA),
        AnchorAugmentationConfig(),
        torch.Generator().manual_seed(10),
    )
    assert replica["h_gr"].shape == (2, 64)
    assert torch.isfinite(replica["clean_gr"]).all()


def test_current_matching_readout_denoiser_objective_backward() -> None:
    batch = materialize_denoising_batch(
        _batch(DenoisingSource.ANCHOR_TRANSFER),
        AnchorAugmentationConfig(),
        torch.Generator().manual_seed(11),
    )
    model = MatchingReadoutDenoiser(AnisotropicUNetAligner(in_ch=16, base=4))
    output = model(
        batch["h_gr"],
        batch["typewell_gr"],
        batch["path"],
        batch["visible_mask"],
    )
    loss, parts = matching_readout_objective(
        output,
        batch["typewell_gr"],
        batch["clean_gr"],
        batch["path"],
        batch["visible_mask"],
        MatchingReadoutLossConfig(),
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.matcher.head.weight.grad is not None
    assert model.matcher.stem.branches[0][0].weight.grad is not None
