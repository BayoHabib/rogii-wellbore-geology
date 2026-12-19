from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from models.masked_canonical_patch_data import (
    CanonicalMaskSamplingConfig,
    MaskedCanonicalPatchDataset,
    collate_canonical_patches,
    normalize_xy_to_anchor,
)
from models.canonical_signal_data import (
    apply_missing_intervals,
    augment_tvt_trajectory,
    make_physical_real_case,
    split_real_well_typewell_grouped_fold,
    typewell_content_signature,
)
from models.masked_canonical_typewell_denoiser import (
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalLossConfig,
    MaskedCanonicalTypewellDenoiser,
    masked_canonical_objective,
    overlapping_canonical_reconstruction,
    physical_overlapping_canonical_reconstruction,
)
from experiments.train_masked_canonical_typewell_denoiser import _future_metrics


def _signals(batch: int = 2, n_md: int = 48, n_tvt: int = 64):
    tvt_axis = torch.linspace(0, 8, n_tvt)
    typewell = torch.stack(
        [torch.sin(tvt_axis + 0.2 * row) + 0.25 * torch.sin(3.0 * tvt_axis) for row in range(batch)]
    )
    position = torch.stack(
        [12 + 18 * torch.linspace(0, 1, n_md) + 2 * torch.sin(torch.linspace(0, 7, n_md) + row) for row in range(batch)]
    )
    left = position.floor().long().clamp(0, n_tvt - 2)
    alpha = position - left
    clean = typewell.gather(1, left) * (1 - alpha) + typewell.gather(1, left + 1) * alpha
    observed = 1.1 * clean + 0.12 * torch.sin(torch.linspace(0, 15, n_md))[None]
    mask = torch.zeros(batch, n_md)
    mask[:, :8] = 1
    known = clean * mask
    anchor_observed = observed[:, :12]
    anchor_clean = clean[:, :12]
    anchor_mask = torch.ones_like(anchor_observed)
    return observed, clean, typewell, position, mask, known, anchor_observed, anchor_clean, anchor_mask


def _model() -> MaskedCanonicalTypewellDenoiser:
    return MaskedCanonicalTypewellDenoiser(
        MaskedCanonicalDenoiserConfig(
            feature_dim=8,
            correlation_groups=2,
            volume_channels=4,
            dropout=0.0,
        )
    )


def _xy_model() -> MaskedCanonicalTypewellDenoiser:
    return MaskedCanonicalTypewellDenoiser(
        MaskedCanonicalDenoiserConfig(
            feature_dim=8,
            correlation_groups=2,
            volume_channels=4,
            dropout=0.0,
            use_xy_geometry=True,
        )
    )


def test_masked_correlator_outputs_typewell_readout() -> None:
    values = _signals()
    output = _model()(values[0], values[2], values[5], values[4], *values[6:])
    assert output["logits"].shape == (2, 48, 64)
    assert output["probabilities"].shape == (2, 48, 64)
    assert output["predicted_gr"].shape == (2, 48)
    torch.testing.assert_close(
        output["probabilities"].sum(dim=-1), torch.ones(2, 48), atol=1.0e-5, rtol=1.0e-5
    )
    lower = values[2].min(dim=-1).values[:, None]
    upper = values[2].max(dim=-1).values[:, None]
    assert torch.all(output["predicted_gr"] >= lower - 1.0e-5)
    assert torch.all(output["predicted_gr"] <= upper + 1.0e-5)


def test_variable_typewell_padding_has_exactly_zero_probability() -> None:
    values = _signals(batch=2, n_tvt=64)
    valid = torch.ones(2, 64, dtype=torch.bool)
    valid[0, 51:] = False
    typewell = values[2].clone()
    typewell[0, 51:] = 1234.0
    output = _model()(
        values[0], typewell, values[5], values[4], *values[6:],
        typewell_mask=valid,
    )
    assert torch.all(output["probabilities"][0, :, 51:] == 0.0)
    torch.testing.assert_close(
        output["probabilities"].sum(dim=-1),
        torch.ones(2, 48),
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_hidden_clean_values_cannot_leak_into_model() -> None:
    values = _signals(batch=1)
    model = _model().eval()
    clean_known = values[5]
    contaminated = clean_known + (1.0 - values[4]) * 1000.0 * torch.randn_like(clean_known)
    with torch.inference_mode():
        reference = model(values[0], values[2], clean_known, values[4], *values[6:])
        changed = model(values[0], values[2], contaminated, values[4], *values[6:])
    torch.testing.assert_close(reference["predicted_gr"], changed["predicted_gr"])
    torch.testing.assert_close(reference["logits"], changed["logits"])


def test_xy_geometry_is_required_and_changes_matching_logits() -> None:
    values = _signals(batch=1)
    model = _xy_model().eval()
    xy = torch.stack(
        [torch.linspace(0.0, 2.0, 48), torch.sin(torch.linspace(0.0, 3.0, 48))],
        dim=0,
    )[None]
    with torch.inference_mode():
        reference = model(values[0], values[2], values[5], values[4], *values[6:], horizontal_xy=xy)
        changed = model(values[0], values[2], values[5], values[4], *values[6:], horizontal_xy=-xy)
    assert not torch.allclose(reference["logits"], changed["logits"])
    try:
        model(values[0], values[2], values[5], values[4], *values[6:])
    except ValueError as exc:
        assert "horizontal_xy is required" in str(exc)
    else:
        raise AssertionError("XY-enabled model accepted a missing trajectory")


def test_masked_objective_backpropagates_to_both_signal_encoders() -> None:
    observed, clean, typewell, position, mask, known, *anchor = _signals()
    model = _model()
    output = model(observed, typewell, known, mask, *anchor)
    tvt_grid = torch.arange(typewell.shape[-1], dtype=torch.float32)[None].expand(2, -1)
    loss, parts = masked_canonical_objective(
        output,
        clean,
        mask,
        config=MaskedCanonicalLossConfig(support_weight=0.10),
        target_tvt=position,
        tvt_grid=tvt_grid,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.horizontal_encoder.stem[0].weight.grad is not None
    assert model.typewell_encoder.stem[0].weight.grad is not None
    assert model.score_head.weight.grad is not None
    assert parts["hidden_count"] == 80


def test_overlap_add_reconstructs_every_full_well_position() -> None:
    observed, _, typewell, _, mask, known, *anchor = _signals(batch=1, n_md=48)
    output = overlapping_canonical_reconstruction(
        _model().eval(),
        observed,
        typewell,
        known,
        mask,
        *anchor,
        patch_length=24,
        core_length=16,
        stride=8,
        window_batch_size=2,
    )
    assert output["predicted_gr"].shape == (1, 48)
    assert output["entropy"].shape == (1, 48)
    assert torch.isfinite(output["predicted_gr"]).all()
    assert torch.all(output["overlap_weight"] > 0)
    assert output["window_starts"].tolist() == [0, 8, 16, 24, 32]


def test_physical_overlap_add_handles_nonuniform_native_md() -> None:
    observed, _, typewell, _, mask, known, *anchor = _signals(batch=1, n_md=48)
    md = torch.cumsum(torch.linspace(8.0, 13.0, 48), dim=0)[None]
    output = physical_overlapping_canonical_reconstruction(
        _model().eval(),
        md,
        observed,
        typewell,
        known,
        mask,
        *anchor,
        patch_width_ft=300.0,
        core_width_ft=150.0,
        stride_ft=75.0,
        patch_samples=32,
        window_batch_size=2,
        return_probabilities=True,
    )
    assert output["predicted_gr"].shape == observed.shape
    assert output["entropy"].shape == observed.shape
    assert torch.isfinite(output["predicted_gr"]).all()
    assert torch.all(output["overlap_weight"] > 0)
    assert output["probabilities"].shape == (1, 48, 64)
    torch.testing.assert_close(
        output["probabilities"].sum(dim=-1),
        torch.ones(1, 48),
        atol=1.0e-5,
        rtol=1.0e-5,
    )


def test_physical_overlap_add_adapts_core_to_short_well() -> None:
    observed, _, typewell, _, mask, known, *anchor = _signals(batch=1, n_md=48)
    md = torch.linspace(10000.0, 10120.0, 48)[None]
    output = physical_overlapping_canonical_reconstruction(
        _model().eval(),
        md,
        observed,
        typewell,
        known,
        mask,
        *anchor,
        patch_width_ft=300.0,
        core_width_ft=150.0,
        stride_ft=75.0,
        patch_samples=32,
        window_batch_size=2,
        return_probabilities=True,
    )
    assert output["predicted_gr"].shape == observed.shape
    assert torch.isfinite(output["predicted_gr"]).all()
    assert torch.all(output["overlap_weight"] > 0)
    torch.testing.assert_close(
        output["probabilities"].sum(dim=-1),
        torch.ones(1, 48),
        atol=1.0e-5,
        rtol=1.0e-5,
    )


def test_physical_overlap_add_propagates_xy_geometry() -> None:
    observed, _, typewell, _, mask, known, *anchor = _signals(batch=1, n_md=48)
    md = torch.cumsum(torch.linspace(8.0, 13.0, 48), dim=0)[None]
    xy = torch.stack(
        [torch.linspace(0.0, 1.0, 48), 0.2 * torch.sin(torch.linspace(0.0, 5.0, 48))],
        dim=0,
    )[None]
    output = physical_overlapping_canonical_reconstruction(
        _xy_model().eval(), md, observed, typewell, known, mask, *anchor,
        patch_width_ft=300.0, core_width_ft=150.0, stride_ft=75.0,
        patch_samples=32, window_batch_size=2, return_probabilities=True,
        horizontal_xy=xy,
    )
    assert output["probabilities"].shape == (1, 48, 64)
    assert torch.isfinite(output["predicted_gr"]).all()


class _FakeBase:
    def __init__(self) -> None:
        n_md, n_tvt = 96, 80
        self.epoch = SimpleNamespace(value=0)
        self.repeats = 1
        self.cases = [
            {
                "well_id": "fake",
                "true_tvt": np.linspace(100, 120, n_md, dtype=np.float32),
                "tvt_grid": np.linspace(80, 140, n_tvt, dtype=np.float32),
                "md": np.linspace(10000, 11000, n_md, dtype=np.float32),
                "x": np.linspace(100.0, 900.0, n_md, dtype=np.float32),
                "y": np.linspace(-50.0, 150.0, n_md, dtype=np.float32),
            }
        ]
        target = torch.sin(torch.linspace(0, 8, n_md))
        visible = torch.zeros(n_md)
        visible[:12] = 1
        self.sample = {
            "h_gr": target + 0.1,
            "h_xy": torch.stack(
                [torch.linspace(100.0, 900.0, n_md), torch.linspace(-50.0, 150.0, n_md)]
            ),
            "clean_gr": target,
            "t_gr": torch.sin(torch.linspace(0, 10, n_tvt)),
            "visible_mask": visible,
            "well_id": "fake",
            "source_id": torch.tensor(0),
        }

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int):
        return self.sample

    def set_epoch(self, epoch: int) -> None:
        self.epoch.value = epoch


def test_patch_dataset_masks_clean_signal_and_keeps_full_typewell() -> None:
    dataset = MaskedCanonicalPatchDataset(
        _FakeBase(),
        patch_length=64,
        core_length=32,
        anchor_length=16,
        patch_width_ft=600.0,
        core_width_ft=300.0,
        anchor_width_ft=200.0,
        training=True,
        mask_config=CanonicalMaskSamplingConfig(
            suffix_probability=1.0,
            block_probability=0.0,
            multiblock_probability=0.0,
            point_probability=0.0,
        ),
    )
    sample = dataset[0]
    assert sample["h_gr"].shape == sample["clean_gr"].shape == (64,)
    assert sample["h_xy"].shape == (2, 64)
    assert sample["t_gr"].shape == (80,)
    assert sample["supervision_region"].sum() == 32
    assert 0 < sample["anchor_mask"].sum() <= 16
    assert torch.isclose(sample["md"][-1] - sample["md"][0], torch.tensor(600.0))
    assert sample["patch_width_ft"] == 600.0
    assert sample["core_width_ft"] == 300.0
    assert sample["mask_mode"] == "conditional"
    future = sample["md"] > sample["visible_end_md"] + 1.0e-4
    assert not torch.any(sample["canonical_mask"].bool() & future)
    hidden = sample["canonical_mask"] == 0
    assert torch.all(sample["known_canonical_gr"][hidden] == 0)
    assert torch.any(sample["h_gr"][hidden] != 0)


def test_patch_collation_pads_only_the_typewell_axis() -> None:
    first = {
        "h_gr": torch.arange(5, dtype=torch.float32),
        "t_gr": torch.arange(4, dtype=torch.float32),
        "tvt_grid": torch.arange(4, dtype=torch.float32) * 0.5,
        "well_id": "a",
    }
    second = {
        "h_gr": torch.arange(5, dtype=torch.float32),
        "t_gr": torch.arange(7, dtype=torch.float32),
        "tvt_grid": torch.arange(7, dtype=torch.float32) * 0.5,
        "well_id": "b",
    }
    batch = collate_canonical_patches([first, second])
    assert batch["h_gr"].shape == (2, 5)
    assert batch["t_gr"].shape == batch["tvt_grid"].shape == (2, 7)
    assert batch["typewell_mask"].shape == (2, 7)
    assert batch["typewell_mask"][0].sum() == 4
    assert batch["typewell_mask"][1].sum() == 7
    assert torch.all(batch["t_gr"][0, 4:] == 0.0)


def test_physical_case_preserves_native_signal_resolution(tmp_path) -> None:
    md = np.arange(0.0, 401.0, 1.0)
    tvt = 100.0 + 0.05 * md
    visible = md <= 40.0
    typewell_tvt = np.arange(90.0, 131.0, 0.5)
    # Alternating samples expose any hidden coarse resampling immediately.
    typewell_gr = np.where(np.arange(len(typewell_tvt)) % 2, 2.0, -1.0)
    path = tmp_path / "physical.npz"
    np.savez(
        path,
        h_MD=md,
        h_GR=np.sin(md / 13.0),
        h_X=md,
        h_Y=0.25 * md,
        h_TVT=tvt,
        h_TVT_input=np.where(visible, tvt, np.nan),
        h_visible_mask=visible,
        t_TVT=typewell_tvt,
        t_GR=typewell_gr,
        well_id=np.asarray("physical"),
    )
    case = make_physical_real_case(path, 1.0, 0.5, visible_frac=0.10)
    np.testing.assert_allclose(np.diff(case["md"]), 1.0)
    np.testing.assert_allclose(np.diff(case["tvt_grid"]), 0.5)
    assert len(case["t_gr"]) == len(typewell_tvt)
    # A 384-bin preprocessing would attenuate this alternating native detail.
    assert np.min(case["t_gr"]) < -0.6
    assert np.max(case["t_gr"]) > 0.6
    expected = np.interp(case["true_tvt"], case["tvt_grid"], case["t_gr"])
    np.testing.assert_allclose(case["oracle_gr"], expected, atol=1.0e-6)


def test_xy_normalization_is_anchor_relative_and_physical() -> None:
    xy = torch.tensor([[100.0, 140.0, 180.0], [50.0, 30.0, 10.0]])
    visible = torch.tensor([1.0, 1.0, 0.0])
    normalized = normalize_xy_to_anchor(xy, visible, scale_ft=40.0)
    torch.testing.assert_close(normalized[:, 1], torch.zeros(2))
    torch.testing.assert_close(normalized[:, 2], torch.tensor([1.0, -0.5]))


def test_legacy_synthetic_masking_remains_explicitly_available() -> None:
    dataset = MaskedCanonicalPatchDataset(
        _FakeBase(),
        patch_length=64,
        core_length=32,
        anchor_length=16,
        patch_width_ft=600.0,
        core_width_ft=300.0,
        anchor_width_ft=200.0,
        training=True,
        allow_synthetic_canonical_context=True,
        mask_config=CanonicalMaskSamplingConfig(
            suffix_probability=1.0,
            block_probability=0.0,
            multiblock_probability=0.0,
            point_probability=0.0,
        ),
    )
    sample = dataset[0]
    assert sample["mask_mode"] == "suffix"
    hidden_core = (
        sample["supervision_region"].bool()
        & ~sample["canonical_mask"].bool()
    )
    assert torch.any(hidden_core)


def test_typewell_grouped_split_is_disjoint_and_deterministic(tmp_path) -> None:
    paths = []
    curves = [
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([3.0, 2.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([2.0, 0.0, 2.0]),
        np.array([4.0, 3.0, 4.0]),
    ]
    for index, curve in enumerate(curves):
        path = tmp_path / f"well_{index}.npz"
        np.savez(path, t_TVT=np.arange(3, dtype=float), t_GR=curve)
        paths.append(path)
    train_a, validation_a = split_real_well_typewell_grouped_fold(paths, 0, 3, 17)
    train_b, validation_b = split_real_well_typewell_grouped_fold(paths, 0, 3, 17)
    assert train_a == train_b
    assert validation_a == validation_b
    train_groups = {typewell_content_signature(path) for path in train_a}
    validation_groups = {typewell_content_signature(path) for path in validation_a}
    assert train_groups.isdisjoint(validation_groups)
    assert sorted(train_a + validation_a) == sorted(paths)


def test_tvt_trajectory_augmentation_preserves_anchor_and_support() -> None:
    md = np.linspace(10000.0, 18000.0, 384)
    path = 500.0 + 20.0 * np.sin(np.linspace(0.0, 8.0, 384))
    visible = np.zeros(384, dtype=np.float32)
    visible[:24] = 1.0
    warped, metadata = augment_tvt_trajectory(
        path, md, visible, 400.0, 600.0, np.random.default_rng(19)
    )
    np.testing.assert_allclose(warped[visible > 0.5], path[visible > 0.5])
    assert np.min(warped) >= 400.0
    assert np.max(warped) <= 600.0
    assert np.max(np.abs(warped[24:] - path[24:])) > 0.1
    assert metadata["path_bound_scale"] > 0.0


def test_missing_intervals_change_only_input_and_return_mask() -> None:
    clean = np.sin(np.linspace(0.0, 12.0, 256)).astype(np.float32)
    observed, valid = apply_missing_intervals(
        clean, np.random.default_rng(23), probability=1.0, maximum_blocks=3
    )
    assert np.any(valid == 0.0)
    assert np.all(np.isfinite(observed))
    np.testing.assert_allclose(observed[valid > 0.5], clean[valid > 0.5])


def test_recall_uses_probability_candidates_not_scalar_readout() -> None:
    n_md, n_tvt = 4, 384
    probabilities = torch.full((n_md, n_tvt), 1.0e-8)
    true_indices = torch.tensor([11, 37, 109, 271])
    probabilities[torch.arange(n_md), true_indices] = 1.0
    probabilities /= probabilities.sum(dim=-1, keepdim=True)
    tvt_grid = torch.linspace(1000.0, 1383.0, n_tvt)
    true_tvt = tvt_grid[true_indices]
    metrics = _future_metrics(
        predicted=torch.full((n_md,), -999.0),
        target=torch.zeros(n_md),
        future=torch.ones(n_md, dtype=torch.bool),
        probabilities=probabilities,
        tvt_grid=tvt_grid,
        true_tvt=true_tvt,
    )
    assert metrics["recall20_1_count"] == n_md
    assert metrics["recall64_1_count"] == n_md
