from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from experiments.run_real_typewell_reconstruction_finetune import (
    RealFineTuneDataset,
    geological_typewell_augmentation,
    robust_normalize,
)


def _dataset(*, augment: bool, geological_probability: float, tool_probability: float) -> RealFineTuneDataset:
    n = 64
    tvt_grid = np.linspace(100.0, 220.0, n, dtype=np.float32)
    true_tvt = tvt_grid.copy()
    typewell = (
        np.sin(np.linspace(0.0, 10.0, n))
        + 0.25 * np.sin(np.linspace(0.0, 37.0, n))
    ).astype(np.float32)
    dataset = RealFineTuneDataset.__new__(RealFineTuneDataset)
    dataset.n_md = n
    dataset.n_tvt = n
    dataset.repeats = 1
    dataset.augment = augment
    dataset.seed = 17
    dataset.epoch = SimpleNamespace(value=0)
    dataset.geological_probability = geological_probability
    dataset.layer_gain_std = 0.10
    dataset.layer_offset_std = 0.15
    dataset.tool_probability = tool_probability
    dataset.tool_blur_max = 3.0
    dataset.tool_noise_max = 0.18
    dataset.tool_drift_max = 0.12
    dataset.tool_gap_probability = 0.25
    dataset.cases = [
        {
            "well_id": "TEST",
            "h_gr": np.full(n, 99.0, dtype=np.float32),
            "t_gr": typewell,
            "tvt_grid": tvt_grid,
            "true_tvt": true_tvt,
            "visible_mask": (np.arange(n) < 5).astype(np.float32),
        }
    ]
    return dataset


def test_training_signal_is_generated_from_typewell_not_real_horizontal_gr():
    dataset = _dataset(augment=True, geological_probability=0.0, tool_probability=0.0)
    item = dataset[0]
    expected_clean = dataset.cases[0]["t_gr"]
    np.testing.assert_allclose(item["clean_gr"].numpy(), expected_clean, atol=1.0e-6)
    np.testing.assert_allclose(item["h_gr"].numpy(), robust_normalize(expected_clean), atol=1.0e-6)
    np.testing.assert_allclose(item["true_tvt"].numpy(), dataset.cases[0]["true_tvt"])
    assert not np.any(item["h_gr"].numpy() == 99.0)


def test_validation_preserves_real_horizontal_gr_without_augmentation():
    dataset = _dataset(augment=False, geological_probability=1.0, tool_probability=1.0)
    item = dataset[0]
    np.testing.assert_array_equal(item["h_gr"].numpy(), dataset.cases[0]["h_gr"])
    np.testing.assert_allclose(item["true_tvt"].numpy(), dataset.cases[0]["true_tvt"])


def test_tvt_domain_geology_changes_response_without_moving_targets():
    dataset = _dataset(augment=True, geological_probability=1.0, tool_probability=0.0)
    first = dataset[0]
    dataset.epoch.value = 1
    second = dataset[0]
    expected_position = np.arange(dataset.n_tvt, dtype=np.float32)
    np.testing.assert_allclose(first["target_position"].numpy(), expected_position, atol=1.0e-5)
    np.testing.assert_allclose(second["target_position"].numpy(), expected_position, atol=1.0e-5)
    assert not np.allclose(first["h_gr"].numpy(), second["h_gr"].numpy())


def test_geological_typewell_augmentation_is_finite_and_shape_preserving():
    typewell = np.sin(np.linspace(0.0, 12.0, 96)).astype(np.float32)
    augmented = geological_typewell_augmentation(
        typewell,
        np.random.default_rng(5),
        layer_gain_std=0.10,
        layer_offset_std=0.15,
    )
    assert augmented.shape == typewell.shape
    assert np.isfinite(augmented).all()
    assert not np.allclose(augmented, typewell)


if __name__ == "__main__":
    test_training_signal_is_generated_from_typewell_not_real_horizontal_gr()
    test_validation_preserves_real_horizontal_gr_without_augmentation()
    test_tvt_domain_geology_changes_response_without_moving_targets()
    test_geological_typewell_augmentation_is_finite_and_shape_preserving()
    print("augmentation tests passed")
