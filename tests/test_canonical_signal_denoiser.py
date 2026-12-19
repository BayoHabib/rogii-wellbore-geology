from __future__ import annotations

import multiprocessing as mp

import numpy as np
import torch

from models.canonical_signal_data import CanonicalSignalRealWellDataset
from models.canonical_signal_denoiser import (
    CanonicalSignalDenoiser,
    CanonicalSignalDenoiserConfig,
    CanonicalSignalLossConfig,
    canonical_signal_objective,
)


def make_signals(batch: int = 2, n_md: int = 32, n_tvt: int = 48):
    tvt = torch.linspace(0.0, 7.0, n_tvt)
    typewell = torch.stack(
        [torch.sin(tvt + 0.2 * row) + 0.25 * torch.sin(4.0 * tvt) for row in range(batch)]
    )
    path = torch.stack(
        [12.0 + 8.0 * torch.linspace(0.0, 1.0, n_md) for _ in range(batch)]
    )
    lower = path.floor().long()
    fraction = path - lower
    clean = typewell.gather(1, lower) * (1.0 - fraction) + typewell.gather(1, lower + 1) * fraction
    observed = 1.2 * clean + 0.15 * torch.sin(torch.linspace(0.0, 12.0, n_md))[None]
    visible = torch.zeros(batch, n_md)
    visible[:, :5] = 1.0
    visible_position = path * visible
    return observed, clean, typewell, visible_position, visible


def make_model() -> CanonicalSignalDenoiser:
    return CanonicalSignalDenoiser(
        CanonicalSignalDenoiserConfig(
            channels=(8, 16),
            degradation_dim=8,
            degradation_local_channels=4,
        )
    )


def test_output_is_one_gr_value_per_md_and_backpropagates() -> None:
    observed, clean, typewell, visible_position, visible = make_signals()
    model = make_model()
    output = model(observed, typewell, visible_position, visible)
    assert output["predicted_gr"].shape == clean.shape
    assert output["log_variance"].shape == clean.shape
    loss, parts = canonical_signal_objective(
        output,
        clean,
        CanonicalSignalLossConfig(identity_weight=0.0),
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert model.signal_denoiser.correction_head.weight.grad is not None
    assert model.degradation_encoder.local[0][0].weight.grad is not None


def test_hidden_tvt_positions_cannot_change_prediction() -> None:
    observed, _, typewell, visible_position, visible = make_signals(batch=1)
    model = make_model().eval()
    corrupted = visible_position.clone()
    corrupted[visible == 0] = torch.linspace(0.0, typewell.shape[-1] - 1, int((visible == 0).sum()))
    with torch.inference_mode():
        expected = model(observed, typewell, visible_position, visible)["predicted_gr"]
        actual = model(observed, typewell, corrupted, visible)["predicted_gr"]
    torch.testing.assert_close(actual, expected)


def test_dataset_augmentations_keep_the_canonical_target_fixed() -> None:
    n_md, n_tvt = 64, 80
    dataset = CanonicalSignalRealWellDataset.__new__(CanonicalSignalRealWellDataset)
    dataset.n_tvt = n_tvt
    dataset.repeats = 2
    dataset.generate_synthetic_variants = True
    dataset.seed = 17
    dataset.epoch = mp.Value("i", 0)
    dataset.real_augmented_probability = 0.0
    dataset.real_tool_probability = 0.0
    dataset.geological_probability = 0.0
    dataset.layer_gain_std = 0.2
    dataset.layer_offset_std = 0.2
    dataset.tool_probability = 0.0
    dataset.tool_blur_max = 2.0
    dataset.tool_noise_max = 0.2
    dataset.tool_drift_max = 0.1
    dataset.tool_gap_probability = 0.2
    dataset.trajectory_warp_probability = 0.0
    dataset.trajectory_scale_min = 0.82
    dataset.trajectory_scale_max = 1.18
    dataset.trajectory_translation_fraction = 0.08
    dataset.trajectory_residual_fraction = 0.05
    dataset.trajectory_residual_knots = 8
    dataset.trajectory_transition_fraction = 0.08
    dataset.missing_probability = 0.0
    dataset.missing_maximum_blocks = 3
    observed = np.sin(np.linspace(0.0, 10.0, n_md)).astype(np.float32)
    target = np.cos(np.linspace(0.0, 6.0, n_md)).astype(np.float32)
    dataset.cases = [
        {
            "h_gr": observed,
            "oracle_gr": target,
            "target_index": np.linspace(10.0, 60.0, n_md).astype(np.float32),
            "true_tvt": np.linspace(100.0, 160.0, n_md).astype(np.float32),
            "tvt_grid": np.linspace(80.0, 180.0, n_tvt).astype(np.float32),
            "md": np.linspace(10000.0, 11000.0, n_md).astype(np.float32),
            "x": np.linspace(5000.0, 5800.0, n_md).astype(np.float32),
            "y": np.linspace(2000.0, 2300.0, n_md).astype(np.float32),
            "t_gr": np.sin(np.linspace(0.0, 12.0, n_tvt)).astype(np.float32),
            "visible_position": np.r_[np.linspace(10.0, 15.0, 8), np.zeros(n_md - 8)].astype(np.float32),
            "visible_mask": np.r_[np.ones(8), np.zeros(n_md - 8)].astype(np.float32),
            "well_id": "test",
        }
    ]
    first = dataset[0]
    synthetic_clean = dataset[1]
    torch.testing.assert_close(first["clean_gr"], synthetic_clean["clean_gr"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(first["h_gr"], torch.from_numpy(observed), rtol=0.0, atol=0.0)
    torch.testing.assert_close(synthetic_clean["h_gr"], synthetic_clean["clean_gr"], rtol=0.0, atol=0.0)
    assert int(first["source_id"]) == 0
    assert int(synthetic_clean["source_id"]) == 2

    dataset.real_augmented_probability = 1.0
    dataset.geological_probability = 1.0
    real_augmented = dataset[1]
    torch.testing.assert_close(first["clean_gr"], real_augmented["clean_gr"], rtol=0.0, atol=0.0)
    assert int(real_augmented["source_id"]) == 1
    assert not torch.equal(first["h_gr"], real_augmented["h_gr"])

    dataset.real_augmented_probability = 0.0
    dataset.tool_probability = 1.0
    synthetic_augmented = dataset[1]
    torch.testing.assert_close(first["clean_gr"], synthetic_augmented["clean_gr"], rtol=0.0, atol=0.0)
    assert int(synthetic_augmented["source_id"]) == 2
    assert not torch.equal(synthetic_augmented["h_gr"], synthetic_augmented["clean_gr"])


def test_identity_input_starts_close_to_identity() -> None:
    _, clean, typewell, visible_position, visible = make_signals(batch=1)
    output = make_model()(clean, typewell, visible_position, visible)
    assert (output["predicted_gr"] - clean).abs().mean() < 0.05


def test_shape_and_amplitude_losses_reward_a_faithful_waveform() -> None:
    _, clean, _, _, _ = make_signals(batch=2)
    perfect = {
        "predicted_gr": clean.clone(),
        "log_variance": torch.zeros_like(clean),
    }
    compressed = {
        "predicted_gr": 0.25 * clean,
        "log_variance": torch.zeros_like(clean),
    }
    config = CanonicalSignalLossConfig(
        signal_weight=0.0,
        uncertainty_weight=0.0,
        derivative_weight=0.0,
        multiscale_weight=0.0,
        identity_weight=0.0,
        shape_weight=1.0,
        amplitude_weight=1.0,
    )
    perfect_loss, perfect_parts = canonical_signal_objective(perfect, clean, config)
    compressed_loss, compressed_parts = canonical_signal_objective(compressed, clean, config)
    assert perfect_parts["shape_loss"] < 1.0e-5
    assert perfect_parts["amplitude_loss"] < 1.0e-5
    assert compressed_parts["amplitude_loss"] > perfect_parts["amplitude_loss"]
    assert compressed_loss > perfect_loss
