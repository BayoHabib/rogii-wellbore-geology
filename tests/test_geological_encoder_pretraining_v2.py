from pathlib import Path

import numpy as np
import pytest
import torch

from models.geological_encoder_hybrid_data import (
    CpuGeologicalBatchStream,
    build_cached_geological_batches,
)
from models.geological_encoder_pretraining_v2 import (
    CandidateConditionedGeologicalPretrainer,
    GeologicalEncoderV2LossConfig,
    geological_encoder_v2_loss,
)
from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.synthetic_typewell_scenarios import load_scenario_bank


def synthetic_batch(batch_size: int = 3, length: int = 64, negatives: int = 2):
    torch.manual_seed(31)
    clean = torch.randn(batch_size, length)
    observed = clean + 0.15 * torch.randn_like(clean)
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    offset = torch.stack(
        [torch.roll(clean, shifts=2 + index, dims=-1) for index in range(negatives)], dim=1
    )
    return {
        "horizontal": torch.stack((observed, mask.float()), dim=1),
        "canonical": torch.stack((clean, mask.float()), dim=1),
        "horizontal_mask": mask,
        "canonical_mask": mask,
        "offset_canonical": torch.stack(
            (offset, torch.ones_like(offset)), dim=2
        ),
        "offset_mask": torch.ones(batch_size, negatives, length, dtype=torch.bool),
        "offset_ft": torch.tensor([-4.0, 4.0])[:negatives],
        "family_id": torch.zeros(batch_size, dtype=torch.long),
    }


def test_candidate_conditioned_model_has_finite_loss_and_gradients():
    config = GeologicalSignalEncoderConfig(
        hidden_channels=16,
        embedding_channels=8,
        expansion=2,
        context_scales_ft=(8.0, 16.0),
        dropout=0.0,
    )
    model = CandidateConditionedGeologicalPretrainer(
        GeologicalSignalEncoder(config)
    )
    batch = synthetic_batch()
    output = model(batch)
    loss, metrics = geological_encoder_v2_loss(
        batch, output, GeologicalEncoderV2LossConfig(level_weights=(0.4, 0.6))
    )
    assert output["local_probabilities"].shape == (3, 3, 64)
    torch.testing.assert_close(
        output["local_probabilities"].sum(dim=1), torch.ones(3, 64)
    )
    assert output["reconstruction"].shape == (3, 64)
    assert all(torch.isfinite(value) for value in metrics.values())
    loss.backward()
    assert model.encoder.horizontal_stem.conv.weight.grad is not None
    assert model.encoder.typewell_stem.conv.weight.grad is not None


def test_cpu_batch_stream_emits_prefabricated_batches():
    try:
        torch.as_tensor(np.asarray([1], dtype=np.int64))
    except RuntimeError:
        pytest.skip("local Torch/NumPy ABI does not expose NumPy tensors")
    bank_path = Path("data/scenarios/typewell_pretrain_scenarios_v5.npz")
    if not bank_path.exists():
        return
    bank = load_scenario_bank(bank_path)
    coordinate = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    typewell = np.sin(30.0 * coordinate) + 0.4 * np.cos(7.0 * coordinate)
    stream = CpuGeologicalBatchStream(
        [typewell.astype(np.float32)],
        bank,
        batch_size=2,
        window_points=32,
        window_length_ft=32.0,
        offset_ft=(-4.0, 4.0),
        offset_count=1,
        seed=19,
    )
    batch = next(iter(stream))
    assert batch["horizontal"].shape == (2, 2, 32)
    assert batch["offset_canonical"].shape == (2, 1, 2, 32)
    assert batch["horizontal"].device.type == "cpu"
    assert torch.isfinite(batch["horizontal"]).all()


def test_cached_validation_batches_are_finite_and_fixed():
    try:
        torch.as_tensor(np.asarray([1], dtype=np.int64))
    except RuntimeError:
        pytest.skip("local Torch/NumPy ABI does not expose NumPy tensors")
    bank_path = Path("data/scenarios/typewell_pretrain_scenarios_v5.npz")
    if not bank_path.exists():
        return
    bank = load_scenario_bank(bank_path)
    coordinate = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    typewell = np.sin(30.0 * coordinate).astype(np.float32)
    kwargs = dict(
        typewells=[typewell],
        bank=bank,
        batches=2,
        batch_size=2,
        window_points=32,
        window_length_ft=32.0,
        offset_ft=(-4.0, 4.0),
        offset_count=2,
        seed=41,
        pin_memory=False,
    )
    first = build_cached_geological_batches(**kwargs)
    second = build_cached_geological_batches(**kwargs)
    assert len(first) == 2
    for first_batch, second_batch in zip(first, second):
        for name in first_batch:
            torch.testing.assert_close(first_batch[name], second_batch[name])
