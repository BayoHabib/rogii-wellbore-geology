import torch

from experiments.train_geological_signal_encoder_v2 import (
    hard_family_sampling_probabilities,
)
from models.geological_encoder_pretraining_v3 import (
    GeologicalEncoderV3LossConfig,
    SparseIdentityGeologicalPretrainer,
    geological_encoder_v3_loss,
    sparsemax,
)
from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.synthetic_typewell_scenarios import FAMILY_NAMES


def synthetic_batch(batch_size: int = 3, length: int = 64, negatives: int = 2):
    torch.manual_seed(47)
    clean = torch.randn(batch_size, length)
    observed = clean + 0.20 * torch.randn_like(clean)
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    offset = torch.stack(
        [torch.roll(clean, shifts=2 + index, dims=-1) for index in range(negatives)],
        dim=1,
    )
    return {
        "horizontal": torch.stack((observed, mask.float()), dim=1),
        "canonical": torch.stack((clean, mask.float()), dim=1),
        "horizontal_mask": mask,
        "canonical_mask": mask,
        "offset_canonical": torch.stack((offset, torch.ones_like(offset)), dim=2),
        "offset_mask": torch.ones(batch_size, negatives, length, dtype=torch.bool),
        "offset_ft": torch.tensor([-4.0, 4.0])[:negatives],
        "family_id": torch.zeros(batch_size, dtype=torch.long),
    }


def test_sparsemax_is_normalized_sparse_and_masked():
    logits = torch.tensor([[[3.0, 1.0], [1.0, 2.0], [-2.0, 4.0]]])
    mask = torch.tensor([[[True, True], [True, True], [False, True]]])
    probability = sparsemax(logits, mask, dim=1)
    torch.testing.assert_close(probability.sum(dim=1), torch.ones(1, 2))
    assert probability[0, 2, 0] == 0.0
    assert (probability == 0.0).sum() >= 2


def test_v3_loss_is_finite_and_updates_encoder_and_gate():
    config = GeologicalSignalEncoderConfig(
        hidden_channels=16,
        embedding_channels=8,
        expansion=2,
        context_scales_ft=(8.0, 16.0),
        dropout=0.0,
    )
    model = SparseIdentityGeologicalPretrainer(GeologicalSignalEncoder(config))
    batch = synthetic_batch()
    output = model(batch)
    loss, metrics = geological_encoder_v3_loss(
        batch,
        output,
        GeologicalEncoderV3LossConfig(level_weights=(0.4, 0.6)),
    )
    assert output["reconstruction"].shape == (3, 64)
    torch.testing.assert_close(
        output["readout_weights"].sum(dim=1), torch.ones(3, 64)
    )
    assert output["readout_weights"][:, 1].mean() > 0.80
    torch.testing.assert_close(
        output["local_probabilities"].sum(dim=1), torch.ones(3, 64)
    )
    assert all(torch.isfinite(value) for value in metrics.values())
    loss.backward()
    assert model.encoder.horizontal_stem.conv.weight.grad is not None
    assert model.readout_gate[0].weight.grad is not None


def test_hard_family_distribution_has_requested_mass():
    probability = hard_family_sampling_probabilities(0.60)
    assert probability is not None
    hard = {"stable", "plateau", "boundary", "layer_exit_return"}
    hard_mass = sum(
        value for name, value in zip(FAMILY_NAMES, probability) if name in hard
    )
    assert abs(sum(probability) - 1.0) < 1.0e-8
    assert abs(hard_mass - 0.60) < 1.0e-8
