import torch

from models.geological_encoder_pretraining import (
    GeologicalEncoderLossConfig,
    GeologicalEncoderPretrainer,
    geological_encoder_loss,
)
from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)


def _batch(batch_size: int = 3, candidates: int = 4, length: int = 96):
    clean = torch.randn(batch_size, length)
    observed = clean + 0.2 * torch.randn_like(clean)
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    mask[:, -8:] = False
    offset = torch.stack(
        [torch.roll(clean, shifts=shift, dims=-1) for shift in (-8, -4, 4, 8)], dim=1
    )
    return {
        "horizontal": torch.stack([observed * mask, mask.float()], dim=1),
        "canonical": torch.stack([clean, torch.ones_like(clean)], dim=1),
        "horizontal_mask": mask,
        "canonical_mask": torch.ones_like(mask),
        "offset_canonical": torch.stack(
            [offset, torch.ones_like(offset)], dim=2
        ),
        "offset_mask": torch.ones(batch_size, candidates, length, dtype=torch.bool),
        "offset_ft": torch.tensor([-8.0, -4.0, 4.0, 8.0]),
        "family_id": torch.zeros(batch_size, dtype=torch.long),
    }


def test_pretraining_loss_is_finite_and_reaches_both_stems():
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(
            hidden_channels=32,
            embedding_channels=16,
            expansion=2,
            dropout=0.0,
        )
    )
    model = GeologicalEncoderPretrainer(encoder)
    batch = _batch()
    output = model(batch)
    loss, metrics = geological_encoder_loss(
        batch, output, GeologicalEncoderLossConfig(), offset_factor=1.0
    )
    assert torch.isfinite(loss)
    assert 0.0 <= float(metrics["offset_accuracy"]) <= 1.0
    loss.backward()
    assert encoder.horizontal_stem.conv.weight.grad is not None
    assert encoder.typewell_stem.conv.weight.grad is not None
    assert encoder.shared_blocks[-1].depthwise.weight.grad is not None


def test_offset_curriculum_removes_only_offset_term():
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(
            hidden_channels=32,
            embedding_channels=16,
            expansion=2,
            dropout=0.0,
        )
    )
    model = GeologicalEncoderPretrainer(encoder).eval()
    batch = _batch(batch_size=2)
    output = model(batch)
    config = GeologicalEncoderLossConfig()
    warmup, _ = geological_encoder_loss(batch, output, config, offset_factor=0.0)
    full, metrics = geological_encoder_loss(batch, output, config, offset_factor=1.0)
    expected = config.offset_weight * metrics["offset_loss"]
    torch.testing.assert_close(full - warmup, expected)
