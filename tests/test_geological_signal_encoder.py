import torch

from models.geological_pf_comparator import GeologicalPFComparator
from models.geological_signal_encoder import (
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)


def _signals(batch: int = 3, length: int = 192):
    horizontal = torch.randn(batch, 2, length)
    typewell = torch.randn(batch, 2, length)
    horizontal[:, 1] = 1.0
    typewell[:, 1] = 1.0
    return horizontal, typewell


def test_encoder_preserves_grid_and_exposes_physical_scales():
    model = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(dropout=0.0))
    horizontal, typewell = _signals()
    output = model(horizontal, typewell)
    assert model.receptive_fields_ft == (9.0, 25.0, 65.0, 129.0)
    for domain in ("horizontal", "typewell"):
        levels = output[domain]["levels"]
        assert len(levels) == 4
        assert all(level.shape == (3, 64, 192) for level in levels)
        assert output[domain]["confidence"].shape == (3, 192)


def test_encoder_masks_invalid_samples_at_every_level():
    model = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(dropout=0.0)).eval()
    horizontal, typewell = _signals(batch=2, length=96)
    mask = torch.ones(2, 96, dtype=torch.bool)
    mask[:, 72:] = False
    output = model(horizontal, typewell, mask, mask)
    for domain in ("horizontal", "typewell"):
        for level in output[domain]["levels"]:
            assert torch.count_nonzero(level[..., 72:]) == 0
        assert torch.count_nonzero(output[domain]["confidence"][:, 72:]) == 0


def test_domain_stems_are_distinct_and_shared_trunk_receives_both_gradients():
    model = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(dropout=0.0))
    assert model.horizontal_stem.conv.weight is not model.typewell_stem.conv.weight
    horizontal, typewell = _signals(batch=2, length=64)
    output = model(horizontal, typewell)
    loss = output["horizontal"]["final"].square().mean()
    loss = loss + output["typewell"]["final"].abs().mean()
    loss.backward()
    assert model.horizontal_stem.conv.weight.grad is not None
    assert model.typewell_stem.conv.weight.grad is not None
    assert model.shared_blocks[0].depthwise.weight.grad is not None


def test_encoder_accepts_different_md_and_typewell_lengths():
    model = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(dropout=0.0))
    horizontal = torch.randn(2, 2, 128)
    typewell = torch.randn(2, 2, 320)
    output = model(horizontal, typewell)
    assert output["horizontal"]["final"].shape[-1] == 128
    assert output["typewell"]["final"].shape[-1] == 320


def test_masked_right_padding_does_not_change_valid_embeddings():
    model = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(dropout=0.0)).eval()
    horizontal, typewell = _signals(batch=1, length=96)
    reference = model(horizontal, typewell)["horizontal"]["final"]
    padded_h = torch.cat([horizontal, torch.randn(1, 2, 48)], dim=-1)
    padded_t = torch.cat([typewell, torch.randn(1, 2, 48)], dim=-1)
    mask = torch.zeros(1, 144, dtype=torch.bool)
    mask[:, :96] = True
    padded = model(padded_h, padded_t, mask, mask)["horizontal"]["final"][..., :96]
    torch.testing.assert_close(padded, reference, atol=1.0e-6, rtol=1.0e-5)


def test_pf_comparator_returns_finite_pair_scores():
    model = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(dropout=0.0)).eval()
    comparator = GeologicalPFComparator(model).eval()
    horizontal, typewell = _signals(batch=3, length=64)
    output = comparator(horizontal, typewell)
    assert output["score"].shape == (3,)
    assert output["distance"].shape == (3,)
    assert torch.isfinite(output["score"]).all()
    torch.testing.assert_close(output["score"], -output["distance"])
