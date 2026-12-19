import torch

from tvt_contextual.encoders import (
    AnchorContextEncoder,
    FiLMAdapter,
    SharedTCNEncoder,
)
from tvt_contextual.synthetic import make_synthetic_batch


def test_shared_encoder_preserves_sequence_length():
    encoder = SharedTCNEncoder(
        in_channels=1,
        hidden_channels=12,
        out_channels=16,
        dilations=(1, 2, 4),
    )
    x = torch.randn(3, 1, 57)
    y = encoder(x)
    assert y.shape == (3, 16, 57)


def test_anchor_context_ignores_future_gr():
    torch.manual_seed(3)
    batch, _, _ = make_synthetic_batch(batch_size=1)
    encoder = AnchorContextEncoder(context_dim=12, hidden_channels=12)
    encoder.eval()

    context_a = encoder(batch)
    changed = batch.gr_h.clone()
    future = ~batch.observed_mask
    changed[future] = changed[future] + 1000.0
    batch.gr_h = changed
    context_b = encoder(batch)

    assert torch.allclose(context_a, context_b, atol=1e-6)


def test_film_is_identity_at_initialization():
    adapter = FiLMAdapter(feature_dim=8, context_dim=6)
    features = torch.randn(2, 8, 31)
    context = torch.randn(2, 6)
    output = adapter(features, context)
    assert torch.allclose(output, features, atol=1e-6)
