import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from models.geometric_aware_typewell_reader import (
    GeometryAwareProbabilisticTypewellReader,
    GeometryAwareReaderConfig,
    expectation_from_belief,
)


def make_model(**kwargs):
    params = dict(
        h_in=3,
        t_in=3,
        hidden=16,
        n_blocks=1,
        dilations=(1, 2),
        dropout=0.0,
        min_transition_window_bins=3,
        max_transition_window_bins=9,
        transition_chunk_bins=7,
        use_horizontal_self_attention=False,
    )
    params.update(kwargs)
    model = GeometryAwareProbabilisticTypewellReader(GeometryAwareReaderConfig(**params))
    model.eval()
    return model


class TestGeometryAwareProbabilisticTypewellReader(unittest.TestCase):
    def test_forward_outputs_normalized_belief_and_masks_invalid_typewell(self):
        torch.manual_seed(11)
        model = make_model()
        b, lh, lt = 2, 8, 31
        hx = torch.randn(b, 3, lh)
        tx = torch.randn(b, 3, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(100.0, 130.0, lt).repeat(b, 1)
        type_mask = torch.ones(b, lt, dtype=torch.bool)
        type_mask[1, -4:] = False
        anchor = torch.full((b, lh), 112.0)

        out = model(hx, tx, tvt, md, type_mask=type_mask, anchor_tvt=anchor)

        self.assertEqual(out["belief"].shape, (b, lh, lt))
        self.assertEqual(out["reset_probability"].shape, (b, lh))
        self.assertEqual(out["window_saturated"].shape, (b, lh))
        self.assertTrue(torch.allclose(out["belief"].sum(dim=-1), torch.ones(b, lh), atol=1e-5))
        self.assertTrue(bool(torch.all(out["belief"][1, :, -4:] == 0)))
        self.assertTrue(bool(torch.isfinite(out["belief"]).all()))

    def test_chunked_transition_is_chunk_size_invariant(self):
        torch.manual_seed(12)
        base = make_model(transition_chunk_bins=5)
        large = make_model(transition_chunk_bins=999)
        b, lt = 3, 37
        prev = torch.randn(b, lt).log_softmax(dim=-1)
        tvt = torch.stack(
            [
                torch.linspace(0.0, 36.0, lt),
                torch.linspace(2.0, 40.0, lt),
                torch.linspace(-5.0, 35.0, lt),
            ],
            dim=0,
        )
        mask = torch.ones(b, lt, dtype=torch.bool)
        mask[1, -3:] = False
        kwargs = dict(
            prev_log_belief=prev,
            tvt_type=tvt,
            delta_md=torch.tensor([1.0, 2.0, 0.5]),
            total_shift_ft_per_md=torch.tensor([0.0, 1.25, -0.5]),
            diffusion_ft_per_sqrt_md=torch.tensor([0.8, 1.1, 0.6]),
            type_mask=mask,
        )

        got, diag_got = base.propagate_log_belief(**kwargs)
        ref, diag_ref = large.propagate_log_belief(**kwargs)

        self.assertTrue(torch.allclose(got, ref, atol=1e-5))
        self.assertTrue(torch.allclose(diag_got["expected_shift_ft"], diag_ref["expected_shift_ft"], atol=1e-6))
        self.assertTrue(bool(torch.all(got[~mask] < -1.0e3)))
        self.assertTrue(torch.allclose(got.exp().sum(dim=-1), torch.ones(b), atol=1e-5))

    def test_self_attention_forward_is_auditable_and_differentiable(self):
        torch.manual_seed(13)
        model = make_model(
            use_horizontal_self_attention=True,
            horizontal_attention_heads=4,
            horizontal_attention_dropout=0.0,
            transition_chunk_bins=6,
        )
        b, lh, lt = 2, 9, 29
        hx = torch.randn(b, 3, lh, requires_grad=True)
        tx = torch.randn(b, 3, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(0.0, 28.0, lt)
        anchor = torch.full((b, lh), 12.0)

        out = model(hx, tx, tvt, md, anchor_tvt=anchor, return_activations=True)
        pred = expectation_from_belief(out["belief"], tvt)
        loss = pred.mean() + out["belief_logits"].mean() * 0.01
        loss.backward()

        self.assertIn("h.self_attention_weights", out["activations"])
        self.assertEqual(out["activations"]["h.self_attention_weights"].shape, (b, 4, lh, lh))
        self.assertIsNotNone(hx.grad)
        self.assertTrue(bool(torch.isfinite(hx.grad).all()))
        self.assertGreater(sum(p.grad is not None for p in model.parameters()), 0)


if __name__ == "__main__":
    unittest.main()
