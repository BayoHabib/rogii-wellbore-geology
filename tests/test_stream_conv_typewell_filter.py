import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from models.stream_conv import (
    StreamingConvolutionalTypewellFilter,
    StreamingHistogramFilterConfig,
)


def make_model(**kwargs):
    params = dict(
        h_in=3,
        t_in=3,
        hidden=12,
        kernel_size=3,
        dilations=(1, 2),
        dropout=0.0,
        transition_half_width_bins=4,
        use_contextual_fusion=True,
        fusion_hidden=16,
    )
    params.update(kwargs)
    model = StreamingConvolutionalTypewellFilter(StreamingHistogramFilterConfig(**params))
    model.eval()
    return model


class TestStreamingConvolutionalTypewellFilter(unittest.TestCase):
    def test_forward_online_nll_and_final_belief_are_finite(self):
        torch.manual_seed(21)
        model = make_model()
        b, lh, lt = 2, 7, 31
        hx = torch.randn(b, 3, lh)
        tx = torch.randn(b, 3, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(100.0, 115.0, lt).repeat(b, 1)
        type_mask = torch.ones(b, lt, dtype=torch.bool)
        type_mask[1, -3:] = False
        anchor = torch.full((b, lh), 105.0)
        target = torch.full((b, lh), 10, dtype=torch.long)
        valid = torch.ones(b, lh, dtype=torch.bool)

        out = model(
            hx,
            tx,
            tvt,
            md,
            type_mask=type_mask,
            anchor_tvt=anchor,
            target_state_index=target,
            target_mask=valid,
            return_belief_sequence=True,
        )

        self.assertIn("state_nll", out)
        self.assertEqual(out["belief"].shape, (b, lh, lt))
        self.assertEqual(out["posterior_peak"].shape, (b, lh))
        self.assertTrue(torch.isfinite(out["state_nll"]))
        self.assertTrue(bool(torch.isfinite(out["belief"]).all()))
        self.assertTrue(bool((out["posterior_peak"] >= 0).all()))
        self.assertTrue(bool((out["posterior_peak"] <= 1).all()))
        self.assertTrue(torch.allclose(out["belief"].sum(dim=-1), torch.ones(b, lh), atol=1e-5))
        self.assertTrue(bool(torch.all(out["belief"][1, :, -3:] == 0)))

    def test_zero_initialized_contextual_fusion_matches_legacy_fusion(self):
        torch.manual_seed(22)
        model = make_model()
        b, lt = 3, 19
        prior = torch.randn(b, lt).softmax(dim=-1)
        evidence = torch.randn(b, lt)
        type_emb = torch.randn(b, lt, model.cfg.hidden)
        state = torch.randn(b, model.cfg.hidden)
        reliability = torch.randn(b, model.N_RELIABILITY_FEATURES)
        evidence_weight = torch.sigmoid(torch.randn(b))
        tvt = torch.linspace(0.0, 18.0, lt).repeat(b, 1)
        mask = torch.ones(b, lt, dtype=torch.bool)

        got, diag = model._contextual_posterior_logits(
            prior=prior,
            evidence_logits=evidence,
            typewell_embeddings=type_emb,
            horizontal_state=state,
            reliability_features=reliability,
            evidence_weight=evidence_weight,
            anchor_step=None,
            tvt_type=tvt,
            type_mask=mask,
        )
        expected = prior.clamp_min(1e-12).log() + evidence_weight[:, None] * evidence

        self.assertTrue(torch.allclose(got, expected, atol=1e-6))
        self.assertTrue(torch.allclose(diag["prior_retention"], torch.ones_like(prior), atol=1e-6))
        self.assertTrue(torch.allclose(diag["evidence_gain"], torch.ones_like(prior), atol=1e-6))
        self.assertTrue(torch.allclose(diag["fusion_correction"], torch.zeros_like(prior), atol=1e-6))

    def test_contextual_fusion_backward_reaches_fusion_parameters(self):
        torch.manual_seed(23)
        model = make_model()
        model.train()
        b, lh, lt = 2, 6, 25
        hx = torch.randn(b, 3, lh)
        tx = torch.randn(b, 3, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(0.0, 12.0, lt).repeat(b, 1)
        target = torch.randint(0, lt, (b, lh))
        valid = torch.ones(b, lh, dtype=torch.bool)

        out = model(
            hx,
            tx,
            tvt,
            md,
            target_state_index=target,
            target_mask=valid,
        )
        out["state_nll"].backward()

        final = model.posterior_fusion[-1]
        self.assertIsNotNone(final.weight.grad)
        self.assertTrue(bool(torch.isfinite(final.weight.grad).all()))

    def test_precomputed_tvt_spacing_matches_internal_grid_validation(self):
        torch.manual_seed(24)
        model = make_model()
        b, lh, lt = 2, 6, 25
        hx = torch.randn(b, 3, lh)
        tx = torch.randn(b, 3, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(20.0, 32.0, lt).repeat(b, 1)
        target = torch.randint(0, lt, (b, lh))
        valid = torch.ones(b, lh, dtype=torch.bool)

        with_internal = model(
            hx,
            tx,
            tvt,
            md,
            target_state_index=target,
            target_mask=valid,
        )
        with_precomputed = model(
            hx,
            tx,
            tvt,
            md,
            tvt_spacing_ft=torch.full((b,), 0.5),
            target_state_index=target,
            target_mask=valid,
        )

        self.assertTrue(torch.allclose(with_internal["expected_tvt"], with_precomputed["expected_tvt"], atol=1e-6))
        self.assertTrue(torch.allclose(with_internal["state_nll"], with_precomputed["state_nll"], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
