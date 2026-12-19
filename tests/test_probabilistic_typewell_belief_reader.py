import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from models.probabilistic_typewell_belief_reader import (
    ProbabilisticReaderConfig,
    ProbabilisticTypewellBeliefReader,
    expectation_from_belief,
)


def make_model(**kwargs):
    params = dict(
        h_in=2,
        t_in=2,
        hidden=16,
        n_blocks=1,
        dilations=(1, 2),
        dropout=0.0,
        transition_window_bins=8,
        evidence_gate_bias=-20.0,
    )
    params.update(kwargs)
    cfg = ProbabilisticReaderConfig(**params)
    model = ProbabilisticTypewellBeliefReader(cfg)
    model.eval()
    return model


def reference_propagate_log_belief(model, prev_log_belief, tvt_type, delta_md, shift_ft_per_md, sigma_ft, type_mask=None):
    bsz, n_type = prev_log_belief.shape
    if tvt_type.ndim == 1:
        tvt_type = tvt_type.unsqueeze(0).expand(bsz, -1)
    tvt_type = tvt_type.to(prev_log_belief.dtype)
    delta_md = delta_md.to(prev_log_belief.dtype).clamp_min(1e-3)
    expected_shift = shift_ft_per_md.to(prev_log_belief.dtype) * delta_md
    sigma = (sigma_ft.to(prev_log_belief.dtype) * delta_md.sqrt()).clamp_min(float(model.cfg.min_transition_sigma_ft))
    half_window = max(int(model.cfg.transition_window_bins), 0)
    candidates = []
    for offset in range(-half_window, half_window + 1):
        shifted = torch.full_like(prev_log_belief, -1.0e4)
        tvt_prev = torch.zeros_like(tvt_type)
        valid = torch.zeros_like(prev_log_belief, dtype=torch.bool)
        if offset < 0:
            shifted[:, :offset] = prev_log_belief[:, -offset:]
            tvt_prev[:, :offset] = tvt_type[:, -offset:]
            valid[:, :offset] = True
        elif offset > 0:
            shifted[:, offset:] = prev_log_belief[:, :-offset]
            tvt_prev[:, offset:] = tvt_type[:, :-offset]
            valid[:, offset:] = True
        else:
            shifted = prev_log_belief
            tvt_prev = tvt_type
            valid = torch.ones_like(prev_log_belief, dtype=torch.bool)
        step = tvt_type - tvt_prev
        penalty = -0.5 * ((step - expected_shift[:, None]) / sigma[:, None]).pow(2)
        candidates.append((shifted + penalty).masked_fill(~valid, -1.0e4))
    out = torch.logsumexp(torch.stack(candidates, dim=0), dim=0)
    if type_mask is not None:
        out = out.masked_fill(~type_mask.bool(), -1.0e4)
    return torch.log_softmax(out, dim=-1)


class TestProbabilisticTypewellBeliefReader(unittest.TestCase):
    def test_forward_outputs_normalized_belief_and_shapes(self):
        torch.manual_seed(0)
        model = make_model()
        b, lh, lt = 2, 9, 31
        hx = torch.randn(b, 2, lh)
        tx = torch.randn(b, 2, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(100.0, 130.0, lt)
        anchor = torch.full((b, lh), 110.0)

        out = model(hx, tx, tvt, md, anchor_tvt=anchor)

        self.assertEqual(out["belief"].shape, (b, lh, lt))
        self.assertEqual(out["prior_logits"].shape, (b, lh, lt))
        self.assertEqual(out["evidence_logits"].shape, (b, lh, lt))
        self.assertEqual(out["evidence_weight"].shape, (b, lh))
        self.assertTrue(torch.allclose(out["belief"].sum(dim=-1), torch.ones(b, lh), atol=1e-5))
        self.assertTrue(bool(torch.isfinite(out["belief"]).all()))

    def test_horizontal_self_attention_context_is_optional_and_auditable(self):
        torch.manual_seed(3)
        model = make_model(
            use_horizontal_self_attention=True,
            horizontal_attention_heads=4,
            horizontal_attention_dropout=0.0,
            evidence_gate_bias=-2.0,
        )
        b, lh, lt = 2, 10, 29
        hx = torch.randn(b, 2, lh)
        tx = torch.randn(b, 2, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(100.0, 128.0, lt)
        anchor = torch.full((b, lh), 112.0)

        out = model(hx, tx, tvt, md, anchor_tvt=anchor, return_activations=True)

        self.assertEqual(out["belief"].shape, (b, lh, lt))
        self.assertEqual(out["evidence_weight"].shape, (b, lh))
        self.assertTrue(torch.allclose(out["belief"].sum(dim=-1), torch.ones(b, lh), atol=1e-5))
        acts = out["activations"]
        self.assertIn("h.self_attention_out", acts)
        self.assertIn("h.self_attention_delta", acts)
        self.assertIn("h.self_attention_weights", acts)
        self.assertEqual(acts["h.self_attention_out"].shape, (b, 16, lh))
        self.assertEqual(acts["h.self_attention_delta"].shape, (b, 16, lh))
        self.assertEqual(acts["h.self_attention_weights"].shape, (b, 4, lh, lh))
        self.assertTrue(bool(torch.isfinite(acts["h.self_attention_weights"]).all()))


    def test_type_mask_keeps_invalid_typewell_bins_zero_probability(self):
        model = make_model()
        b, lh, lt = 1, 5, 17
        hx = torch.randn(b, 2, lh)
        tx = torch.randn(b, 2, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(0.0, 16.0, lt)
        mask = torch.ones(b, lt, dtype=torch.bool)
        mask[:, -4:] = False

        out = model(hx, tx, tvt, md, type_mask=mask, anchor_tvt=torch.tensor([4.0]))

        self.assertTrue(bool(torch.all(out["belief"][..., -4:] == 0)))
        self.assertTrue(torch.allclose(out["belief"].sum(dim=-1), torch.ones(b, lh), atol=1e-5))


    def test_zero_evidence_gate_preserves_slow_prior_near_anchor(self):
        torch.manual_seed(1)
        model = make_model(init_sigma_ft=1.0, max_shift_ft_per_md=0.0, min_transition_sigma_ft=0.2, max_transition_sigma_ft=0.2)
        b, lh, lt = 1, 12, 81
        hx = torch.randn(b, 2, lh)
        tx = torch.randn(b, 2, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(0.0, 80.0, lt)

        out = model(hx, tx, tvt, md, anchor_tvt=torch.tensor([40.0]))
        pred = expectation_from_belief(out["belief"], tvt)

        self.assertLess(out["evidence_weight"].max().item(), 1e-7)
        self.assertLess(torch.max(torch.abs(pred - 40.0)).item(), 0.75)


    def test_multimodal_transition_keeps_two_modes_alive(self):
        model = make_model(max_shift_ft_per_md=0.0, min_transition_sigma_ft=0.35, max_transition_sigma_ft=0.35)
        tvt = torch.arange(0.0, 51.0).unsqueeze(0)
        prev = torch.full((1, 51), 1e-9)
        prev[0, 15] = 0.5
        prev[0, 35] = 0.5
        prev_log = prev.log()

        out = model.propagate_log_belief(
            prev_log,
            tvt,
            delta_md=torch.tensor([1.0]),
            shift_ft_per_md=torch.tensor([0.0]),
            sigma_ft=torch.tensor([0.35]),
        ).exp()

        top = torch.topk(out[0], k=2).indices.sort().values
        self.assertTrue(torch.equal(top, torch.tensor([15, 35])))
        self.assertGreater(out[0, 15].item(), 0.20)
        self.assertGreater(out[0, 35].item(), 0.20)

    def test_vectorized_transition_matches_reference_loop(self):
        torch.manual_seed(7)
        model = make_model(transition_window_bins=5, min_transition_sigma_ft=0.2)
        prev = torch.randn(3, 29).log_softmax(dim=-1)
        tvt = torch.stack(
            [
                torch.linspace(0.0, 28.0, 29),
                torch.linspace(4.0, 34.0, 29),
                torch.linspace(-3.0, 25.0, 29),
            ],
            dim=0,
        )
        mask = torch.ones(3, 29, dtype=torch.bool)
        mask[1, -3:] = False

        got = model.propagate_log_belief(
            prev,
            tvt,
            delta_md=torch.tensor([1.0, 2.0, 0.5]),
            shift_ft_per_md=torch.tensor([0.0, 1.25, -0.75]),
            sigma_ft=torch.tensor([0.5, 1.0, 0.7]),
            type_mask=mask,
        )
        ref = reference_propagate_log_belief(
            model,
            prev,
            tvt,
            delta_md=torch.tensor([1.0, 2.0, 0.5]),
            shift_ft_per_md=torch.tensor([0.0, 1.25, -0.75]),
            sigma_ft=torch.tensor([0.5, 1.0, 0.7]),
            type_mask=mask,
        )

        self.assertTrue(torch.allclose(got, ref, atol=1e-5))
        self.assertTrue(bool(torch.isfinite(got[mask]).all()))
        self.assertTrue(bool(torch.all(got[~mask] < -1.0e3)))


    def test_transition_shift_moves_belief_in_physical_tvt_direction(self):
        model = make_model(min_transition_sigma_ft=0.3, max_transition_sigma_ft=0.3)
        tvt = torch.arange(0.0, 51.0).unsqueeze(0)
        prev = torch.full((1, 51), 1e-9)
        prev[0, 20] = 1.0
        prev_log = prev.log()

        out = model.propagate_log_belief(
            prev_log,
            tvt,
            delta_md=torch.tensor([2.0]),
            shift_ft_per_md=torch.tensor([2.0]),
            sigma_ft=torch.tensor([0.3]),
        ).exp()

        self.assertEqual(int(out[0].argmax()), 24)


    def test_evidence_gate_can_override_prior_when_explicitly_opened(self):
        model = make_model(evidence_gate_bias=20.0, init_sigma_ft=1.0, max_evidence_weight=10.0)
        b, lh, lt = 1, 2, 21
        hx = torch.zeros(b, 2, lh)
        tx = torch.zeros(b, 2, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(0.0, 20.0, lt)

        def fake_evidence(_h, _t, type_mask=None):
            logits = torch.zeros(b, lh, lt)
            logits[..., 15] = 10.0
            return logits

        model.evidence_logits = fake_evidence
        out = model(hx, tx, tvt, md, anchor_tvt=torch.tensor([5.0]))

        self.assertEqual(int(out["belief"][0, 0].argmax()), 15)
        self.assertGreater(out["evidence_weight"][0, 0].item(), 9.0)


    def test_end_to_end_gradients_flow_through_filter(self):
        torch.manual_seed(2)
        model = make_model(evidence_gate_bias=-1.0)
        b, lh, lt = 2, 6, 23
        hx = torch.randn(b, 2, lh, requires_grad=True)
        tx = torch.randn(b, 2, lt)
        md = torch.arange(lh, dtype=torch.float32).repeat(b, 1)
        tvt = torch.linspace(0.0, 22.0, lt)

        out = model(hx, tx, tvt, md, anchor_tvt=torch.tensor([8.0, 14.0]))
        pred = expectation_from_belief(out["belief"], tvt)
        loss = pred.mean() + out["evidence_logits"].mean()
        loss.backward()

        self.assertIsNotNone(hx.grad)
        self.assertTrue(bool(torch.isfinite(hx.grad).all()))
        self.assertGreater(sum(p.grad is not None for p in model.parameters()), 0)


if __name__ == "__main__":
    unittest.main()
