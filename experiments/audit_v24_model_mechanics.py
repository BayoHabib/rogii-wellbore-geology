#!/usr/bin/env python3
"""Scientific audit for v24 dense alignment model mechanics.

The data-preparation audit checks that tensors mean what we think they mean.
This script checks the next layer:

1. The model returns a [B, n_md, n_tvt] similarity matrix.
2. Embeddings are L2-normalized before cosine/dot similarity.
3. Soft CE rewards probability mass near the true TVT bin.
4. Masked rows do not contribute to the loss.
5. Anchor boost changes only visible-anchor rows.
6. Viterbi follows a known synthetic ridge under the configured transition.
7. Continuous decoder smooths distribution means while respecting anchors.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v24_dense_gr_typewell_alignment import (  # noqa: E402
    CFG as TrainCFG,
    H_GEO_CHANNELS,
    H_GR_CHANNELS,
    T_HIGH_FREQ_CHANNELS,
    DenseGRTypewellAligner,
    add_anchor_boost,
    apply_feature_ablation,
    apply_train_feature_augmentation,
    continuous_curve_decode,
    expected_tvt_loss,
    parse_ablation_modes,
    soft_cross_entropy,
    viterbi_decode,
)


@dataclass
class CFG:
    out_dir: str = "outputs/audit_v24_model_mechanics"
    batch: int = 2
    n_md: int = 24
    n_tvt: int = 40
    h_channels: int = 17
    t_channels: int = 7
    hidden: int = 24
    emb_dim: int = 12
    seed: int = 123


def assert_true(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def audit_model_shapes_and_norms(cfg: CFG, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    model = DenseGRTypewellAligner(cfg.h_channels, cfg.t_channels, cfg.hidden, cfg.emb_dim, dropout=0.0).to(device)
    h = torch.randn(cfg.batch, cfg.h_channels, cfg.n_md, device=device)
    t = torch.randn(cfg.batch, cfg.t_channels, cfg.n_tvt, device=device)
    out = model(h, t)
    logits = out["logits"]
    z_h = out["z_h"]
    z_t = out["z_t"]
    assert_true(tuple(logits.shape) == (cfg.batch, cfg.n_md, cfg.n_tvt), f"bad logits shape {tuple(logits.shape)}")
    assert_true(tuple(z_h.shape) == (cfg.batch, cfg.n_md, cfg.emb_dim), f"bad z_h shape {tuple(z_h.shape)}")
    assert_true(tuple(z_t.shape) == (cfg.batch, cfg.n_tvt, cfg.emb_dim), f"bad z_t shape {tuple(z_t.shape)}")
    h_norm = torch.linalg.norm(z_h, dim=-1)
    t_norm = torch.linalg.norm(z_t, dim=-1)
    assert_true(torch.allclose(h_norm, torch.ones_like(h_norm), atol=1e-5), "horizontal embeddings are not L2-normalized")
    assert_true(torch.allclose(t_norm, torch.ones_like(t_norm), atol=1e-5), "typewell embeddings are not L2-normalized")
    reconstructed = torch.bmm(z_h, z_t.transpose(1, 2)) * out["scale"]
    assert_true(torch.allclose(logits, reconstructed, atol=1e-5), "logits are not scaled cosine/dot products")
    return {
        "logits_shape": list(logits.shape),
        "z_h_norm_mean": float(h_norm.mean().detach().cpu()),
        "z_t_norm_mean": float(t_norm.mean().detach().cpu()),
        "scale": float(out["scale"].detach().cpu()),
    }


def audit_soft_cross_entropy(device: torch.device) -> dict[str, Any]:
    logits_good = torch.zeros(1, 3, 11, device=device)
    logits_bad = torch.zeros(1, 3, 11, device=device)
    target = torch.tensor([[2, 5, 8]], dtype=torch.long, device=device)
    mask = torch.ones(1, 3, device=device)
    for i, j in enumerate([2, 5, 8]):
        logits_good[0, i, j] = 8.0
        logits_bad[0, i, 10 - j] = 8.0
    loss_good = soft_cross_entropy(logits_good, target, mask, sigma_bins=1.0)
    loss_bad = soft_cross_entropy(logits_bad, target, mask, sigma_bins=1.0)
    zero_mask_loss = soft_cross_entropy(logits_good, target, torch.zeros_like(mask), sigma_bins=1.0)
    assert_true(float(loss_good) < float(loss_bad), "soft CE does not prefer the correct bin")
    assert_true(abs(float(zero_mask_loss)) < 1e-7, "zero mask should produce zero loss")
    return {
        "loss_good": float(loss_good.detach().cpu()),
        "loss_bad": float(loss_bad.detach().cpu()),
        "zero_mask_loss": float(zero_mask_loss.detach().cpu()),
    }


def audit_expected_tvt_loss(device: torch.device) -> dict[str, Any]:
    target = torch.tensor([[2.2, 5.0, 8.7]], dtype=torch.float32, device=device)
    mask = torch.ones(1, 3, device=device)
    logits_good = torch.zeros(1, 3, 11, device=device)
    logits_bad = torch.zeros(1, 3, 11, device=device)
    for i, j in enumerate([2, 5, 9]):
        logits_good[0, i, j] = 10.0
        logits_bad[0, i, 10 - j] = 10.0
    loss_good = expected_tvt_loss(logits_good, target, mask, beta_bins=1.0)
    loss_bad = expected_tvt_loss(logits_bad, target, mask, beta_bins=1.0)
    zero_mask_loss = expected_tvt_loss(logits_good, target, torch.zeros_like(mask), beta_bins=1.0)
    assert_true(float(loss_good) < float(loss_bad), "expected TVT loss does not prefer correct expectation")
    assert_true(abs(float(zero_mask_loss)) < 1e-7, "zero mask should produce zero expected loss")
    return {
        "loss_good": float(loss_good.detach().cpu()),
        "loss_bad": float(loss_bad.detach().cpu()),
        "zero_mask_loss": float(zero_mask_loss.detach().cpu()),
    }


def audit_anchor_boost() -> dict[str, Any]:
    logits = np.zeros((6, 12), dtype=np.float32)
    anchor_idx = np.array([0, 2, 4, 6, 8, 10], dtype=np.int64)
    anchor_mask = np.array([0, 1, 0, 1, 0, 0], dtype=np.float32)
    boosted = add_anchor_boost(logits, anchor_idx, anchor_mask, boost=3.0, sigma=1.0)
    changed_rows = np.flatnonzero(np.max(np.abs(boosted - logits), axis=1) > 1e-6)
    assert_true(np.array_equal(changed_rows, np.array([1, 3])), f"anchor boost changed rows {changed_rows}")
    assert_true(int(np.argmax(boosted[1])) == 2, "anchor boost row 1 peak is not at anchor")
    assert_true(int(np.argmax(boosted[3])) == 6, "anchor boost row 3 peak is not at anchor")
    return {
        "changed_rows": changed_rows.tolist(),
        "row1_argmax": int(np.argmax(boosted[1])),
        "row3_argmax": int(np.argmax(boosted[3])),
    }


def audit_viterbi_known_ridge() -> dict[str, Any]:
    n, m = 30, 40
    true_path = np.rint(np.linspace(4, 28, n)).astype(np.int32)
    logits = np.full((n, m), -6.0, dtype=np.float32)
    for i, j in enumerate(true_path):
        logits[i, j] = 6.0
        if j > 0:
            logits[i, j - 1] = 3.0
        if j + 1 < m:
            logits[i, j + 1] = 3.0
    decoded = viterbi_decode(logits, transition_band=4, transition_penalty=0.1)
    max_abs_err = int(np.max(np.abs(decoded - true_path)))
    assert_true(max_abs_err <= 1, f"Viterbi failed known ridge max_abs_err={max_abs_err}")
    return {
        "known_ridge_max_abs_err_bins": max_abs_err,
        "decoded_start": int(decoded[0]),
        "decoded_end": int(decoded[-1]),
    }


def audit_continuous_decoder() -> dict[str, Any]:
    rng = np.random.default_rng(123)
    n = 96
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    true = 1000.0 + 80.0 * x + 8.0 * np.sin(2 * np.pi * x)
    mu = true + rng.normal(0.0, 8.0, n).astype(np.float32)
    sigma = np.full(n, 12.0, dtype=np.float32)
    anchors = np.full(n, np.nan, dtype=np.float32)
    anchors[:24] = true[:24]
    cfg = TrainCFG(
        continuous_smooth_lambda=60.0,
        continuous_anchor_weight=1000.0,
        continuous_data_weight=1.0,
        continuous_min_sigma_ft=2.0,
        continuous_max_sigma_ft=80.0,
    )
    decoded = continuous_curve_decode(mu, sigma, anchors, cfg, float(true.min() - 50), float(true.max() + 50))
    eval_mask = np.arange(n) >= 24
    rmse_mu = float(np.sqrt(np.mean((mu[eval_mask] - true[eval_mask]) ** 2)))
    rmse_decoded = float(np.sqrt(np.mean((decoded[eval_mask] - true[eval_mask]) ** 2)))
    anchor_rmse = float(np.sqrt(np.mean((decoded[:24] - true[:24]) ** 2)))
    rough_mu = float(np.sqrt(np.mean(np.diff(mu, n=2) ** 2)))
    rough_decoded = float(np.sqrt(np.mean(np.diff(decoded, n=2) ** 2)))
    assert_true(rmse_decoded < rmse_mu, f"continuous decoder did not improve noisy mu {rmse_decoded} >= {rmse_mu}")
    assert_true(anchor_rmse < 0.25, f"continuous decoder does not respect anchors anchor_rmse={anchor_rmse}")
    assert_true(rough_decoded < rough_mu, "continuous decoder did not reduce curvature noise")
    return {
        "rmse_mu": rmse_mu,
        "rmse_decoded": rmse_decoded,
        "anchor_rmse": anchor_rmse,
        "rough_mu": rough_mu,
        "rough_decoded": rough_decoded,
    }


def audit_feature_augmentation(device: torch.device) -> dict[str, Any]:
    h = torch.arange(2 * 17 * 8, dtype=torch.float32, device=device).view(2, 17, 8)
    t = torch.arange(2 * 7 * 9, dtype=torch.float32, device=device).view(2, 7, 9)
    h0 = h.clone()
    t0 = t.clone()
    cfg = TrainCFG(h_gr_drop_prob=1.0, t_highfreq_drop_prob=1.0)
    h_aug, t_aug = apply_train_feature_augmentation(h, t, cfg)
    assert_true(torch.allclose(h, h0), "train augmentation mutated h input in place")
    assert_true(torch.allclose(t, t0), "train augmentation mutated t input in place")
    assert_true(torch.all(h_aug[:, list(H_GR_CHANNELS), :] == 0.0), "h GR channels were not dropped")
    assert_true(torch.all(t_aug[:, list(T_HIGH_FREQ_CHANNELS), :] == 0.0), "t high-frequency channels were not dropped")
    untouched_h = [c for c in range(h.shape[1]) if c not in H_GR_CHANNELS]
    untouched_t = [c for c in range(t.shape[1]) if c not in T_HIGH_FREQ_CHANNELS]
    assert_true(torch.allclose(h_aug[:, untouched_h, :], h0[:, untouched_h, :]), "h non-target channels changed")
    assert_true(torch.allclose(t_aug[:, untouched_t, :], t0[:, untouched_t, :]), "t non-target channels changed")

    h_geo, t_geo = apply_feature_ablation(h, t, "drop_h_geo")
    assert_true(torch.all(h_geo[:, list(H_GEO_CHANNELS), :] == 0.0), "drop_h_geo did not zero geo channels")
    assert_true(torch.allclose(t_geo, t0), "drop_h_geo changed typewell features")
    modes = parse_ablation_modes("all")
    assert_true("baseline" in modes and "drop_h_gr" in modes and "drop_t_gr" in modes, "parse_ablation_modes('all') incomplete")
    return {
        "train_h_gr_drop_zeroed": True,
        "train_t_highfreq_drop_zeroed": True,
        "eval_drop_h_geo_zeroed": True,
        "all_modes_count": len(modes),
    }


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {
        "device": str(device),
        "model": audit_model_shapes_and_norms(cfg, device),
        "soft_cross_entropy": audit_soft_cross_entropy(device),
        "expected_tvt_loss": audit_expected_tvt_loss(device),
        "anchor_boost": audit_anchor_boost(),
        "viterbi": audit_viterbi_known_ridge(),
        "continuous_decoder": audit_continuous_decoder(),
        "feature_augmentation": audit_feature_augmentation(device),
    }
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


if __name__ == "__main__":
    main()
