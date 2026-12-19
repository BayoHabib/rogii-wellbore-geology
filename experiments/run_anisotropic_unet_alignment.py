#!/usr/bin/env python3
"""Anisotropic MD x TVT alignment network with activation inspection.

This is a synthetic-first prototype for the hypothesis:

    horizontal GR windows are long in MD but short in TVT.

The model therefore operates on an MD x TVT matching image and uses anisotropic
convolutions, e.g. long kernels along MD and short kernels along TVT.  It
exports intermediate activations so we can inspect whether the network learns
shape bands and trajectory constraints rather than a pointwise GR equality.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    med = np.nanmedian(y)
    mad = np.nanmedian(np.abs(y - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = np.nanstd(y)
    if not np.isfinite(scale) or scale < eps:
        return np.zeros_like(y, dtype=np.float32)
    return ((y - med) / scale).astype(np.float32)


def gaussian_kernel1d(sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 0.5)
    radius = max(2, int(math.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= np.sum(k)
    return k.astype(np.float32)


def smooth1d(x: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    y = np.asarray(x, dtype=float)
    pad = len(k) // 2
    padded = np.pad(y, (pad, pad), mode="edge")
    out = np.convolve(padded, k, mode="valid")
    if len(out) > len(y):
        start = (len(out) - len(y)) // 2
        out = out[start : start + len(y)]
    elif len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)), mode="edge")
    return out.astype(np.float32)


def interp1d(values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    x = np.arange(len(values), dtype=float)
    return np.interp(positions, x, values).astype(np.float32)


def make_typewell_signal(rng: np.random.Generator, n_tvt: int) -> np.ndarray:
    x = np.linspace(0, 1, n_tvt, dtype=np.float32)
    base = (
        0.8 * np.sin(2 * np.pi * (2.0 + rng.uniform(-0.4, 0.4)) * x + rng.uniform(0, 2 * np.pi))
        + 0.5 * np.sin(2 * np.pi * (5.0 + rng.uniform(-1.0, 1.0)) * x + rng.uniform(0, 2 * np.pi))
        + 0.25 * np.sin(2 * np.pi * (11.0 + rng.uniform(-2.0, 2.0)) * x + rng.uniform(0, 2 * np.pi))
    )
    noise = smooth1d(rng.normal(0, 0.6, n_tvt), sigma=1.2)
    y = base + noise

    # Add sparse shale-like peaks and blocky plateaus.
    for _ in range(rng.integers(4, 9)):
        c = rng.integers(5, n_tvt - 5)
        width = rng.uniform(0.7, 2.5)
        amp = rng.uniform(1.0, 3.0) * rng.choice([-1.0, 1.0], p=[0.25, 0.75])
        yy = np.arange(n_tvt)
        y += amp * np.exp(-0.5 * ((yy - c) / width) ** 2)
    for _ in range(rng.integers(2, 5)):
        a = rng.integers(0, n_tvt - 12)
        b = min(n_tvt, a + rng.integers(8, 30))
        y[a:b] += rng.uniform(-0.8, 0.8)
    return robust_z(y)


def make_tvt_path(rng: np.random.Generator, n_md: int, n_tvt: int) -> np.ndarray:
    """Synthetic TVT trajectory with variable local stretch and direction."""

    start = rng.uniform(0.25 * n_tvt, 0.75 * n_tvt)
    base_rate = rng.choice([-1.0, 1.0]) * rng.uniform(1 / 180, 1 / 45)
    rate = np.full(n_md, base_rate, dtype=np.float32)
    rate += smooth1d(rng.normal(0, abs(base_rate) * 0.9 + 0.006, n_md), sigma=rng.uniform(20, 80))
    # A few steering intervals with stronger stratigraphic movement.
    for _ in range(rng.integers(2, 5)):
        a = rng.integers(0, max(1, n_md - 80))
        b = min(n_md, a + rng.integers(40, 180))
        rate[a:b] += rng.choice([-1.0, 1.0]) * rng.uniform(1 / 80, 1 / 25)
    path = start + np.cumsum(rate)

    # Reflect softly inside the typewell band.
    lo, hi = 4.0, float(n_tvt - 5)
    for i in range(1, n_md):
        if path[i] < lo:
            path[i:] += 2 * (lo - path[i])
        if path[i] > hi:
            path[i:] -= 2 * (path[i] - hi)
    return np.clip(path, lo, hi).astype(np.float32)


def signal_features(x: np.ndarray) -> dict[str, np.ndarray]:
    z = robust_z(x)
    d1 = robust_z(np.gradient(z))
    d2 = robust_z(np.gradient(d1))
    low = smooth1d(z, sigma=max(2.0, len(z) / 80))
    high = robust_z(z - low)
    return {"z": z, "d1": d1, "d2": d2, "low": robust_z(low), "high": high}


@dataclass
class SyntheticCase:
    x: np.ndarray  # [C, H, W]
    target: np.ndarray  # [H]
    visible_mask: np.ndarray  # [H]
    h_gr: np.ndarray
    t_gr: np.ndarray
    path: np.ndarray


def build_matching_image(
    h_gr: np.ndarray,
    t_gr: np.ndarray,
    path: np.ndarray,
    visible_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    h_feat = signal_features(h_gr)
    t_feat = signal_features(t_gr)
    h = len(h_gr)
    w = len(t_gr)
    hh = {k: v[:, None] for k, v in h_feat.items()}
    tt = {k: v[None, :] for k, v in t_feat.items()}

    channels = []
    # Pointwise morphology channels. Context is learned by anisotropic kernels.
    for k in ["z", "d1", "d2", "low", "high"]:
        diff = hh[k] - tt[k]
        channels.append(np.exp(-0.5 * diff * diff).astype(np.float32))
        channels.append(np.abs(diff).astype(np.float32))
    channels.append((hh["z"] * tt["z"]).astype(np.float32))
    channels.append((hh["d1"] * tt["d1"]).astype(np.float32))

    md_coord = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    tvt_coord = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    channels.append(np.broadcast_to(md_coord, (h, w)).astype(np.float32))
    channels.append(np.broadcast_to(tvt_coord, (h, w)).astype(np.float32))

    visible_mask = np.zeros(h, dtype=np.float32)
    n_visible = int(round(h * visible_frac))
    visible_mask[:n_visible] = 1.0
    target_idx = np.clip(np.rint(path).astype(np.int64), 0, w - 1)
    j = np.arange(w, dtype=np.float32)[None, :]
    anchor = np.exp(-0.5 * ((j - target_idx[:, None]) / 1.5) ** 2).astype(np.float32)
    anchor *= visible_mask[:, None]
    channels.append(anchor)
    channels.append(np.broadcast_to(visible_mask[:, None], (h, w)).astype(np.float32))

    x = np.stack(channels, axis=0).astype(np.float32)
    return x, visible_mask


def make_synthetic_case(rng: np.random.Generator, n_md: int, n_tvt: int, visible_frac: float) -> SyntheticCase:
    t_gr = make_typewell_signal(rng, n_tvt)
    path = make_tvt_path(rng, n_md, n_tvt)
    h_clean = interp1d(t_gr, path)
    lateral = smooth1d(rng.normal(0, rng.uniform(0.1, 0.45), n_md), sigma=rng.uniform(20, 80))
    gain = rng.uniform(0.75, 1.30)
    offset = rng.uniform(-0.35, 0.35)
    h_gr = gain * h_clean + lateral + offset + rng.normal(0, rng.uniform(0.08, 0.22), n_md)
    # Occasional lateral event not present in the typewell.
    for _ in range(rng.integers(0, 3)):
        c = rng.integers(0, n_md)
        width = rng.uniform(8, 35)
        amp = rng.uniform(-1.2, 1.2)
        xx = np.arange(n_md)
        h_gr += amp * np.exp(-0.5 * ((xx - c) / width) ** 2)
    h_gr = robust_z(h_gr)
    x, visible_mask = build_matching_image(h_gr, t_gr, path, visible_frac=visible_frac)
    return SyntheticCase(
        x=x,
        target=np.clip(np.rint(path).astype(np.int64), 0, n_tvt - 1),
        visible_mask=visible_mask,
        h_gr=h_gr.astype(np.float32),
        t_gr=t_gr.astype(np.float32),
        path=path.astype(np.float32),
    )


class SyntheticAlignmentDataset(Dataset):
    def __init__(self, n_cases: int, n_md: int, n_tvt: int, visible_frac: float, seed: int):
        rng = np.random.default_rng(seed)
        self.cases = [make_synthetic_case(rng, n_md, n_tvt, visible_frac) for _ in range(n_cases)]

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        c = self.cases[idx]
        return {
            "x": torch.from_numpy(c.x),
            "target": torch.from_numpy(c.target).long(),
            "visible_mask": torch.from_numpy(c.visible_mask),
            "h_gr": torch.from_numpy(c.h_gr),
            "t_gr": torch.from_numpy(c.t_gr),
            "path": torch.from_numpy(c.path),
        }


class AnisotropicBlock(nn.Module):
    """Multi-branch anisotropic block.

    Kernels are intentionally long along MD and short along TVT.  Branch outputs
    are fused with a residual projection.
    """

    def __init__(self, in_ch: int, out_ch: int, kernels: tuple[tuple[int, int], ...], dropout: float = 0.0):
        super().__init__()
        branch_ch = max(4, out_ch // len(kernels))
        self.branches = nn.ModuleList()
        for km, kt in kernels:
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, branch_ch, kernel_size=(km, kt), padding=(km // 2, kt // 2), bias=False),
                    nn.GroupNorm(1, branch_ch),
                    nn.GELU(),
                    nn.Conv2d(branch_ch, branch_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(1, branch_ch),
                    nn.GELU(),
                )
            )
        fused_ch = branch_ch * len(kernels)
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(1, out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.residual = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([b(x) for b in self.branches], dim=1)
        return self.fuse(y) + self.residual(x)


class AnisotropicUNetAligner(nn.Module):
    def __init__(self, in_ch: int, base: int = 24, dropout: float = 0.05):
        super().__init__()
        k1 = ((17, 1), (33, 3), (65, 5), (1, 7))
        k2 = ((17, 1), (49, 3), (97, 5), (1, 7))
        k3 = ((33, 1), (65, 3), (129, 5), (1, 9))
        self.stem = AnisotropicBlock(in_ch, base, k1, dropout=dropout)
        self.enc1 = AnisotropicBlock(base, base, k1, dropout=dropout)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.enc2 = AnisotropicBlock(base, base * 2, k2, dropout=dropout)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.bottleneck = AnisotropicBlock(base * 2, base * 4, k3, dropout=dropout)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=(2, 1), stride=(2, 1))
        self.dec2 = AnisotropicBlock(base * 4, base * 2, k2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=(2, 1), stride=(2, 1))
        self.dec1 = AnisotropicBlock(base * 2, base, k1, dropout=dropout)
        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        acts = {}
        s = self.stem(x)
        e1 = self.enc1(s)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        b = self.bottleneck(p2)
        u2 = self.up2(b)
        if u2.shape[-2:] != e2.shape[-2:]:
            u2 = F.interpolate(u2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.up1(d2)
        if u1.shape[-2:] != e1.shape[-2:]:
            u1 = F.interpolate(u1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        logits = self.head(d1).squeeze(1)
        if return_activations:
            acts = {
                "stem": s,
                "enc1": e1,
                "enc2": e2,
                "bottleneck": b,
                "dec2": d2,
                "dec1": d1,
                "logits": logits,
            }
            return logits, acts
        return logits


def batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def path_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    visible_mask: torch.Tensor,
    sharpen_temperature: float = 0.5,
) -> dict[str, float]:
    pred = torch.argmax(logits, dim=-1)
    abs_err = (pred - target).abs().float()
    hidden = visible_mask < 0.5
    if hidden.sum() == 0:
        hidden = torch.ones_like(hidden, dtype=torch.bool)
    out = {
        "top1_abs_all": float(abs_err.mean().detach().cpu()),
        "top1_abs_hidden": float(abs_err[hidden].mean().detach().cpu()),
    }
    probs = torch.softmax(logits, dim=-1)
    grid = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    expected = (probs * grid[None, None, :]).sum(dim=-1)
    rmse = torch.sqrt(torch.mean((expected - target.float()) ** 2))
    rmse_hidden = torch.sqrt(torch.mean((expected[hidden] - target.float()[hidden]) ** 2))
    out["expect_rmse_all"] = float(rmse.detach().cpu())
    out["expect_rmse_hidden"] = float(rmse_hidden.detach().cpu())
    if sharpen_temperature > 0:
        sharp_probs = torch.softmax(logits / sharpen_temperature, dim=-1)
        sharp_expected = (sharp_probs * grid[None, None, :]).sum(dim=-1)
        sharp_rmse = torch.sqrt(torch.mean((sharp_expected - target.float()) ** 2))
        sharp_rmse_hidden = torch.sqrt(torch.mean((sharp_expected[hidden] - target.float()[hidden]) ** 2))
        out["sharp_expect_rmse_all"] = float(sharp_rmse.detach().cpu())
        out["sharp_expect_rmse_hidden"] = float(sharp_rmse_hidden.detach().cpu())
    return out


def smoothness_loss(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    grid = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    expected = (probs * grid[None, None, :]).sum(dim=-1)
    d2 = expected[:, 2:] - 2 * expected[:, 1:-1] + expected[:, :-2]
    return torch.mean(d2 * d2)


def expected_path(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    grid = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    return (probs * grid[None, None, :]).sum(dim=-1)


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    p = torch.exp(logp)
    return torch.mean(-(p * logp).sum(dim=-1))


def weighted_alignment_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    visible_mask: torch.Tensor,
    visible_weight: float,
    hidden_weight: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    ce = ce.reshape_as(target).float()
    weights = torch.where(visible_mask > 0.5, torch.full_like(ce, visible_weight), torch.full_like(ce, hidden_weight))
    if valid_mask is not None:
        weights = weights * valid_mask.float()
    return (ce * weights).sum() / torch.clamp(weights.sum(), min=1.0)


def weighted_expectation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    visible_mask: torch.Tensor,
    visible_weight: float,
    hidden_weight: float,
    beta: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    expected = expected_path(logits)
    err = F.smooth_l1_loss(expected, target.float(), reduction="none", beta=float(beta))
    weights = torch.where(
        visible_mask > 0.5,
        torch.full_like(err, visible_weight),
        torch.full_like(err, hidden_weight),
    )
    if valid_mask is not None:
        weights = weights * valid_mask.float()
    return (err * weights).sum() / torch.clamp(weights.sum(), min=1.0)


def weighted_slope_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    visible_mask: torch.Tensor,
    visible_weight: float,
    hidden_weight: float,
    beta: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    expected = expected_path(logits)
    pred_slope = expected[:, 1:] - expected[:, :-1]
    true_slope = target.float()[:, 1:] - target.float()[:, :-1]
    err = F.smooth_l1_loss(pred_slope, true_slope, reduction="none", beta=float(beta))
    hidden_pair = (visible_mask[:, 1:] < 0.5) | (visible_mask[:, :-1] < 0.5)
    weights = torch.where(hidden_pair, torch.full_like(err, hidden_weight), torch.full_like(err, visible_weight))
    if valid_mask is not None:
        valid_pair = (valid_mask[:, 1:] > 0.5) & (valid_mask[:, :-1] > 0.5)
        weights = weights * valid_pair.float()
    return (err * weights).sum() / torch.clamp(weights.sum(), min=1.0)


def apply_anchor_dropout(batch: dict[str, torch.Tensor], dropout: float) -> dict[str, torch.Tensor]:
    if dropout <= 0:
        return batch
    x = batch["x"].clone()
    # Last two channels are visible-anchor likelihood and visible-mask.  Drop
    # only the likelihood so the model still knows which interval is visible,
    # but cannot always copy the true TVT ridge from the anchor channel.
    keep = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) >= dropout).float()
    x[:, -2:-1] *= keep
    batch = dict(batch)
    batch["x"] = x
    return batch


def train_one_epoch(
    model,
    loader,
    opt,
    device,
    smooth_weight: float,
    entropy_weight: float,
    visible_weight: float,
    hidden_weight: float,
    anchor_dropout: float,
    path_weight: float,
    slope_weight: float,
    path_beta: float,
    grad_clip: float = 1.0,
    return_stats: bool = False,
) -> float | dict[str, float]:
    model.train()
    total = 0.0
    count = 0
    grad_sum = 0.0
    grad_max = 0.0
    grad_count = 0
    grad_values: list[float] = []
    clipped_steps = 0
    skipped = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        batch = apply_anchor_dropout(batch, anchor_dropout)
        opt.zero_grad(set_to_none=True)
        logits = model(batch["x"])
        valid_mask = batch.get("loss_mask")
        loss = weighted_alignment_loss(
            logits,
            batch["target"],
            batch["visible_mask"],
            visible_weight=visible_weight,
            hidden_weight=hidden_weight,
            valid_mask=valid_mask,
        )
        loss = loss + smooth_weight * smoothness_loss(logits)
        if entropy_weight > 0:
            loss = loss + entropy_weight * entropy_loss(logits)
        if path_weight > 0:
            loss = loss + path_weight * weighted_expectation_loss(
                logits,
                batch["target"],
                batch["visible_mask"],
                visible_weight=visible_weight,
                hidden_weight=hidden_weight,
                beta=path_beta,
                valid_mask=valid_mask,
            )
        if slope_weight > 0:
            loss = loss + slope_weight * weighted_slope_loss(
                logits,
                batch["target"],
                batch["visible_mask"],
                visible_weight=visible_weight,
                hidden_weight=hidden_weight,
                beta=path_beta,
                valid_mask=valid_mask,
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        grad_value = float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)
        if not np.isfinite(grad_value):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        grad_sum += grad_value
        grad_max = max(grad_max, grad_value)
        grad_values.append(grad_value)
        if grad_value > float(grad_clip):
            clipped_steps += 1
        grad_count += 1
        opt.step()
        total += float(loss.detach().cpu()) * int(batch["x"].shape[0])
        count += int(batch["x"].shape[0])
    loss_value = total / max(count, 1)
    if return_stats:
        grad_arr = np.asarray(grad_values, dtype=float)
        grad_p50 = float(np.percentile(grad_arr, 50)) if len(grad_arr) else 0.0
        grad_p95 = float(np.percentile(grad_arr, 95)) if len(grad_arr) else 0.0
        return {
            "loss": float(loss_value),
            "grad_norm_mean": float(grad_sum / max(grad_count, 1)),
            "grad_norm_p50": grad_p50,
            "grad_norm_p95": grad_p95,
            "grad_norm_max": float(grad_max),
            "clipped_steps": int(clipped_steps),
            "clip_fraction": float(clipped_steps / max(grad_count, 1)),
            "skipped_steps": int(skipped),
        }
    return loss_value


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        logits = model(batch["x"])
        m = path_metrics(logits, batch["target"], batch["visible_mask"])
        bs = int(batch["x"].shape[0])
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        n += bs
    return {k: v / max(n, 1) for k, v in sums.items()}


def activation_image(t: torch.Tensor) -> np.ndarray:
    """Convert activation [C,H,W] or [H,W] to a normalized image."""
    x = t.detach().float().cpu()
    if x.ndim == 3:
        x = x.abs().mean(dim=0)
    arr = x.numpy()
    lo, hi = np.nanpercentile(arr, [2, 98])
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


@torch.no_grad()
def export_debug_figures(model, dataset: SyntheticAlignmentDataset, out_dir: Path, device: torch.device, n_cases: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for idx in range(min(n_cases, len(dataset))):
        raw = dataset[idx]
        batch = {k: v.unsqueeze(0).to(device) for k, v in raw.items()}
        logits, acts = model(batch["x"], return_activations=True)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        pred = probs.argmax(axis=1)
        grid = torch.arange(logits.shape[-1], device=device, dtype=torch.float32)
        expect = (torch.softmax(logits, dim=-1) * grid[None, None, :]).sum(dim=-1)[0].detach().cpu().numpy()
        target = raw["target"].numpy()
        visible = raw["visible_mask"].numpy().astype(bool)
        x = raw["x"].numpy()

        panels = [
            ("input z-sim", x[0]),
            ("input d1-sim", x[2]),
            ("visible anchor", x[-2]),
            ("stem mean|act|", activation_image(acts["stem"][0])),
            ("enc2 mean|act|", activation_image(acts["enc2"][0])),
            ("bottleneck mean|act|", activation_image(acts["bottleneck"][0])),
            ("dec1 mean|act|", activation_image(acts["dec1"][0])),
            ("P(TVT|MD)", probs),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), constrained_layout=True)
        for ax, (title, img) in zip(axes.ravel(), panels):
            ax.imshow(img.T, origin="lower", aspect="auto", cmap="viridis")
            ax.plot(target, color="white", lw=1.5, alpha=0.9, label="true")
            ax.plot(pred, color="#ef4444", lw=0.9, alpha=0.85, label="argmax")
            ax.plot(expect, color="#fbbf24", lw=0.9, alpha=0.85, label="expect")
            if np.any(visible):
                ax.scatter(np.flatnonzero(visible), target[visible], s=3, color="#60a5fa", alpha=0.9)
            ax.set_title(title)
            ax.set_xlabel("MD index")
            ax.set_ylabel("TVT index")
        axes.ravel()[-1].legend(loc="upper right", fontsize=8)
        fig.savefig(out_dir / f"case_{idx:03d}_alignment_activations.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False, constrained_layout=True)
        axes[0].plot(raw["t_gr"].numpy(), color="black", lw=1.0)
        axes[0].set_title(f"case {idx:03d} typewell GR")
        axes[0].set_ylabel("GR")
        axes[0].grid(True, alpha=0.25)
        axes[1].plot(raw["h_gr"].numpy(), color="#475569", lw=0.9)
        axes[1].set_title("horizontal GR")
        axes[1].set_ylabel("GR")
        axes[1].grid(True, alpha=0.25)
        axes[2].plot(target, color="black", lw=1.4, label="true TVT index")
        axes[2].plot(pred, color="#ef4444", lw=1.0, label="argmax")
        axes[2].plot(expect, color="#f59e0b", lw=1.0, label="expect")
        if np.any(visible):
            axes[2].scatter(np.flatnonzero(visible), target[visible], s=8, color="#2563eb", label="visible anchors")
        axes[2].set_title("path")
        axes[2].set_xlabel("MD index")
        axes[2].set_ylabel("TVT index")
        axes[2].legend()
        axes[2].grid(True, alpha=0.25)
        fig.savefig(out_dir / f"case_{idx:03d}_signals_path.png", dpi=160)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/anisotropic_unet_synth_smoke"))
    ap.add_argument("--train-cases", type=int, default=96)
    ap.add_argument("--val-cases", type=int, default=16)
    ap.add_argument("--n-md", type=int, default=256)
    ap.add_argument("--n-tvt", type=int, default=96)
    ap.add_argument("--visible-frac", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--base", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--smooth-weight", type=float, default=0.01)
    ap.add_argument("--entropy-weight", type=float, default=0.0)
    ap.add_argument("--visible-loss-weight", type=float, default=0.35)
    ap.add_argument("--hidden-loss-weight", type=float, default=1.0)
    ap.add_argument("--anchor-dropout", type=float, default=0.0)
    ap.add_argument("--path-weight", type=float, default=0.0)
    ap.add_argument("--slope-weight", type=float, default=0.0)
    ap.add_argument("--path-beta", type=float, default=2.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug-cases", type=int, default=4)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds = SyntheticAlignmentDataset(args.train_cases, args.n_md, args.n_tvt, args.visible_frac, seed=args.seed)
    val_ds = SyntheticAlignmentDataset(args.val_cases, args.n_md, args.n_tvt, args.visible_frac, seed=args.seed + 10_000)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    in_ch = int(train_ds[0]["x"].shape[0])
    model = AnisotropicUNetAligner(in_ch=in_ch, base=args.base, dropout=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    summary = {
        "device": str(device),
        "in_channels": in_ch,
        "train_cases": args.train_cases,
        "val_cases": args.val_cases,
        "n_md": args.n_md,
        "n_tvt": args.n_tvt,
        "visible_frac": args.visible_frac,
        "base": args.base,
        "epochs": args.epochs,
        "smooth_weight": args.smooth_weight,
        "entropy_weight": args.entropy_weight,
        "visible_loss_weight": args.visible_loss_weight,
        "hidden_loss_weight": args.hidden_loss_weight,
        "anchor_dropout": args.anchor_dropout,
        "path_weight": args.path_weight,
        "slope_weight": args.slope_weight,
        "path_beta": args.path_beta,
        "grad_clip": args.grad_clip,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    (args.out_dir / "config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    best = float("inf")
    best_state = None
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            opt,
            device,
            smooth_weight=args.smooth_weight,
            entropy_weight=args.entropy_weight,
            visible_weight=args.visible_loss_weight,
            hidden_weight=args.hidden_loss_weight,
            anchor_dropout=args.anchor_dropout,
            path_weight=args.path_weight,
            slope_weight=args.slope_weight,
            path_beta=args.path_beta,
            grad_clip=args.grad_clip,
            return_stats=True,
        )
        metrics = evaluate(model, val_loader, device)
        score = min(metrics["expect_rmse_hidden"], metrics.get("sharp_expect_rmse_hidden", metrics["expect_rmse_hidden"]))
        if score < best:
            best = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        rec = {
            "epoch": epoch,
            **train_stats,
            **metrics,
            "best_expect_rmse_hidden": best,
            "sec": time.perf_counter() - t0,
        }
        append_jsonl(progress_path, rec)
        print(json.dumps(rec), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, args.out_dir / "best_model.pt")
    final_metrics = evaluate(model, val_loader, device)
    final = {**summary, **{f"final_{k}": v for k, v in final_metrics.items()}, "best_expect_rmse_hidden": best}
    (args.out_dir / "summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    export_debug_figures(model, val_ds, args.out_dir / "debug_activations", device, n_cases=args.debug_cases)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
