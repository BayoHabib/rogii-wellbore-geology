#!/usr/bin/env python3
"""Train a GR-horizontal to typewell-compatible denoiser.

This runner implements the current modeling pivot:

    GR horizontal patch -> local typewell-like GR patch

The target patch is built from the true train TVT path.  The model is not asked
to output TVT directly.  It learns a domain translation / representation that
can later feed a similarity matrix and a curve decoder.

The adversarial component is intentionally optional and weak.  With
``--gan-weight 0`` this is a supervised denoiser.  With ``--gan-weight > 0`` a
small 1D PatchGAN regularizes the generated patch to look typewell-like.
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

from run_anisotropic_unet_alignment import append_jsonl, robust_z, signal_features, smooth1d


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    out = np.interp(x_new, xp, fp, left=np.nan, right=np.nan)
    if np.isfinite(fill):
        out[~np.isfinite(out)] = fill
    return out.astype(np.float32)


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(y), dtype=np.float32)
    first = int(finite[0])
    last = int(finite[-1])
    out[:first] = out[first]
    out[last + 1 :] = out[last]
    return out.astype(np.float32)


def load_index(npz_root: Path, split: str) -> list[Path]:
    index_path = Path(npz_root) / f"{split}_index.json"
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    return [Path(npz_root) / r["path"] if not Path(r["path"]).is_absolute() else Path(r["path"]) for r in rows]


def split_fold(paths: list[Path], fold: int, n_folds: int) -> tuple[list[Path], list[Path]]:
    paths = sorted(paths, key=lambda p: p.stem)
    val = [p for i, p in enumerate(paths) if i % int(n_folds) == int(fold)]
    train = [p for i, p in enumerate(paths) if i % int(n_folds) != int(fold)]
    return train, val


def standardize_signal(x: np.ndarray, mode: str) -> np.ndarray:
    x = fill_nan_1d(x)
    if mode == "none":
        return x.astype(np.float32)
    if mode == "z":
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        if not np.isfinite(sd) or sd < 1e-6:
            return np.zeros_like(x, dtype=np.float32)
        return ((x - mu) / sd).astype(np.float32)
    if mode == "robust":
        return robust_z(x)
    raise ValueError(f"unknown standardization mode: {mode}")


def make_input_features(
    h_gr: np.ndarray,
    h_z: np.ndarray,
    h_valid: np.ndarray,
    standardization: str,
) -> np.ndarray:
    h_gr_s = standardize_signal(h_gr, standardization)
    feats = signal_features(h_gr_s)
    z_s = robust_z(fill_nan_1d(h_z))
    valid = np.asarray(h_valid, dtype=np.float32)
    coord = np.linspace(-1.0, 1.0, len(h_gr_s), dtype=np.float32)
    channels = [
        feats["z"],
        feats["d1"],
        feats["d2"],
        feats["low"],
        feats["high"],
        z_s,
        valid,
        coord,
    ]
    return np.stack(channels, axis=0).astype(np.float32)


def pearson_corr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    num = (pred * target).sum(dim=-1)
    den = torch.sqrt((pred.square().sum(dim=-1) * target.square().sum(dim=-1)).clamp_min(eps))
    return num / den


def corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (1.0 - pearson_corr(pred, target)).mean()


def derivative_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])


def multiscale_l1(pred: torch.Tensor, target: torch.Tensor, scales: tuple[int, ...] = (3, 9, 21)) -> torch.Tensor:
    pred_ch = pred[:, None, :]
    target_ch = target[:, None, :]
    loss = F.smooth_l1_loss(pred, target)
    for k in scales:
        if pred.shape[-1] <= k:
            continue
        pad = k // 2
        p = F.avg_pool1d(F.pad(pred_ch, (pad, pad), mode="replicate"), kernel_size=k, stride=1)
        t = F.avg_pool1d(F.pad(target_ch, (pad, pad), mode="replicate"), kernel_size=k, stride=1)
        if p.shape[-1] != pred.shape[-1]:
            p = p[..., : pred.shape[-1]]
            t = t[..., : target.shape[-1]]
        loss = loss + F.smooth_l1_loss(p[:, 0], t[:, 0])
    return loss


def grad_norm(parameters) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        v = float(p.grad.detach().norm(2).cpu())
        total += v * v
    return math.sqrt(total)


@dataclass
class DenoiseSample:
    x: np.ndarray
    target: np.ndarray
    h_gr: np.ndarray
    t_tvt: np.ndarray
    center_md: float
    center_tvt: float
    well_id: str


class RealGRTypewellDenoisingDataset(Dataset):
    """Paired GR-horizontal and typewell patches from train wells."""

    def __init__(
        self,
        npz_paths: list[Path],
        n_horizontal: int,
        n_typewell: int,
        h_window_ft: float,
        t_window_ft: float,
        patches_per_well: int,
        random_sample: bool,
        hidden_prob: float,
        standardization: str,
        augment: bool,
        gr_noise_std: float,
        gr_drift_std: float,
        seed: int,
        min_targets: int = 128,
    ):
        self.npz_paths = [Path(p) for p in npz_paths]
        self.n_horizontal = int(n_horizontal)
        self.n_typewell = int(n_typewell)
        self.h_window_ft = float(h_window_ft)
        self.t_window_ft = float(t_window_ft)
        self.patches_per_well = max(1, int(patches_per_well))
        self.random_sample = bool(random_sample)
        self.hidden_prob = float(hidden_prob)
        self.standardization = str(standardization)
        self.augment = bool(augment)
        self.gr_noise_std = float(gr_noise_std)
        self.gr_drift_std = float(gr_drift_std)
        self.seed = int(seed)
        self.rows = self._filter_paths(min_targets=min_targets)
        self.fixed_centers = self._build_fixed_centers() if not self.random_sample else []

    def _filter_paths(self, min_targets: int) -> list[Path]:
        out: list[Path] = []
        for p in self.npz_paths:
            try:
                with np.load(p, allow_pickle=False) as z:
                    h_tvt = z["h_TVT"].astype(float)
                    t_tvt = z["t_TVT"].astype(float)
                    t_gr = z["t_GR"].astype(float)
                    ok = np.isfinite(h_tvt).sum() >= int(min_targets) and np.isfinite(t_tvt).sum() >= 32 and np.isfinite(t_gr).sum() >= 32
                    if ok:
                        out.append(p)
            except Exception:
                continue
        return out

    def _build_fixed_centers(self) -> list[tuple[int, int]]:
        centers: list[tuple[int, int]] = []
        for wi, p in enumerate(self.rows):
            with np.load(p, allow_pickle=False) as z:
                h_tvt = z["h_TVT"].astype(float)
            valid = np.flatnonzero(np.isfinite(h_tvt))
            if len(valid) == 0:
                continue
            qs = np.linspace(0.10, 0.90, self.patches_per_well)
            chosen = valid[np.clip(np.rint(qs * (len(valid) - 1)).astype(int), 0, len(valid) - 1)]
            centers.extend((wi, int(c)) for c in chosen)
        return centers

    def __len__(self) -> int:
        if self.random_sample:
            return len(self.rows) * self.patches_per_well
        return len(self.fixed_centers)

    def _choose_center(self, z: np.lib.npyio.NpzFile, rng: np.random.Generator) -> int:
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_in = z["h_TVT_input"].astype(float)
        valid = np.flatnonzero(np.isfinite(h_tvt))
        if len(valid) == 0:
            return 0
        hidden = np.flatnonzero(np.isfinite(h_tvt) & ~np.isfinite(h_tvt_in))
        if len(hidden) > 0 and float(rng.random()) < self.hidden_prob:
            return int(rng.choice(hidden))
        return int(rng.choice(valid))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        if self.random_sample:
            wi = idx % len(self.rows)
            rng = np.random.default_rng(self.seed + idx + int(time.time_ns() % 1_000_003))
            center_idx = None
        else:
            wi, center_idx = self.fixed_centers[idx]
            rng = np.random.default_rng(self.seed + idx)
        p = self.rows[wi]
        with np.load(p, allow_pickle=False) as z:
            if center_idx is None:
                center_idx = self._choose_center(z, rng)
            sample = self._make_sample(z, int(center_idx), rng, p.stem)
        return {
            "x": torch.from_numpy(sample.x),
            "target": torch.from_numpy(sample.target),
            "h_gr": torch.from_numpy(sample.h_gr),
            "t_tvt": torch.from_numpy(sample.t_tvt),
            "center_md": torch.tensor(sample.center_md, dtype=torch.float32),
            "center_tvt": torch.tensor(sample.center_tvt, dtype=torch.float32),
            "well_id": sample.well_id,
        }

    def _make_sample(
        self,
        z: np.lib.npyio.NpzFile,
        center_idx: int,
        rng: np.random.Generator,
        well_id: str,
    ) -> DenoiseSample:
        h_md = z["h_MD"].astype(float)
        h_z = z["h_Z"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)

        order_h = np.argsort(h_md)
        h_md_o = h_md[order_h]
        h_z_o = h_z[order_h]
        h_gr_o = h_gr[order_h]
        h_tvt_o = h_tvt[order_h]
        center_md = float(h_md[center_idx])
        center_tvt = float(h_tvt[center_idx])
        if not np.isfinite(center_md):
            center_md = float(np.nanmedian(h_md_o))
        if not np.isfinite(center_tvt):
            center_tvt = float(np.nanmedian(h_tvt_o))

        h_grid = center_md + np.linspace(-0.5 * self.h_window_ft, 0.5 * self.h_window_ft, self.n_horizontal)
        h_gr_patch = finite_interp(h_grid, h_md_o, h_gr_o)
        h_z_patch = finite_interp(h_grid, h_md_o, h_z_o)
        h_valid = np.isfinite(h_gr_patch).astype(np.float32)
        h_gr_patch = fill_nan_1d(h_gr_patch)
        h_z_patch = fill_nan_1d(h_z_patch)
        if self.random_sample and self.augment:
            if self.gr_noise_std > 0:
                h_gr_patch = h_gr_patch + rng.normal(0.0, self.gr_noise_std, size=len(h_gr_patch)).astype(np.float32)
            if self.gr_drift_std > 0:
                drift = smooth1d(rng.normal(0.0, self.gr_drift_std, size=len(h_gr_patch)), sigma=max(8.0, len(h_gr_patch) / 12))
                h_gr_patch = h_gr_patch + drift

        t_grid = center_tvt + np.linspace(-0.5 * self.t_window_ft, 0.5 * self.t_window_ft, self.n_typewell)
        target = finite_interp(t_grid, t_tvt, t_gr)
        target = standardize_signal(target, self.standardization)
        x = make_input_features(h_gr_patch, h_z_patch, h_valid, self.standardization)
        return DenoiseSample(
            x=x,
            target=target.astype(np.float32),
            h_gr=standardize_signal(h_gr_patch, self.standardization),
            t_tvt=t_grid.astype(np.float32),
            center_md=center_md,
            center_tvt=center_tvt,
            well_id=well_id,
        )


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        pad = int(dilation) * 3
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=7, padding=pad, dilation=dilation),
            nn.GroupNorm(8 if channels >= 8 else 1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=7, padding=pad, dilation=dilation),
            nn.GroupNorm(8 if channels >= 8 else 1, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class GRToTypewellGenerator(nn.Module):
    """1D multi-scale denoiser from horizontal GR features to typewell patch."""

    def __init__(self, in_ch: int, out_len: int, base: int = 48, dropout: float = 0.05):
        super().__init__()
        self.out_len = int(out_len)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, base, kernel_size=9, padding=4),
            nn.GroupNorm(8 if base >= 8 else 1, base),
            nn.GELU(),
            ResidualBlock1D(base, dilation=1, dropout=dropout),
        )
        self.down1 = nn.Sequential(
            nn.Conv1d(base, base * 2, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, base * 2),
            nn.GELU(),
            ResidualBlock1D(base * 2, dilation=1, dropout=dropout),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(base * 2, base * 4, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, base * 4),
            nn.GELU(),
            ResidualBlock1D(base * 4, dilation=1, dropout=dropout),
        )
        self.bottleneck = nn.Sequential(
            ResidualBlock1D(base * 4, dilation=1, dropout=dropout),
            ResidualBlock1D(base * 4, dilation=2, dropout=dropout),
            ResidualBlock1D(base * 4, dilation=4, dropout=dropout),
            ResidualBlock1D(base * 4, dilation=8, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Conv1d(base * 4, base * 2, kernel_size=5, padding=2),
            nn.GroupNorm(8, base * 2),
            nn.GELU(),
            ResidualBlock1D(base * 2, dilation=1, dropout=dropout),
            nn.Conv1d(base * 2, base, kernel_size=5, padding=2),
            nn.GroupNorm(8 if base >= 8 else 1, base),
            nn.GELU(),
            nn.Conv1d(base, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        a0 = self.stem(x)
        a1 = self.down1(a0)
        a2 = self.down2(a1)
        z = self.bottleneck(a2)
        z_up = F.interpolate(z, size=self.out_len, mode="linear", align_corners=False)
        y = self.head(z_up)[:, 0, :]
        if return_activations:
            return y, {"stem": a0, "down1": a1, "down2": a2, "bottleneck": z, "out": y}
        return y


class PatchDiscriminator1D(nn.Module):
    def __init__(self, base: int = 48, spectral_norm: bool = True):
        super().__init__()

        def conv(in_ch: int, out_ch: int, k: int, stride: int, pad: int):
            layer = nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad)
            return nn.utils.spectral_norm(layer) if spectral_norm else layer

        self.net = nn.Sequential(
            conv(1, base, 7, 2, 3),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base, base * 2, 7, 2, 3),
            nn.GroupNorm(8, base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base * 2, base * 4, 7, 2, 3),
            nn.GroupNorm(8, base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base * 4, base * 4, 5, 1, 2),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base * 4, 1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, None, :])


def generator_loss_parts(
    pred: torch.Tensor,
    target: torch.Tensor,
    recon_weight: float,
    corr_weight: float,
    deriv_weight: float,
    multiscale_weight: float,
) -> dict[str, torch.Tensor]:
    recon = F.smooth_l1_loss(pred, target)
    corr = corr_loss(pred, target)
    deriv = derivative_loss(pred, target)
    ms = multiscale_l1(pred, target)
    total = recon_weight * recon + corr_weight * corr + deriv_weight * deriv + multiscale_weight * ms
    return {"total_sup": total, "recon": recon, "corr_loss": corr, "deriv": deriv, "multiscale": ms}


def train_one_epoch(
    generator: GRToTypewellGenerator,
    discriminator: PatchDiscriminator1D | None,
    loader: DataLoader,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer | None,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float]:
    generator.train()
    if discriminator is not None:
        discriminator.train()
    totals: dict[str, float] = {}
    n = 0
    g_norms = []
    d_norms = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True).float()
        target = batch["target"].to(device, non_blocking=True).float()
        bsz = int(x.shape[0])

        d_loss = torch.tensor(0.0, device=device)
        if discriminator is not None and opt_d is not None and args.gan_weight > 0:
            with torch.no_grad():
                fake = generator(x)
            real_logits = discriminator(target)
            fake_logits = discriminator(fake.detach())
            d_loss = 0.5 * (F.mse_loss(real_logits, torch.ones_like(real_logits)) + F.mse_loss(fake_logits, torch.zeros_like(fake_logits)))
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            d_norm = grad_norm(discriminator.parameters())
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), args.grad_clip)
            opt_d.step()
            d_norms.append(d_norm)

        pred = generator(x)
        parts = generator_loss_parts(
            pred,
            target,
            recon_weight=args.recon_weight,
            corr_weight=args.corr_weight,
            deriv_weight=args.deriv_weight,
            multiscale_weight=args.multiscale_weight,
        )
        adv = torch.tensor(0.0, device=device)
        if discriminator is not None and args.gan_weight > 0:
            fake_logits_g = discriminator(pred)
            adv = F.mse_loss(fake_logits_g, torch.ones_like(fake_logits_g))
        g_loss = parts["total_sup"] + args.gan_weight * adv
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        g_norm = grad_norm(generator.parameters())
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(generator.parameters(), args.grad_clip)
        opt_g.step()
        g_norms.append(g_norm)

        with torch.no_grad():
            corr = pearson_corr(pred, target).mean()
            rmse = torch.sqrt(torch.mean((pred - target).square()))
        rec = {
            "loss_g": float(g_loss.detach().cpu()),
            "loss_sup": float(parts["total_sup"].detach().cpu()),
            "loss_d": float(d_loss.detach().cpu()),
            "adv": float(adv.detach().cpu()),
            "recon": float(parts["recon"].detach().cpu()),
            "corr_loss": float(parts["corr_loss"].detach().cpu()),
            "deriv": float(parts["deriv"].detach().cpu()),
            "multiscale": float(parts["multiscale"].detach().cpu()),
            "corr": float(corr.detach().cpu()),
            "rmse": float(rmse.detach().cpu()),
        }
        for k, v in rec.items():
            totals[k] = totals.get(k, 0.0) + v * bsz
        n += bsz
    out = {k: v / max(n, 1) for k, v in totals.items()}
    out["g_grad_norm_mean"] = float(np.mean(g_norms)) if g_norms else 0.0
    out["g_grad_norm_p95"] = float(np.percentile(g_norms, 95)) if g_norms else 0.0
    out["d_grad_norm_mean"] = float(np.mean(d_norms)) if d_norms else 0.0
    return out


@torch.no_grad()
def evaluate(generator: GRToTypewellGenerator, loader: DataLoader, device: torch.device, args: argparse.Namespace) -> dict[str, float]:
    generator.eval()
    totals: dict[str, float] = {}
    n = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True).float()
        target = batch["target"].to(device, non_blocking=True).float()
        pred = generator(x)
        parts = generator_loss_parts(
            pred,
            target,
            recon_weight=args.recon_weight,
            corr_weight=args.corr_weight,
            deriv_weight=args.deriv_weight,
            multiscale_weight=args.multiscale_weight,
        )
        corr = pearson_corr(pred, target)
        rmse = torch.sqrt(torch.mean((pred - target).square(), dim=-1))
        mae = torch.mean(torch.abs(pred - target), dim=-1)
        bsz = int(x.shape[0])
        rec = {
            "val_loss_sup": float(parts["total_sup"].detach().cpu()),
            "val_recon": float(parts["recon"].detach().cpu()),
            "val_corr_loss": float(parts["corr_loss"].detach().cpu()),
            "val_deriv": float(parts["deriv"].detach().cpu()),
            "val_multiscale": float(parts["multiscale"].detach().cpu()),
            "val_corr": float(corr.mean().detach().cpu()),
            "val_rmse": float(rmse.mean().detach().cpu()),
            "val_mae": float(mae.mean().detach().cpu()),
        }
        for k, v in rec.items():
            totals[k] = totals.get(k, 0.0) + v * bsz
        n += bsz
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def export_debug(
    generator: GRToTypewellGenerator,
    dataset: RealGRTypewellDenoisingDataset,
    out_dir: Path,
    device: torch.device,
    n_cases: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    generator.eval()
    for i in range(min(int(n_cases), len(dataset))):
        sample = dataset[i]
        x = sample["x"][None].to(device).float()
        target = sample["target"].numpy()
        pred, acts = generator(x, return_activations=True)
        pred_np = pred[0].detach().cpu().numpy()
        h_gr = sample["h_gr"].numpy()
        t_tvt = sample["t_tvt"].numpy()
        fig, axes = plt.subplots(3, 1, figsize=(11, 7), constrained_layout=True)
        axes[0].plot(h_gr, color="black", lw=1)
        axes[0].set_title(f"Horizontal GR patch well={sample['well_id']} center_tvt={float(sample['center_tvt']):.2f}")
        axes[1].plot(t_tvt, target, label="target typewell", color="tab:blue", lw=1.5)
        axes[1].plot(t_tvt, pred_np, label="generated", color="tab:orange", lw=1.2)
        axes[1].legend(loc="best")
        axes[1].set_title(f"corr={float(np.corrcoef(target, pred_np)[0, 1]) if np.std(target) > 1e-6 and np.std(pred_np) > 1e-6 else 0.0:.3f}")
        axes[2].plot(t_tvt, pred_np - target, color="tab:red", lw=1)
        axes[2].axhline(0, color="black", lw=0.7)
        axes[2].set_title("generated - target")
        fig.savefig(out_dir / f"case_{i:02d}.png", dpi=150)
        plt.close(fig)

        act_payload = {
            "input": sample["x"].numpy().astype(np.float32),
            "target": target.astype(np.float32),
            "pred": pred_np.astype(np.float32),
            "t_tvt": t_tvt.astype(np.float32),
        }
        for name, tensor in acts.items():
            arr = tensor[0].detach().cpu().numpy()
            if arr.ndim == 2:
                act_payload[f"act_{name}_mean"] = arr.mean(axis=0).astype(np.float32)
                act_payload[f"act_{name}_std"] = arr.std(axis=0).astype(np.float32)
        np.savez(out_dir / f"case_{i:02d}_activations.npz", **act_payload)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--n-horizontal", type=int, default=512)
    ap.add_argument("--n-typewell", type=int, default=128)
    ap.add_argument("--h-window-ft", type=float, default=1200.0)
    ap.add_argument("--t-window-ft", type=float, default=64.0)
    ap.add_argument("--patches-per-well", type=int, default=8)
    ap.add_argument("--val-patches-per-well", type=int, default=3)
    ap.add_argument("--hidden-prob", type=float, default=0.65)
    ap.add_argument("--standardization", choices=["robust", "z", "none"], default="robust")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--gr-noise-std", type=float, default=0.03)
    ap.add_argument("--gr-drift-std", type=float, default=0.08)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--disc-base", type=int, default=32)
    ap.add_argument("--gan-weight", type=float, default=0.0)
    ap.add_argument("--recon-weight", type=float, default=1.0)
    ap.add_argument("--corr-weight", type=float, default=0.75)
    ap.add_argument("--deriv-weight", type=float, default=0.25)
    ap.add_argument("--multiscale-weight", type=float, default=0.35)
    ap.add_argument("--lr-g", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--early-patience", type=int, default=8)
    ap.add_argument("--early-min-epochs", type=int, default=8)
    ap.add_argument("--early-min-delta", type=float, default=0.001)
    ap.add_argument("--score-metric", choices=["val_loss_sup", "val_rmse", "val_corr_loss"], default="val_loss_sup")
    ap.add_argument("--debug-cases", type=int, default=6)
    ap.add_argument("--activation-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = load_index(args.npz_root, "train")
    train_paths, val_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_train > 0:
        train_paths = train_paths[: args.max_train]
    if args.max_val > 0:
        val_paths = val_paths[: args.max_val]

    train_ds = RealGRTypewellDenoisingDataset(
        train_paths,
        n_horizontal=args.n_horizontal,
        n_typewell=args.n_typewell,
        h_window_ft=args.h_window_ft,
        t_window_ft=args.t_window_ft,
        patches_per_well=args.patches_per_well,
        random_sample=True,
        hidden_prob=args.hidden_prob,
        standardization=args.standardization,
        augment=args.augment,
        gr_noise_std=args.gr_noise_std,
        gr_drift_std=args.gr_drift_std,
        seed=args.seed,
    )
    val_ds = RealGRTypewellDenoisingDataset(
        val_paths,
        n_horizontal=args.n_horizontal,
        n_typewell=args.n_typewell,
        h_window_ft=args.h_window_ft,
        t_window_ft=args.t_window_ft,
        patches_per_well=args.val_patches_per_well,
        random_sample=False,
        hidden_prob=0.0,
        standardization=args.standardization,
        augment=False,
        gr_noise_std=0.0,
        gr_drift_std=0.0,
        seed=args.seed + 1000,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    in_ch = int(train_ds[0]["x"].shape[0])
    generator = GRToTypewellGenerator(in_ch=in_ch, out_len=args.n_typewell, base=args.base, dropout=args.dropout).to(device)
    discriminator = None
    opt_d = None
    if args.gan_weight > 0:
        discriminator = PatchDiscriminator1D(base=args.disc_base).to(device)
        opt_d = torch.optim.AdamW(discriminator.parameters(), lr=args.lr_d, weight_decay=args.weight_decay, betas=(0.5, 0.99))
    opt_g = torch.optim.AdamW(generator.parameters(), lr=args.lr_g, weight_decay=args.weight_decay)

    summary = {
        **vars(args),
        "npz_root": str(args.npz_root),
        "out_dir": str(args.out_dir),
        "device": str(device),
        "train_wells": len(train_ds.rows),
        "val_wells": len(val_ds.rows),
        "train_cases": len(train_ds),
        "val_cases": len(val_ds),
        "in_channels": in_ch,
        "generator_parameters": int(sum(p.numel() for p in generator.parameters())),
        "discriminator_parameters": int(sum(p.numel() for p in discriminator.parameters())) if discriminator is not None else 0,
    }
    (args.out_dir / "config.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str), flush=True)

    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()

    best = float("inf")
    best_state = None
    bad_epochs = 0
    stopped_epoch = 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(generator, discriminator, train_loader, opt_g, opt_d, device, args)
        val_stats = evaluate(generator, val_loader, device, args)
        score = float(val_stats[args.score_metric])
        improved = score < best - float(args.early_min_delta)
        if improved:
            best = score
            best_state = {k: v.detach().cpu() for k, v in generator.state_dict().items()}
            torch.save(best_state, args.out_dir / "best_generator.pt")
            if discriminator is not None:
                torch.save({k: v.detach().cpu() for k, v in discriminator.state_dict().items()}, args.out_dir / "last_discriminator.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1
        rec = {
            "epoch": epoch,
            **train_stats,
            **val_stats,
            "score": score,
            "best_score": best,
            "bad_epochs": int(bad_epochs),
            "improved": bool(improved),
            "sec": time.perf_counter() - t0,
        }
        append_jsonl(progress_path, rec)
        print(json.dumps(rec), flush=True)
        if args.activation_every > 0 and (epoch == 1 or improved or epoch % args.activation_every == 0):
            export_debug(generator, val_ds, args.out_dir / "debug" / f"epoch_{epoch:03d}", device, n_cases=args.debug_cases)
        if args.early_patience > 0 and epoch >= args.early_min_epochs and bad_epochs >= args.early_patience:
            stopped_epoch = epoch
            print(f"[denoise-gan] early stop epoch={epoch} best={best:.6f}", flush=True)
            break

    if best_state is not None:
        generator.load_state_dict(best_state)
    final_stats = evaluate(generator, val_loader, device, args)
    final = {
        **summary,
        **{f"final_{k}": v for k, v in final_stats.items()},
        "best_score": best,
        "stopped_epoch": int(stopped_epoch),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")
    export_debug(generator, val_ds, args.out_dir / "debug" / "best", device, n_cases=args.debug_cases)
    print(json.dumps(final, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
