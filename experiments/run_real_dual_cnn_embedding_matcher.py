#!/usr/bin/env python3
"""Dual-CNN GR/typewell embedding matcher with inspectable embeddings.

First step of the new architecture:

    GR_H window      -> CNN isotropic encoder -> horizontal embedding
    Typewell window  -> CNN isotropic encoder -> typewell embedding
    concat(emb_h, emb_t) -> shallow scorer -> match score

The model is trained on real train wells using true TVT only to create paired
windows and soft labels.  It does not predict a full TVT curve yet.  Its purpose
is to learn an embedding space where horizontal GR windows and typewell windows
that describe the same stratigraphic event are separable.

Debug exports intentionally save intermediate feature maps and embeddings so we
can inspect whether the encoders learn useful morphology rather than shortcuts.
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


def standardize_signal(x: np.ndarray, mode: str) -> np.ndarray:
    x = fill_nan_1d(x)
    if mode == "none":
        return x.astype(np.float32)
    if mode == "z":
        sd = float(np.nanstd(x))
        if not np.isfinite(sd) or sd < 1e-6:
            return np.zeros_like(x, dtype=np.float32)
        return ((x - float(np.nanmean(x))) / sd).astype(np.float32)
    if mode == "robust":
        return robust_z(x)
    raise ValueError(f"unknown standardization={mode!r}")


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((Path(npz_root) / f"{split}_index.json").read_text(encoding="utf-8"))
    out = []
    for r in rows:
        p = Path(r["path"])
        if p.is_absolute() or p.exists():
            out.append(p)
        else:
            out.append(Path(npz_root) / p)
    return out


def split_fold(paths: list[Path], fold: int, n_folds: int) -> tuple[list[Path], list[Path]]:
    paths = sorted(paths, key=lambda p: p.stem)
    val = [p for i, p in enumerate(paths) if i % int(n_folds) == int(fold)]
    train = [p for i, p in enumerate(paths) if i % int(n_folds) != int(fold)]
    return train, val


def gr_feature_channels(gr: np.ndarray, valid: np.ndarray, standardization: str) -> np.ndarray:
    gr_s = standardize_signal(gr, standardization)
    feats = signal_features(gr_s)
    coord = np.linspace(-1.0, 1.0, len(gr_s), dtype=np.float32)
    channels = [
        feats["z"],
        feats["d1"],
        feats["d2"],
        feats["low"],
        feats["high"],
        np.asarray(valid, dtype=np.float32),
        coord,
    ]
    return np.stack(channels, axis=0).astype(np.float32)


def extract_h_patch(
    h_md: np.ndarray,
    h_gr: np.ndarray,
    center_md: float,
    n_samples: int,
    window_ft: float,
    standardization: str,
) -> np.ndarray:
    order = np.argsort(h_md)
    md = h_md[order]
    gr = h_gr[order]
    grid = float(center_md) + np.linspace(-0.5 * window_ft, 0.5 * window_ft, int(n_samples))
    patch = finite_interp(grid, md, gr)
    valid = np.isfinite(patch).astype(np.float32)
    patch = fill_nan_1d(patch)
    return gr_feature_channels(patch, valid, standardization)


def extract_t_patch(
    t_tvt: np.ndarray,
    t_gr: np.ndarray,
    center_tvt: float,
    n_samples: int,
    window_ft: float,
    standardization: str,
) -> np.ndarray:
    grid = float(center_tvt) + np.linspace(-0.5 * window_ft, 0.5 * window_ft, int(n_samples))
    patch = finite_interp(grid, t_tvt, t_gr)
    valid = np.isfinite(patch).astype(np.float32)
    patch = fill_nan_1d(patch)
    return gr_feature_channels(patch, valid, standardization)


def soft_label_from_delta(delta_ft: float, positive_sigma_ft: float) -> float:
    s = max(float(positive_sigma_ft), 1e-3)
    return float(math.exp(-0.5 * (float(delta_ft) / s) ** 2))


def sample_offset(rng: np.random.Generator, near_ft: float, far_ft: float) -> float:
    u = float(rng.random())
    if u < 0.35:
        return float(rng.normal(0.0, near_ft))
    if u < 0.75:
        return float(rng.choice([-1.0, 1.0]) * rng.uniform(near_ft, 0.45 * far_ft))
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * far_ft, far_ft))


@dataclass
class WellArrays:
    path: Path
    well_id: str
    h_md: np.ndarray
    h_gr: np.ndarray
    h_tvt: np.ndarray
    h_tvt_input: np.ndarray
    t_tvt: np.ndarray
    t_gr: np.ndarray
    valid_idx: np.ndarray
    hidden_idx: np.ndarray


class RealDualCNNPairDataset(Dataset):
    def __init__(
        self,
        npz_paths: list[Path],
        n_h: int,
        n_t: int,
        h_window_ft: float,
        t_window_ft: float,
        pairs_per_well: int,
        random_sample: bool,
        hidden_prob: float,
        positive_sigma_ft: float,
        near_offset_ft: float,
        max_offset_ft: float,
        standardization: str,
        augment: bool,
        gr_noise_std: float,
        gr_drift_std: float,
        seed: int,
        stochastic_resample: bool = False,
        min_patch_valid_frac: float = 0.50,
        max_sample_attempts: int = 16,
        min_targets: int = 128,
    ):
        self.n_h = int(n_h)
        self.n_t = int(n_t)
        self.h_window_ft = float(h_window_ft)
        self.t_window_ft = float(t_window_ft)
        self.pairs_per_well = max(1, int(pairs_per_well))
        self.random_sample = bool(random_sample)
        self.hidden_prob = float(hidden_prob)
        self.positive_sigma_ft = float(positive_sigma_ft)
        self.near_offset_ft = float(near_offset_ft)
        self.max_offset_ft = float(max_offset_ft)
        self.standardization = str(standardization)
        self.augment = bool(augment)
        self.gr_noise_std = float(gr_noise_std)
        self.gr_drift_std = float(gr_drift_std)
        self.seed = int(seed)
        self.stochastic_resample = bool(stochastic_resample)
        self.min_patch_valid_frac = float(min_patch_valid_frac)
        self.max_sample_attempts = max(1, int(max_sample_attempts))
        self.epoch = 0
        self.load_rejections: dict[str, int] = {}
        self.fixed_rejections = 0
        self.wells = self._load_wells(npz_paths, min_targets)
        self.fixed = self._build_fixed_pairs() if not self.random_sample else []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _reject(self, reason: str) -> None:
        self.load_rejections[reason] = self.load_rejections.get(reason, 0) + 1

    @staticmethod
    def _patch_valid_fraction(patch: np.ndarray) -> float:
        if patch.ndim != 2 or patch.shape[0] <= 5:
            return 0.0
        return float(np.mean(np.asarray(patch[5]) > 0.5))

    def _load_wells(self, paths: list[Path], min_targets: int) -> list[WellArrays]:
        wells: list[WellArrays] = []
        for p in paths:
            try:
                with np.load(p, allow_pickle=False) as z:
                    h_tvt = z["h_TVT"].astype(float)
                    h_tvt_input = z["h_TVT_input"].astype(float)
                    valid = np.flatnonzero(np.isfinite(h_tvt))
                    if len(valid) < int(min_targets):
                        self._reject("few_horizontal_targets")
                        continue
                    t_tvt = z["t_TVT"].astype(float)
                    t_gr = z["t_GR"].astype(float)
                    if np.isfinite(t_tvt).sum() < 32 or np.isfinite(t_gr).sum() < 32:
                        self._reject("few_typewell_samples")
                        continue
                    hidden = np.flatnonzero(np.isfinite(h_tvt) & ~np.isfinite(h_tvt_input))
                    wells.append(
                        WellArrays(
                            path=Path(p),
                            well_id=Path(p).stem,
                            h_md=z["h_MD"].astype(float),
                            h_gr=z["h_GR"].astype(float),
                            h_tvt=h_tvt,
                            h_tvt_input=h_tvt_input,
                            t_tvt=t_tvt,
                            t_gr=t_gr,
                            valid_idx=valid.astype(np.int64),
                            hidden_idx=hidden.astype(np.int64),
                        )
                    )
            except KeyError:
                self._reject("missing_npz_key")
                continue
            except Exception:
                self._reject("load_exception")
                continue
        return wells

    def _build_fixed_pairs(self) -> list[tuple[int, int, float]]:
        fixed: list[tuple[int, int, float]] = []
        offsets = np.linspace(-self.max_offset_ft, self.max_offset_ft, self.pairs_per_well)
        if self.pairs_per_well >= 3:
            offsets[len(offsets) // 2] = 0.0
        for wi, w in enumerate(self.wells):
            idxs = w.hidden_idx if len(w.hidden_idx) > 0 else w.valid_idx
            qs = np.linspace(0.10, 0.90, max(1, min(8, len(idxs))))
            centers = idxs[np.clip(np.rint(qs * (len(idxs) - 1)).astype(int), 0, len(idxs) - 1)]
            for center in centers:
                center_md = float(w.h_md[int(center)])
                true_tvt = float(w.h_tvt[int(center)])
                h = extract_h_patch(w.h_md, w.h_gr, center_md, self.n_h, self.h_window_ft, self.standardization)
                if self._patch_valid_fraction(h) < self.min_patch_valid_frac:
                    self.fixed_rejections += len(offsets)
                    continue
                for off in offsets:
                    t = extract_t_patch(w.t_tvt, w.t_gr, true_tvt + float(off), self.n_t, self.t_window_ft, self.standardization)
                    if self._patch_valid_fraction(t) < self.min_patch_valid_frac:
                        self.fixed_rejections += 1
                        continue
                    fixed.append((wi, int(center), float(off)))
        return fixed

    def __len__(self) -> int:
        if self.random_sample:
            return len(self.wells) * self.pairs_per_well
        return len(self.fixed)

    def _choose_center(self, w: WellArrays, rng: np.random.Generator) -> int:
        if len(w.hidden_idx) > 0 and float(rng.random()) < self.hidden_prob:
            return int(rng.choice(w.hidden_idx))
        return int(rng.choice(w.valid_idx))

    def _augment_h(self, h: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.augment:
            return h
        out = h.copy()
        if self.gr_noise_std > 0:
            out[0] = out[0] + rng.normal(0.0, self.gr_noise_std, size=out.shape[-1]).astype(np.float32)
        if self.gr_drift_std > 0:
            drift = smooth1d(rng.normal(0.0, self.gr_drift_std, size=out.shape[-1]), sigma=max(8.0, out.shape[-1] / 16))
            out[0] = out[0] + drift.astype(np.float32)
        return out.astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        if self.random_sample:
            wi = idx % len(self.wells)
            rng_seed = self.seed + idx + 1_000_003 * int(self.epoch)
            if self.stochastic_resample:
                rng_seed += int(time.time_ns() % 1_000_003)
            rng = np.random.default_rng(rng_seed)
            last = None
            for _ in range(self.max_sample_attempts):
                w = self.wells[wi]
                center_idx = self._choose_center(w, rng)
                offset = sample_offset(rng, self.near_offset_ft, self.max_offset_ft)
                center_md = float(w.h_md[center_idx])
                true_tvt = float(w.h_tvt[center_idx])
                candidate_tvt = true_tvt + float(offset)
                h = extract_h_patch(w.h_md, w.h_gr, center_md, self.n_h, self.h_window_ft, self.standardization)
                t = extract_t_patch(w.t_tvt, w.t_gr, candidate_tvt, self.n_t, self.t_window_ft, self.standardization)
                last = (w, center_idx, offset, center_md, true_tvt, candidate_tvt, h, t)
                if self._patch_valid_fraction(h) >= self.min_patch_valid_frac and self._patch_valid_fraction(t) >= self.min_patch_valid_frac:
                    break
            assert last is not None
            w, center_idx, offset, center_md, true_tvt, candidate_tvt, h, t = last
        else:
            wi, center_idx, offset = self.fixed[idx]
            rng = np.random.default_rng(self.seed + idx)
            w = self.wells[wi]
            center_md = float(w.h_md[center_idx])
            true_tvt = float(w.h_tvt[center_idx])
            candidate_tvt = true_tvt + float(offset)
            h = extract_h_patch(w.h_md, w.h_gr, center_md, self.n_h, self.h_window_ft, self.standardization)
            t = extract_t_patch(w.t_tvt, w.t_gr, candidate_tvt, self.n_t, self.t_window_ft, self.standardization)
        h = self._augment_h(h, rng)
        y = soft_label_from_delta(candidate_tvt - true_tvt, self.positive_sigma_ft)
        hard = float(abs(candidate_tvt - true_tvt) <= self.positive_sigma_ft)
        return {
            "h": torch.from_numpy(h),
            "t": torch.from_numpy(t),
            "y": torch.tensor(y, dtype=torch.float32),
            "hard_y": torch.tensor(hard, dtype=torch.float32),
            "delta_ft": torch.tensor(candidate_tvt - true_tvt, dtype=torch.float32),
            "center_md": torch.tensor(center_md, dtype=torch.float32),
            "true_tvt": torch.tensor(true_tvt, dtype=torch.float32),
            "candidate_tvt": torch.tensor(candidate_tvt, dtype=torch.float32),
            "well_id": w.well_id,
        }


class IsoConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int, dropout: float):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=pad),
            nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel, padding=pad),
            nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch),
            nn.GELU(),
        )
        self.skip = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class IsotropicSignalEncoder(nn.Module):
    def __init__(self, in_ch: int, base: int, embedding_dim: int, dropout: float):
        super().__init__()
        self.block1 = IsoConvBlock(in_ch, base, kernel=9, stride=1, dropout=dropout)
        self.block2 = IsoConvBlock(base, base * 2, kernel=7, stride=2, dropout=dropout)
        self.block3 = IsoConvBlock(base * 2, base * 4, kernel=5, stride=2, dropout=dropout)
        self.block4 = IsoConvBlock(base * 4, base * 4, kernel=5, stride=2, dropout=dropout)
        self.token_proj = nn.Conv1d(base * 4, embedding_dim, kernel_size=1)
        self.token_norm = nn.LayerNorm(embedding_dim)
        self.proj = nn.Sequential(
            nn.Linear(base * 8, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def _features(self, x: torch.Tensor):
        a1 = self.block1(x)
        a2 = self.block2(a1)
        a3 = self.block3(a2)
        a4 = self.block4(a3)
        return a1, a2, a3, a4

    def tokens_from_block4(self, a4: torch.Tensor) -> torch.Tensor:
        tokens = self.token_proj(a4).transpose(1, 2).contiguous()
        return self.token_norm(tokens)

    def forward_tokens(self, x: torch.Tensor, return_activations: bool = False):
        a1, a2, a3, a4 = self._features(x)
        tokens = self.tokens_from_block4(a4)
        pooled = torch.cat([a4.mean(dim=-1), a4.amax(dim=-1)], dim=1)
        emb = self.proj(pooled)
        emb = F.normalize(emb, dim=1)
        if return_activations:
            return tokens, emb, {"block1": a1, "block2": a2, "block3": a3, "block4": a4, "tokens": tokens, "embedding": emb}
        return tokens, emb

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        if return_activations:
            _, emb, act = self.forward_tokens(x, return_activations=True)
            return emb, act
        _, emb = self.forward_tokens(x, return_activations=False)
        return emb


class DualCNNEmbeddingMatcher(nn.Module):
    def __init__(
        self,
        in_ch: int,
        base: int = 48,
        embedding_dim: int = 128,
        dropout: float = 0.10,
        shared_encoder: bool = False,
    ):
        super().__init__()
        self.shared_encoder = bool(shared_encoder)
        self.h_encoder = IsotropicSignalEncoder(in_ch, base, embedding_dim, dropout)
        self.t_encoder = self.h_encoder if self.shared_encoder else IsotropicSignalEncoder(in_ch, base, embedding_dim, dropout)
        self.scorer = nn.Sequential(
            nn.Linear(2 * embedding_dim, 2 * embedding_dim),
            nn.LayerNorm(2 * embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, h: torch.Tensor, t: torch.Tensor, return_activations: bool = False, return_attention: bool = False):
        if return_activations:
            h_emb, h_act = self.h_encoder(h, return_activations=True)
            t_emb, t_act = self.t_encoder(t, return_activations=True)
        else:
            h_emb = self.h_encoder(h)
            t_emb = self.t_encoder(t)
        fused = torch.cat([h_emb, t_emb], dim=1)
        logit = self.scorer(fused).squeeze(1)
        if return_activations:
            return logit, {
                "h": h_act,
                "t": t_act,
                "h_embedding": h_emb,
                "t_embedding": t_emb,
                "cosine": (h_emb * t_emb).sum(dim=1),
            }
        return logit


class TokenSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float, ffn_mult: int = 2):
        super().__init__()
        heads = max(1, int(num_heads))
        if int(dim) % heads != 0:
            heads = 1
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = max(dim, int(ffn_mult) * dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        y = self.norm1(x)
        y, weights = self.attn(y, y, y, need_weights=need_weights, average_attn_weights=False)
        x = x + self.drop1(y)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, weights


class CrossAttentionEmbeddingMatcher(nn.Module):
    def __init__(
        self,
        in_ch: int,
        base: int = 48,
        embedding_dim: int = 128,
        dropout: float = 0.10,
        shared_encoder: bool = False,
        num_heads: int = 4,
        self_attention_layers: int = 1,
        ffn_mult: int = 2,
    ):
        super().__init__()
        self.shared_encoder = bool(shared_encoder)
        self.h_encoder = IsotropicSignalEncoder(in_ch, base, embedding_dim, dropout)
        self.t_encoder = self.h_encoder if self.shared_encoder else IsotropicSignalEncoder(in_ch, base, embedding_dim, dropout)
        heads = max(1, int(num_heads))
        if embedding_dim % heads != 0:
            heads = 1
        self.h_self_attention = nn.ModuleList(
            [TokenSelfAttentionBlock(embedding_dim, heads, dropout, ffn_mult=ffn_mult) for _ in range(max(0, int(self_attention_layers)))]
        )
        self.t_self_attention = nn.ModuleList(
            [TokenSelfAttentionBlock(embedding_dim, heads, dropout, ffn_mult=ffn_mult) for _ in range(max(0, int(self_attention_layers)))]
        )
        self.h_to_t = nn.MultiheadAttention(embedding_dim, heads, dropout=dropout, batch_first=True)
        self.t_to_h = nn.MultiheadAttention(embedding_dim, heads, dropout=dropout, batch_first=True)
        self.h_norm = nn.LayerNorm(embedding_dim)
        self.t_norm = nn.LayerNorm(embedding_dim)
        pair_dim = 8 * embedding_dim + 2
        self.scorer = nn.Sequential(
            nn.Linear(pair_dim, 2 * embedding_dim),
            nn.LayerNorm(2 * embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1),
        )

    @staticmethod
    def _pool_tokens(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1)

    @staticmethod
    def _attention_stats(weights: torch.Tensor | None) -> torch.Tensor:
        if weights is None:
            return torch.zeros(1, 3, device="cpu")
        # weights: [B, heads, query, key]
        w = weights.mean(dim=1)
        peak = w.amax(dim=-1).mean(dim=-1)
        entropy = -(w.clamp_min(1e-8) * w.clamp_min(1e-8).log()).sum(dim=-1).mean(dim=-1)
        arg = w.argmax(dim=-1).float()
        monotonic = torch.diff(arg, dim=-1).abs().mean(dim=-1) if arg.shape[-1] > 1 else torch.zeros_like(peak)
        return torch.stack([peak, entropy, monotonic], dim=1)

    def forward(self, h: torch.Tensor, t: torch.Tensor, return_activations: bool = False, return_attention: bool = False):
        if return_activations:
            h_tok, h_emb, h_act = self.h_encoder.forward_tokens(h, return_activations=True)
            t_tok, t_emb, t_act = self.t_encoder.forward_tokens(t, return_activations=True)
        else:
            h_tok, h_emb = self.h_encoder.forward_tokens(h, return_activations=False)
            t_tok, t_emb = self.t_encoder.forward_tokens(t, return_activations=False)
        need_weights = bool(return_activations and return_attention)
        h_self_weights = []
        t_self_weights = []
        for block in self.h_self_attention:
            h_tok, weights = block(h_tok, need_weights=need_weights)
            if need_weights and weights is not None:
                h_self_weights.append(weights)
        for block in self.t_self_attention:
            t_tok, weights = block(t_tok, need_weights=need_weights)
            if need_weights and weights is not None:
                t_self_weights.append(weights)
        h_ctx, att_ht = self.h_to_t(h_tok, t_tok, t_tok, need_weights=need_weights, average_attn_weights=False)
        t_ctx, att_th = self.t_to_h(t_tok, h_tok, h_tok, need_weights=need_weights, average_attn_weights=False)
        h_ctx = self.h_norm(h_tok + h_ctx)
        t_ctx = self.t_norm(t_tok + t_ctx)
        hp = self._pool_tokens(h_ctx)
        tp = self._pool_tokens(t_ctx)
        diff = torch.abs(hp - tp)
        prod = hp * tp
        cosine = (h_emb * t_emb).sum(dim=1)
        h_global = h_ctx.mean(dim=1)
        t_global = t_ctx.mean(dim=1)
        ctx_cosine = F.cosine_similarity(h_global, t_global, dim=1)
        fused = torch.cat([hp, tp, diff, prod, cosine[:, None], ctx_cosine[:, None]], dim=1)
        logit = self.scorer(fused).squeeze(1)
        if return_activations:
            out = {
                "h": h_act,
                "t": t_act,
                "h_embedding": h_emb,
                "t_embedding": t_emb,
                "h_context_tokens": h_ctx,
                "t_context_tokens": t_ctx,
                "cosine": cosine,
                "ctx_cosine": ctx_cosine,
            }
            if need_weights:
                out["attention_ht"] = att_ht
                out["attention_th"] = att_th
                if h_self_weights:
                    out["h_self_attention"] = h_self_weights[-1]
                if t_self_weights:
                    out["t_self_attention"] = t_self_weights[-1]
            return logit, out
        return logit


def binary_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-score)
    yy = y[order]
    tp = np.cumsum(yy)
    precision = tp / np.arange(1, len(yy) + 1)
    return float((precision * yy).sum() / max(1, yy.sum()))


def grad_norm(parameters) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        v = float(p.grad.detach().norm(2).cpu())
        total += v * v
    return math.sqrt(total)


def embedding_loss(logit: torch.Tensor, h_emb: torch.Tensor, t_emb: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    cosine = (h_emb * t_emb).sum(dim=1)
    # Map cosine [-1, 1] to match probability [0, 1].
    p = 0.5 * (cosine + 1.0)
    return F.smooth_l1_loss(p, y)


MAXIMIZE_METRICS = {
    "val_auc",
    "val_ap",
    "val_soft_corr",
    "sweep_within_8ft",
    "sweep_within_16ft",
    "sweep_margin_mean",
}


def metric_direction(metric: str) -> str:
    return "max" if str(metric) in MAXIMIZE_METRICS else "min"


def initial_best(metric: str) -> float:
    return -float("inf") if metric_direction(metric) == "max" else float("inf")


def score_improved(score: float, best: float, metric: str, min_delta: float) -> bool:
    if not np.isfinite(score):
        return False
    if metric_direction(metric) == "max":
        return bool(score > best + float(min_delta))
    return bool(score < best - float(min_delta))


def compact_start(summary: dict) -> str:
    return (
        "[dual-cnn] "
        f"start fold={summary['fold']}/{summary['n_folds']} "
        f"fusion={summary.get('fusion', 'concat')} "
        f"device={summary['device']} "
        f"train_wells={summary['train_wells']} val_wells={summary['val_wells']} "
        f"train_pairs={summary['train_pairs']} val_pairs={summary['val_pairs']} "
        f"params={summary['parameters']}"
    )


def compact_epoch(rec: dict) -> str:
    metric = str(rec.get("score_metric", "score"))
    return (
        "[dual-cnn] "
        f"ep={int(rec['epoch']):03d} "
        f"loss={rec.get('loss', float('nan')):.4f} "
        f"bce={rec.get('bce', float('nan')):.4f} "
        f"auc={rec.get('val_auc', float('nan')):.3f} "
        f"ap={rec.get('val_ap', float('nan')):.3f} "
        f"soft={rec.get('val_soft_corr', float('nan')):.3f} "
        f"sweep={rec.get('sweep_top1_abs_ft_mean', float('nan')):.2f}ft "
        f"med={rec.get('sweep_top1_abs_ft_median', float('nan')):.2f}ft "
        f"w16={rec.get('sweep_within_16ft', float('nan')):.3f} "
        f"margin={rec.get('sweep_margin_mean', float('nan')):.4f} "
        f"y={rec.get('target_mean', float('nan')):.3f} "
        f"p={rec.get('prob_mean', float('nan')):.3f} "
        f"score[{metric}]={rec.get('score', float('nan')):.4f} "
        f"best={rec.get('best_score', float('nan')):.4f} "
        f"bad={int(rec.get('bad_epochs', 0))} "
        f"grad95={rec.get('grad_norm_p95', float('nan')):.2f} "
        f"logit_max={rec.get('logit_abs_max', float('nan')):.2f} "
        f"sec={rec.get('sec', float('nan')):.0f}"
    )


def compact_final(final: dict) -> str:
    stopped = int(final.get("stopped_epoch", 0))
    return (
        "[dual-cnn] "
        f"done fold={final['fold']} "
        f"best[{final.get('score_metric', 'score')}]={final.get('best_score', float('nan')):.4f} "
        f"final_sweep={final.get('final_sweep_top1_abs_ft_mean', float('nan')):.2f}ft "
        f"final_med={final.get('final_sweep_top1_abs_ft_median', float('nan')):.2f}ft "
        f"final_w16={final.get('final_sweep_within_16ft', float('nan')):.3f} "
        f"stopped_epoch={stopped if stopped > 0 else 'none'}"
    )


def train_one_epoch(model, loader, opt, device, args) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    n = 0
    norms = []
    for batch in loader:
        h = batch["h"].to(device, non_blocking=True).float()
        t = batch["t"].to(device, non_blocking=True).float()
        y = batch["y"].to(device, non_blocking=True).float()
        hard_y = batch["hard_y"].to(device, non_blocking=True).float()
        if args.embedding_weight > 0:
            logit, act = model(h, t, return_activations=True)
        else:
            logit = model(h, t, return_activations=False)
            act = None
        bce = F.binary_cross_entropy_with_logits(logit, y)
        if act is not None:
            emb = embedding_loss(logit, act["h_embedding"], act["t_embedding"], y)
        else:
            emb = torch.zeros((), device=device)
        loss = bce + args.embedding_weight * emb
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "non-finite training loss: "
                f"loss={float(loss.detach().cpu())} "
                f"bce={float(bce.detach().cpu())} "
                f"emb={float(emb.detach().cpu())} "
                f"logit_min={float(logit.detach().amin().cpu())} "
                f"logit_max={float(logit.detach().amax().cpu())} "
                f"target_min={float(y.detach().amin().cpu())} "
                f"target_max={float(y.detach().amax().cpu())}"
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = grad_norm(model.parameters())
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        norms.append(gnorm)
        with torch.no_grad():
            prob = torch.sigmoid(logit)
            pred = (prob >= 0.5).float()
            acc = (pred == hard_y).float().mean()
            corr = torch.corrcoef(torch.stack([prob.detach().flatten(), y.detach().flatten()]))[0, 1]
            if not torch.isfinite(corr):
                corr = torch.tensor(0.0, device=device)
        bsz = int(h.shape[0])
        rec = {
            "loss": float(loss.detach().cpu()),
            "bce": float(bce.detach().cpu()),
            "emb_loss": float(emb.detach().cpu()),
            "soft_corr": float(corr.detach().cpu()),
            "hard_acc": float(acc.detach().cpu()),
            "target_mean": float(y.detach().mean().cpu()),
            "prob_mean": float(prob.detach().mean().cpu()),
            "prob_std": float(prob.detach().std(unbiased=False).cpu()),
            "logit_abs_max": float(logit.detach().abs().amax().cpu()),
        }
        for k, v in rec.items():
            totals[k] = totals.get(k, 0.0) + v * bsz
        n += bsz
    out = {k: v / max(n, 1) for k, v in totals.items()}
    out["grad_norm_mean"] = float(np.mean(norms)) if norms else 0.0
    out["grad_norm_p95"] = float(np.percentile(norms, 95)) if norms else 0.0
    return out


@torch.no_grad()
def evaluate_pairs(model, loader, device, args) -> dict[str, float]:
    model.eval()
    losses = []
    probs = []
    soft = []
    hard = []
    deltas = []
    cosines = []
    for batch in loader:
        h = batch["h"].to(device, non_blocking=True).float()
        t = batch["t"].to(device, non_blocking=True).float()
        y = batch["y"].to(device, non_blocking=True).float()
        logit, act = model(h, t, return_activations=True)
        bce = F.binary_cross_entropy_with_logits(logit, y)
        losses.append(float(bce.detach().cpu()) * int(h.shape[0]))
        probs.append(torch.sigmoid(logit).detach().cpu().numpy())
        soft.append(batch["y"].numpy())
        hard.append(batch["hard_y"].numpy())
        deltas.append(batch["delta_ft"].numpy())
        cosines.append(act["cosine"].detach().cpu().numpy())
    p = np.concatenate(probs) if probs else np.array([])
    y_soft = np.concatenate(soft) if soft else np.array([])
    y_hard = np.concatenate(hard).astype(int) if hard else np.array([])
    d = np.concatenate(deltas) if deltas else np.array([])
    c = np.concatenate(cosines) if cosines else np.array([])
    soft_corr = float(np.corrcoef(p, y_soft)[0, 1]) if len(p) > 2 and np.std(p) > 1e-8 and np.std(y_soft) > 1e-8 else 0.0
    return {
        "val_bce": float(sum(losses) / max(len(p), 1)),
        "val_soft_corr": soft_corr,
        "val_auc": binary_auc(y_hard, p),
        "val_ap": average_precision(y_hard, p),
        "val_hard_acc": float(((p >= 0.5).astype(int) == y_hard).mean()) if len(p) else float("nan"),
        "val_pos_prob": float(p[y_hard == 1].mean()) if np.any(y_hard == 1) else float("nan"),
        "val_neg_prob": float(p[y_hard == 0].mean()) if np.any(y_hard == 0) else float("nan"),
        "val_prob_std": float(p.std()) if len(p) else 0.0,
        "val_cosine_mean": float(c.mean()) if len(c) else 0.0,
        "val_abs_delta_mean": float(np.abs(d).mean()) if len(d) else 0.0,
    }


def representative_center_keys(dataset: RealDualCNNPairDataset, max_cases: int, seed: int) -> list[tuple[int, int]]:
    by_well: dict[int, list[int]] = {}
    seen: set[tuple[int, int]] = set()
    for wi, center_idx, _ in dataset.fixed:
        key = (int(wi), int(center_idx))
        if key in seen:
            continue
        seen.add(key)
        by_well.setdefault(int(wi), []).append(int(center_idx))
    rng = np.random.default_rng(int(seed))
    well_ids = sorted(by_well)
    rng.shuffle(well_ids)
    for centers in by_well.values():
        centers.sort()
        rng.shuffle(centers)
    selected: list[tuple[int, int]] = []
    while len(selected) < int(max_cases):
        added = False
        for wi in well_ids:
            centers = by_well.get(wi, [])
            if not centers:
                continue
            selected.append((wi, int(centers.pop())))
            added = True
            if len(selected) >= int(max_cases):
                break
        if not added:
            break
    return selected


def valid_typewell_candidates(
    dataset: RealDualCNNPairDataset,
    w: WellArrays,
    true_tvt: float,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    patches = []
    valid_offsets = []
    for off in offsets:
        t_patch = extract_t_patch(w.t_tvt, w.t_gr, true_tvt + float(off), dataset.n_t, dataset.t_window_ft, dataset.standardization)
        if dataset._patch_valid_fraction(t_patch) < dataset.min_patch_valid_frac:
            continue
        patches.append(t_patch)
        valid_offsets.append(float(off))
    if not patches:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.stack(patches, axis=0).astype(np.float32), np.asarray(valid_offsets, dtype=np.float32)


@torch.no_grad()
def evaluate_candidate_sweep(model, dataset: RealDualCNNPairDataset, device, args, max_cases: int = 320) -> dict[str, float]:
    model.eval()
    if len(dataset.fixed) == 0:
        return {}
    keys = representative_center_keys(dataset, int(max_cases), int(args.seed) + 9_173)
    offsets = np.linspace(-args.sweep_range_ft, args.sweep_range_ft, int(args.sweep_candidates), dtype=np.float32)
    abs_errors = []
    margins = []
    for wi, center_idx in keys:
        w = dataset.wells[wi]
        center_md = float(w.h_md[center_idx])
        true_tvt = float(w.h_tvt[center_idx])
        h_np = extract_h_patch(w.h_md, w.h_gr, center_md, dataset.n_h, dataset.h_window_ft, dataset.standardization)
        if dataset._patch_valid_fraction(h_np) < dataset.min_patch_valid_frac:
            continue
        t_np, valid_offsets = valid_typewell_candidates(dataset, w, true_tvt, offsets)
        if len(valid_offsets) == 0:
            continue
        h = torch.from_numpy(np.repeat(h_np[None], len(valid_offsets), axis=0)).to(device).float()
        t = torch.from_numpy(t_np).to(device).float()
        logits = model(h, t).detach().cpu().numpy()
        best = int(np.argmax(logits))
        abs_errors.append(abs(float(valid_offsets[best])))
        top2 = np.sort(logits)[-2:]
        margins.append(float(top2[-1] - top2[-2]) if len(top2) == 2 else 0.0)
    return {
        "sweep_cases": int(len(abs_errors)),
        "sweep_top1_abs_ft_mean": float(np.mean(abs_errors)) if abs_errors else float("nan"),
        "sweep_top1_abs_ft_median": float(np.median(abs_errors)) if abs_errors else float("nan"),
        "sweep_within_8ft": float(np.mean(np.asarray(abs_errors) <= 8.0)) if abs_errors else float("nan"),
        "sweep_within_16ft": float(np.mean(np.asarray(abs_errors) <= 16.0)) if abs_errors else float("nan"),
        "sweep_margin_mean": float(np.mean(margins)) if margins else 0.0,
    }


@torch.no_grad()
def export_debug(model, dataset: RealDualCNNPairDataset, out_dir: Path, device, args, n_cases: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if len(dataset.fixed) == 0:
        return
    offsets = np.linspace(-args.sweep_range_ft, args.sweep_range_ft, int(args.sweep_candidates), dtype=np.float32)
    candidates = []
    for wi, center_idx in representative_center_keys(dataset, int(args.debug_pool_cases), int(args.seed) + 12_379):
        w = dataset.wells[wi]
        center_md = float(w.h_md[center_idx])
        true_tvt = float(w.h_tvt[center_idx])
        h_np = extract_h_patch(w.h_md, w.h_gr, center_md, dataset.n_h, dataset.h_window_ft, dataset.standardization)
        if dataset._patch_valid_fraction(h_np) < dataset.min_patch_valid_frac:
            continue
        t_np, valid_offsets = valid_typewell_candidates(dataset, w, true_tvt, offsets)
        if len(valid_offsets) == 0:
            continue
        h = torch.from_numpy(np.repeat(h_np[None], len(valid_offsets), axis=0)).to(device).float()
        t = torch.from_numpy(t_np).to(device).float()
        logits = model(h, t).detach().cpu().numpy()
        order = np.argsort(logits)
        best = int(order[-1])
        second = int(order[-2]) if len(order) > 1 else best
        candidates.append(
            {
                "wi": wi,
                "center_idx": center_idx,
                "margin": float(logits[best] - logits[second]),
                "best_abs_offset": abs(float(valid_offsets[best])),
            }
        )
    candidates.sort(key=lambda r: (r["margin"], -r["best_abs_offset"]), reverse=True)

    exported = 0
    for rec in candidates[: int(n_cases)]:
        wi = int(rec["wi"])
        center_idx = int(rec["center_idx"])
        w = dataset.wells[wi]
        center_md = float(w.h_md[center_idx])
        true_tvt = float(w.h_tvt[center_idx])
        h_np = extract_h_patch(w.h_md, w.h_gr, center_md, dataset.n_h, dataset.h_window_ft, dataset.standardization)
        t_np, valid_offsets = valid_typewell_candidates(dataset, w, true_tvt, offsets)
        if len(valid_offsets) == 0:
            continue
        h = torch.from_numpy(np.repeat(h_np[None], len(valid_offsets), axis=0)).to(device).float()
        t = torch.from_numpy(t_np).to(device).float()
        logits, act = model(h, t, return_activations=True, return_attention=True)
        prob = torch.sigmoid(logits).detach().cpu().numpy()
        h_emb = act["h_embedding"][0].detach().cpu().numpy()
        t_emb = act["t_embedding"].detach().cpu().numpy()
        cosine = act["cosine"].detach().cpu().numpy()
        best = int(np.argmax(prob))
        true_idx = int(np.argmin(np.abs(valid_offsets)))
        has_attention = "attention_ht" in act
        has_h_self = "h_self_attention" in act
        has_t_self = "t_self_attention" in act

        fig_rows = 3 + int(has_attention) + int(has_h_self) + int(has_t_self)
        fig, axes = plt.subplots(fig_rows, 1, figsize=(11, 2.7 * fig_rows), constrained_layout=True)
        axes[0].plot(h_np[0], color="black", lw=1)
        axes[0].set_title(f"{w.well_id} horizontal GR feature z, MD={center_md:.1f}, TVT={true_tvt:.1f}")
        axes[1].plot(valid_offsets, prob, label="match prob", color="tab:blue")
        axes[1].plot(valid_offsets, cosine, label="embedding cosine", color="tab:orange", alpha=0.8)
        axes[1].axvline(0, color="black", lw=0.8)
        axes[1].axvline(float(valid_offsets[best]), color="tab:red", lw=0.8)
        axes[1].legend(loc="best")
        axes[1].set_title(f"sweep best offset={float(valid_offsets[best]):.1f} ft")
        axes[2].plot(t_np[best, 0], label="best candidate typewell z", color="tab:red")
        axes[2].plot(t_np[true_idx, 0], label="true-center typewell z", color="tab:green", alpha=0.8)
        axes[2].legend(loc="best")
        row = 3
        if has_attention:
            att_ht = act["attention_ht"].detach().cpu().numpy()
            att_best = att_ht[best].mean(axis=0)
            im = axes[row].imshow(att_best, aspect="auto", origin="lower", cmap="viridis")
            axes[row].set_title("cross-attention GR_H tokens -> typewell tokens, best candidate")
            axes[row].set_xlabel("typewell token")
            axes[row].set_ylabel("horizontal token")
            fig.colorbar(im, ax=axes[row], fraction=0.025, pad=0.02)
            row += 1
        if has_h_self:
            h_self = act["h_self_attention"].detach().cpu().numpy()[best].mean(axis=0)
            im = axes[row].imshow(h_self, aspect="auto", origin="lower", cmap="magma")
            axes[row].set_title("horizontal GR self-attention, best candidate")
            axes[row].set_xlabel("horizontal token")
            axes[row].set_ylabel("horizontal token")
            fig.colorbar(im, ax=axes[row], fraction=0.025, pad=0.02)
            row += 1
        if has_t_self:
            t_self = act["t_self_attention"].detach().cpu().numpy()[best].mean(axis=0)
            im = axes[row].imshow(t_self, aspect="auto", origin="lower", cmap="magma")
            axes[row].set_title("typewell self-attention, best candidate")
            axes[row].set_xlabel("typewell token")
            axes[row].set_ylabel("typewell token")
            fig.colorbar(im, ax=axes[row], fraction=0.025, pad=0.02)
        fig.savefig(out_dir / f"case_{exported:02d}.png", dpi=150)
        plt.close(fig)

        payload = {
            "offsets": valid_offsets.astype(np.float32),
            "prob": prob.astype(np.float32),
            "cosine": cosine.astype(np.float32),
            "ctx_cosine": act.get("ctx_cosine", torch.zeros_like(logits)).detach().cpu().numpy().astype(np.float32),
            "h_input": h_np.astype(np.float32),
            "t_inputs": t_np.astype(np.float32),
            "h_embedding": h_emb.astype(np.float32),
            "t_embeddings": t_emb.astype(np.float32),
            "center_md": np.asarray(center_md, dtype=np.float32),
            "true_tvt": np.asarray(true_tvt, dtype=np.float32),
        }
        if has_attention:
            att_ht = act["attention_ht"].detach().cpu().numpy().astype(np.float32)
            att_th = act["attention_th"].detach().cpu().numpy().astype(np.float32)
            payload["attention_ht_best"] = att_ht[best].mean(axis=0)
            payload["attention_ht_true"] = att_ht[true_idx].mean(axis=0)
            payload["attention_th_best"] = att_th[best].mean(axis=0)
            payload["attention_th_true"] = att_th[true_idx].mean(axis=0)
        if has_h_self:
            h_self = act["h_self_attention"].detach().cpu().numpy().astype(np.float32)
            payload["h_self_attention_best"] = h_self[best].mean(axis=0)
            payload["h_self_attention_true"] = h_self[true_idx].mean(axis=0)
        if has_t_self:
            t_self = act["t_self_attention"].detach().cpu().numpy().astype(np.float32)
            payload["t_self_attention_best"] = t_self[best].mean(axis=0)
            payload["t_self_attention_true"] = t_self[true_idx].mean(axis=0)
        for branch in ["h", "t"]:
            for name in ["block1", "block2", "block3", "block4"]:
                arr = act[branch][name][0 if branch == "h" else true_idx].detach().cpu().numpy()
                payload[f"{branch}_{name}_mean"] = arr.mean(axis=0).astype(np.float32)
                payload[f"{branch}_{name}_std"] = arr.std(axis=0).astype(np.float32)
            if "tokens" in act[branch]:
                arr = act[branch]["tokens"][0 if branch == "h" else true_idx].detach().cpu().numpy()
                payload[f"{branch}_tokens_mean"] = arr.mean(axis=1).astype(np.float32)
                payload[f"{branch}_tokens_std"] = arr.std(axis=1).astype(np.float32)
        np.savez(out_dir / f"case_{exported:02d}_embeddings.npz", **payload)
        exported += 1
        if exported >= int(n_cases):
            break


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--n-h", type=int, default=512)
    ap.add_argument("--n-t", type=int, default=256)
    ap.add_argument("--h-window-ft", type=float, default=1200.0)
    ap.add_argument("--t-window-ft", type=float, default=96.0)
    ap.add_argument("--pairs-per-well", type=int, default=32)
    ap.add_argument("--val-pairs-per-well", type=int, default=17)
    ap.add_argument("--hidden-prob", type=float, default=0.70)
    ap.add_argument("--positive-sigma-ft", type=float, default=8.0)
    ap.add_argument("--near-offset-ft", type=float, default=12.0)
    ap.add_argument("--max-offset-ft", type=float, default=96.0)
    ap.add_argument("--standardization", choices=["robust", "z", "none"], default="robust")
    ap.add_argument("--min-targets", type=int, default=128)
    ap.add_argument("--min-patch-valid-frac", type=float, default=0.50)
    ap.add_argument("--max-sample-attempts", type=int, default=16)
    ap.add_argument("--stochastic-resample", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--gr-noise-std", type=float, default=0.03)
    ap.add_argument("--gr-drift-std", type=float, default=0.08)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--embedding-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--fusion", choices=["concat", "cross_attention"], default="concat")
    ap.add_argument("--attention-heads", type=int, default=4)
    ap.add_argument("--self-attention-layers", type=int, default=1)
    ap.add_argument("--attention-ffn-mult", type=int, default=2)
    ap.add_argument("--shared-encoder", action="store_true")
    ap.add_argument("--embedding-weight", type=float, default=0.20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument(
        "--score-metric",
        choices=[
            "val_bce",
            "val_auc",
            "val_ap",
            "val_soft_corr",
            "sweep_top1_abs_ft_mean",
            "sweep_top1_abs_ft_median",
            "sweep_within_8ft",
            "sweep_within_16ft",
            "sweep_margin_mean",
        ],
        default="val_bce",
    )
    ap.add_argument("--sweep-candidates", type=int, default=81)
    ap.add_argument("--sweep-range-ft", type=float, default=96.0)
    ap.add_argument("--sweep-max-cases", type=int, default=320)
    ap.add_argument("--early-min-epochs", type=int, default=8)
    ap.add_argument("--early-patience", type=int, default=8)
    ap.add_argument("--early-min-delta", type=float, default=0.01)
    ap.add_argument("--activation-every", type=int, default=5)
    ap.add_argument("--debug-cases", type=int, default=6)
    ap.add_argument("--debug-pool-cases", type=int, default=64)
    ap.add_argument("--log-format", choices=["json", "compact"], default="json")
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

    train_ds = RealDualCNNPairDataset(
        train_paths,
        n_h=args.n_h,
        n_t=args.n_t,
        h_window_ft=args.h_window_ft,
        t_window_ft=args.t_window_ft,
        pairs_per_well=args.pairs_per_well,
        random_sample=True,
        hidden_prob=args.hidden_prob,
        positive_sigma_ft=args.positive_sigma_ft,
        near_offset_ft=args.near_offset_ft,
        max_offset_ft=args.max_offset_ft,
        standardization=args.standardization,
        augment=args.augment,
        gr_noise_std=args.gr_noise_std,
        gr_drift_std=args.gr_drift_std,
        seed=args.seed,
        stochastic_resample=args.stochastic_resample,
        min_patch_valid_frac=args.min_patch_valid_frac,
        max_sample_attempts=args.max_sample_attempts,
        min_targets=args.min_targets,
    )
    val_ds = RealDualCNNPairDataset(
        val_paths,
        n_h=args.n_h,
        n_t=args.n_t,
        h_window_ft=args.h_window_ft,
        t_window_ft=args.t_window_ft,
        pairs_per_well=args.val_pairs_per_well,
        random_sample=False,
        hidden_prob=0.0,
        positive_sigma_ft=args.positive_sigma_ft,
        near_offset_ft=args.near_offset_ft,
        max_offset_ft=args.max_offset_ft,
        standardization=args.standardization,
        augment=False,
        gr_noise_std=0.0,
        gr_drift_std=0.0,
        seed=args.seed + 10_000,
        stochastic_resample=False,
        min_patch_valid_frac=args.min_patch_valid_frac,
        max_sample_attempts=args.max_sample_attempts,
        min_targets=args.min_targets,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            "empty train/validation dataset after filtering; "
            f"train_wells={len(train_ds.wells)} val_wells={len(val_ds.wells)} "
            f"min_targets={args.min_targets}"
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )
    in_ch = int(train_ds[0]["h"].shape[0])
    if args.fusion == "cross_attention":
        model = CrossAttentionEmbeddingMatcher(
            in_ch=in_ch,
            base=args.base,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
            shared_encoder=args.shared_encoder,
            num_heads=args.attention_heads,
            self_attention_layers=args.self_attention_layers,
            ffn_mult=args.attention_ffn_mult,
        ).to(device)
    else:
        model = DualCNNEmbeddingMatcher(
            in_ch=in_ch,
            base=args.base,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
            shared_encoder=args.shared_encoder,
        ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    summary = {
        **vars(args),
        "npz_root": str(args.npz_root),
        "out_dir": str(args.out_dir),
        "device": str(device),
        "train_wells": len(train_ds.wells),
        "val_wells": len(val_ds.wells),
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "in_channels": in_ch,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "score_direction": metric_direction(args.score_metric),
        "train_load_rejections": dict(train_ds.load_rejections),
        "val_load_rejections": dict(val_ds.load_rejections),
        "val_fixed_rejections": int(val_ds.fixed_rejections),
    }
    (args.out_dir / "config.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if args.log_format == "compact":
        print(compact_start(summary), flush=True)
    else:
        print(json.dumps(summary, indent=2, default=str), flush=True)

    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()

    best = initial_best(args.score_metric)
    best_state = None
    bad = 0
    stopped_epoch = 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        train_stats = train_one_epoch(model, train_loader, opt, device, args)
        val_stats = evaluate_pairs(model, val_loader, device, args)
        val_stats.update(evaluate_candidate_sweep(model, val_ds, device, args, max_cases=args.sweep_max_cases))
        score = float(val_stats[args.score_metric])
        improved = score_improved(score, best, args.score_metric, args.early_min_delta)
        if improved:
            best = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, args.out_dir / "best_model.pt")
            bad = 0
        else:
            bad += 1
        rec = {
            "epoch": epoch,
            **train_stats,
            **val_stats,
            "score": score,
            "score_metric": args.score_metric,
            "score_direction": metric_direction(args.score_metric),
            "best_score": best,
            "bad_epochs": int(bad),
            "improved": bool(improved),
            "sec": time.perf_counter() - t0,
        }
        append_jsonl(progress_path, rec)
        if args.log_format == "compact":
            print(compact_epoch(rec), flush=True)
        else:
            print(json.dumps(rec), flush=True)
        if args.activation_every > 0 and (epoch == 1 or improved or epoch % args.activation_every == 0):
            export_debug(model, val_ds, args.out_dir / "debug" / f"epoch_{epoch:03d}", device, args, n_cases=args.debug_cases)
        if args.early_patience > 0 and epoch >= args.early_min_epochs and bad >= args.early_patience:
            stopped_epoch = epoch
            print(f"[dual-cnn] early stop epoch={epoch} best={best:.5f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_stats = evaluate_pairs(model, val_loader, device, args)
    final_stats.update(evaluate_candidate_sweep(model, val_ds, device, args, max_cases=args.sweep_max_cases))
    final = {
        **summary,
        **{f"final_{k}": v for k, v in final_stats.items()},
        "best_score": best,
        "stopped_epoch": int(stopped_epoch),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")
    export_debug(model, val_ds, args.out_dir / "debug" / "best", device, args, n_cases=args.debug_cases)
    if args.log_format == "compact":
        print(compact_final(final), flush=True)
    else:
        print(json.dumps(final, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
