#!/usr/bin/env python3
"""Dense GR horizontal/typewell alignment without prior + delta correction.

This experiment treats the problem as a global alignment task:

    GR_h(MD) encoder       -> z_h(MD)
    GR_typewell(TVT) enc.  -> z_t(TVT)
    similarity map         -> S(MD, TVT)
    path decoder           -> TVT_hat(MD)

The target TVT is used only as supervision.  Deployable inputs are the NPZ
fields available in both train and test: MD, X, Y, Z, GR, TVT_input and the
typewell TVT/GR.  Train-only surfaces are intentionally not used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


SURFACE_COLUMNS = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")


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


def signal_features(x: np.ndarray) -> dict[str, np.ndarray]:
    z = robust_z(x)
    d1 = robust_z(np.gradient(z))
    d2 = robust_z(np.gradient(d1))
    low = smooth1d(z, sigma=max(2.0, len(z) / 80))
    high = robust_z(z - low)
    return {"z": z, "d1": d1, "d2": d2, "low": robust_z(low), "high": high}


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    out_dir: str = "outputs/v24_dense_gr_typewell_alignment"
    seed: int = 42
    n_folds: int = 5
    folds: str = "0"
    max_wells: int = 0
    n_md: int = 512
    n_tvt: int = 512
    batch_size: int = 4
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 96
    emb_dim: int = 64
    dropout: float = 0.05
    soft_sigma_bins: float = 2.0
    anchor_weight: float = 0.25
    slope_weight: float = 0.05
    expected_weight: float = 8.0
    expected_huber_beta_bins: float = 2.0
    grad_clip: float = 1.0
    decode_band: int = 24
    transition_penalty: float = 0.05
    anchor_decode_boost: float = 3.0
    continuous_smooth_lambda: float = 25.0
    continuous_anchor_weight: float = 1000.0
    continuous_data_weight: float = 1.0
    continuous_min_sigma_ft: float = 2.0
    continuous_max_sigma_ft: float = 80.0
    min_visible: int = 64
    min_eval: int = 64
    num_workers: int = 0
    device: str = "auto"
    max_train_batches: int = 0
    max_val_wells: int = 0
    diagnostic_plots: int = 3
    log_every: int = 25
    score_metric: str = "mean_rmse_continuous"
    early_stopping_patience: int = 0
    score_min_delta: float = 0.0
    h_gr_noise_std: float = 0.0
    t_gr_noise_std: float = 0.0
    h_gr_drop_prob: float = 0.0
    t_gr_drop_prob: float = 0.0
    h_highfreq_drop_prob: float = 0.0
    t_highfreq_drop_prob: float = 0.0
    h_geo_drop_prob: float = 0.0
    h_anchor_drop_prob: float = 0.0
    eval_ablation_modes: str = "baseline"


H_GR_CHANNELS = (0, 1, 2, 3, 4)
H_HIGH_FREQ_CHANNELS = (1, 2, 4)
H_GEO_CHANNELS = (6, 7, 8, 9, 10, 11, 12, 13)
H_ANCHOR_CHANNELS = (14, 15, 16)
T_GR_CHANNELS = (0, 1, 2, 3, 4)
T_HIGH_FREQ_CHANNELS = (1, 2, 4)
ABLATION_CHANNELS = {
    "drop_h_gr": ("h", H_GR_CHANNELS),
    "drop_t_gr": ("t", T_GR_CHANNELS),
    "drop_h_highfreq": ("h", H_HIGH_FREQ_CHANNELS),
    "drop_t_highfreq": ("t", T_HIGH_FREQ_CHANNELS),
    "drop_h_geo": ("h", H_GEO_CHANNELS),
    "drop_h_anchor": ("h", H_ANCHOR_CHANNELS),
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def nearest_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = 0.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x)
    if int(m.sum()) == 0:
        return np.full(len(x_new), fill, dtype=y.dtype if len(y) else np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    yp = y[m][order]
    idx = np.searchsorted(xp, x_new, side="left")
    idx = np.clip(idx, 0, len(xp) - 1)
    left = np.clip(idx - 1, 0, len(xp) - 1)
    use_left = np.abs(x_new - xp[left]) < np.abs(x_new - xp[idx])
    out = yp[idx].copy()
    out[use_left] = yp[left[use_left]]
    return out


def masked_robust_z(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(values)
    out = np.zeros(len(values), dtype=np.float32)
    if int(mask.sum()) >= 2:
        out[mask] = robust_z(values[mask])
    elif int(mask.sum()) == 1:
        out[mask] = 0.0
    return out


def anchor_observed_tvt(tvt_input: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
    tvt_input = np.asarray(tvt_input, dtype=float)
    visible_mask = np.asarray(visible_mask, dtype=bool) & np.isfinite(tvt_input)
    out = np.full(len(tvt_input), np.nan, dtype=np.float32)
    out[visible_mask] = tvt_input[visible_mask].astype(np.float32)
    return out


def last_anchor_constant_baseline(tvt_input: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
    tvt_input = np.asarray(tvt_input, dtype=float)
    visible_mask = np.asarray(visible_mask, dtype=bool) & np.isfinite(tvt_input)
    out = np.full(len(tvt_input), np.nan, dtype=np.float32)
    idx = np.flatnonzero(visible_mask)
    if len(idx) == 0:
        return out
    out[:] = float(tvt_input[idx[-1]])
    out[visible_mask] = tvt_input[visible_mask].astype(np.float32)
    return out


def distance_after_last_anchor(md: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    visible_mask = np.asarray(visible_mask, dtype=bool) & np.isfinite(md)
    out = np.zeros(len(md), dtype=np.float32)
    idx = np.flatnonzero(visible_mask)
    if len(idx) == 0:
        return out
    last = int(idx[-1])
    denom = max(float(np.nanmax(md) - md[last]), 1.0)
    out[last + 1 :] = np.maximum(md[last + 1 :] - md[last], 0.0) / denom
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def gr_channels(gr: np.ndarray, valid: np.ndarray) -> list[np.ndarray]:
    gr_filled = fill_nan_1d(gr)
    feats = signal_features(robust_z(gr_filled))
    return [
        feats["z"],
        feats["d1"],
        feats["d2"],
        feats["low"],
        feats["high"],
        np.asarray(valid, dtype=np.float32),
    ]


def validate_probability(name: str, value: float) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def maybe_drop_feature_family(x: torch.Tensor, channels: tuple[int, ...], prob: float) -> torch.Tensor:
    prob = float(prob)
    if prob <= 0.0 or not channels:
        return x
    validate_probability("feature drop probability", prob)
    y = x.clone()
    if prob >= 1.0:
        y[:, list(channels), :] = 0.0
        return y
    keep = (torch.rand((y.shape[0], 1, 1), device=y.device, dtype=y.dtype) >= prob).to(y.dtype)
    y[:, list(channels), :] = y[:, list(channels), :] * keep
    return y


def add_feature_noise(x: torch.Tensor, channels: tuple[int, ...], sigma: float) -> torch.Tensor:
    sigma = float(sigma)
    if sigma <= 0.0 or not channels:
        return x
    y = x.clone()
    y[:, list(channels), :] = y[:, list(channels), :] + sigma * torch.randn_like(y[:, list(channels), :])
    return y


def apply_train_feature_augmentation(h_feat: torch.Tensor, t_feat: torch.Tensor, cfg: CFG) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply train-only perturbations to make channel reliance auditable."""
    h_feat = add_feature_noise(h_feat, H_GR_CHANNELS, cfg.h_gr_noise_std)
    t_feat = add_feature_noise(t_feat, T_GR_CHANNELS, cfg.t_gr_noise_std)
    h_feat = maybe_drop_feature_family(h_feat, H_GR_CHANNELS, cfg.h_gr_drop_prob)
    t_feat = maybe_drop_feature_family(t_feat, T_GR_CHANNELS, cfg.t_gr_drop_prob)
    h_feat = maybe_drop_feature_family(h_feat, H_HIGH_FREQ_CHANNELS, cfg.h_highfreq_drop_prob)
    t_feat = maybe_drop_feature_family(t_feat, T_HIGH_FREQ_CHANNELS, cfg.t_highfreq_drop_prob)
    h_feat = maybe_drop_feature_family(h_feat, H_GEO_CHANNELS, cfg.h_geo_drop_prob)
    h_feat = maybe_drop_feature_family(h_feat, H_ANCHOR_CHANNELS, cfg.h_anchor_drop_prob)
    return h_feat, t_feat


def parse_ablation_modes(text: str) -> list[str]:
    if not text:
        return ["baseline"]
    raw = [x.strip() for x in text.split(",") if x.strip()]
    if not raw or raw == ["none"]:
        return ["baseline"]
    if "all" in raw:
        raw = ["baseline", *ABLATION_CHANNELS.keys()]
    modes: list[str] = []
    for mode in raw:
        if mode == "baseline" or mode in ABLATION_CHANNELS:
            if mode not in modes:
                modes.append(mode)
        else:
            raise ValueError(f"unknown eval ablation mode: {mode}")
    return modes or ["baseline"]


def apply_feature_ablation(h_feat: torch.Tensor, t_feat: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "baseline":
        return h_feat, t_feat
    if mode not in ABLATION_CHANNELS:
        raise ValueError(f"unknown eval ablation mode: {mode}")
    side, channels = ABLATION_CHANNELS[mode]
    if side == "h":
        return maybe_drop_feature_family(h_feat, channels, 1.0), t_feat
    return h_feat, maybe_drop_feature_family(t_feat, channels, 1.0)


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        p = Path(row["path"])
        paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return paths


def split_fold(paths: list[Path], fold: int, n_folds: int) -> tuple[list[Path], list[Path]]:
    paths = sorted(paths, key=lambda p: p.stem)
    val = [p for i, p in enumerate(paths) if i % n_folds == fold]
    train = [p for i, p in enumerate(paths) if i % n_folds != fold]
    return train, val


class DenseAlignmentDataset(Dataset):
    """One resampled full well per item."""

    def __init__(
        self,
        npz_paths: list[Path],
        n_md: int,
        n_tvt: int,
        min_visible: int,
        min_eval: int,
        return_meta: bool = False,
    ):
        self.paths = [Path(p) for p in npz_paths]
        self.n_md = int(n_md)
        self.n_tvt = int(n_tvt)
        self.min_visible = int(min_visible)
        self.min_eval = int(min_eval)
        self.return_meta = bool(return_meta)
        self.rows = self._filter_paths()

    def _filter_paths(self) -> list[Path]:
        out: list[Path] = []
        for p in self.paths:
            try:
                with np.load(p, allow_pickle=False) as z:
                    tvt = z["h_TVT"].astype(float)
                    tvt_in = z["h_TVT_input"].astype(float)
                    visible = np.isfinite(tvt_in)
                    eval_mask = (~visible) & np.isfinite(tvt)
                    if int(visible.sum()) >= self.min_visible and int(eval_mask.sum()) >= self.min_eval:
                        out.append(p)
            except Exception:
                continue
        return out

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        p = self.rows[idx]
        with np.load(p, allow_pickle=False) as z:
            well_id = str(z["well_id"].item()) if "well_id" in z.files else p.stem
            h_row_index = z["h_row_index"].astype(float)
            h_md = z["h_MD"].astype(float)
            h_x = z["h_X"].astype(float)
            h_y = z["h_Y"].astype(float)
            h_z = z["h_Z"].astype(float)
            h_gr = z["h_GR"].astype(float)
            h_tvt = z["h_TVT"].astype(float)
            h_tvt_input = z["h_TVT_input"].astype(float)
            h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
            t_tvt = z["t_TVT"].astype(float)
            t_gr = z["t_GR"].astype(float)

        src = np.arange(len(h_md), dtype=float)
        row_pos = np.linspace(0, len(h_md) - 1, self.n_md, dtype=np.float32)
        h_row_s = np.rint(finite_interp(row_pos, src, h_row_index, fill=0)).astype(np.int64)
        md = finite_interp(row_pos, src, h_md)
        x = finite_interp(row_pos, src, h_x)
        y = finite_interp(row_pos, src, h_y)
        zval = finite_interp(row_pos, src, h_z)
        gr = finite_interp(row_pos, src, h_gr)
        gr_valid = np.isfinite(gr).astype(np.float32)
        tvt_true = finite_interp(row_pos, src, h_tvt)
        tvt_input = finite_interp(row_pos, src, h_tvt_input)
        eval_mask = nearest_interp(row_pos, src, h_eval_mask.astype(np.float32), fill=0.0).astype(np.float32) > 0.5
        visible_mask = np.isfinite(tvt_input)
        t_min = float(np.nanmin(t_tvt))
        t_max = float(np.nanmax(t_tvt))
        tvt_grid = np.linspace(t_min, t_max, self.n_tvt, dtype=np.float32)
        t_gr_s = finite_interp(tvt_grid, t_tvt, t_gr)
        t_valid = np.isfinite(t_gr_s).astype(np.float32)
        anchor_observed = anchor_observed_tvt(tvt_input, visible_mask)
        last_anchor_baseline = np.clip(last_anchor_constant_baseline(tvt_input, visible_mask), t_min, t_max).astype(np.float32)
        anchor_distance = distance_after_last_anchor(md, visible_mask)

        h_feats: list[np.ndarray] = []
        h_feats.extend(gr_channels(gr, gr_valid))
        h_feats.extend(
            [
                robust_z(md),
                robust_z(x),
                robust_z(y),
                robust_z(zval),
                robust_z(np.gradient(fill_nan_1d(md))),
                robust_z(np.gradient(fill_nan_1d(x))),
                robust_z(np.gradient(fill_nan_1d(y))),
                robust_z(np.gradient(fill_nan_1d(zval))),
                np.asarray(visible_mask, dtype=np.float32),
                masked_robust_z(tvt_input, visible_mask),
                anchor_distance,
            ]
        )
        h_feat = np.stack(h_feats, axis=0).astype(np.float32)

        t_feats: list[np.ndarray] = []
        t_feats.extend(gr_channels(t_gr_s, t_valid))
        t_feats.append(np.linspace(-1.0, 1.0, self.n_tvt, dtype=np.float32))
        t_feat = np.stack(t_feats, axis=0).astype(np.float32)

        target_float = (tvt_true - t_min) / max(t_max - t_min, 1e-6) * float(self.n_tvt - 1)
        target_idx = np.clip(np.rint(np.nan_to_num(target_float, nan=0.0)), 0, self.n_tvt - 1).astype(np.int64)
        target_ok = np.isfinite(tvt_true) & (target_float >= 0.0) & (target_float <= self.n_tvt - 1)
        loss_mask = target_ok & eval_mask

        anchor_float = (tvt_input - t_min) / max(t_max - t_min, 1e-6) * float(self.n_tvt - 1)
        anchor_idx = np.clip(np.rint(np.nan_to_num(anchor_float, nan=0.0)), 0, self.n_tvt - 1).astype(np.int64)
        anchor_mask = np.isfinite(tvt_input) & (anchor_float >= 0.0) & (anchor_float <= self.n_tvt - 1)

        out: dict[str, Any] = {
            "h_feat": torch.from_numpy(h_feat),
            "t_feat": torch.from_numpy(t_feat),
            "target_idx": torch.from_numpy(target_idx).long(),
            "target_bin_float": torch.from_numpy(np.nan_to_num(target_float, nan=0.0).astype(np.float32)),
            "loss_mask": torch.from_numpy(loss_mask.astype(np.float32)),
            "anchor_idx": torch.from_numpy(anchor_idx).long(),
            "anchor_mask": torch.from_numpy(anchor_mask.astype(np.float32)),
            "eval_mask": torch.from_numpy(eval_mask.astype(np.float32)),
            "tvt_grid": torch.from_numpy(tvt_grid.astype(np.float32)),
            "target_tvt_ft": torch.from_numpy(tvt_true.astype(np.float32)),
            "anchor_observed_tvt": torch.from_numpy(anchor_observed.astype(np.float32)),
            "last_anchor_baseline_tvt": torch.from_numpy(last_anchor_baseline.astype(np.float32)),
            "md": torch.from_numpy(md.astype(np.float32)),
            "z": torch.from_numpy(zval.astype(np.float32)),
            "row_index": torch.from_numpy(h_row_s.astype(np.int64)),
            "well_id": well_id,
        }
        if self.return_meta:
            out["h_gr"] = torch.from_numpy(fill_nan_1d(gr).astype(np.float32))
            out["t_gr"] = torch.from_numpy(fill_nan_1d(t_gr_s).astype(np.float32))
        return out


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel // 2)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation),
            nn.GroupNorm(1, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TCNEncoder(nn.Module):
    def __init__(self, in_ch: int, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 5, padding=2),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResidualTCNBlock(hidden, 5, 1, dropout),
            ResidualTCNBlock(hidden, 5, 2, dropout),
            ResidualTCNBlock(hidden, 5, 4, dropout),
            ResidualTCNBlock(hidden, 5, 8, dropout),
        )
        self.proj = nn.Conv1d(hidden, emb_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(self.blocks(self.stem(x))).transpose(1, 2)
        return F.normalize(y, dim=-1)


class DenseGRTypewellAligner(nn.Module):
    def __init__(self, h_in: int, t_in: int, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        self.h_encoder = TCNEncoder(h_in, hidden, emb_dim, dropout)
        self.t_encoder = TCNEncoder(t_in, hidden, emb_dim, dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.08), dtype=torch.float32))

    def forward(self, h_feat: torch.Tensor, t_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        z_h = self.h_encoder(h_feat)
        z_t = self.t_encoder(t_feat)
        scale = self.logit_scale.exp().clamp(1.0, 80.0)
        logits = torch.bmm(z_h, z_t.transpose(1, 2)) * scale
        return {"logits": logits, "z_h": z_h, "z_t": z_t, "scale": scale}


def soft_cross_entropy(
    logits: torch.Tensor,
    target_idx: torch.Tensor,
    mask: torch.Tensor,
    sigma_bins: float,
) -> torch.Tensor:
    mask = mask.float()
    denom = mask.sum().clamp_min(1.0)
    if float(denom.detach().cpu()) <= 0.0:
        return logits.sum() * 0.0
    m = logits.shape[-1]
    j = torch.arange(m, device=logits.device, dtype=torch.float32).view(1, 1, m)
    center = target_idx.float().unsqueeze(-1)
    sigma = max(float(sigma_bins), 1e-3)
    soft = torch.exp(-0.5 * ((j - center) / sigma) ** 2)
    soft = soft / soft.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    logp = F.log_softmax(logits, dim=-1)
    per = -(soft * logp).sum(dim=-1)
    return (per * mask).sum() / denom


def expected_index(logits: torch.Tensor) -> torch.Tensor:
    prob = F.softmax(logits, dim=-1)
    j = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    return (prob * j.view(1, 1, -1)).sum(dim=-1)


def expected_tvt_loss(logits: torch.Tensor, target_bin_float: torch.Tensor, mask: torch.Tensor, beta_bins: float) -> torch.Tensor:
    mask = mask.float()
    denom = mask.sum().clamp_min(1.0)
    if float(denom.detach().cpu()) <= 0.0:
        return logits.sum() * 0.0
    pred = expected_index(logits)
    per = F.smooth_l1_loss(pred, target_bin_float.float(), reduction="none", beta=max(float(beta_bins), 1e-3))
    scale = max(float(logits.shape[-1] - 1), 1.0)
    return (per * mask).sum() / denom / scale


def slope_loss(logits: torch.Tensor, target_idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = expected_index(logits)
    target = target_idx.float()
    pair_mask = (mask[:, 1:] * mask[:, :-1]).float()
    denom = pair_mask.sum().clamp_min(1.0)
    per = torch.abs((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1]))
    return (per * pair_mask).sum() / denom


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: CFG,
    epoch: int,
) -> dict[str, float]:
    model.train()
    total: dict[str, float] = {"loss": 0.0, "main": 0.0, "expected": 0.0, "anchor": 0.0, "slope": 0.0}
    n_batches = 0
    t0 = time.perf_counter()
    for b, batch in enumerate(loader, start=1):
        h_feat = batch["h_feat"].to(device, non_blocking=True)
        t_feat = batch["t_feat"].to(device, non_blocking=True)
        target_idx = batch["target_idx"].to(device, non_blocking=True)
        target_bin_float = batch["target_bin_float"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)
        anchor_idx = batch["anchor_idx"].to(device, non_blocking=True)
        anchor_mask = batch["anchor_mask"].to(device, non_blocking=True)
        h_feat, t_feat = apply_train_feature_augmentation(h_feat, t_feat, cfg)
        out = model(h_feat, t_feat)
        logits = out["logits"]
        main = soft_cross_entropy(logits, target_idx, loss_mask, cfg.soft_sigma_bins)
        expected = expected_tvt_loss(logits, target_bin_float, loss_mask, cfg.expected_huber_beta_bins)
        anchor = soft_cross_entropy(logits, anchor_idx, anchor_mask, cfg.soft_sigma_bins)
        slope = slope_loss(logits, target_idx, loss_mask)
        loss = main + cfg.expected_weight * expected + cfg.anchor_weight * anchor + cfg.slope_weight * slope
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        total["loss"] += float(loss.detach().cpu())
        total["main"] += float(main.detach().cpu())
        total["expected"] += float(expected.detach().cpu())
        total["anchor"] += float(anchor.detach().cpu())
        total["slope"] += float(slope.detach().cpu())
        n_batches += 1
        if cfg.log_every and (b == 1 or b % cfg.log_every == 0):
            print(
                f"[v24] ep={epoch:03d} batch={b}/{len(loader)} "
                f"loss={total['loss']/n_batches:.4f} main={total['main']/n_batches:.4f} "
                f"expected={total['expected']/n_batches:.4f} "
                f"anchor={total['anchor']/n_batches:.4f} slope={total['slope']/n_batches:.3f} "
                f"sec={time.perf_counter()-t0:.1f}",
                flush=True,
            )
        if cfg.max_train_batches and b >= cfg.max_train_batches:
            break
    return {k: v / max(n_batches, 1) for k, v in total.items()}


def add_anchor_boost(
    logits: np.ndarray,
    anchor_idx: np.ndarray,
    anchor_mask: np.ndarray,
    boost: float,
    sigma: float,
) -> np.ndarray:
    if boost <= 0:
        return logits
    out = np.asarray(logits, dtype=np.float32).copy()
    j = np.arange(out.shape[1], dtype=np.float32)[None, :]
    active = np.flatnonzero(anchor_mask > 0.5)
    if len(active) == 0:
        return out
    centers = anchor_idx[active].astype(np.float32)[:, None]
    out[active] += float(boost) * np.exp(-0.5 * ((j - centers) / max(sigma, 1e-3)) ** 2)
    return out


def viterbi_decode(logits: np.ndarray, transition_band: int, transition_penalty: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    n, m = logits.shape
    band = int(max(1, min(transition_band, m - 1)))
    logp = logits - np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - logits.max(
        axis=1, keepdims=True
    )
    prev = logp[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    dst_all = np.arange(m, dtype=np.int32)
    for i in range(1, n):
        best = np.full(m, -1e30, dtype=np.float32)
        bp = np.zeros(m, dtype=np.int32)
        for shift in range(-band, band + 1):
            if shift >= 0:
                dst = dst_all[shift:]
                src = dst - shift
            else:
                dst = dst_all[: m + shift]
                src = dst - shift
            cand = prev[src] - float(transition_penalty) * abs(shift)
            better = cand > best[dst]
            if np.any(better):
                best[dst[better]] = cand[better]
                bp[dst[better]] = src[better]
        prev = best + logp[i]
        back[i] = bp
    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(prev))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def distribution_moments(prob: np.ndarray, tvt_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous TVT mean and standard deviation from row-wise probabilities."""
    p = np.asarray(prob, dtype=np.float64)
    grid = np.asarray(tvt_grid, dtype=np.float64)
    denom = np.maximum(p.sum(axis=1), 1e-12)
    mu = (p @ grid) / denom
    var = np.sum(p * ((grid[None, :] - mu[:, None]) ** 2), axis=1) / denom
    sigma = np.sqrt(np.maximum(var, 0.0))
    return mu.astype(np.float32), sigma.astype(np.float32)


def continuous_curve_decode(
    mu_tvt: np.ndarray,
    sigma_tvt: np.ndarray,
    anchor_observed: np.ndarray,
    cfg: CFG,
    tvt_min: float,
    tvt_max: float,
) -> np.ndarray:
    """Decode a continuous TVT curve from distribution moments.

    The solved objective is:

        sum_i w_i (x_i - mu_i)^2
      + lambda * sum_i (x_{i-1} - 2*x_i + x_{i+1})^2
      + anchor_weight * sum_known_anchor (x_i - anchor_i)^2

    This uses only model distribution moments and observed TVT_input anchors.
    It does not use target TVT or eval_mask.
    """
    mu = np.asarray(mu_tvt, dtype=np.float64)
    sigma = np.asarray(sigma_tvt, dtype=np.float64)
    anchor = np.asarray(anchor_observed, dtype=np.float64)
    n = len(mu)
    if n == 0:
        return mu.astype(np.float32)
    finite_mu = np.isfinite(mu)
    if not np.any(finite_mu):
        return np.full(n, np.nan, dtype=np.float32)

    fill = mu.copy()
    x = np.arange(n, dtype=float)
    fill[~finite_mu] = np.interp(x[~finite_mu], x[finite_mu], mu[finite_mu])

    sigma = np.where(np.isfinite(sigma), sigma, float(cfg.continuous_max_sigma_ft))
    sigma = np.clip(sigma, float(cfg.continuous_min_sigma_ft), float(cfg.continuous_max_sigma_ft))
    data_w = 1.0 / np.maximum(sigma**2, 1e-6)
    data_w[~finite_mu] = 0.0
    positive = data_w[data_w > 0]
    if len(positive):
        data_w = data_w / max(float(np.median(positive)), 1e-12)
    data_w *= float(cfg.continuous_data_weight)

    anchor_mask = np.isfinite(anchor)
    anchor_w = np.zeros(n, dtype=np.float64)
    anchor_w[anchor_mask] = float(cfg.continuous_anchor_weight)

    diag_w = data_w + anchor_w
    a = np.diag(diag_w + 1e-6)
    b = data_w * fill + anchor_w * np.where(anchor_mask, anchor, 0.0)

    lam = float(cfg.continuous_smooth_lambda)
    if lam > 0 and n >= 3:
        d2 = np.zeros((n - 2, n), dtype=np.float64)
        rows = np.arange(n - 2)
        d2[rows, rows] = 1.0
        d2[rows, rows + 1] = -2.0
        d2[rows, rows + 2] = 1.0
        a += lam * (d2.T @ d2)

    try:
        curve = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        curve = np.linalg.lstsq(a, b, rcond=None)[0]
    curve = np.clip(curve, float(tvt_min), float(tvt_max))
    return curve.astype(np.float32)


def rmse(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(p)
    if int(mask.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG, out_dir: Path | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    model.eval()
    ablation_modes = parse_ablation_modes(cfg.eval_ablation_modes)
    pred_rows: list[pd.DataFrame] = []
    well_rows: list[dict] = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if cfg.max_val_wells and i >= cfg.max_val_wells:
                break
            h_feat = batch["h_feat"].to(device)
            t_feat = batch["t_feat"].to(device)
            out = model(h_feat, t_feat)
            logits_t = out["logits"]
            logits = logits_t[0].detach().cpu().numpy()
            probs = torch.softmax(logits_t, dim=-1)[0].detach().cpu().numpy()
            tvt_grid = batch["tvt_grid"][0].numpy()
            target_tvt = batch["target_tvt_ft"][0].numpy()
            md = batch["md"][0].numpy()
            z = batch["z"][0].numpy()
            row_index = batch["row_index"][0].numpy()
            eval_mask = batch["eval_mask"][0].numpy() > 0.5
            anchor_observed = batch["anchor_observed_tvt"][0].numpy()
            last_anchor_baseline = batch["last_anchor_baseline_tvt"][0].numpy()
            anchor_idx = batch["anchor_idx"][0].numpy()
            anchor_mask = batch["anchor_mask"][0].numpy() > 0.5
            well_id = batch["well_id"][0] if isinstance(batch["well_id"], list) else str(batch["well_id"])

            argmax_idx = probs.argmax(axis=1)
            argmax_tvt = tvt_grid[argmax_idx]
            expected_tvt, sigma_tvt = distribution_moments(probs, tvt_grid)
            boosted = add_anchor_boost(logits, anchor_idx, anchor_mask, cfg.anchor_decode_boost, cfg.soft_sigma_bins)
            path_idx = viterbi_decode(boosted, cfg.decode_band, cfg.transition_penalty)
            path_tvt = tvt_grid[path_idx]
            continuous_tvt = continuous_curve_decode(
                expected_tvt,
                sigma_tvt,
                anchor_observed,
                cfg,
                float(tvt_grid[0]),
                float(tvt_grid[-1]),
            )
            confidence = probs.max(axis=1)

            well_metric = {
                "well": well_id,
                "n_eval": int(eval_mask.sum()),
                "rmse_argmax": rmse(target_tvt, argmax_tvt, eval_mask),
                "rmse_expected": rmse(target_tvt, expected_tvt, eval_mask),
                "rmse_path": rmse(target_tvt, path_tvt, eval_mask),
                "rmse_continuous": rmse(target_tvt, continuous_tvt, eval_mask),
                "rmse_last_anchor_baseline": rmse(target_tvt, last_anchor_baseline, eval_mask),
                "median_abs_path": float(np.nanmedian(np.abs(path_tvt[eval_mask] - target_tvt[eval_mask]))) if int(eval_mask.sum()) else float("nan"),
                "median_abs_continuous": float(np.nanmedian(np.abs(continuous_tvt[eval_mask] - target_tvt[eval_mask]))) if int(eval_mask.sum()) else float("nan"),
                "median_sigma_tvt": float(np.nanmedian(sigma_tvt[eval_mask])) if int(eval_mask.sum()) else float("nan"),
            }
            for mode in ablation_modes:
                if mode == "baseline":
                    continue
                h_alt, t_alt = apply_feature_ablation(h_feat, t_feat, mode)
                alt_logits_t = model(h_alt, t_alt)["logits"]
                alt_logits = alt_logits_t[0].detach().cpu().numpy()
                alt_probs = torch.softmax(alt_logits_t, dim=-1)[0].detach().cpu().numpy()
                alt_argmax_tvt = tvt_grid[alt_probs.argmax(axis=1)]
                alt_expected_tvt, alt_sigma_tvt = distribution_moments(alt_probs, tvt_grid)
                alt_boosted = add_anchor_boost(alt_logits, anchor_idx, anchor_mask, cfg.anchor_decode_boost, cfg.soft_sigma_bins)
                alt_path_tvt = tvt_grid[viterbi_decode(alt_boosted, cfg.decode_band, cfg.transition_penalty)]
                alt_continuous_tvt = continuous_curve_decode(
                    alt_expected_tvt,
                    alt_sigma_tvt,
                    anchor_observed,
                    cfg,
                    float(tvt_grid[0]),
                    float(tvt_grid[-1]),
                )
                well_metric[f"rmse_argmax__{mode}"] = rmse(target_tvt, alt_argmax_tvt, eval_mask)
                well_metric[f"rmse_expected__{mode}"] = rmse(target_tvt, alt_expected_tvt, eval_mask)
                well_metric[f"rmse_path__{mode}"] = rmse(target_tvt, alt_path_tvt, eval_mask)
                well_metric[f"rmse_continuous__{mode}"] = rmse(target_tvt, alt_continuous_tvt, eval_mask)
                well_metric[f"expected_shift_rmse__{mode}"] = float(np.sqrt(np.mean((alt_expected_tvt - expected_tvt) ** 2)))
                well_metric[f"path_shift_rmse__{mode}"] = float(np.sqrt(np.mean((alt_path_tvt - path_tvt) ** 2)))
                well_metric[f"continuous_shift_rmse__{mode}"] = float(np.sqrt(np.mean((alt_continuous_tvt - continuous_tvt) ** 2)))
            well_rows.append(well_metric)
            pred_rows.append(
                pd.DataFrame(
                    {
                        "well": well_id,
                        "row_id": row_index,
                        "MD": md,
                        "Z": z,
                        "TVT_true": target_tvt,
                        "TVT_argmax": argmax_tvt,
                        "TVT_expected": expected_tvt,
                        "TVT_path": path_tvt,
                        "TVT_continuous": continuous_tvt,
                        "TVT_anchor_observed": anchor_observed,
                        "TVT_last_anchor_baseline": last_anchor_baseline,
                        "TVT_sigma": sigma_tvt,
                        "confidence": confidence,
                        "best_candidate_tvt": argmax_tvt,
                        "best_candidate_weight": confidence,
                        "eval_mask": eval_mask.astype(int),
                    }
                )
            )
            if out_dir is not None and i < cfg.diagnostic_plots:
                export_case_diagnostic(
                    out_dir / "diagnostics",
                    well_id,
                    md,
                    target_tvt,
                    argmax_tvt,
                    expected_tvt,
                    path_tvt,
                    continuous_tvt,
                    anchor_observed,
                    last_anchor_baseline,
                    eval_mask,
                    logits,
                    tvt_grid,
                )
    pred = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    per_well = pd.DataFrame(well_rows)
    metrics = summarize_metrics(per_well)
    if not pred.empty:
        m = pred["eval_mask"].to_numpy(dtype=bool)
        y = pred["TVT_true"].to_numpy(dtype=float)
        metrics["line_rmse_path"] = rmse(y, pred["TVT_path"].to_numpy(dtype=float), m)
        metrics["line_rmse_argmax"] = rmse(y, pred["TVT_argmax"].to_numpy(dtype=float), m)
        metrics["line_rmse_expected"] = rmse(y, pred["TVT_expected"].to_numpy(dtype=float), m)
        metrics["line_rmse_continuous"] = rmse(y, pred["TVT_continuous"].to_numpy(dtype=float), m)
        metrics["line_rmse_last_anchor_baseline"] = rmse(y, pred["TVT_last_anchor_baseline"].to_numpy(dtype=float), m)
    return metrics, pred, per_well


def summarize_metrics(per_well: pd.DataFrame) -> dict:
    if per_well.empty:
        return {}
    out: dict[str, float] = {}
    rmse_cols = ["rmse_path", "rmse_argmax", "rmse_expected", "rmse_continuous", "rmse_last_anchor_baseline"]
    rmse_cols.extend(
        c
        for c in per_well.columns
        if c.startswith(
            (
                "rmse_path__",
                "rmse_argmax__",
                "rmse_expected__",
                "rmse_continuous__",
                "expected_shift_rmse__",
                "path_shift_rmse__",
                "continuous_shift_rmse__",
            )
        )
    )
    for col in rmse_cols:
        if col not in per_well.columns:
            continue
        vals = per_well[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            out[f"mean_{col}"] = float("nan")
            out[f"median_{col}"] = float("nan")
            out[f"p90_{col}"] = float("nan")
        else:
            out[f"mean_{col}"] = float(np.mean(vals))
            out[f"median_{col}"] = float(np.median(vals))
            out[f"p90_{col}"] = float(np.percentile(vals, 90))
    out["cat_path_gt5"] = int(np.sum(per_well["rmse_path"].to_numpy(dtype=float) > 5.0))
    out["cat_path_gt10"] = int(np.sum(per_well["rmse_path"].to_numpy(dtype=float) > 10.0))
    out["cat_continuous_gt5"] = int(np.sum(per_well["rmse_continuous"].to_numpy(dtype=float) > 5.0))
    out["cat_continuous_gt10"] = int(np.sum(per_well["rmse_continuous"].to_numpy(dtype=float) > 10.0))
    out["gain_vs_last_anchor_baseline"] = float(out["mean_rmse_last_anchor_baseline"] - out["mean_rmse_path"])
    out["gain_expected_vs_last_anchor_baseline"] = float(out["mean_rmse_last_anchor_baseline"] - out["mean_rmse_expected"])
    out["gap_expected_vs_last_anchor_baseline"] = float(out["mean_rmse_expected"] - out["mean_rmse_last_anchor_baseline"])
    out["gain_argmax_vs_last_anchor_baseline"] = float(out["mean_rmse_last_anchor_baseline"] - out["mean_rmse_argmax"])
    out["gain_continuous_vs_last_anchor_baseline"] = float(out["mean_rmse_last_anchor_baseline"] - out["mean_rmse_continuous"])
    out["gap_continuous_vs_last_anchor_baseline"] = float(out["mean_rmse_continuous"] - out["mean_rmse_last_anchor_baseline"])
    return out


def export_case_diagnostic(
    out_dir: Path,
    well_id: str,
    md: np.ndarray,
    target_tvt: np.ndarray,
    argmax_tvt: np.ndarray,
    expected_tvt: np.ndarray,
    path_tvt: np.ndarray,
    continuous_tvt: np.ndarray,
    anchor_observed: np.ndarray,
    last_anchor_baseline: np.ndarray,
    eval_mask: np.ndarray,
    logits: np.ndarray,
    tvt_grid: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well_id)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    lo = np.percentile(logits, 2)
    hi = np.percentile(logits, 98)
    axes[0].imshow(
        logits.T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=lo,
        vmax=hi,
        extent=[float(md[0]), float(md[-1]), float(tvt_grid[0]), float(tvt_grid[-1])],
    )
    axes[0].plot(md, target_tvt, color="white", lw=1.2, label="true")
    axes[0].plot(md, path_tvt, color="red", lw=1.0, label="path")
    axes[0].set_title(f"{well_id} similarity logits")
    axes[0].set_xlabel("MD")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="upper right")

    axes[1].plot(md, target_tvt, color="black", lw=1.2, label="true")
    axes[1].plot(md, path_tvt, color="red", lw=1.0, label="viterbi path")
    axes[1].plot(md, expected_tvt, color="tab:blue", lw=0.9, alpha=0.8, label="expected")
    axes[1].plot(md, continuous_tvt, color="tab:purple", lw=1.0, alpha=0.9, label="continuous")
    axes[1].plot(md, argmax_tvt, color="tab:orange", lw=0.8, alpha=0.7, label="argmax")
    anchor_known = np.isfinite(anchor_observed)
    if np.any(anchor_known):
        axes[1].scatter(md[anchor_known], anchor_observed[anchor_known], color="tab:green", s=6, alpha=0.7, label="anchor observed")
    if np.any(eval_mask):
        axes[1].axvspan(float(md[np.flatnonzero(eval_mask)[0]]), float(md[np.flatnonzero(eval_mask)[-1]]), color="0.9", zorder=-1)
    axes[1].set_title("decoded TVT")
    axes[1].set_xlabel("MD")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best")
    fig.savefig(out_dir / f"{safe}_alignment.png", dpi=150)
    plt.close(fig)


def make_loaders(train_paths: list[Path], val_paths: list[Path], cfg: CFG) -> tuple[Dataset, Dataset, DataLoader, DataLoader]:
    train_ds = DenseAlignmentDataset(train_paths, cfg.n_md, cfg.n_tvt, cfg.min_visible, cfg.min_eval, return_meta=False)
    val_ds = DenseAlignmentDataset(val_paths, cfg.n_md, cfg.n_tvt, cfg.min_visible, cfg.min_eval, return_meta=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_ds, val_ds, train_loader, val_loader


def parse_folds(text: str, n_folds: int) -> list[int]:
    if text.lower() in {"all", "*"}:
        return list(range(n_folds))
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_device(text: str) -> torch.device:
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


def save_config(cfg: CFG, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def run_fold(fold: int, train_paths: list[Path], val_paths: list[Path], cfg: CFG, device: torch.device, out_root: Path) -> dict:
    fold_dir = out_root / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, train_loader, val_loader = make_loaders(train_paths, val_paths, cfg)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"fold={fold} has empty dataset train={len(train_ds)} val={len(val_ds)}")
    sample = train_ds[0]
    model = DenseGRTypewellAligner(
        h_in=int(sample["h_feat"].shape[0]),
        t_in=int(sample["t_feat"].shape[0]),
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        dropout=cfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = float("inf")
    best_epoch = 0
    best_payload: tuple[dict, pd.DataFrame, pd.DataFrame] | None = None
    print(
        f"[v24] fold={fold} train_wells={len(train_ds)} val_wells={len(val_ds)} "
        f"h_ch={sample['h_feat'].shape[0]} t_ch={sample['t_feat'].shape[0]} device={device}",
        flush=True,
    )
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, opt, device, cfg, epoch)
        val_metrics, pred, per_well = evaluate(model, val_loader, device, cfg, fold_dir)
        score = float(val_metrics.get(cfg.score_metric, float("inf")))
        improved = score < (best - float(cfg.score_min_delta))
        if improved:
            best = score
            best_epoch = epoch
            best_payload = (val_metrics, pred.copy(), per_well.copy())
            torch.save(model.state_dict(), fold_dir / "model_best.pt")
        rec = {
            "fold": fold,
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **val_metrics,
            f"best_{cfg.score_metric}": best,
            "sec": time.perf_counter() - t0,
        }
        append_jsonl(fold_dir / "train_log.jsonl", rec)
        print(
            f"[v24] fold={fold} ep={epoch:03d}/{cfg.epochs} "
            f"loss={train_metrics['loss']:.4f} main={train_metrics['main']:.4f} "
            f"exp_loss={train_metrics.get('expected', float('nan')):.4f} "
            f"path={val_metrics.get('mean_rmse_path', float('nan')):.2f} "
            f"argmax={val_metrics.get('mean_rmse_argmax', float('nan')):.2f} "
            f"expected={val_metrics.get('mean_rmse_expected', float('nan')):.2f} "
            f"continuous={val_metrics.get('mean_rmse_continuous', float('nan')):.2f} "
            f"last_anchor={val_metrics.get('mean_rmse_last_anchor_baseline', float('nan')):.2f} "
            f"gap_cont={val_metrics.get('gap_continuous_vs_last_anchor_baseline', float('nan')):.2f} "
            f"score[{cfg.score_metric}]={score:.2f} best={best:.2f} sec={rec['sec']:.1f}",
            flush=True,
        )
        if cfg.early_stopping_patience > 0 and epoch - best_epoch >= cfg.early_stopping_patience:
            print(
                f"[v24] fold={fold} early_stop epoch={epoch} best_epoch={best_epoch} "
                f"best_{cfg.score_metric}={best:.4f}",
                flush=True,
            )
            break
    if best_payload is None:
        best_payload = evaluate(model, val_loader, device, cfg, fold_dir)
    best_metrics, best_pred, best_per_well = best_payload
    best_pred["fold"] = fold
    best_per_well["fold"] = fold
    best_pred.to_csv(fold_dir / "oof_predictions.csv", index=False)
    best_per_well.to_csv(fold_dir / "per_well_metrics.csv", index=False)
    (fold_dir / "best_metrics.json").write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    return {"fold": fold, **best_metrics}


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = CFG()
    for field, value in asdict(defaults).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    cfg = CFG(**vars(args))
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    save_config(cfg, out_dir)
    paths = load_index(Path(cfg.npz_root), "train")
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]
    folds = parse_folds(cfg.folds, cfg.n_folds)
    print(
        f"[v24] dense alignment wells={len(paths)} folds={folds} n_md={cfg.n_md} n_tvt={cfg.n_tvt} device={device}",
        flush=True,
    )
    fold_rows = []
    for fold in folds:
        train_paths, val_paths = split_fold(paths, fold, cfg.n_folds)
        fold_rows.append(run_fold(fold, train_paths, val_paths, cfg, device, out_dir))
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_dir / "fold_metrics.csv", index=False)
    pred_parts = []
    metric_parts = []
    for fold in folds:
        fdir = out_dir / f"fold{fold}"
        if (fdir / "oof_predictions.csv").exists():
            pred_parts.append(pd.read_csv(fdir / "oof_predictions.csv"))
        if (fdir / "per_well_metrics.csv").exists():
            metric_parts.append(pd.read_csv(fdir / "per_well_metrics.csv"))
    if pred_parts:
        pd.concat(pred_parts, ignore_index=True).to_csv(out_dir / "oof_predictions.csv", index=False)
    if metric_parts:
        pd.concat(metric_parts, ignore_index=True).to_csv(out_dir / "per_well_metrics.csv", index=False)
    print(f"[v24] done out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
