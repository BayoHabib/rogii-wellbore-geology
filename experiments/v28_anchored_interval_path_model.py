#!/usr/bin/env python3
"""Anchored typewell-interval path model.

This is the first model for the interval-alignment formulation:

    hidden state s_i = native typewell interval containing TVT_h(MD_i)

The model predicts emission logits over a fixed candidate interval window
centered on the last known TVT_input anchor.  TVT is decoded only after interval
selection by using native typewell interval midpoints.

Set candidate_mode="absolute" to score every native typewell interval directly.
In that mode, the anchor remains available as a prior/feature, but it no longer
defines the class support.

Important constraints:

* TVT_true is used only to build labels and validation metrics.
* Future TVT_input is not used; the anchor is the last finite TVT_input before
  the first eval row.
* Surfaces are not used.
* Viterbi decoding uses a local transition band, matching the audited fact that
  nearly all true interval transitions are 0 or +/-1.
"""

from __future__ import annotations

import argparse
import json
import math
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


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    out_dir: str = "outputs/v28_anchored_interval_path_model"
    n_folds: int = 5
    folds: str = "0"
    max_wells: int = 0
    radius: int = 256
    candidate_mode: str = "anchor"
    epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 96
    emb_dim: int = 64
    dropout: float = 0.10
    soft_sigma_intervals: float = 1.25
    transition_penalty: float = 1.0
    initial_anchor_penalty: float = 1.0
    viterbi_max_step: int = 8
    viterbi_backend: str = "numpy_band"
    use_anchor_relative_features: int = 1
    emission_far_weight_alpha: float = 0.0
    emission_far_weight_scale: float = 20.0
    emission_far_weight_max: float = 6.0
    delta_aux_weight: float = 0.0
    delta_aux_beta: float = 5.0
    anchor_feature_dropout: float = 0.0
    grad_clip: float = 1.0
    device: str = "auto"
    num_workers: int = 0
    max_train_batches: int = 0
    max_val_wells: int = 0
    eval_every: int = 1
    seed: int = 42
    log_every: int = 25
    self_test: bool = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(text: str) -> torch.device:
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


def parse_folds(text: str, n_folds: int) -> list[int]:
    if str(text).lower() in {"all", "*"}:
        return list(range(n_folds))
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def load_index(npz_root: Path, split: str = "train") -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw_path = str(row["path"]).replace("\\", "/")
        p = Path(raw_path)
        candidates: list[Path]
        if p.is_absolute():
            candidates = [p]
        else:
            candidates = [p, npz_root / p]
            if len(p.parts) >= 2 and p.parts[-2] in {"train", "test"}:
                candidates.append(npz_root / p.parts[-2] / p.name)
            candidates.append(npz_root / split / p.name)
        for candidate in candidates:
            if candidate.exists():
                out.append(candidate)
                break
        else:
            out.append(candidates[-1])
    return sorted(out, key=lambda p: p.stem)


def split_fold(paths: list[Path], fold: int, n_folds: int) -> list[Path]:
    paths = sorted(paths, key=lambda p: p.stem)
    return [p for i, p in enumerate(paths) if i % int(n_folds) == int(fold)]


def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    m = np.isfinite(y)
    if not np.any(m):
        return np.zeros_like(y, dtype=np.float32)
    med = np.nanmedian(y[m])
    mad = np.nanmedian(np.abs(y[m] - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = np.nanstd(y[m])
    if not np.isfinite(scale) or scale < eps:
        scale = 1.0
    out = (y - med) / scale
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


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
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(y), dtype=np.float32)
    out[: int(finite[0])] = out[int(finite[0])]
    out[int(finite[-1]) + 1 :] = out[int(finite[-1])]
    return out.astype(np.float32)


def smooth1d(y: np.ndarray, radius: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if radius <= 0 or len(y) == 0:
        return y.copy()
    width = 2 * int(radius) + 1
    kernel = np.ones(width, dtype=np.float32) / float(width)
    pad = np.pad(y, (radius, radius), mode="edge")
    return np.convolve(pad, kernel, mode="valid").astype(np.float32)


def unique_sorted_axis_signal(tvt: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(tvt, dtype=float)
    y = np.asarray(signal, dtype=float)
    m = np.isfinite(x)
    x = x[m]
    y = y[m]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    rows: list[tuple[float, float]] = []
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and abs(x[j] - x[i]) <= 1e-9:
            j += 1
        vals = y[i:j]
        rows.append((float(x[i]), float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")))
        i = j
    axis = np.asarray([r[0] for r in rows], dtype=np.float64)
    sig = fill_nan_1d(np.asarray([r[1] for r in rows], dtype=np.float64))
    return axis, sig.astype(np.float32)


def locate_interval_idx(values: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    n_intervals = max(len(axis) - 1, 0)
    idx = np.full(len(x), -1, dtype=np.int64)
    alpha = np.full(len(x), np.nan, dtype=float)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool), alpha
    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    left = right - 1
    idx[inside] = left.astype(np.int64)
    width = np.maximum(axis[idx[inside] + 1] - axis[idx[inside]], 1e-9)
    alpha[inside] = np.clip((x[inside] - axis[idx[inside]]) / width, 0.0, 1.0)
    return idx, inside, alpha


def find_anchor(h_tvt_input: np.ndarray, h_eval_mask: np.ndarray, axis: np.ndarray) -> dict[str, Any]:
    eval_pos = np.flatnonzero(h_eval_mask.astype(bool))
    if len(eval_pos) == 0:
        return {"ok": False, "reason": "no_eval_rows"}
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(h_tvt_input)) < first_eval) & np.isfinite(h_tvt_input))
    if len(known_before) == 0:
        return {"ok": False, "reason": "no_known_tvt_before_eval", "first_eval": first_eval}
    anchor_pos = int(known_before[-1])
    anchor_tvt = float(h_tvt_input[anchor_pos])
    idx, inside, alpha = locate_interval_idx(np.asarray([anchor_tvt]), axis)
    if not bool(inside[0]):
        return {"ok": False, "reason": "anchor_outside_typewell", "first_eval": first_eval, "anchor_pos": anchor_pos}
    return {
        "ok": True,
        "reason": "",
        "first_eval": first_eval,
        "anchor_pos": anchor_pos,
        "anchor_tvt": anchor_tvt,
        "anchor_interval": int(idx[0]),
        "anchor_alpha": float(alpha[0]),
    }


def interval_midpoints(axis: np.ndarray) -> np.ndarray:
    return (0.5 * (axis[:-1] + axis[1:])).astype(np.float32)


def torch_array(values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """Create a tensor even when the local torch/numpy bridge is unavailable."""
    arr = np.asarray(values)
    try:
        return torch.from_numpy(arr).to(dtype=dtype)
    except RuntimeError:
        return torch.tensor(arr.tolist(), dtype=dtype)


def tensor_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Move a tensor to numpy, with a fallback for incompatible torch/numpy builds."""
    t = tensor.detach().cpu()
    try:
        return t.numpy()
    except RuntimeError:
        return np.asarray(t.tolist())


def make_horizontal_features(
    h_md: np.ndarray,
    h_x: np.ndarray,
    h_y: np.ndarray,
    h_z: np.ndarray,
    h_gr: np.ndarray,
    anchor_pos: int,
) -> np.ndarray:
    md = np.asarray(h_md, dtype=float)
    x = fill_nan_1d(h_x)
    y = fill_nan_1d(h_y)
    z = fill_nan_1d(h_z)
    gr = fill_nan_1d(h_gr)
    dz = np.gradient(z, md, edge_order=1) if len(md) > 1 else np.zeros_like(z)
    d2z = np.gradient(dz, md, edge_order=1) if len(md) > 1 else np.zeros_like(z)
    dgr = np.gradient(gr, md, edge_order=1) if len(md) > 1 else np.zeros_like(gr)
    gr_s5 = smooth1d(gr, 2)
    gr_s25 = smooth1d(gr, 12)
    md_rel = (md - md[int(anchor_pos)]) / 1000.0
    feats = [
        md_rel.astype(np.float32),
        robust_z(md),
        robust_z(x),
        robust_z(y),
        robust_z(z),
        robust_z(np.gradient(x)),
        robust_z(np.gradient(y)),
        robust_z(dz),
        robust_z(d2z),
        robust_z(gr),
        robust_z(dgr),
        robust_z(gr_s5),
        robust_z(gr_s25),
        robust_z(gr - gr_s5),
        robust_z(gr - gr_s25),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


def make_typewell_interval_features(axis: np.ndarray, t_gr_unique: np.ndarray) -> np.ndarray:
    mid = interval_midpoints(axis)
    width = (axis[1:] - axis[:-1]).astype(np.float32)
    gr_mid = finite_interp(mid, axis, t_gr_unique)
    gr_mid = fill_nan_1d(gr_mid)
    gr_s5 = smooth1d(gr_mid, 2)
    gr_s25 = smooth1d(gr_mid, 12)
    dgr = np.gradient(gr_mid, mid, edge_order=1) if len(mid) > 1 else np.zeros_like(gr_mid)
    feats = [
        robust_z(mid),
        robust_z(width),
        robust_z(gr_mid),
        robust_z(dgr),
        robust_z(gr_s5),
        robust_z(gr_s25),
        robust_z(gr_mid - gr_s5),
        robust_z(gr_mid - gr_s25),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


def build_case(
    path: Path,
    radius: int,
    use_anchor_relative_features: int = 1,
    candidate_mode: str = "anchor",
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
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

    axis, t_gr_u = unique_sorted_axis_signal(t_tvt, t_gr)
    if len(axis) < 2:
        raise ValueError(f"{well}: insufficient typewell axis")
    native_idx, inside, alpha = locate_interval_idx(h_tvt, axis)
    anchor = find_anchor(h_tvt_input, h_eval_mask, axis)
    if not anchor["ok"]:
        raise ValueError(f"{well}: invalid anchor: {anchor['reason']}")
    eval_valid = h_eval_mask & inside & np.isfinite(h_tvt) & np.isfinite(h_md)
    pos = np.flatnonzero(eval_valid)
    if len(pos) == 0:
        raise ValueError(f"{well}: no eval rows inside typewell")
    pos = pos[np.argsort(h_row[pos])]

    n_intervals = len(axis) - 1
    anchor_interval = int(anchor["anchor_interval"])
    mode = str(candidate_mode).lower()
    if mode == "anchor":
        start = anchor_interval - int(radius)
        candidate_ids = start + np.arange(2 * int(radius) + 1, dtype=np.int64)
    elif mode == "absolute":
        start = 0
        candidate_ids = np.arange(n_intervals, dtype=np.int64)
    else:
        raise ValueError(f"{well}: unknown candidate_mode={candidate_mode!r}")
    candidate_valid = (candidate_ids >= 0) & (candidate_ids < n_intervals)
    mids_all = interval_midpoints(axis)
    type_feat_all = make_typewell_interval_features(axis, t_gr_u)

    cand_mid = np.zeros(len(candidate_ids), dtype=np.float32)
    cand_width = np.zeros(len(candidate_ids), dtype=np.float32)
    cand_feat = np.zeros((len(candidate_ids), type_feat_all.shape[1] + 3), dtype=np.float32)
    valid_ids = candidate_ids[candidate_valid]
    cand_mid[candidate_valid] = mids_all[valid_ids]
    cand_width[candidate_valid] = (axis[valid_ids + 1] - axis[valid_ids]).astype(np.float32)
    rel_norm = max(float(radius), 1.0) if mode == "anchor" else max(float(n_intervals), 1.0)
    rel_idx = (candidate_ids - anchor_interval).astype(np.float32) / rel_norm
    rel_tvt = (cand_mid - float(anchor["anchor_tvt"])) / 100.0
    cand_feat[:, 0] = rel_idx
    cand_feat[:, 1] = rel_tvt
    cand_feat[:, 2] = robust_z(cand_width)
    cand_feat[candidate_valid, 3:] = type_feat_all[valid_ids]

    row_feat_all = make_horizontal_features(h_md, h_x, h_y, h_z, h_gr, int(anchor["anchor_pos"]))
    row_feat = row_feat_all[pos]
    md = h_md[pos].astype(np.float32)
    tvt_true = h_tvt[pos].astype(np.float32)
    true_abs = native_idx[pos].astype(np.int64)
    target_local = true_abs - start
    covered = (target_local >= 0) & (target_local < len(candidate_ids)) & candidate_valid[np.clip(target_local, 0, len(candidate_ids) - 1)]
    target_local_safe = np.where(covered, target_local, 0).astype(np.int64)
    interval_mid_oracle = mids_all[true_abs].astype(np.float32)

    md_rel = ((md - float(h_md[int(anchor["anchor_pos"])])) / 1000.0).astype(np.float32)
    pair = np.empty((len(pos), len(candidate_ids), 4), dtype=np.float32)
    pair[:, :, 0] = md_rel[:, None]
    pair[:, :, 1] = rel_idx[None, :]
    pair[:, :, 2] = rel_tvt[None, :]
    pair[:, :, 3] = rel_tvt[None, :] / np.maximum(np.abs(md_rel[:, None]), 1e-3)
    pair = np.nan_to_num(pair, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if not int(use_anchor_relative_features):
        # Remove explicit anchor-relative coordinates that make "stay near
        # anchor" the easiest representational shortcut.
        row_feat[:, 0] = 0.0
        cand_feat[:, 0:2] = 0.0
        pair[:, :, :] = 0.0

    return {
        "well": well,
        "row_id": h_row[pos].astype(np.int64),
        "MD": md,
        "row_feat": row_feat,
        "cand_feat": cand_feat,
        "pair_feat": pair,
        "candidate_ids": candidate_ids.astype(np.int64),
        "candidate_valid": candidate_valid.astype(np.bool_),
        "candidate_mid": cand_mid,
        "target_local": target_local_safe,
        "target_abs": true_abs,
        "covered_mask": covered.astype(np.bool_),
        "TVT_true": tvt_true,
        "TVT_interval_mid_oracle": interval_mid_oracle,
        "interval_alpha_true": alpha[pos].astype(np.float32),
        "anchor_interval": anchor_interval,
        "anchor_tvt": float(anchor["anchor_tvt"]),
        "anchor_md": float(h_md[int(anchor["anchor_pos"])]),
        "candidate_mode": mode,
        "coverage": float(np.mean(covered)) if len(covered) else float("nan"),
    }


class IntervalPathDataset(Dataset):
    def __init__(self, paths: list[Path], cfg: CFG):
        self.paths = paths
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        case = build_case(
            self.paths[idx],
            self.cfg.radius,
            self.cfg.use_anchor_relative_features,
            self.cfg.candidate_mode,
        )
        return {
            "well": case["well"],
            "row_id": torch_array(case["row_id"], torch.long),
            "MD": torch_array(case["MD"], torch.float32),
            "row_feat": torch_array(case["row_feat"], torch.float32),
            "cand_feat": torch_array(case["cand_feat"], torch.float32),
            "pair_feat": torch_array(case["pair_feat"], torch.float32),
            "candidate_ids": torch_array(case["candidate_ids"], torch.long),
            "candidate_valid": torch_array(case["candidate_valid"], torch.bool),
            "candidate_mid": torch_array(case["candidate_mid"], torch.float32),
            "target_local": torch_array(case["target_local"], torch.long),
            "target_abs": torch_array(case["target_abs"], torch.long),
            "covered_mask": torch_array(case["covered_mask"], torch.bool),
            "TVT_true": torch_array(case["TVT_true"], torch.float32),
            "TVT_interval_mid_oracle": torch_array(case["TVT_interval_mid_oracle"], torch.float32),
            "interval_alpha_true": torch_array(case["interval_alpha_true"], torch.float32),
            "anchor_interval": torch.tensor(case["anchor_interval"]).long(),
            "anchor_tvt": torch.tensor(case["anchor_tvt"]).float(),
            "anchor_md": torch.tensor(case["anchor_md"]).float(),
            "coverage": torch.tensor(case["coverage"]).float(),
        }


def single_well_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if len(batch) != 1:
        raise ValueError("This prototype uses batch_size=1 because wells have variable sequence lengths.")
    item = batch[0]
    out: dict[str, Any] = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.unsqueeze(0)
        else:
            out[key] = [value]
    return out


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        y = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x + y)


class HorizontalEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.blocks = nn.ModuleList([ResidualConvBlock(hidden, d, dropout) for d in [1, 2, 4, 8]])
        self.out = nn.Linear(hidden, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return F.normalize(self.out(h), dim=-1)


class IntervalPathModel(nn.Module):
    def __init__(self, row_dim: int, cand_dim: int, pair_dim: int, cfg: CFG):
        super().__init__()
        self.h_enc = HorizontalEncoder(row_dim, cfg.hidden, cfg.emb_dim, cfg.dropout)
        self.t_enc = nn.Sequential(
            nn.Linear(cand_dim, cfg.hidden),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.emb_dim),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, cfg.hidden // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden // 2, 1),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(cfg.emb_dim, cfg.hidden // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden // 2, 1),
        )
        self.scale = math.sqrt(float(cfg.emb_dim))

    def forward(
        self,
        row_feat: torch.Tensor,
        cand_feat: torch.Tensor,
        pair_feat: torch.Tensor,
        candidate_valid: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.h_enc(row_feat)
        t = F.normalize(self.t_enc(cand_feat), dim=-1)
        logits = torch.matmul(h, t.transpose(1, 2)) / self.scale
        logits = logits + self.pair_mlp(pair_feat).squeeze(-1)
        logits = logits.masked_fill(~candidate_valid[:, None, :], -1e9)
        if return_aux:
            return logits, self.delta_head(h).squeeze(-1)
        return logits


def soft_interval_ce(
    logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_valid: torch.Tensor,
    target_abs: torch.Tensor,
    covered_mask: torch.Tensor,
    sigma: float,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    dist = candidate_ids[:, None, :].float() - target_abs[:, :, None].float()
    target = torch.exp(-0.5 * (dist / float(sigma)) ** 2)
    target = target * candidate_valid[:, None, :].float()
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    per = -(target * logp).sum(dim=-1)
    mask = covered_mask.float()
    weight = torch.ones_like(per) if sample_weight is None else sample_weight.to(per.device).float()
    weight = torch.where(covered_mask, weight, torch.zeros_like(weight))
    return (per * weight * mask).sum() / (weight * mask).sum().clamp_min(1.0)


def anchor_distance_weight(target_abs: torch.Tensor, anchor_interval: torch.Tensor, covered_mask: torch.Tensor, cfg: CFG) -> torch.Tensor:
    if cfg.emission_far_weight_alpha <= 0:
        return torch.ones_like(target_abs, dtype=torch.float32)
    delta = torch.abs(target_abs.float() - anchor_interval[:, None].float())
    scale = max(float(cfg.emission_far_weight_scale), 1e-6)
    weight = 1.0 + float(cfg.emission_far_weight_alpha) * (delta / scale)
    if cfg.emission_far_weight_max > 0:
        weight = torch.clamp(weight, max=float(cfg.emission_far_weight_max))
    return torch.where(covered_mask, weight, torch.ones_like(weight))


def expected_tvt(logits: torch.Tensor, candidate_mid: torch.Tensor) -> torch.Tensor:
    prob = torch.softmax(logits, dim=-1)
    return (prob * candidate_mid[:, None, :]).sum(dim=-1)


def rmse(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(p)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))


def mae(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(p)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.mean(np.abs(p[m] - y[m])))


def _viterbi_band_reference(
    logits: np.ndarray,
    candidate_ids: np.ndarray,
    candidate_valid: np.ndarray,
    anchor_interval: int,
    transition_penalty: float,
    max_step: int,
    initial_anchor_penalty: float | None = None,
) -> np.ndarray:
    scores = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    valid = np.asarray(candidate_valid, dtype=bool)
    t_len, k_len = scores.shape
    neg = -1e30
    init_penalty = float(transition_penalty if initial_anchor_penalty is None else initial_anchor_penalty)
    dp = np.where(valid, scores[0] - init_penalty * np.abs(ids - int(anchor_interval)), neg)
    back = np.full((t_len, k_len), -1, dtype=np.int16)
    for i in range(1, t_len):
        new = np.full(k_len, neg, dtype=np.float64)
        for j in range(k_len):
            if not valid[j]:
                continue
            lo = max(0, j - int(max_step))
            hi = min(k_len, j + int(max_step) + 1)
            prev_idx = np.arange(lo, hi)
            trans = float(transition_penalty) * np.abs(ids[prev_idx] - ids[j])
            vals = dp[prev_idx] - trans
            best_local = int(np.argmax(vals))
            best_prev = int(prev_idx[best_local])
            new[j] = scores[i, j] + vals[best_local]
            back[i, j] = best_prev
        dp = new
    path = np.full(t_len, -1, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for i in range(t_len - 1, 0, -1):
        path[i - 1] = int(back[i, path[i]])
        if path[i - 1] < 0:
            path[i - 1] = path[i]
    return path


def viterbi_band(
    logits: np.ndarray,
    candidate_ids: np.ndarray,
    candidate_valid: np.ndarray,
    anchor_interval: int,
    transition_penalty: float,
    max_step: int,
    initial_anchor_penalty: float | None = None,
) -> np.ndarray:
    """Decode a local-band Viterbi path.

    The candidate window built by this experiment is consecutive in native
    interval id, so the transition cost only depends on the offset inside the
    candidate vector.  This implementation keeps the same objective as the
    reference decoder but removes the Python loop over candidates.
    """
    scores = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    valid = np.asarray(candidate_valid, dtype=bool)
    if scores.ndim != 2:
        raise ValueError(f"expected logits [T,K], got shape={scores.shape}")
    t_len, k_len = scores.shape
    if t_len == 0 or k_len == 0:
        return np.zeros(t_len, dtype=np.int64)
    if len(ids) != k_len or len(valid) != k_len:
        raise ValueError("candidate ids/valid length must match logits K")
    if k_len > 1 and not np.all(np.diff(ids) == 1):
        return _viterbi_band_reference(scores, ids, valid, anchor_interval, transition_penalty, max_step, initial_anchor_penalty)

    neg = -1e30
    max_step = min(max(int(max_step), 0), max(k_len - 1, 0))
    init_penalty = float(transition_penalty if initial_anchor_penalty is None else initial_anchor_penalty)
    dp = np.where(valid, scores[0] - init_penalty * np.abs(ids - int(anchor_interval)), neg)
    back_dtype = np.int16 if k_len <= np.iinfo(np.int16).max else np.int32
    back = np.full((t_len, k_len), -1, dtype=back_dtype)

    offsets = np.arange(-max_step, max_step + 1, dtype=np.int64)
    cols = np.arange(k_len, dtype=np.int64)
    prev_idx = cols[None, :] + offsets[:, None]
    transition_ok = (prev_idx >= 0) & (prev_idx < k_len)
    prev_idx_clip = np.clip(prev_idx, 0, k_len - 1)
    penalty = float(transition_penalty) * np.abs(offsets).astype(np.float64)

    for i in range(1, t_len):
        vals = dp[prev_idx_clip] - penalty[:, None]
        vals = np.where(transition_ok, vals, neg)
        best_band = np.argmax(vals, axis=0)
        best_vals = vals[best_band, cols]
        best_prev = prev_idx[best_band, cols]
        new = scores[i] + best_vals
        reachable = valid & (best_vals > neg / 2)
        dp = np.where(reachable, new, neg)
        back[i] = np.where(reachable, best_prev, -1).astype(back_dtype)

    path = np.full(t_len, -1, dtype=np.int64)
    last = int(np.argmax(dp))
    if dp[last] <= neg / 2:
        masked = np.where(valid[None, :], scores, neg)
        return np.argmax(masked, axis=1).astype(np.int64)
    path[-1] = last
    for i in range(t_len - 1, 0, -1):
        prev = int(back[i, path[i]])
        path[i - 1] = prev if prev >= 0 else path[i]
    return path


def _viterbi_l1_reference(
    logits: np.ndarray,
    candidate_ids: np.ndarray,
    candidate_valid: np.ndarray,
    anchor_interval: int,
    transition_penalty: float,
    initial_anchor_penalty: float | None = None,
) -> np.ndarray:
    """Reference unbanded L1 Viterbi in O(T*K*K), for tests and fallbacks."""
    scores = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    valid = np.asarray(candidate_valid, dtype=bool)
    if scores.ndim != 2:
        raise ValueError(f"expected logits [T,K], got shape={scores.shape}")
    t_len, k_len = scores.shape
    if t_len == 0 or k_len == 0:
        return np.zeros(t_len, dtype=np.int64)
    neg = -1e30
    init_penalty = float(transition_penalty if initial_anchor_penalty is None else initial_anchor_penalty)
    dp = np.where(valid, scores[0] - init_penalty * np.abs(ids - int(anchor_interval)), neg)
    back_dtype = np.int16 if k_len <= np.iinfo(np.int16).max else np.int32
    back = np.full((t_len, k_len), -1, dtype=back_dtype)
    for i in range(1, t_len):
        new = np.full(k_len, neg, dtype=np.float64)
        for j in range(k_len):
            if not valid[j]:
                continue
            vals = dp - float(transition_penalty) * np.abs(ids - ids[j])
            best_prev = int(np.argmax(vals))
            new[j] = scores[i, j] + vals[best_prev]
            back[i, j] = best_prev
        dp = new
    path = np.full(t_len, -1, dtype=np.int64)
    last = int(np.argmax(dp))
    if dp[last] <= neg / 2:
        masked = np.where(valid[None, :], scores, neg)
        return np.argmax(masked, axis=1).astype(np.int64)
    path[-1] = last
    for i in range(t_len - 1, 0, -1):
        prev = int(back[i, path[i]])
        path[i - 1] = prev if prev >= 0 else path[i]
    return path


def viterbi_l1(
    logits: np.ndarray,
    candidate_ids: np.ndarray,
    candidate_valid: np.ndarray,
    anchor_interval: int,
    transition_penalty: float,
    initial_anchor_penalty: float | None = None,
) -> np.ndarray:
    """Unbanded Viterbi with finite L1 jump cost in O(T*K).

    Objective:

        sum_i score[i, s_i]
        - transition_penalty * sum_i |candidate_id[s_i] - candidate_id[s_{i-1}]|

    There is no hard max-step. Large jumps remain possible, but must pay a
    linearly increasing cost.  This is the intended diagnostic decoder for the
    hypothesis that hard local transitions are the failure mode.
    """
    scores = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    valid = np.asarray(candidate_valid, dtype=bool)
    if scores.ndim != 2:
        raise ValueError(f"expected logits [T,K], got shape={scores.shape}")
    t_len, k_len = scores.shape
    if t_len == 0 or k_len == 0:
        return np.zeros(t_len, dtype=np.int64)
    if len(ids) != k_len or len(valid) != k_len:
        raise ValueError("candidate ids/valid length must match logits K")
    if k_len > 1 and not np.all(np.diff(ids) >= 0):
        return _viterbi_l1_reference(scores, ids, valid, anchor_interval, transition_penalty, initial_anchor_penalty)

    neg = -1e30
    lam = float(transition_penalty)
    init_penalty = float(transition_penalty if initial_anchor_penalty is None else initial_anchor_penalty)
    coord = ids.astype(np.float64)
    dp = np.where(valid, scores[0] - init_penalty * np.abs(ids - int(anchor_interval)), neg)
    back_dtype = np.int16 if k_len <= np.iinfo(np.int16).max else np.int32
    back = np.full((t_len, k_len), -1, dtype=back_dtype)

    for i in range(1, t_len):
        left_source = dp + lam * coord
        left_val = np.maximum.accumulate(left_source)
        left_arg = np.maximum.accumulate(np.where(left_source == left_val, np.arange(k_len), -1))

        right_source = dp - lam * coord
        right_source_rev = right_source[::-1]
        right_val_rev = np.maximum.accumulate(right_source_rev)
        right_arg_rev = np.maximum.accumulate(np.where(right_source_rev == right_val_rev, np.arange(k_len), -1))
        right_val = right_val_rev[::-1]
        right_arg = (k_len - 1 - right_arg_rev)[::-1]

        left_score = left_val - lam * coord
        right_score = right_val + lam * coord
        use_left = left_score >= right_score
        best_vals = np.where(use_left, left_score, right_score)
        best_prev = np.where(use_left, left_arg, right_arg)
        reachable = valid & (best_vals > neg / 2) & (best_prev >= 0)
        dp = np.where(reachable, scores[i] + best_vals, neg)
        back[i] = np.where(reachable, best_prev, -1).astype(back_dtype)

    path = np.full(t_len, -1, dtype=np.int64)
    last = int(np.argmax(dp))
    if dp[last] <= neg / 2:
        masked = np.where(valid[None, :], scores, neg)
        return np.argmax(masked, axis=1).astype(np.int64)
    path[-1] = last
    for i in range(t_len - 1, 0, -1):
        prev = int(back[i, path[i]])
        path[i - 1] = prev if prev >= 0 else path[i]
    return path


def viterbi_band_torch(
    logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_valid: torch.Tensor,
    anchor_interval: int,
    transition_penalty: float,
    max_step: int,
    initial_anchor_penalty: float | None = None,
) -> torch.Tensor:
    """Torch/GPU equivalent of :func:`viterbi_band` for consecutive candidates."""
    scores = logits.to(dtype=torch.float32)
    ids = candidate_ids.to(device=scores.device, dtype=torch.long)
    valid = candidate_valid.to(device=scores.device, dtype=torch.bool)
    if scores.ndim != 2:
        raise ValueError(f"expected logits [T,K], got shape={tuple(scores.shape)}")
    t_len, k_len = scores.shape
    if t_len == 0 or k_len == 0:
        return torch.empty(t_len, dtype=torch.long, device=scores.device)
    if ids.numel() != k_len or valid.numel() != k_len:
        raise ValueError("candidate ids/valid length must match logits K")
    if k_len > 1 and not bool(torch.all(torch.diff(ids) == 1).detach().cpu()):
        path = viterbi_band(
            tensor_numpy(scores),
            tensor_numpy(ids),
            tensor_numpy(valid).astype(bool),
            anchor_interval,
            transition_penalty,
            max_step,
            initial_anchor_penalty,
        )
        return torch_array(path, torch.long).to(scores.device)

    neg = torch.tensor(-1e20, dtype=scores.dtype, device=scores.device)
    max_step = min(max(int(max_step), 0), max(k_len - 1, 0))
    anchor = torch.tensor(int(anchor_interval), dtype=torch.long, device=scores.device)
    init_penalty = float(transition_penalty if initial_anchor_penalty is None else initial_anchor_penalty)
    dp = scores[0] - init_penalty * torch.abs(ids - anchor).to(scores.dtype)
    dp = torch.where(valid, dp, neg)
    back = torch.full((t_len, k_len), -1, dtype=torch.int32, device=scores.device)

    offsets = torch.arange(-max_step, max_step + 1, dtype=torch.long, device=scores.device)
    cols = torch.arange(k_len, dtype=torch.long, device=scores.device)
    prev_idx = cols.unsqueeze(0) + offsets.unsqueeze(1)
    transition_ok = (prev_idx >= 0) & (prev_idx < k_len)
    prev_idx_clip = prev_idx.clamp(0, k_len - 1)
    penalty = float(transition_penalty) * torch.abs(offsets).to(scores.dtype)

    for i in range(1, t_len):
        vals = dp[prev_idx_clip] - penalty[:, None]
        vals = vals.masked_fill(~transition_ok, float(neg.item()))
        best_vals, best_band = torch.max(vals, dim=0)
        best_prev = prev_idx.gather(0, best_band.unsqueeze(0)).squeeze(0)
        reachable = valid & (best_vals > neg / 2)
        dp = torch.where(reachable, scores[i] + best_vals, neg)
        back[i] = torch.where(reachable, best_prev.to(torch.int32), torch.full_like(best_prev, -1, dtype=torch.int32))

    last = int(torch.argmax(dp).detach().cpu())
    if float(dp[last].detach().cpu()) <= float((neg / 2).detach().cpu()):
        masked = scores.masked_fill(~valid[None, :], float(neg.item()))
        return torch.argmax(masked, dim=1).to(torch.long)

    path = torch.full((t_len,), -1, dtype=torch.long, device=scores.device)
    path[-1] = last
    for i in range(t_len - 1, 0, -1):
        prev = int(back[i, path[i]].detach().cpu())
        path[i - 1] = prev if prev >= 0 else path[i]
    return path


def viterbi_l1_torch(
    logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_valid: torch.Tensor,
    anchor_interval: int,
    transition_penalty: float,
    initial_anchor_penalty: float | None = None,
) -> torch.Tensor:
    """Unbanded Viterbi with L1 transition cost in O(T*K).

    This changes the objective when ``viterbi_max_step`` was intended as a hard
    constraint.  It is useful as an experimental decoder when large jumps should
    remain possible but linearly penalized.
    """
    scores = logits.to(dtype=torch.float32)
    ids = candidate_ids.to(device=scores.device, dtype=torch.long)
    valid = candidate_valid.to(device=scores.device, dtype=torch.bool)
    if scores.ndim != 2:
        raise ValueError(f"expected logits [T,K], got shape={tuple(scores.shape)}")
    t_len, k_len = scores.shape
    if t_len == 0 or k_len == 0:
        return torch.empty(t_len, dtype=torch.long, device=scores.device)
    if ids.numel() != k_len or valid.numel() != k_len:
        raise ValueError("candidate ids/valid length must match logits K")

    neg = torch.tensor(-1e20, dtype=scores.dtype, device=scores.device)
    anchor = torch.tensor(int(anchor_interval), dtype=torch.long, device=scores.device)
    lam = float(transition_penalty)
    init_penalty = float(transition_penalty if initial_anchor_penalty is None else initial_anchor_penalty)
    idx = ids.to(scores.dtype)
    dp = scores[0] - init_penalty * torch.abs(ids - anchor).to(scores.dtype)
    dp = torch.where(valid, dp, neg)
    back = torch.full((t_len, k_len), -1, dtype=torch.int32, device=scores.device)

    for i in range(1, t_len):
        left_val, left_arg = torch.cummax(dp + lam * idx, dim=0)
        right_rev_val, right_rev_arg = torch.cummax(torch.flip(dp - lam * idx, dims=[0]), dim=0)
        right_val = torch.flip(right_rev_val, dims=[0])
        right_arg = (k_len - 1) - torch.flip(right_rev_arg, dims=[0])

        left_score = left_val - lam * idx
        right_score = right_val + lam * idx
        use_left = left_score >= right_score
        best_vals = torch.where(use_left, left_score, right_score)
        best_prev = torch.where(use_left, left_arg, right_arg)

        reachable = valid & (best_vals > neg / 2)
        dp = torch.where(reachable, scores[i] + best_vals, neg)
        back[i] = torch.where(reachable, best_prev.to(torch.int32), torch.full_like(best_prev, -1, dtype=torch.int32))

    last = int(torch.argmax(dp).detach().cpu())
    if float(dp[last].detach().cpu()) <= float((neg / 2).detach().cpu()):
        masked = scores.masked_fill(~valid[None, :], float(neg.item()))
        return torch.argmax(masked, dim=1).to(torch.long)

    path = torch.full((t_len,), -1, dtype=torch.long, device=scores.device)
    path[-1] = last
    for i in range(t_len - 1, 0, -1):
        prev = int(back[i, path[i]].detach().cpu())
        path[i - 1] = prev if prev >= 0 else path[i]
    return path


def decode_viterbi_path(
    logits_t: torch.Tensor,
    candidate_ids_t: torch.Tensor,
    candidate_valid_t: torch.Tensor,
    anchor_interval: int,
    cfg: CFG,
) -> np.ndarray:
    backend = str(cfg.viterbi_backend).lower().replace("_", "-")
    if backend == "auto":
        backend = "torch-band" if logits_t.is_cuda else "numpy-band"
    if backend in {"torch-band", "gpu-band"}:
        path = viterbi_band_torch(
            logits_t,
            candidate_ids_t,
            candidate_valid_t,
            anchor_interval,
            cfg.transition_penalty,
            cfg.viterbi_max_step,
            cfg.initial_anchor_penalty,
        )
        return tensor_numpy(path).astype(np.int64)
    if backend in {"torch-l1", "gpu-l1", "l1"}:
        path = viterbi_l1_torch(
            logits_t,
            candidate_ids_t,
            candidate_valid_t,
            anchor_interval,
            cfg.transition_penalty,
            cfg.initial_anchor_penalty,
        )
        return tensor_numpy(path).astype(np.int64)
    if backend in {"numpy-l1", "cpu-l1"}:
        return viterbi_l1(
            tensor_numpy(logits_t),
            tensor_numpy(candidate_ids_t),
            tensor_numpy(candidate_valid_t).astype(bool),
            anchor_interval,
            cfg.transition_penalty,
            cfg.initial_anchor_penalty,
        )
    if backend not in {"numpy-band", "cpu-band", "band"}:
        raise ValueError(f"unknown viterbi_backend={cfg.viterbi_backend!r}")
    return viterbi_band(
        tensor_numpy(logits_t),
        tensor_numpy(candidate_ids_t),
        tensor_numpy(candidate_valid_t).astype(bool),
        anchor_interval,
        cfg.transition_penalty,
        cfg.viterbi_max_step,
        cfg.initial_anchor_penalty,
    )


def interval_accuracy(pred_abs: np.ndarray, true_abs: np.ndarray, mask: np.ndarray, tol: int) -> float:
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return float("nan")
    return float(np.mean(np.abs(pred_abs[m] - true_abs[m]) <= int(tol)))


def train_one_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer, device: torch.device, cfg: CFG, epoch: int) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "ce": 0.0, "delta_loss": 0.0, "delta_mae": 0.0, "far_weight": 0.0, "rmse_expected": 0.0, "coverage": 0.0}
    n = 0
    t0 = time.perf_counter()
    for b, batch in enumerate(loader, start=1):
        row = batch["row_feat"].to(device)
        cand = batch["cand_feat"].to(device)
        pair = batch["pair_feat"].to(device)
        if cfg.anchor_feature_dropout > 0 and float(torch.rand((), device=device).detach().cpu()) < float(cfg.anchor_feature_dropout):
            row = row.clone()
            cand = cand.clone()
            pair = pair.clone()
            row[..., 0] = 0.0
            cand[..., 0:2] = 0.0
            pair[...] = 0.0
        cvalid = batch["candidate_valid"].to(device)
        cids = batch["candidate_ids"].to(device)
        target_abs = batch["target_abs"].to(device)
        covered = batch["covered_mask"].to(device)
        cmid = batch["candidate_mid"].to(device)
        true_tvt = batch["TVT_true"].to(device)
        anchor_interval = batch["anchor_interval"].to(device)
        logits, pred_delta = model(row, cand, pair, cvalid, return_aux=True)
        far_weight = anchor_distance_weight(target_abs, anchor_interval, covered, cfg)
        ce = soft_interval_ce(logits, cids, cvalid, target_abs, covered, cfg.soft_sigma_intervals, sample_weight=far_weight)
        pred = expected_tvt(logits, cmid)
        tvt_aux = F.smooth_l1_loss(pred[covered], true_tvt[covered]) if torch.any(covered) else ce * 0.0
        delta_target = target_abs.float() - anchor_interval[:, None].float()
        if torch.any(covered):
            delta_loss = F.smooth_l1_loss(pred_delta[covered], delta_target[covered], beta=float(cfg.delta_aux_beta))
            delta_mae_t = torch.mean(torch.abs(pred_delta[covered] - delta_target[covered]))
        else:
            delta_loss = ce * 0.0
            delta_mae_t = ce * 0.0
        loss = ce + 0.02 * tvt_aux + float(cfg.delta_aux_weight) * delta_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        with torch.no_grad():
            err = pred[covered] - true_tvt[covered]
            rmse_batch = torch.sqrt(torch.mean(err * err)).item() if err.numel() else float("nan")
        totals["loss"] += float(loss.detach().cpu())
        totals["ce"] += float(ce.detach().cpu())
        totals["delta_loss"] += float(delta_loss.detach().cpu())
        totals["delta_mae"] += float(delta_mae_t.detach().cpu())
        totals["far_weight"] += float(far_weight[covered].mean().detach().cpu()) if torch.any(covered) else 1.0
        totals["rmse_expected"] += float(rmse_batch)
        totals["coverage"] += float(covered.float().mean().detach().cpu())
        n += 1
        if cfg.log_every and (b == 1 or b % cfg.log_every == 0):
            print(
                f"[v28] ep={epoch:03d} batch={b}/{len(loader)} "
                f"loss={totals['loss']/n:.4f} ce={totals['ce']/n:.4f} "
                f"dmae={totals['delta_mae']/n:.2f} w={totals['far_weight']/n:.2f} "
                f"rmse_exp={totals['rmse_expected']/n:.2f} cov={totals['coverage']/n:.3f} "
                f"sec={time.perf_counter()-t0:.1f}",
                flush=True,
            )
        if cfg.max_train_batches and b >= cfg.max_train_batches:
            break
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    model.eval()
    pred_parts: list[pd.DataFrame] = []
    well_rows: list[dict[str, Any]] = []
    for i, batch in enumerate(loader):
        if cfg.max_val_wells and i >= cfg.max_val_wells:
            break
        row = batch["row_feat"].to(device)
        cand = batch["cand_feat"].to(device)
        pair = batch["pair_feat"].to(device)
        cvalid = batch["candidate_valid"].to(device)
        logits_t = model(row, cand, pair, cvalid)
        prob_t = torch.softmax(logits_t, dim=-1)
        cmid_t = batch["candidate_mid"].to(device)
        cids_t = batch["candidate_ids"].to(device)
        logits_np = tensor_numpy(logits_t[0])
        prob_np = tensor_numpy(prob_t[0])
        candidate_mid = tensor_numpy(batch["candidate_mid"][0])
        candidate_ids = tensor_numpy(batch["candidate_ids"][0])
        pred_expected = tensor_numpy((prob_t * cmid_t[:, None, :]).sum(dim=-1)[0])
        top_local = tensor_numpy(prob_t[0].argmax(dim=-1)).astype(np.int64)
        pred_top = candidate_mid[top_local]
        pred_top_abs = candidate_ids[top_local]
        anchor_interval = int(batch["anchor_interval"][0].item())
        anchor_tvt = float(batch["anchor_tvt"][0].item())
        anchor_local_arr = np.flatnonzero(candidate_ids == anchor_interval)
        anchor_mid_value = float(candidate_mid[int(anchor_local_arr[0])]) if len(anchor_local_arr) else anchor_tvt
        path_local = decode_viterbi_path(
            logits_t[0],
            cids_t[0],
            cvalid[0],
            anchor_interval,
            cfg,
        )
        pred_path = candidate_mid[path_local]
        pred_path_abs = candidate_ids[path_local]
        true = tensor_numpy(batch["TVT_true"][0])
        true_abs = tensor_numpy(batch["target_abs"][0]).astype(np.int64)
        covered = tensor_numpy(batch["covered_mask"][0]).astype(bool)
        oracle = tensor_numpy(batch["TVT_interval_mid_oracle"][0])
        well = batch["well"][0]
        target_local = np.searchsorted(candidate_ids, true_abs)
        target_ok = covered & (target_local >= 0) & (target_local < len(candidate_ids))
        if np.any(target_ok):
            target_ok = target_ok & (candidate_ids[np.clip(target_local, 0, len(candidate_ids) - 1)] == true_abs)
        ok_pos = np.flatnonzero(target_ok)
        if len(ok_pos):
            tl = target_local[ok_pos]
            prob_true = prob_np[ok_pos, tl]
            prob_anchor = prob_np[ok_pos, int(anchor_local_arr[0])] if len(anchor_local_arr) else np.full(len(ok_pos), np.nan)
            rank_true = 1 + np.sum(logits_np[ok_pos] > logits_np[ok_pos, tl][:, None], axis=1)
            mass_true_pm2 = np.asarray([prob_np[p, np.abs(candidate_ids - true_abs[p]) <= 2].sum() for p in ok_pos], dtype=float)
            mass_anchor_pm2 = prob_np[ok_pos][:, np.abs(candidate_ids - anchor_interval) <= 2].sum(axis=1)
        else:
            prob_true = prob_anchor = rank_true = mass_true_pm2 = mass_anchor_pm2 = np.asarray([], dtype=float)
        met = {
            "well": well,
            "n_eval": int(len(true)),
            "coverage": float(np.mean(covered)),
            "rmse_expected": rmse(true, pred_expected, covered),
            "rmse_top": rmse(true, pred_top, covered),
            "rmse_path": rmse(true, pred_path, covered),
            "rmse_anchor": rmse(true, np.full_like(true, anchor_tvt, dtype=float), covered),
            "rmse_anchor_mid": rmse(true, np.full_like(true, anchor_mid_value, dtype=float), covered),
            "rmse_interval_mid_oracle": rmse(true, oracle, covered),
            "mae_path": mae(true, pred_path, covered),
            "top_interval_acc0": interval_accuracy(pred_top_abs, true_abs, covered, 0),
            "top_interval_acc1": interval_accuracy(pred_top_abs, true_abs, covered, 1),
            "path_interval_acc0": interval_accuracy(pred_path_abs, true_abs, covered, 0),
            "path_interval_acc1": interval_accuracy(pred_path_abs, true_abs, covered, 1),
            "path_abs_interval_error_mean": float(np.mean(np.abs(pred_path_abs[covered] - true_abs[covered]))) if np.any(covered) else float("nan"),
            "path_jump_rate_gt1": float(np.mean(np.abs(np.diff(pred_path_abs)) > 1)) if len(pred_path_abs) > 1 else 0.0,
            "true_jump_rate_gt1": float(np.mean(np.abs(np.diff(true_abs)) > 1)) if len(true_abs) > 1 else 0.0,
            "prob_true_mean": float(np.mean(prob_true)) if len(prob_true) else float("nan"),
            "prob_anchor_mean": float(np.mean(prob_anchor)) if len(prob_anchor) else float("nan"),
            "rank_true_median": float(np.median(rank_true)) if len(rank_true) else float("nan"),
            "mass_true_pm2_mean": float(np.mean(mass_true_pm2)) if len(mass_true_pm2) else float("nan"),
            "mass_anchor_pm2_mean": float(np.mean(mass_anchor_pm2)) if len(mass_anchor_pm2) else float("nan"),
        }
        well_rows.append(met)
        pred_parts.append(
            pd.DataFrame(
                {
                    "well": well,
                    "row_id": tensor_numpy(batch["row_id"][0]),
                    "MD": tensor_numpy(batch["MD"][0]),
                    "TVT_true": true,
                    "true_interval": true_abs,
                    "covered": covered.astype(int),
                    "TVT_pred_expected": pred_expected,
                    "TVT_pred_top": pred_top,
                    "TVT_pred_path": pred_path,
                    "TVT_anchor": np.full_like(true, anchor_tvt, dtype=float),
                    "TVT_anchor_mid": np.full_like(true, anchor_mid_value, dtype=float),
                    "pred_top_interval": pred_top_abs,
                    "pred_path_interval": pred_path_abs,
                    "anchor_interval": np.full_like(true_abs, anchor_interval),
                    "abs_true_minus_anchor_interval": np.abs(true_abs - anchor_interval),
                    "TVT_interval_mid_oracle": oracle,
                }
            )
        )
    pred = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    per_well = pd.DataFrame(well_rows)
    metrics: dict[str, float] = {}
    if not per_well.empty:
        for col in per_well.columns:
            if col == "well":
                continue
            vals = per_well[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                metrics[f"mean_{col}"] = float(np.mean(vals))
                metrics[f"median_{col}"] = float(np.median(vals))
    if not pred.empty:
        m = pred["covered"].to_numpy(dtype=bool)
        y = pred["TVT_true"].to_numpy(dtype=float)
        for col in ["TVT_pred_expected", "TVT_pred_top", "TVT_pred_path", "TVT_interval_mid_oracle"]:
            metrics[f"line_rmse_{col}"] = rmse(y, pred[col].to_numpy(dtype=float), m)
        for col in ["TVT_anchor", "TVT_anchor_mid"]:
            metrics[f"line_rmse_{col}"] = rmse(y, pred[col].to_numpy(dtype=float), m)
        dist = pred["abs_true_minus_anchor_interval"].to_numpy(dtype=float)
        buckets = [
            ("le5", dist <= 5),
            ("gt5_le20", (dist > 5) & (dist <= 20)),
            ("gt20_le50", (dist > 20) & (dist <= 50)),
            ("gt50_le100", (dist > 50) & (dist <= 100)),
            ("gt100", dist > 100),
        ]
        for name, bm in buckets:
            bucket_mask = m & bm
            metrics[f"line_count_anchor_dist_{name}"] = int(bucket_mask.sum())
            if int(bucket_mask.sum()) == 0:
                continue
            for col in ["TVT_pred_expected", "TVT_pred_top", "TVT_pred_path", "TVT_anchor", "TVT_anchor_mid"]:
                metrics[f"line_rmse_{col}_anchor_dist_{name}"] = rmse(y, pred[col].to_numpy(dtype=float), bucket_mask)
    return metrics, pred, per_well


def make_loaders(train_paths: list[Path], val_paths: list[Path], cfg: CFG) -> tuple[IntervalPathDataset, IntervalPathDataset, DataLoader, DataLoader]:
    train_ds = IntervalPathDataset(train_paths, cfg)
    val_ds = IntervalPathDataset(val_paths, cfg)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=cfg.num_workers, collate_fn=single_well_collate)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=single_well_collate)
    return train_ds, val_ds, train_loader, val_loader


def run_fold(fold: int, train_paths: list[Path], val_paths: list[Path], cfg: CFG, device: torch.device, out_root: Path) -> dict[str, float]:
    fold_dir = out_root / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, train_loader, val_loader = make_loaders(train_paths, val_paths, cfg)
    sample = train_ds[0]
    model = IntervalPathModel(sample["row_feat"].shape[-1], sample["cand_feat"].shape[-1], sample["pair_feat"].shape[-1], cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = float("inf")
    best_payload: tuple[dict[str, float], pd.DataFrame, pd.DataFrame] | None = None
    print(
        f"[v28] fold={fold} train={len(train_ds)} val={len(val_ds)} mode={cfg.candidate_mode} "
        f"radius={cfg.radius} K={sample['candidate_ids'].shape[-1]} device={device}",
        flush=True,
    )
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, opt, device, cfg, epoch)
        should_eval = cfg.eval_every <= 1 or epoch % int(cfg.eval_every) == 0 or epoch == cfg.epochs
        metrics: dict[str, float] = {}
        if should_eval:
            metrics, pred, per_well = evaluate(model, val_loader, device, cfg)
            score = float(metrics.get("mean_rmse_path", float("inf")))
            if score < best:
                best = score
                best_payload = (metrics, pred.copy(), per_well.copy())
                torch.save(model.state_dict(), fold_dir / "model_best.pt")
        rec = {"fold": fold, "epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, **metrics, "best": best, "sec": time.perf_counter() - t0}
        with open(fold_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if should_eval:
            print(
                f"[v28] fold={fold} ep={epoch:03d}/{cfg.epochs} loss={tr['loss']:.4f} "
                f"path={metrics.get('mean_rmse_path', float('nan')):.2f} "
                f"top={metrics.get('mean_rmse_top', float('nan')):.2f} "
                f"exp={metrics.get('mean_rmse_expected', float('nan')):.2f} "
                f"anchor={metrics.get('mean_rmse_anchor', float('nan')):.2f} "
                f"oracle={metrics.get('mean_rmse_interval_mid_oracle', float('nan')):.3f} "
                f"cov={metrics.get('mean_coverage', float('nan')):.3f} "
                f"acc1={metrics.get('mean_path_interval_acc1', float('nan')):.3f} "
                f"rank={metrics.get('mean_rank_true_median', float('nan')):.1f} "
                f"ptrue={metrics.get('mean_prob_true_mean', float('nan')):.4f} "
                f"best={best:.2f} sec={rec['sec']:.1f}",
                flush=True,
            )
        else:
            print(
                f"[v28] fold={fold} ep={epoch:03d}/{cfg.epochs} loss={tr['loss']:.4f} "
                f"train_exp={tr['rmse_expected']:.2f} eval=skipped "
                f"best={best:.2f} sec={rec['sec']:.1f}",
                flush=True,
            )
    if best_payload is None:
        best_payload = evaluate(model, val_loader, device, cfg)
    metrics, pred, per_well = best_payload
    pred["fold"] = fold
    per_well["fold"] = fold
    pred.to_csv(fold_dir / "oof_predictions.csv", index=False)
    per_well.to_csv(fold_dir / "per_well_metrics.csv", index=False)
    (fold_dir / "best_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"fold": fold, **metrics}


def run_self_tests() -> None:
    axis = np.asarray([0.0, 1.0, 2.0])
    idx, inside, alpha = locate_interval_idx(np.asarray([0.0, 0.5, 1.0, 2.0, -1.0, 3.0]), axis)
    assert idx.tolist()[:4] == [0, 0, 1, 1], (idx, inside, alpha)
    assert inside.tolist() == [True, True, True, True, False, False], inside
    assert np.allclose(alpha[:4], [0.0, 0.5, 0.0, 1.0]), alpha

    tvt_input = np.asarray([10.0, 11.0, np.nan, np.nan])
    eval_mask = np.asarray([False, False, True, True])
    anchor = find_anchor(tvt_input, eval_mask, np.asarray([9.0, 10.5, 11.5, 12.5]))
    assert anchor["ok"] and anchor["anchor_interval"] == 1, anchor

    logits = np.full((5, 7), -5.0, dtype=np.float32)
    truth = np.asarray([2, 3, 3, 4, 5])
    for i, j in enumerate(truth):
        logits[i, j] = 5.0
    path = viterbi_band(logits, np.arange(7), np.ones(7, dtype=bool), 2, transition_penalty=0.5, max_step=2)
    assert np.array_equal(path, truth), (path, truth)
    path_t = tensor_numpy(
        viterbi_band_torch(
            torch_array(logits, torch.float32),
            torch_array(np.arange(7), torch.long),
            torch_array(np.ones(7, dtype=bool), torch.bool),
            2,
            transition_penalty=0.5,
            max_step=2,
        )
    )
    assert np.array_equal(path_t, truth), (path_t, truth)

    rng = np.random.default_rng(123)
    for t_len in [1, 3, 19]:
        for k_len in [5, 17, 33]:
            for max_step in [0, 1, 4, 32]:
                logits = rng.normal(size=(t_len, k_len)).astype(np.float32)
                valid = rng.random(k_len) > 0.15
                valid[0] = True
                valid[-1] = True
                ids = np.arange(100, 100 + k_len, dtype=np.int64)
                anchor_interval = int(ids[k_len // 2])
                ref = _viterbi_band_reference(logits, ids, valid, anchor_interval, 0.7, max_step)
                fast = viterbi_band(logits, ids, valid, anchor_interval, 0.7, max_step)
                assert np.array_equal(fast, ref), (t_len, k_len, max_step, fast, ref)
                torch_band = tensor_numpy(
                    viterbi_band_torch(
                        torch_array(logits, torch.float32),
                        torch_array(ids, torch.long),
                        torch_array(valid, torch.bool),
                        anchor_interval,
                        0.7,
                        max_step,
                    )
                )
                assert np.array_equal(torch_band, ref), (t_len, k_len, max_step, torch_band, ref)
                if max_step >= k_len - 1:
                    numpy_l1 = viterbi_l1(logits, ids, valid, anchor_interval, 0.7)
                    assert np.array_equal(numpy_l1, ref), (t_len, k_len, max_step, numpy_l1, ref)
                    torch_l1 = tensor_numpy(
                        viterbi_l1_torch(
                            torch_array(logits, torch.float32),
                            torch_array(ids, torch.long),
                            torch_array(valid, torch.bool),
                            anchor_interval,
                            0.7,
                        )
                    )
                    assert np.array_equal(torch_l1, ref), (t_len, k_len, max_step, torch_l1, ref)

    print("[v28] self-test passed", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in asdict(defaults).items():
        arg = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(arg, action="store_true" if not v else "store_false", default=v)
        else:
            ap.add_argument(arg, type=type(v), default=v)
    return ap


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    if cfg.self_test:
        run_self_tests()
        return
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = load_index(Path(cfg.npz_root), "train")
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]
    folds = parse_folds(cfg.folds, cfg.n_folds)
    device = resolve_device(cfg.device)
    rows: list[dict[str, float]] = []
    print(f"[v28] wells={len(paths)} folds={folds} radius={cfg.radius} epochs={cfg.epochs}", flush=True)
    for fold in folds:
        val_paths = split_fold(paths, fold, cfg.n_folds)
        val_names = {p.stem for p in val_paths}
        train_paths = [p for p in paths if p.stem not in val_names]
        rows.append(run_fold(fold, train_paths, val_paths, cfg, device, out_dir))
    pd.DataFrame(rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    pred_parts = []
    well_parts = []
    for fold in folds:
        fdir = out_dir / f"fold{fold}"
        if (fdir / "oof_predictions.csv").exists():
            pred_parts.append(pd.read_csv(fdir / "oof_predictions.csv"))
        if (fdir / "per_well_metrics.csv").exists():
            well_parts.append(pd.read_csv(fdir / "per_well_metrics.csv"))
    if pred_parts:
        pd.concat(pred_parts, ignore_index=True).to_csv(out_dir / "oof_predictions.csv", index=False)
    if well_parts:
        pd.concat(well_parts, ignore_index=True).to_csv(out_dir / "per_well_metrics.csv", index=False)
    print(f"[v28] done out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
