#!/usr/bin/env python3
"""Article-style triplet segment encoder for GR/typewell matching.

This is intentionally separated from the HiFormer/context-aware experiments.
It implements the core idea described in the automated geosteering paper:

  1. Take a GR interval as an anchor segment.
  2. Generate a positive segment by realistic distortions of the same interval
     (noise, smoothing, amplitude/offset perturbation, mild stretch).
  3. Take a negative segment from a different typewell TVT interval.
  4. Train an encoder with triplet loss so similar intervals are close in latent
     space and different intervals are far.
  5. Use Euclidean latent distance to build a horizontal GR -> typewell TVT
     similarity surface.

No anchor bias, no context-aware term, no HiFormer, no TVT-as-input.  TVT_true is
used only for validation metrics and plots.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    out_dir: Path = Path("outputs/article_triplet_geosteering")
    seed: int = 42
    device: str = "cuda"
    limit_wells: int = 96
    eval_wells: str = ""
    max_eval_wells: int = 6

    segment_ft: float = 32.0
    resample_n: int = 128
    candidate_step_ft: float = 1.0
    min_negative_sep_ft: float = 80.0

    # Article feature 1: coarse-to-fine search.  Coarse search proposes a few
    # broad typewell zones; fine search ranks only candidates inside those zones.
    decode_mode: str = "global"  # global | coarse_to_fine
    coarse_segment_ft: float = 96.0
    coarse_step_ft: float = 4.0
    coarse_topk: int = 8
    fine_radius_ft: float = 80.0

    # Article feature 2: coherent lateral interpretation.  This is a path
    # decoder over the similarity spectrum, analogous to penalizing abrupt dip
    # changes between adjacent geosteering segments.
    use_path_decoder: bool = False
    path_decoder_mode: str = "viterbi"  # viterbi | lookahead
    path_sigma_ft: float = 8.0
    path_weight: float = 0.35
    path_max_jump_ft: float = 40.0
    lookahead_steps: int = 6
    lookahead_sigma_ft: float = 16.0
    lookahead_weight: float = 0.65

    steps: int = 1200
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    margin: float = 0.35
    embed_dim: int = 48
    hidden: int = 192
    dropout: float = 0.05
    log_every: int = 100

    eval_stride_rows: int = 8
    topk: int = 20


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fill_nan_by_axis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).copy()
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros_like(y, dtype=np.float32)
    if ok.sum() == 1:
        y[~ok] = y[ok][0]
        return y.astype(np.float32)
    y[~ok] = np.interp(x[~ok], x[ok], y[ok])
    return y.astype(np.float32)


def normalize_segment(y: np.ndarray) -> np.ndarray:
    """Article-style local scaling: min-max plus centered shape channels."""
    y = np.asarray(y, dtype=np.float32)
    finite = np.isfinite(y)
    if finite.sum() < 3:
        return np.zeros((3, len(y)), dtype=np.float32)
    yy = y.copy()
    yy[~finite] = np.nanmedian(yy[finite])
    lo = float(np.min(yy))
    hi = float(np.max(yy))
    span = hi - lo
    minmax = (yy - lo) / span if span > 1e-6 else np.zeros_like(yy)
    mean = float(np.mean(yy))
    std = float(np.std(yy) + 1e-6)
    z = (yy - mean) / std
    dz = np.gradient(z).astype(np.float32)
    return np.stack([minmax * 2.0 - 1.0, z, dz]).astype(np.float32)


def interp_typewell_segment(tw: pd.DataFrame, center_tvt: float, half_ft: float, n: int) -> np.ndarray:
    tvt = tw["TVT"].to_numpy(float)
    gr = tw["GR"].to_numpy(float)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    if ok.sum() < 3:
        return np.zeros((3, n), dtype=np.float32)
    order = np.argsort(tvt[ok])
    xp = tvt[ok][order]
    fp = gr[ok][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp, fp = xp[keep], fp[keep]
    q = np.linspace(center_tvt - half_ft, center_tvt + half_ft, n)
    y = np.interp(q, xp, fp, left=np.nan, right=np.nan)
    return normalize_segment(y)


def interp_horizontal_segment(h: pd.DataFrame, center_row: int, half_md: float, n: int) -> np.ndarray:
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    center_md = float(md[center_row])
    q = np.linspace(center_md - half_md, center_md + half_md, n)
    y = np.interp(q, md, fill_nan_by_axis(md, gr), left=np.nan, right=np.nan)
    return normalize_segment(y)


def augment_segment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate paper-style positive distortions of the same interval."""
    y = x.copy()
    # Work mostly on all channels consistently through the raw-like first two channels.
    amp = rng.normal(1.0, 0.06)
    offset = rng.normal(0.0, 0.04)
    y[:2] = amp * y[:2] + offset
    if rng.random() < 0.70:
        noise = rng.normal(0.0, rng.uniform(0.015, 0.055), size=y.shape).astype(np.float32)
        y = y + noise
    if rng.random() < 0.55:
        k = int(rng.choice([3, 5, 7]))
        kernel = np.ones(k, dtype=np.float32) / k
        y = np.stack([np.convolve(ch, kernel, mode="same") for ch in y]).astype(np.float32)
    if rng.random() < 0.45:
        # Mild stretch/compression on u in [0,1].
        n = y.shape[1]
        u = np.linspace(0.0, 1.0, n)
        scale = rng.uniform(0.90, 1.10)
        uu = np.clip((u - 0.5) / scale + 0.5, 0.0, 1.0)
        y = np.stack([np.interp(u, uu, ch) for ch in y]).astype(np.float32)
    return y.astype(np.float32)


def list_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv"))


def load_typewells(cfg: CFG, wells: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for w in wells:
        p = cfg.data_dir / f"{w}__typewell.csv"
        if p.exists():
            tw = pd.read_csv(p)
            if {"TVT", "GR"}.issubset(tw.columns) and tw["GR"].notna().sum() > 16:
                out[w] = tw
    return out


class SegmentEncoder(nn.Module):
    def __init__(self, in_channels: int, n: int, hidden: int, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(64 * 16, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def sample_batch(cfg: CFG, typewells: dict[str, pd.DataFrame], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wells = list(typewells)
    a, p, n = [], [], []
    half = cfg.segment_ft / 2.0
    for _ in range(cfg.batch_size):
        w = str(rng.choice(wells))
        tw = typewells[w]
        tvt = tw["TVT"].to_numpy(float)
        lo = float(np.nanmin(tvt) + half)
        hi = float(np.nanmax(tvt) - half)
        if hi <= lo:
            continue
        c = float(rng.uniform(lo, hi))
        neg = float(rng.uniform(lo, hi))
        tries = 0
        while abs(neg - c) < cfg.min_negative_sep_ft and tries < 30:
            neg = float(rng.uniform(lo, hi))
            tries += 1
        seg = interp_typewell_segment(tw, c, half, cfg.resample_n)
        a.append(seg)
        p.append(augment_segment(seg, rng))
        n.append(interp_typewell_segment(tw, neg, half, cfg.resample_n))
    return np.stack(a), np.stack(p), np.stack(n)


@torch.no_grad()
def encode_bank(model: nn.Module, bank: np.ndarray, device: torch.device, batch: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(bank), batch):
        x = torch.as_tensor(bank[i : i + batch], dtype=torch.float32, device=device)
        outs.append(model(x).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def build_typewell_bank(cfg: CFG, tw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return build_typewell_bank_for_segment(tw, cfg.segment_ft, cfg.candidate_step_ft, cfg.resample_n)


def build_typewell_bank_for_segment(tw: pd.DataFrame, segment_ft: float, step_ft: float, resample_n: int) -> tuple[np.ndarray, np.ndarray]:
    half = segment_ft / 2.0
    tvt = tw["TVT"].to_numpy(float)
    lo = float(np.nanmin(tvt) + half)
    hi = float(np.nanmax(tvt) - half)
    centers = np.arange(lo, hi + 1e-6, step_ft)
    bank = np.stack([interp_typewell_segment(tw, float(c), half, resample_n) for c in centers]).astype(np.float32)
    return centers, bank


def rowwise_topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(int(k), scores.shape[1]))
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, idx, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)


def build_fine_mask_from_coarse(
    coarse_centers: np.ndarray,
    coarse_scores: np.ndarray,
    fine_centers: np.ndarray,
    cfg: CFG,
) -> np.ndarray:
    """Return [N, Kfine] mask of fine candidates allowed by coarse top-K zones."""
    top = rowwise_topk_indices(coarse_scores, cfg.coarse_topk)
    mask = np.zeros((coarse_scores.shape[0], len(fine_centers)), dtype=bool)
    for i in range(coarse_scores.shape[0]):
        chosen = coarse_centers[top[i]]
        allowed = np.zeros(len(fine_centers), dtype=bool)
        for c in chosen:
            allowed |= np.abs(fine_centers - c) <= cfg.fine_radius_ft
        if not allowed.any():
            allowed[np.argmax(np.max(coarse_scores[i]))] = True
        mask[i] = allowed
    return mask


def restricted_expected(scores: np.ndarray, centers: np.ndarray, mask: np.ndarray, temp: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    masked = scores.copy()
    masked[~mask] = -1e9
    arg = np.argmax(masked, axis=1)
    prob = stable_softmax(masked / temp)
    return centers[arg], prob @ centers


def decode_path(
    scores: np.ndarray,
    centers: np.ndarray,
    mask: np.ndarray | None,
    cfg: CFG,
) -> np.ndarray:
    """Viterbi path over TVT candidates with local transition penalty.

    This implements a geosteering-style continuity prior, not an anchor prior.
    The path can move up or down, but it pays a cost for implausibly large
    jumps between adjacent horizontal positions.
    """
    emission = np.asarray(scores, dtype=np.float32).copy()
    if mask is not None:
        emission[~mask] = -1e9
    n, k = emission.shape
    dp = np.full((n, k), -1e9, dtype=np.float32)
    back = np.full((n, k), -1, dtype=np.int32)
    dp[0] = emission[0]
    for i in range(1, n):
        for j, tvt_j in enumerate(centers):
            if emission[i, j] < -1e8:
                continue
            ok = np.abs(centers - tvt_j) <= cfg.path_max_jump_ft
            if mask is not None:
                ok &= mask[i - 1]
            idx = np.where(ok)[0]
            if len(idx) == 0:
                continue
            jump_cost = cfg.path_weight * np.square((centers[idx] - tvt_j) / max(cfg.path_sigma_ft, 1e-9))
            vals = dp[i - 1, idx] - jump_cost.astype(np.float32)
            b = int(idx[int(np.argmax(vals))])
            back[i, j] = b
            dp[i, j] = emission[i, j] + float(np.max(vals))
    path_idx = np.zeros(n, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 1, 0, -1):
        prev = back[i, path_idx[i]]
        path_idx[i - 1] = int(prev) if prev >= 0 else path_idx[i]
    return centers[path_idx]


def add_lookahead_scores(scores: np.ndarray, centers: np.ndarray, cfg: CFG) -> np.ndarray:
    """Forward-looking local evidence.

    For each current TVT candidate c at row i, estimate whether future rows
    contain strong evidence near c. This approximates the article's "looking
    forward" idea: a local extremum is more credible if the next segment(s) can
    continue from it.
    """
    s = np.asarray(scores, dtype=np.float32)
    n, k = s.shape
    out = np.zeros_like(s, dtype=np.float32)
    dist = np.square((centers[None, :] - centers[:, None]) / max(cfg.lookahead_sigma_ft, 1e-9))
    kernel = np.exp(-0.5 * dist).astype(np.float32)  # [K current, K future]
    kernel /= kernel.sum(axis=1, keepdims=True).clip(min=1e-12)
    for i in range(n):
        acc = np.zeros(k, dtype=np.float32)
        weight_sum = 0.0
        for h in range(1, int(cfg.lookahead_steps) + 1):
            j = i + h
            if j >= n:
                break
            decay = 1.0 / h
            # For each current candidate, average future evidence around it.
            acc += decay * (kernel @ s[j])
            weight_sum += decay
        if weight_sum > 0:
            out[i] = acc / weight_sum
    return out


def evaluate_well(cfg: CFG, model: nn.Module, well: str, device: torch.device) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray]:
    h = pd.read_csv(cfg.data_dir / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(cfg.data_dir / f"{well}__typewell.csv")
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    eval_mask = ~np.isfinite(h["TVT_input"].to_numpy(float)) & np.isfinite(h["GR"].to_numpy(float)) & np.isfinite(h["TVT"].to_numpy(float))
    rows_idx = np.flatnonzero(eval_mask)[:: max(1, int(cfg.eval_stride_rows))]
    centers, bank = build_typewell_bank(cfg, tw)
    bank_emb = encode_bank(model, bank, device)

    q = np.stack([interp_horizontal_segment(h, int(i), cfg.segment_ft / 2.0, cfg.resample_n) for i in rows_idx]).astype(np.float32)
    q_emb = encode_bank(model, q, device)
    # cosine similarity because embeddings are L2-normalized; equivalent ranking to Euclidean distance.
    scores = q_emb @ bank_emb.T
    pred_idx = np.argmax(scores, axis=1)
    pred = centers[pred_idx]
    prob = stable_softmax(scores / 0.05)
    exp_pred = prob @ centers

    coarse_argmax = np.full(len(rows_idx), np.nan, dtype=float)
    allowed_frac = np.full(len(rows_idx), np.nan, dtype=float)
    fine_mask = np.ones_like(scores, dtype=bool)
    if cfg.decode_mode == "coarse_to_fine":
        coarse_centers, coarse_bank = build_typewell_bank_for_segment(
            tw, cfg.coarse_segment_ft, cfg.coarse_step_ft, cfg.resample_n
        )
        coarse_emb = encode_bank(model, coarse_bank, device)
        q_coarse = np.stack(
            [interp_horizontal_segment(h, int(i), cfg.coarse_segment_ft / 2.0, cfg.resample_n) for i in rows_idx]
        ).astype(np.float32)
        q_coarse_emb = encode_bank(model, q_coarse, device)
        coarse_scores = q_coarse_emb @ coarse_emb.T
        coarse_argmax = coarse_centers[np.argmax(coarse_scores, axis=1)]
        fine_mask = build_fine_mask_from_coarse(coarse_centers, coarse_scores, centers, cfg)
        allowed_frac = fine_mask.mean(axis=1)
        pred, exp_pred = restricted_expected(scores, centers, fine_mask)
    score_for_path = scores
    lookahead_score = np.zeros_like(scores, dtype=np.float32)
    if cfg.path_decoder_mode == "lookahead":
        lookahead_score = add_lookahead_scores(scores, centers, cfg)
        score_for_path = scores + cfg.lookahead_weight * lookahead_score
    path_pred = decode_path(score_for_path, centers, fine_mask, cfg) if cfg.use_path_decoder else np.full(len(rows_idx), np.nan)

    out = pd.DataFrame(
        {
            "well": well,
            "row_id": rows_idx,
            "MD": h["MD"].to_numpy(float)[rows_idx],
            "TVT_true": h["TVT"].to_numpy(float)[rows_idx],
            "TVT_anchor": h["TVT_anchor"].to_numpy(float)[rows_idx],
            "TVT_argmax": pred,
            "TVT_expected": exp_pred,
            "TVT_global_argmax": centers[pred_idx],
            "TVT_path": path_pred,
            "TVT_coarse_argmax": coarse_argmax,
            "coarse_allowed_frac": allowed_frac,
            "lookahead_score_at_path": [
                float(lookahead_score[i, int(np.nanargmin(np.abs(centers - path_pred[i])))])
                if np.isfinite(path_pred[i])
                else np.nan
                for i in range(len(path_pred))
            ],
            "best_score": scores[np.arange(len(rows_idx)), pred_idx],
        }
    )
    metrics = {
        "well": well,
        "n": int(len(out)),
        "rmse_anchor": safe_rmse(out["TVT_true"].to_numpy(float), out["TVT_anchor"].to_numpy(float)),
        "rmse_argmax": safe_rmse(out["TVT_true"].to_numpy(float), out["TVT_argmax"].to_numpy(float)),
        "rmse_expected": safe_rmse(out["TVT_true"].to_numpy(float), out["TVT_expected"].to_numpy(float)),
        "rmse_global_argmax": safe_rmse(out["TVT_true"].to_numpy(float), out["TVT_global_argmax"].to_numpy(float)),
        "rmse_path": safe_rmse(out["TVT_true"].to_numpy(float), out["TVT_path"].to_numpy(float)),
        "mean_coarse_allowed_frac": float(np.nanmean(out["coarse_allowed_frac"])),
        "mean_best_score": float(np.nanmean(out["best_score"])),
    }
    return out, metrics, centers, scores


def stable_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.nanmax(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=1, keepdims=True).clip(min=1e-12)
    return p.astype(np.float32)


def safe_rmse(y: np.ndarray, yp: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yp)
    return float(np.sqrt(np.mean(np.square(yp[m] - y[m])))) if m.any() else float("nan")


def plot_well(cfg: CFG, pred: pd.DataFrame, centers: np.ndarray, scores: np.ndarray) -> None:
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    md = pred["MD"].to_numpy(float)
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), constrained_layout=True)
    fig.suptitle(f"{pred['well'].iloc[0]} article-triplet latent similarity")
    im = axes[0].imshow(
        scores.T,
        aspect="auto",
        origin="lower",
        extent=[md.min(), md.max(), centers.min(), centers.max()],
        cmap="viridis",
    )
    axes[0].plot(md, pred["TVT_true"], color="white", lw=1.4, label="true")
    axes[0].plot(md, pred["TVT_anchor"], color="cyan", lw=1.0, label="anchor")
    axes[0].plot(md, pred["TVT_argmax"], color="red", lw=1.0, label="argmax")
    if np.isfinite(pred["TVT_path"]).any():
        axes[0].plot(md, pred["TVT_path"], color="orange", lw=1.0, label="path")
    axes[0].set_ylabel("candidate TVT")
    axes[0].legend(loc="upper right")
    fig.colorbar(im, ax=axes[0], label="latent cosine similarity")

    axes[1].plot(md, pred["TVT_true"], color="black", lw=1.4, label="true")
    axes[1].plot(md, pred["TVT_anchor"], color="green", lw=1.0, label="anchor")
    if np.isfinite(pred["TVT_coarse_argmax"]).any():
        axes[1].scatter(md, pred["TVT_coarse_argmax"], color="0.55", s=8, alpha=0.5, label="coarse argmax")
        axes[1].plot(md, pred["TVT_global_argmax"], color="tab:orange", lw=0.7, alpha=0.7, label="global argmax")
    axes[1].plot(md, pred["TVT_argmax"], color="red", lw=1.0, label="argmax")
    if np.isfinite(pred["TVT_path"]).any():
        axes[1].plot(md, pred["TVT_path"], color="orange", lw=1.2, label="path")
    axes[1].plot(md, pred["TVT_expected"], color="tab:blue", lw=1.0, label="expected")
    axes[1].set_xlabel("MD")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)
    fig.savefig(out / f"{pred['well'].iloc[0]}_article_triplet_similarity.png", dpi=160)
    plt.close(fig)


def train(cfg: CFG) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")
    seed_everything(cfg.seed)
    device = torch.device(cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    wells = list_wells(cfg.data_dir)
    if cfg.limit_wells:
        wells = wells[: cfg.limit_wells]
    typewells = load_typewells(cfg, wells)
    if len(typewells) < 2:
        raise RuntimeError("not enough typewells for triplet training")
    rng = np.random.default_rng(cfg.seed)
    model = SegmentEncoder(3, cfg.resample_n, cfg.hidden, cfg.embed_dim, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.TripletMarginLoss(margin=cfg.margin, p=2)
    log_rows = []
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        a, p, n = sample_batch(cfg, typewells, rng)
        ta = torch.as_tensor(a, dtype=torch.float32, device=device)
        tp = torch.as_tensor(p, dtype=torch.float32, device=device)
        tn = torch.as_tensor(n, dtype=torch.float32, device=device)
        opt.zero_grad(set_to_none=True)
        ea, ep, en = model(ta), model(tp), model(tn)
        loss = loss_fn(ea, ep, en)
        with torch.no_grad():
            d_pos = torch.linalg.norm(ea - ep, dim=1).mean()
            d_neg = torch.linalg.norm(ea - en, dim=1).mean()
            sep = d_neg - d_pos
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step % cfg.log_every == 0 or step == 1:
            row = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "d_pos": float(d_pos.detach().cpu()),
                "d_neg": float(d_neg.detach().cpu()),
                "sep": float(sep.detach().cpu()),
                "sec": time.time() - t0,
            }
            log_rows.append(row)
            print("[article-triplet]", row, flush=True)
    pd.DataFrame(log_rows).to_csv(cfg.out_dir / "train_log.csv", index=False)
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, cfg.out_dir / "article_triplet_encoder.pt")

    eval_wells = [w.strip() for w in cfg.eval_wells.split(",") if w.strip()] if cfg.eval_wells else list(typewells)[: cfg.max_eval_wells]
    preds, metrics = [], []
    for w in eval_wells:
        pred, met, centers, scores = evaluate_well(cfg, model, w, device)
        pred.to_csv(cfg.out_dir / f"{w}_predictions.csv", index=False)
        np.savez_compressed(cfg.out_dir / f"{w}_similarity.npz", centers=centers, md=pred["MD"].to_numpy(float), scores=scores)
        plot_well(cfg, pred, centers, scores)
        preds.append(pred)
        metrics.append(met)
        print("[article-triplet-eval]", met, flush=True)
    pd.DataFrame(metrics).to_csv(cfg.out_dir / "well_metrics.csv", index=False)
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(cfg.out_dir / "predictions.csv", index=False)


def parse_args() -> CFG:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--seed", type=int, default=CFG.seed)
    p.add_argument("--device", default=CFG.device)
    p.add_argument("--limit-wells", type=int, default=CFG.limit_wells)
    p.add_argument("--eval-wells", default=CFG.eval_wells)
    p.add_argument("--max-eval-wells", type=int, default=CFG.max_eval_wells)
    p.add_argument("--segment-ft", type=float, default=CFG.segment_ft)
    p.add_argument("--resample-n", type=int, default=CFG.resample_n)
    p.add_argument("--candidate-step-ft", type=float, default=CFG.candidate_step_ft)
    p.add_argument("--decode-mode", default=CFG.decode_mode, choices=["global", "coarse_to_fine"])
    p.add_argument("--coarse-segment-ft", type=float, default=CFG.coarse_segment_ft)
    p.add_argument("--coarse-step-ft", type=float, default=CFG.coarse_step_ft)
    p.add_argument("--coarse-topk", type=int, default=CFG.coarse_topk)
    p.add_argument("--fine-radius-ft", type=float, default=CFG.fine_radius_ft)
    p.add_argument("--use-path-decoder", action="store_true", default=CFG.use_path_decoder)
    p.add_argument("--path-decoder-mode", default=CFG.path_decoder_mode, choices=["viterbi", "lookahead"])
    p.add_argument("--path-sigma-ft", type=float, default=CFG.path_sigma_ft)
    p.add_argument("--path-weight", type=float, default=CFG.path_weight)
    p.add_argument("--path-max-jump-ft", type=float, default=CFG.path_max_jump_ft)
    p.add_argument("--lookahead-steps", type=int, default=CFG.lookahead_steps)
    p.add_argument("--lookahead-sigma-ft", type=float, default=CFG.lookahead_sigma_ft)
    p.add_argument("--lookahead-weight", type=float, default=CFG.lookahead_weight)
    p.add_argument("--steps", type=int, default=CFG.steps)
    p.add_argument("--batch-size", type=int, default=CFG.batch_size)
    p.add_argument("--lr", type=float, default=CFG.lr)
    p.add_argument("--embed-dim", type=int, default=CFG.embed_dim)
    p.add_argument("--hidden", type=int, default=CFG.hidden)
    p.add_argument("--log-every", type=int, default=CFG.log_every)
    args = p.parse_args()
    return CFG(**vars(args))


if __name__ == "__main__":
    train(parse_args())
