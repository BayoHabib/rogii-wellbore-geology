#!/usr/bin/env python3
"""Sequence reranker over v25 multiscale TVT candidates.

Stage B:

    v25 generates top-K plausible TVT candidates for each MD sample.
    v26 learns to choose/rerank a coherent candidate sequence.

The model no longer scores every TVT bin.  It sees candidate-level features and
uses a BiGRU over MD to inject sequential context.
"""

from __future__ import annotations

import argparse
import json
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_anisotropic_unet_alignment import robust_z  # noqa: E402
from v25_multiscale_candidate_generator import (  # noqa: E402
    CFG as GenCFG,
    combined_score_matrix,
    finite_interp,
    fill_nan_1d,
    load_index,
    parse_scale_pairs,
    resample_well,
    split_fold,
    topk_separated,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    out_dir: str = "outputs/v26_candidate_sequence_reranker"
    candidate_cache_dir: str = ""
    n_folds: int = 5
    folds: str = "0"
    max_wells: int = 0
    n_md: int = 512
    n_tvt: int = 512
    top_k: int = 64
    patch_points: int = 64
    scale_pairs: str = "80:8,160:16,320:32,640:64,1200:96"
    nms_sep_ft: float = 2.0
    min_patch_valid: float = 0.70
    batch_size: int = 2
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 96
    cand_dim: int = 96
    gru_hidden: int = 96
    gru_layers: int = 2
    dropout: float = 0.10
    target_sigma_ft: float = 6.0
    train_max_oracle_ft: float = 25.0
    smooth_weight: float = 0.03
    grad_clip: float = 1.0
    score_metric: str = "mean_rmse_expected_covered_25ft"
    device: str = "auto"
    num_workers: int = 0
    max_train_batches: int = 0
    max_val_wells: int = 0
    seed: int = 42
    log_every: int = 25


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_folds(text: str, n_folds: int) -> list[int]:
    if str(text).lower() in {"all", "*"}:
        return list(range(n_folds))
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def resolve_device(text: str) -> torch.device:
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


def nearest_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) == 0:
        return np.full(len(x_new), fill, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    yp = y[m][order]
    idx = np.searchsorted(xp, x_new, side="left")
    idx = np.clip(idx, 0, len(xp) - 1)
    left = np.clip(idx - 1, 0, len(xp) - 1)
    use_left = np.abs(x_new - xp[left]) < np.abs(x_new - xp[idx])
    out = yp[idx].copy()
    out[use_left] = yp[left[use_left]]
    return out.astype(np.float32)


def anchor_linear_prior(md: np.ndarray, tvt_input: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    tvt_input = np.asarray(tvt_input, dtype=float)
    m = np.isfinite(md) & np.isfinite(tvt_input)
    if int(m.sum()) == 0:
        return np.full(len(md), 0.5 * (t_min + t_max), dtype=np.float32)
    x = md[m]
    y = tvt_input[m]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    keep = np.concatenate([[True], np.diff(x) > 1e-9])
    x = x[keep]
    y = y[keep]
    if len(x) == 1:
        out = np.full(len(md), y[0], dtype=np.float32)
    else:
        out = np.interp(md, x, y).astype(np.float32)
        k = min(len(x), 64)
        try:
            left = np.polyfit(x[:k], y[:k], 1)
            right = np.polyfit(x[-k:], y[-k:], 1)
            out[md < x[0]] = left[0] * md[md < x[0]] + left[1]
            out[md > x[-1]] = right[0] * md[md > x[-1]] + right[1]
        except Exception:
            out[md < x[0]] = y[0]
            out[md > x[-1]] = y[-1]
    return np.clip(out, t_min, t_max).astype(np.float32)


def load_extra_horizontal(path: Path, md_resampled: np.ndarray) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        h_md = z["h_MD"].astype(float)
        out = {
            "x": finite_interp(md_resampled, h_md, z["h_X"].astype(float)),
            "y": finite_interp(md_resampled, h_md, z["h_Y"].astype(float)),
            "z": finite_interp(md_resampled, h_md, z["h_Z"].astype(float)),
            "tvt_input": finite_interp(md_resampled, h_md, z["h_TVT_input"].astype(float)),
        }
    return {k: v.astype(np.float32) for k, v in out.items()}


def generator_cfg(cfg: CFG) -> GenCFG:
    return GenCFG(
        npz_root=cfg.npz_root,
        out_dir=cfg.out_dir,
        n_md=cfg.n_md,
        n_tvt=cfg.n_tvt,
        patch_points=cfg.patch_points,
        top_k=cfg.top_k,
        nms_sep_ft=cfg.nms_sep_ft,
        scale_pairs=cfg.scale_pairs,
        min_patch_valid=cfg.min_patch_valid,
        diagnostic_plots=0,
    )


def cache_path(cache_dir: Path, path: Path, cfg: CFG) -> Path:
    key = f"{path.stem}_md{cfg.n_md}_tvt{cfg.n_tvt}_k{cfg.top_k}_p{cfg.patch_points}.npz"
    return cache_dir / key


def build_or_load_candidates(path: Path, cfg: CFG, cache_dir: Path) -> dict[str, np.ndarray | str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_path(cache_dir, path, cfg)
    if cp.exists():
        with np.load(cp, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    gen_cfg = generator_cfg(cfg)
    case = resample_well(path, cfg.n_md, cfg.n_tvt)
    score = combined_score_matrix(case, gen_cfg, parse_scale_pairs(cfg.scale_pairs))
    top_idx, top_score = topk_separated(score, case["tvt_grid"], cfg.top_k, cfg.nms_sep_ft)
    payload: dict[str, np.ndarray] = {
        "well_id": np.asarray(str(case["well_id"])),
        "md": case["md"],
        "h_gr": case["h_gr"],
        "t_gr": case["t_gr"],
        "tvt_grid": case["tvt_grid"],
        "tvt_true": case["tvt_true"],
        "eval_mask": case["eval_mask"].astype(np.bool_),
        "top_idx": top_idx.astype(np.int32),
        "top_tvt": case["tvt_grid"][top_idx].astype(np.float32),
        "top_score": top_score.astype(np.float32),
    }
    extra = load_extra_horizontal(path, payload["md"])
    t_min = float(np.nanmin(payload["tvt_grid"]))
    t_max = float(np.nanmax(payload["tvt_grid"]))
    payload["x"] = extra["x"]
    payload["y"] = extra["y"]
    payload["z"] = extra["z"]
    payload["tvt_input"] = extra["tvt_input"]
    payload["anchor_prior"] = anchor_linear_prior(payload["md"], extra["tvt_input"], t_min, t_max)
    np.savez_compressed(cp, **payload)
    return payload


def row_features(case: dict[str, np.ndarray | str]) -> np.ndarray:
    md = case["md"].astype(np.float32)
    h_gr = case["h_gr"].astype(np.float32)
    x = case["x"].astype(np.float32)
    y = case["y"].astype(np.float32)
    z = case["z"].astype(np.float32)
    tvt_input = case["tvt_input"].astype(np.float32)
    anchor_prior = case["anchor_prior"].astype(np.float32)
    visible = np.isfinite(tvt_input).astype(np.float32)
    h = robust_z(fill_nan_1d(h_gr))
    feats = [
        robust_z(md),
        h,
        robust_z(np.gradient(h)),
        robust_z(x),
        robust_z(y),
        robust_z(z),
        robust_z(np.gradient(fill_nan_1d(x))),
        robust_z(np.gradient(fill_nan_1d(y))),
        robust_z(np.gradient(fill_nan_1d(z))),
        visible,
        robust_z(fill_nan_1d(tvt_input)),
        robust_z(anchor_prior),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


def candidate_features(case: dict[str, np.ndarray | str]) -> np.ndarray:
    top_tvt = case["top_tvt"].astype(np.float32)
    top_score = case["top_score"].astype(np.float32)
    tvt_grid = case["tvt_grid"].astype(np.float32)
    t_gr = case["t_gr"].astype(np.float32)
    h_gr = case["h_gr"].astype(np.float32)
    anchor_prior = case["anchor_prior"].astype(np.float32)
    n, k = top_tvt.shape
    t_min = float(tvt_grid[0])
    t_max = float(tvt_grid[-1])
    denom = max(t_max - t_min, 1e-6)
    t_gr_c = nearest_interp(top_tvt.reshape(-1), tvt_grid, robust_z(fill_nan_1d(t_gr))).reshape(n, k)
    t_d1_c = nearest_interp(top_tvt.reshape(-1), tvt_grid, robust_z(np.gradient(robust_z(fill_nan_1d(t_gr))))).reshape(n, k)
    h_gr_z = robust_z(fill_nan_1d(h_gr))[:, None]
    h_d1 = robust_z(np.gradient(robust_z(fill_nan_1d(h_gr))))[:, None]
    rank = np.linspace(0.0, 1.0, k, dtype=np.float32)[None, :]
    score_z = (top_score - np.nanmean(top_score, axis=1, keepdims=True)) / np.maximum(np.nanstd(top_score, axis=1, keepdims=True), 1e-6)
    delta_anchor = (top_tvt - anchor_prior[:, None]) / denom
    feats = [
        score_z,
        top_score,
        np.broadcast_to(rank, (n, k)),
        (top_tvt - t_min) / denom,
        delta_anchor,
        np.abs(delta_anchor),
        np.broadcast_to(h_gr_z, (n, k)),
        t_gr_c,
        np.broadcast_to(h_gr_z, (n, k)) - t_gr_c,
        np.broadcast_to(h_d1, (n, k)),
        t_d1_c,
        np.broadcast_to(h_d1, (n, k)) - t_d1_c,
    ]
    return np.stack(feats, axis=-1).astype(np.float32)


class CandidateRerankDataset(Dataset):
    def __init__(self, paths: list[Path], cfg: CFG, cache_dir: Path):
        self.paths = [Path(p) for p in paths]
        self.cfg = cfg
        self.cache_dir = cache_dir

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        case = build_or_load_candidates(self.paths[idx], self.cfg, self.cache_dir)
        row = row_features(case)
        cand = candidate_features(case)
        top_tvt = case["top_tvt"].astype(np.float32)
        tvt_true = case["tvt_true"].astype(np.float32)
        eval_mask = case["eval_mask"].astype(bool)
        dist = np.abs(top_tvt - tvt_true[:, None])
        oracle_err = np.nanmin(dist, axis=1).astype(np.float32)
        train_mask = eval_mask & np.isfinite(tvt_true) & (oracle_err <= float(self.cfg.train_max_oracle_ft))
        return {
            "well_id": str(case["well_id"].item() if hasattr(case["well_id"], "item") else case["well_id"]),
            "row_feat": torch.from_numpy(row),
            "cand_feat": torch.from_numpy(cand),
            "top_tvt": torch.from_numpy(top_tvt),
            "tvt_true": torch.from_numpy(tvt_true),
            "eval_mask": torch.from_numpy(eval_mask.astype(np.float32)),
            "train_mask": torch.from_numpy(train_mask.astype(np.float32)),
            "oracle_err": torch.from_numpy(oracle_err),
            "md": torch.from_numpy(case["md"].astype(np.float32)),
        }


class CandidateSequenceReranker(nn.Module):
    def __init__(self, row_in: int, cand_in: int, cfg: CFG):
        super().__init__()
        self.row_proj = nn.Sequential(
            nn.Linear(row_in, cfg.hidden),
            nn.LayerNorm(cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.cand_mlp = nn.Sequential(
            nn.Linear(cand_in, cfg.cand_dim),
            nn.LayerNorm(cfg.cand_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.cand_dim, cfg.cand_dim),
            nn.LayerNorm(cfg.cand_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=cfg.hidden + cfg.cand_dim,
            hidden_size=cfg.gru_hidden,
            num_layers=cfg.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.gru_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.cand_dim + 2 * cfg.gru_hidden + cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )

    def forward(self, row_feat: torch.Tensor, cand_feat: torch.Tensor) -> torch.Tensor:
        row = self.row_proj(row_feat)
        cand = self.cand_mlp(cand_feat)
        pooled = cand.max(dim=2).values
        ctx_in = torch.cat([row, pooled], dim=-1)
        ctx, _ = self.gru(ctx_in)
        n_cand = cand.shape[2]
        ctx_exp = ctx.unsqueeze(2).expand(-1, -1, n_cand, -1)
        row_exp = row.unsqueeze(2).expand(-1, -1, n_cand, -1)
        logits = self.head(torch.cat([cand, ctx_exp, row_exp], dim=-1)).squeeze(-1)
        return logits


def soft_candidate_ce(logits: torch.Tensor, top_tvt: torch.Tensor, tvt_true: torch.Tensor, mask: torch.Tensor, sigma_ft: float) -> torch.Tensor:
    dist = top_tvt - tvt_true.unsqueeze(-1)
    soft = torch.exp(-0.5 * (dist / max(float(sigma_ft), 1e-3)) ** 2)
    soft = soft / soft.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    logp = F.log_softmax(logits, dim=-1)
    per = -(soft * logp).sum(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (per * mask).sum() / denom


def expected_tvt(logits: torch.Tensor, top_tvt: torch.Tensor) -> torch.Tensor:
    return (torch.softmax(logits, dim=-1) * top_tvt).sum(dim=-1)


def smooth_loss(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pair = mask[:, 1:] * mask[:, :-1]
    denom = pair.sum().clamp_min(1.0)
    per = torch.abs((pred[:, 1:] - pred[:, :-1]) - (true[:, 1:] - true[:, :-1]))
    return (per * pair).sum() / denom


def train_one_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer, device: torch.device, cfg: CFG, epoch: int) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "ce": 0.0, "smooth": 0.0}
    n = 0
    t0 = time.perf_counter()
    for b, batch in enumerate(loader, start=1):
        row = batch["row_feat"].to(device)
        cand = batch["cand_feat"].to(device)
        top_tvt = batch["top_tvt"].to(device)
        true = batch["tvt_true"].to(device)
        mask = batch["train_mask"].to(device)
        logits = model(row, cand)
        ce = soft_candidate_ce(logits, top_tvt, true, mask, cfg.target_sigma_ft)
        pred = expected_tvt(logits, top_tvt)
        sm = smooth_loss(pred, true, mask)
        loss = ce + cfg.smooth_weight * sm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        totals["loss"] += float(loss.detach().cpu())
        totals["ce"] += float(ce.detach().cpu())
        totals["smooth"] += float(sm.detach().cpu())
        n += 1
        if cfg.log_every and (b == 1 or b % cfg.log_every == 0):
            print(
                f"[v26] ep={epoch:03d} batch={b}/{len(loader)} "
                f"loss={totals['loss']/n:.4f} ce={totals['ce']/n:.4f} smooth={totals['smooth']/n:.2f} "
                f"sec={time.perf_counter()-t0:.1f}",
                flush=True,
            )
        if cfg.max_train_batches and b >= cfg.max_train_batches:
            break
    return {k: v / max(n, 1) for k, v in totals.items()}


def rmse(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(p)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))


def add_covered_metrics(
    met: dict[str, Any],
    true: np.ndarray,
    preds: dict[str, np.ndarray],
    base_mask: np.ndarray,
    oracle_err: np.ndarray,
) -> None:
    for thr in [10.0, 20.0, 25.0, 50.0]:
        suffix = f"covered_{int(thr)}ft"
        covered = base_mask & np.isfinite(oracle_err) & (oracle_err <= thr)
        met[f"frac_{suffix}"] = float(np.mean(covered[base_mask])) if base_mask.any() else float("nan")
        for name, pred in preds.items():
            met[f"rmse_{name}_{suffix}"] = rmse(true, pred, covered)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    model.eval()
    pred_parts = []
    well_rows = []
    for i, batch in enumerate(loader):
        if cfg.max_val_wells and i >= cfg.max_val_wells:
            break
        row = batch["row_feat"].to(device)
        cand = batch["cand_feat"].to(device)
        top_tvt_t = batch["top_tvt"].to(device)
        logits = model(row, cand)
        prob = torch.softmax(logits, dim=-1)
        pred_expected = (prob * top_tvt_t).sum(dim=-1)[0].cpu().numpy()
        pred_top = top_tvt_t[0, torch.arange(top_tvt_t.shape[1], device=device), prob[0].argmax(dim=-1)].cpu().numpy()
        true = batch["tvt_true"][0].numpy()
        mask = batch["eval_mask"][0].numpy() > 0.5
        top_tvt = batch["top_tvt"][0].numpy()
        oracle_err = np.nanmin(np.abs(top_tvt - true[:, None]), axis=1)
        oracle_best = top_tvt[np.arange(len(top_tvt)), np.nanargmin(np.abs(top_tvt - true[:, None]), axis=1)]
        base_top1 = top_tvt[:, 0]
        preds = {
            "expected": pred_expected,
            "top": pred_top,
            "base_top1": base_top1,
            "oracle": oracle_best,
        }
        well = batch["well_id"][0] if isinstance(batch["well_id"], list) else str(batch["well_id"])
        met = {
            "well": well,
            "n_eval": int(mask.sum()),
            "rmse_expected": rmse(true, pred_expected, mask),
            "rmse_top": rmse(true, pred_top, mask),
            "rmse_base_top1": rmse(true, base_top1, mask),
            "rmse_oracle": rmse(true, oracle_best, mask),
            "recall_oracle_10ft": float(np.mean(oracle_err[mask] <= 10.0)) if mask.any() else float("nan"),
            "recall_oracle_20ft": float(np.mean(oracle_err[mask] <= 20.0)) if mask.any() else float("nan"),
            "trainable_frac_25ft": float(np.mean(oracle_err[mask] <= cfg.train_max_oracle_ft)) if mask.any() else float("nan"),
        }
        add_covered_metrics(met, true, preds, mask, oracle_err)
        well_rows.append(met)
        pred_parts.append(
            pd.DataFrame(
                {
                    "well": well,
                    "MD": batch["md"][0].numpy(),
                    "TVT_true": true,
                    "TVT_pred_expected": pred_expected,
                    "TVT_pred_top": pred_top,
                    "TVT_base_top1": base_top1,
                    "TVT_oracle": oracle_best,
                    "oracle_abs_err": oracle_err,
                    "covered_20ft": (mask & (oracle_err <= 20.0)).astype(int),
                    "covered_25ft": (mask & (oracle_err <= 25.0)).astype(int),
                    "covered_50ft": (mask & (oracle_err <= 50.0)).astype(int),
                    "eval_mask": mask.astype(int),
                }
            )
        )
    pred = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    per_well = pd.DataFrame(well_rows)
    metrics = summarize_metrics(per_well, pred)
    return metrics, pred, per_well


def summarize_metrics(per_well: pd.DataFrame, pred: pd.DataFrame) -> dict:
    out: dict[str, float | int] = {}
    if not per_well.empty:
        metric_cols = [
            c
            for c in per_well.columns
            if c.startswith("rmse_") or c.startswith("recall_") or c.startswith("frac_") or c.endswith("_frac_25ft")
        ]
        for col in metric_cols:
            vals = per_well[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                out[f"mean_{col}"] = float(np.mean(vals))
                out[f"median_{col}"] = float(np.median(vals))
    if not pred.empty:
        m = pred["eval_mask"].to_numpy(dtype=bool)
        y = pred["TVT_true"].to_numpy(dtype=float)
        for col in ["TVT_pred_expected", "TVT_pred_top", "TVT_base_top1", "TVT_oracle"]:
            out[f"line_rmse_{col}"] = rmse(y, pred[col].to_numpy(dtype=float), m)
        for suffix in ["20ft", "25ft", "50ft"]:
            ccol = f"covered_{suffix}"
            if ccol not in pred:
                continue
            cm = pred[ccol].to_numpy(dtype=bool)
            for col in ["TVT_pred_expected", "TVT_pred_top", "TVT_base_top1", "TVT_oracle"]:
                out[f"line_rmse_{col}_covered_{suffix}"] = rmse(y, pred[col].to_numpy(dtype=float), cm)
    return out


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


def make_loaders(train_paths: list[Path], val_paths: list[Path], cfg: CFG, cache_dir: Path) -> tuple[Dataset, Dataset, DataLoader, DataLoader]:
    train_ds = CandidateRerankDataset(train_paths, cfg, cache_dir)
    val_ds = CandidateRerankDataset(val_paths, cfg, cache_dir)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    return train_ds, val_ds, train_loader, val_loader


def run_fold(fold: int, train_paths: list[Path], val_paths: list[Path], cfg: CFG, device: torch.device, out_root: Path) -> dict:
    fold_dir = out_root / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg.candidate_cache_dir) if cfg.candidate_cache_dir else out_root / "candidate_cache"
    train_ds, val_ds, train_loader, val_loader = make_loaders(train_paths, val_paths, cfg, cache_dir)
    sample = train_ds[0]
    model = CandidateSequenceReranker(sample["row_feat"].shape[-1], sample["cand_feat"].shape[-1], cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = float("inf")
    best_payload: tuple[dict, pd.DataFrame, pd.DataFrame] | None = None
    print(f"[v26] fold={fold} train={len(train_ds)} val={len(val_ds)} device={device}", flush=True)
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, opt, device, cfg, epoch)
        metrics, pred, per_well = evaluate(model, val_loader, device, cfg)
        score = float(metrics.get(cfg.score_metric, metrics.get("mean_rmse_expected", metrics.get("line_rmse_TVT_pred_expected", float("inf")))))
        if score < best:
            best = score
            best_payload = (metrics, pred.copy(), per_well.copy())
            torch.save(model.state_dict(), fold_dir / "model_best.pt")
        rec = {"fold": fold, "epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, **metrics, "best": best, "sec": time.perf_counter() - t0}
        with open(fold_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[v26] fold={fold} ep={epoch:03d}/{cfg.epochs} loss={tr['loss']:.4f} "
            f"expected={metrics.get('mean_rmse_expected', float('nan')):.2f} "
            f"top={metrics.get('mean_rmse_top', float('nan')):.2f} "
            f"base={metrics.get('mean_rmse_base_top1', float('nan')):.2f} "
            f"oracle={metrics.get('mean_rmse_oracle', float('nan')):.2f} "
            f"cov25={metrics.get('mean_frac_covered_25ft', float('nan')):.3f} "
            f"exp25={metrics.get('mean_rmse_expected_covered_25ft', float('nan')):.2f} "
            f"r20={metrics.get('mean_recall_oracle_20ft', float('nan')):.3f} "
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


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = resolve_device(cfg.device)
    paths = load_index(Path(cfg.npz_root), "train")
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]
    folds = parse_folds(cfg.folds, cfg.n_folds)
    rows = []
    print(f"[v26] wells={len(paths)} folds={folds} n_md={cfg.n_md} n_tvt={cfg.n_tvt} top_k={cfg.top_k}", flush=True)
    for fold in folds:
        val_paths = split_fold(paths, fold, cfg.n_folds)
        val_set = {p.stem for p in val_paths}
        train_paths = [p for p in sorted(paths, key=lambda x: x.stem) if p.stem not in val_set]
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
    print(f"[v26] done out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
