#!/usr/bin/env python3
"""OOF LSTM for GR-envelope-driven TVT-anchor dynamics.

Intent
------
We do not model TVT as independent points.  For each well, we start from the
last known TVT_input anchor and learn the sequential trajectory:

    delta_t = TVT_t - TVT_anchor

from GR envelope states relative to that same anchor:

    dG05, dG95, dCenter, dWidth, slopes, cycle position, ...

This is intentionally a first supervised test of the "recover the dynamics"
formulation.  It uses train targets only as targets, never as input after the
anchor.  The default validation is OOF with 2 well-level folds.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_envelope_dynamics_lstm_oof2"
    n_folds: int = 2
    folds: str = "all"
    seed: int = 42
    max_wells: int = 0
    envelope_half_widths_md: str = "5,15,25,50"
    gr_smooth_window: int = 11
    hidden: int = 96
    layers: int = 2
    dropout: float = 0.10
    batch_size: int = 8
    epochs: int = 30
    lr: float = 8e-4
    weight_decay: float = 1e-4
    huber_beta: float = 0.15
    dynamics_loss_weight: float = 0.35
    anchor_loss_weight: float = 0.25
    grad_clip: float = 2.0
    patience: int = 8
    min_delta: float = 0.005
    target_mode: str = "direct"  # direct | integrated
    max_integrated_step_norm: float = 0.03
    num_workers: int = 0
    device: str = "auto"
    plot_examples: int = 8


@dataclass
class WellSeq:
    well: str
    row: np.ndarray
    md: np.ndarray
    gr: np.ndarray
    tvt: np.ndarray
    anchor_tvt: float
    anchor_md: float
    x: np.ndarray
    y: np.ndarray
    loss_mask: np.ndarray
    metric_mask: np.ndarray


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_folds(text: str, n_folds: int) -> list[int]:
    if str(text).strip().lower() == "all":
        return list(range(int(n_folds)))
    return [int(x) for x in str(text).split(",") if x.strip()]


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw = Path(str(row["path"]).replace("\\", "/"))
        for p in (raw, npz_root / raw, npz_root / split / raw.name):
            if p.exists():
                paths.append(p)
                break
    return sorted(paths, key=lambda p: p.stem)


def fold_ids(n: int, n_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    order = np.arange(int(n))
    rng.shuffle(order)
    folds = np.empty(int(n), dtype=int)
    folds[order] = np.arange(int(n)) % int(n_folds)
    return folds


def finite_interp(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(axis), np.nan, dtype=np.float32)
    m = np.isfinite(axis) & np.isfinite(values)
    if int(m.sum()) < 2:
        if int(np.isfinite(values).sum()) > 0:
            out[:] = float(np.nanmedian(values))
        else:
            out[:] = 0.0
        return out
    order = np.argsort(axis[m])
    xp = axis[m][order]
    fp = values[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    out[:] = np.interp(axis, xp, fp, left=fp[0], right=fp[-1])
    return out.astype(np.float32)


def rolling_quantile_by_md(md: np.ndarray, values: np.ndarray, half_width_md: float, quantile: float) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    step = float(np.nanmedian(np.diff(md[np.isfinite(md)]))) if len(md) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * float(half_width_md)) / step)) + 1)
    if window % 2 == 0:
        window += 1
    min_periods = max(3, window // 8)
    arr = pd.Series(values).rolling(window, center=True, min_periods=min_periods).quantile(float(quantile)).to_numpy(float)
    return finite_interp(md, arr)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    arr = pd.Series(values).rolling(window, center=True, min_periods=1).mean().to_numpy(float)
    return arr.astype(np.float32)


def gradient_by_md(md: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.zeros(len(md), dtype=np.float32)
    m = np.isfinite(md) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    order = np.argsort(md[idx])
    idx = idx[order]
    xp = md[idx]
    yp = values[idx]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    idx = idx[keep]
    xp = xp[keep]
    yp = yp[keep]
    if len(idx) < 3:
        return out
    out[idx] = np.gradient(yp, xp).astype(np.float32)
    return finite_interp(md, out)


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> tuple[int | None, float | None]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return None, None
        idx = int(known[-1])
        return idx, float(tvt_input[idx])
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return None, None
    idx = int(known_before[-1])
    return idx, float(tvt_input[idx])


def load_well_sequence(path: Path, cfg: CFG) -> tuple[WellSeq | None, list[str]]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        order = np.argsort(md)
        md = md[order]
        gr = z["h_GR"].astype(float)[order]
        tvt = z["h_TVT"].astype(float)[order]
        tvt_input = z["h_TVT_input"].astype(float)[order]
        eval_mask = z["h_eval_mask"].astype(bool)[order] if "h_eval_mask" in z.files else ~np.isfinite(tvt_input[order])
        z_coord = z["h_Z"].astype(float)[order] if "h_Z" in z.files else np.zeros_like(md)

    anchor_idx, anchor_tvt = find_anchor(tvt_input, eval_mask)
    if anchor_idx is None or anchor_tvt is None:
        return None, []
    eval_idx = np.flatnonzero(eval_mask & np.isfinite(tvt))
    eval_idx = eval_idx[eval_idx > anchor_idx]
    if len(eval_idx) < 16:
        return None, []

    gr_filled = finite_interp(md, gr)
    gr_smooth = rolling_mean(gr_filled, int(cfg.gr_smooth_window))
    gr_slope = gradient_by_md(md, gr_smooth)
    z_filled = finite_interp(md, z_coord)
    z_slope = gradient_by_md(md, z_filled)
    anchor_md = float(md[anchor_idx])
    anchor_gr = float(gr_smooth[anchor_idx])
    anchor_z = float(z_filled[anchor_idx])

    feature_blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    base = {
        "rel_md_1000": (md - anchor_md) / 1000.0,
        "dmd_step_100": np.r_[0.0, np.diff(md)] / 100.0,
        "gr_smooth_rel": (gr_smooth - anchor_gr) / 50.0,
        "gr_slope": gr_slope * 25.0,
        "z_rel_1000": (z_filled - anchor_z) / 1000.0,
        "z_slope": z_slope,
    }
    for name, arr in base.items():
        feature_blocks.append(np.asarray(arr, dtype=np.float32)[:, None])
        feature_names.append(name)

    widths = [float(x) for x in str(cfg.envelope_half_widths_md).split(",") if str(x).strip()]
    for hw in widths:
        g05 = rolling_quantile_by_md(md, gr_filled, hw, 0.05)
        g95 = rolling_quantile_by_md(md, gr_filled, hw, 0.95)
        center = 0.5 * (g05 + g95)
        width = g95 - g05
        d05 = g05 - float(g05[anchor_idx])
        d95 = g95 - float(g95[anchor_idx])
        dc = center - float(center[anchor_idx])
        dw = width - float(width[anchor_idx])
        cycle_pos = (gr_smooth - g05) / np.maximum(width, 1e-3)
        cycle_pos = np.clip(cycle_pos, -2.0, 3.0)
        block = {
            f"dG05_{hw:g}": d05 / 50.0,
            f"dG95_{hw:g}": d95 / 50.0,
            f"dCenter_{hw:g}": dc / 50.0,
            f"dWidth_{hw:g}": dw / 50.0,
            f"slope_dG05_{hw:g}": gradient_by_md(md, d05) * 25.0 / 50.0,
            f"slope_dG95_{hw:g}": gradient_by_md(md, d95) * 25.0 / 50.0,
            f"slope_dCenter_{hw:g}": gradient_by_md(md, dc) * 25.0 / 50.0,
            f"slope_dWidth_{hw:g}": gradient_by_md(md, dw) * 25.0 / 50.0,
            f"cycle_pos_{hw:g}": cycle_pos,
        }
        for name, arr in block.items():
            feature_blocks.append(np.asarray(arr, dtype=np.float32)[:, None])
            feature_names.append(name)

    X_all = np.concatenate(feature_blocks, axis=1).astype(np.float32)
    seq_idx = np.r_[anchor_idx, eval_idx]
    X = X_all[seq_idx]
    y = (tvt[seq_idx] - float(anchor_tvt)).astype(np.float32)
    # Anchor row is a real supervised point at delta=0, but it is excluded from metrics.
    loss_mask = np.ones(len(seq_idx), dtype=np.float32)
    metric_mask = np.zeros(len(seq_idx), dtype=np.float32)
    metric_mask[1:] = 1.0
    row = seq_idx.astype(np.int32)
    gr_seq = gr_filled[seq_idx].astype(np.float32)
    tvt_seq = tvt[seq_idx].astype(np.float32)
    md_seq = md[seq_idx].astype(np.float32)

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    return (
        WellSeq(
            well=well,
            row=row,
            md=md_seq,
            gr=gr_seq,
            tvt=tvt_seq,
            anchor_tvt=float(anchor_tvt),
            anchor_md=anchor_md,
            x=X,
            y=y,
            loss_mask=loss_mask,
            metric_mask=metric_mask,
        ),
        feature_names,
    )


def compute_norm(wells: list[WellSeq]) -> tuple[np.ndarray, np.ndarray, float]:
    X = np.concatenate([w.x for w in wells], axis=0)
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0)
    sigma[~np.isfinite(sigma) | (sigma < 1e-6)] = 1.0
    y = np.concatenate([w.y[w.metric_mask.astype(bool)] for w in wells], axis=0)
    scale = float(np.nanpercentile(np.abs(y), 95) / 1.96)
    if not np.isfinite(scale) or scale < 1.0:
        scale = float(np.nanstd(y))
    if not np.isfinite(scale) or scale < 1.0:
        scale = 10.0
    return mu.astype(np.float32), sigma.astype(np.float32), float(scale)


class SeqDataset(Dataset):
    def __init__(self, wells: list[WellSeq], x_mean: np.ndarray, x_std: np.ndarray, y_scale: float) -> None:
        self.wells = wells
        self.x_mean = x_mean.astype(np.float32)
        self.x_std = x_std.astype(np.float32)
        self.y_scale = float(y_scale)

    def __len__(self) -> int:
        return len(self.wells)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        w = self.wells[idx]
        x = (w.x - self.x_mean) / self.x_std
        y = w.y / self.y_scale
        return {
            "well": w.well,
            "row": w.row,
            "md": w.md,
            "gr": w.gr,
            "tvt": w.tvt,
            "anchor_tvt": w.anchor_tvt,
            "anchor_md": w.anchor_md,
            "x": x.astype(np.float32),
            "y": y.astype(np.float32),
            "loss_mask": w.loss_mask.astype(np.float32),
            "metric_mask": w.metric_mask.astype(np.float32),
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    bsz = len(batch)
    max_len = max(len(item["y"]) for item in batch)
    feat = batch[0]["x"].shape[1]
    x = np.zeros((bsz, max_len, feat), dtype=np.float32)
    y = np.zeros((bsz, max_len), dtype=np.float32)
    loss_mask = np.zeros((bsz, max_len), dtype=np.float32)
    metric_mask = np.zeros((bsz, max_len), dtype=np.float32)
    length = np.zeros(bsz, dtype=np.int64)
    for i, item in enumerate(batch):
        n = len(item["y"])
        length[i] = n
        x[i, :n] = item["x"]
        y[i, :n] = item["y"]
        loss_mask[i, :n] = item["loss_mask"]
        metric_mask[i, :n] = item["metric_mask"]
    def to_tensor(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        try:
            return torch.from_numpy(arr).to(dtype=dtype)
        except RuntimeError:
            # Some local Windows environments have a PyTorch build compiled
            # against NumPy 1.x while NumPy 2.x is installed.  Kaggle/RunPod
            # should use the fast path above; this fallback keeps local smoke
            # tests usable.
            return torch.tensor(arr.tolist(), dtype=dtype)

    return {
        "well": [item["well"] for item in batch],
        "raw": batch,
        "x": to_tensor(x, torch.float32),
        "y": to_tensor(y, torch.float32),
        "loss_mask": to_tensor(loss_mask, torch.float32),
        "metric_mask": to_tensor(metric_mask, torch.float32),
        "length": to_tensor(length, torch.long),
    }


class DynamicsLSTM(nn.Module):
    def __init__(self, in_features: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input(x)
        out, _ = self.lstm(h)
        return self.head(out).squeeze(-1)


class IntegratedDynamicsLSTM(DynamicsLSTM):
    """Predict normalized delta increments and integrate them from the anchor.

    The first row is the anchor row, so its increment is forced to zero. The
    output is a cumulative normalized delta trajectory, which matches the
    physical formulation better than independent pointwise delta predictions.
    """

    def __init__(self, in_features: int, hidden: int, layers: int, dropout: float, max_step_norm: float) -> None:
        super().__init__(in_features, hidden, layers, dropout)
        self.max_step_norm = float(max_step_norm)
        last = self.head[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input(x)
        out, _ = self.lstm(h)
        raw_inc = self.head(out).squeeze(-1)
        inc = self.max_step_norm * torch.tanh(raw_inc)
        inc = inc.clone()
        inc[:, 0] = 0.0
        return torch.cumsum(inc, dim=1)


def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    err = pred - target
    abs_err = torch.abs(err)
    beta_t = torch.as_tensor(float(beta), device=pred.device, dtype=pred.dtype)
    loss = torch.where(abs_err < beta_t, 0.5 * err * err / beta_t, abs_err - 0.5 * beta_t)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def loss_fn(pred: torch.Tensor, y: torch.Tensor, loss_mask: torch.Tensor, cfg: CFG) -> tuple[torch.Tensor, dict[str, float]]:
    level = masked_huber(pred, y, loss_mask, float(cfg.huber_beta))
    dyn_mask = loss_mask[:, 1:] * loss_mask[:, :-1]
    dyn = masked_huber(pred[:, 1:] - pred[:, :-1], y[:, 1:] - y[:, :-1], dyn_mask, float(cfg.huber_beta))
    anchor_mask = loss_mask[:, :1]
    anchor = masked_huber(pred[:, :1], torch.zeros_like(pred[:, :1]), anchor_mask, float(cfg.huber_beta))
    loss = level + float(cfg.dynamics_loss_weight) * dyn + float(cfg.anchor_loss_weight) * anchor
    return loss, {"level": float(level.detach().cpu()), "dynamics": float(dyn.detach().cpu()), "anchor": float(anchor.detach().cpu())}


@torch.no_grad()
def predict_dataset(model: nn.Module, loader: DataLoader, device: torch.device, y_scale: float) -> pd.DataFrame:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        x = batch["x"].to(device)
        pred_t = model(x).detach().cpu()
        try:
            pred = pred_t.numpy() * float(y_scale)
        except RuntimeError:
            pred = np.asarray(pred_t.tolist(), dtype=np.float32) * float(y_scale)
        for bi, item in enumerate(batch["raw"]):
            n = len(item["y"])
            metric = item["metric_mask"].astype(bool)
            delta_pred = pred[bi, :n]
            for j in np.flatnonzero(metric):
                rows.append(
                    {
                        "well": item["well"],
                        "row": int(item["row"][j]),
                        "MD": float(item["md"][j]),
                        "GR": float(item["gr"][j]),
                        "TVT_true": float(item["tvt"][j]),
                        "TVT_anchor": float(item["anchor_tvt"]),
                        "delta_true": float(item["tvt"][j] - item["anchor_tvt"]),
                        "delta_pred": float(delta_pred[j]),
                        "TVT_pred": float(item["anchor_tvt"] + delta_pred[j]),
                        "anchor_md": float(item["anchor_md"]),
                    }
                )
    return pd.DataFrame(rows)


def metric_rows(pred: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    work = pred.copy()
    work["err_model"] = work["TVT_pred"] - work["TVT_true"]
    work["err_anchor"] = work["TVT_anchor"] - work["TVT_true"]
    line_rmse = float(np.sqrt(np.mean(work["err_model"] ** 2)))
    anchor_line_rmse = float(np.sqrt(np.mean(work["err_anchor"] ** 2)))
    per = (
        work.groupby("well", observed=True)
        .agg(
            n=("row", "size"),
            model_rmse=("err_model", lambda s: float(np.sqrt(np.mean(np.asarray(s) ** 2)))),
            anchor_rmse=("err_anchor", lambda s: float(np.sqrt(np.mean(np.asarray(s) ** 2)))),
            model_mae=("err_model", lambda s: float(np.mean(np.abs(np.asarray(s))))),
            anchor_mae=("err_anchor", lambda s: float(np.mean(np.abs(np.asarray(s))))),
            delta_true_abs_p95=("delta_true", lambda s: float(np.nanpercentile(np.abs(s), 95))),
        )
        .reset_index()
    )
    per["gain_rmse"] = per["anchor_rmse"] - per["model_rmse"]
    metrics = {
        "line_rmse_model": line_rmse,
        "line_rmse_anchor": anchor_line_rmse,
        "line_gain_ft": anchor_line_rmse - line_rmse,
        "mean_well_rmse_model": float(per["model_rmse"].mean()),
        "mean_well_rmse_anchor": float(per["anchor_rmse"].mean()),
        "median_well_rmse_model": float(per["model_rmse"].median()),
        "median_well_rmse_anchor": float(per["anchor_rmse"].median()),
        "frac_wells_better": float((per["model_rmse"] < per["anchor_rmse"]).mean()),
        "n_wells": int(len(per)),
        "n_rows": int(len(work)),
    }
    return metrics, per


def train_one_fold(
    fold: int,
    train_wells: list[WellSeq],
    val_wells: list[WellSeq],
    feature_names: list[str],
    cfg: CFG,
    out_root: Path,
    device: torch.device,
) -> dict[str, float]:
    fold_dir = out_root / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    x_mean, x_std, y_scale = compute_norm(train_wells)
    train_ds = SeqDataset(train_wells, x_mean, x_std, y_scale)
    val_ds = SeqDataset(val_wells, x_mean, x_std, y_scale)
    train_loader = DataLoader(train_ds, batch_size=int(cfg.batch_size), shuffle=True, num_workers=int(cfg.num_workers), collate_fn=collate_batch, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=int(cfg.batch_size), shuffle=False, num_workers=0, collate_fn=collate_batch, pin_memory=device.type == "cuda")
    if cfg.target_mode == "integrated":
        model = IntegratedDynamicsLSTM(
            len(feature_names),
            int(cfg.hidden),
            int(cfg.layers),
            float(cfg.dropout),
            float(cfg.max_integrated_step_norm),
        ).to(device)
    elif cfg.target_mode == "direct":
        model = DynamicsLSTM(len(feature_names), int(cfg.hidden), int(cfg.layers), float(cfg.dropout)).to(device)
    else:
        raise ValueError(f"unknown target_mode={cfg.target_mode}")
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

    best_score = math.inf
    best_state = None
    best_metrics: dict[str, float] = {}
    bad = 0
    t0 = time.perf_counter()
    print(
        f"[gr-dyn-lstm] fold={fold} train_wells={len(train_wells)} val_wells={len(val_wells)} "
        f"features={len(feature_names)} y_scale={y_scale:.3f} device={device}",
        flush=True,
    )
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        losses = []
        levels = []
        dynamics = []
        anchors = []
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["loss_mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss, parts = loss_fn(pred, y, mask, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            opt.step()
            losses.append(float(loss.detach().cpu()))
            levels.append(parts["level"])
            dynamics.append(parts["dynamics"])
            anchors.append(parts["anchor"])

        pred_df = predict_dataset(model, val_loader, device, y_scale)
        metrics, _ = metric_rows(pred_df)
        score = metrics["line_rmse_model"]
        improved = score < best_score - float(cfg.min_delta)
        if improved:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = metrics
            bad = 0
        else:
            bad += 1
        rec = {
            "fold": fold,
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "level": float(np.mean(levels)),
            "dynamics": float(np.mean(dynamics)),
            "anchor_loss": float(np.mean(anchors)),
            **metrics,
            "best_line_rmse_model": float(best_score),
            "bad": bad,
            "sec": float(time.perf_counter() - t0),
        }
        with (fold_dir / "train_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[gr-dyn-lstm] fold={fold} ep={epoch:03d}/{cfg.epochs} "
            f"loss={rec['loss']:.4f} level={rec['level']:.4f} dyn={rec['dynamics']:.4f} "
            f"anchor={metrics['line_rmse_anchor']:.2f} model={metrics['line_rmse_model']:.2f} "
            f"gain={metrics['line_gain_ft']:.2f} best={best_score:.2f} bad={bad}/{cfg.patience}",
            flush=True,
        )
        if bad >= int(cfg.patience):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    pred_df = predict_dataset(model, val_loader, device, y_scale)
    pred_df["fold"] = fold
    metrics, per = metric_rows(pred_df)
    per["fold"] = fold
    pred_df.to_csv(fold_dir / "oof_predictions.csv", index=False)
    per.to_csv(fold_dir / "per_well_metrics.csv", index=False)
    payload = {
        "model_state": model.state_dict(),
        "x_mean": x_mean,
        "x_std": x_std,
        "y_scale": y_scale,
        "feature_names": feature_names,
        "cfg": asdict(cfg),
    }
    torch.save(payload, fold_dir / "model_best.pt")
    (fold_dir / "best_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_examples(pred_df, per, fold_dir, int(cfg.plot_examples), title=f"fold {fold}")
    return {"fold": fold, **metrics, **{f"best_{k}": v for k, v in best_metrics.items()}}


def plot_examples(pred: pd.DataFrame, per: pd.DataFrame, out_dir: Path, n_examples: int, title: str) -> None:
    if n_examples <= 0 or pred.empty or per.empty:
        return
    candidates = pd.concat(
        [
            per.sort_values("gain_rmse", ascending=False).head(max(1, n_examples // 3)),
            per.sort_values("gain_rmse").head(max(1, n_examples // 3)),
            per.sort_values("delta_true_abs_p95", ascending=False).head(max(1, n_examples // 3)),
        ],
        ignore_index=True,
    ).drop_duplicates("well").head(n_examples)
    if candidates.empty:
        return
    fig, axes = plt.subplots(len(candidates), 1, figsize=(14, 3.0 * len(candidates)), sharex=False)
    if len(candidates) == 1:
        axes = [axes]
    for ax, row in zip(axes, candidates.itertuples(index=False)):
        d = pred[pred["well"] == row.well].sort_values("MD")
        ax.plot(d["MD"], d["TVT_true"], color="black", lw=1.2, label="true")
        ax.plot(d["MD"], d["TVT_pred"], color="tab:red", lw=1.0, label="LSTM")
        ax.plot(d["MD"], d["TVT_anchor"], color="0.55", lw=1.0, label="anchor")
        ax.set_title(f"{row.well} | model={row.model_rmse:.2f} anchor={row.anchor_rmse:.2f} gain={row.gain_rmse:.2f}")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("MD")
    fig.suptitle(f"GR envelope dynamics LSTM examples - {title}")
    fig.tight_layout()
    fig.savefig(out_dir / "prediction_examples.png", dpi=160)
    plt.close(fig)


def aggregate_and_write(out_dir: Path, fold_rows: list[dict[str, float]], folds: list[int]) -> None:
    metrics_df = pd.DataFrame(fold_rows)
    metrics_df.to_csv(out_dir / "fold_metrics.csv", index=False)
    preds = []
    per_rows = []
    for fold in folds:
        fdir = out_dir / f"fold{fold}"
        p = fdir / "oof_predictions.csv"
        q = fdir / "per_well_metrics.csv"
        if p.exists():
            preds.append(pd.read_csv(p))
        if q.exists():
            per_rows.append(pd.read_csv(q))
    if not preds:
        return
    pred = pd.concat(preds, ignore_index=True)
    per = pd.concat(per_rows, ignore_index=True) if per_rows else pd.DataFrame()
    pred.to_csv(out_dir / "oof_predictions.csv", index=False)
    per.to_csv(out_dir / "per_well_metrics.csv", index=False)
    overall, per2 = metric_rows(pred)
    summary = {
        **overall,
        "mean_gain_rmse": float(per2["gain_rmse"].mean()),
        "median_gain_rmse": float(per2["gain_rmse"].median()),
        "p10_gain_rmse": float(per2["gain_rmse"].quantile(0.10)),
        "p90_gain_rmse": float(per2["gain_rmse"].quantile(0.90)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[gr-dyn-lstm] OOF summary")
    print(pd.Series(summary).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = CFG()
    for field, value in asdict(defaults).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true", default=value)
        elif isinstance(value, int):
            ap.add_argument(arg, type=int, default=value)
        elif isinstance(value, float):
            ap.add_argument(arg, type=float, default=value)
        else:
            ap.add_argument(arg, default=value)
    args = ap.parse_args()
    cfg = CFG(**vars(args))
    set_seed(int(cfg.seed))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if int(cfg.max_wells) > 0:
        paths = paths[: int(cfg.max_wells)]
    wells: list[WellSeq] = []
    feature_names: list[str] = []
    for path in paths:
        seq, names = load_well_sequence(path, cfg)
        if seq is None:
            continue
        wells.append(seq)
        if not feature_names:
            feature_names = names
    if not wells:
        raise RuntimeError("No wells loaded")
    (out_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    assign = fold_ids(len(wells), int(cfg.n_folds), int(cfg.seed))
    folds = parse_folds(cfg.folds, int(cfg.n_folds))
    print(
        f"[gr-dyn-lstm] wells={len(wells)} folds={folds} n_folds={cfg.n_folds} "
        f"features={len(feature_names)} device={device}",
        flush=True,
    )
    fold_rows = []
    for fold in folds:
        train = [w for i, w in enumerate(wells) if assign[i] != int(fold)]
        val = [w for i, w in enumerate(wells) if assign[i] == int(fold)]
        fold_rows.append(train_one_fold(int(fold), train, val, feature_names, cfg, out_dir, device))
        pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics_partial.csv", index=False)
    aggregate_and_write(out_dir, fold_rows, folds)
    print(f"[gr-dyn-lstm] wrote {out_dir}")


if __name__ == "__main__":
    main()
