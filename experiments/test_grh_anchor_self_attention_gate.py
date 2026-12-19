#!/usr/bin/env python3
"""GR_h-only anchor confidence gate.

Goal
----
Test the hypothesis that horizontal GR context alone can identify intervals
where the anchor should be trusted and typewell alignment should be secondary.

The model does not see typewell GR, surfaces, Z, or true TVT.  It sees only
horizontal GR-derived raw channels and self-attention context along MD.

Target per horizontal row:
    anchor_safe = abs(TVT_true - TVT_anchor) <= threshold_ft

This is intentionally a diagnostic classifier, not a final TVT predictor.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-6 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    z = (x - med) / scale
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def minmax_rel(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = np.nanmin(x), np.nanmax(x)
    span = hi - lo
    if not np.isfinite(span) or span < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return (((x - lo) / span) * 2.0 - 1.0).astype(np.float32)


def simple_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = y_true.astype(bool)
    ok = np.isfinite(score)
    y_true, score = y_true[ok], score[ok]
    n_pos = int(y_true.sum())
    n_neg = int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1, dtype=np.float64)
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return float("nan")
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def float_tensor(x: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert NumPy arrays to torch tensors, with a Windows NumPy-2 fallback.

    Some local PyTorch builds in this workspace were compiled against NumPy 1.x
    and cannot use torch.from_numpy under NumPy 2.x.  RunPod/Kaggle use the fast
    path; the fallback keeps local smoke tests possible.
    """
    try:
        t = torch.from_numpy(x.astype(np.float32, copy=False))
    except RuntimeError as exc:
        if "Numpy is not available" not in str(exc):
            raise
        t = torch.tensor(x.astype(np.float32).tolist(), dtype=torch.float32)
    return t if device is None else t.to(device)


def tensor_to_numpy(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu()
    try:
        return x.numpy()
    except RuntimeError as exc:
        if "Numpy is not available" not in str(exc):
            raise
        return np.asarray(x.tolist(), dtype=np.float32)


def list_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in (data_dir / "train").glob("*__horizontal_well.csv"))


def fold_wells(wells: list[str], n_folds: int, fold: int) -> tuple[list[str], list[str]]:
    val = [w for i, w in enumerate(wells) if i % n_folds == fold]
    train = [w for i, w in enumerate(wells) if i % n_folds != fold]
    return train, val


def load_well(data_dir: Path, well: str, safe_threshold: float) -> dict:
    h = pd.read_csv(data_dir / "train" / f"{well}__horizontal_well.csv")
    md = h["MD"].to_numpy(np.float32)
    gr = h["GR"].to_numpy(np.float32)
    tvt = h["TVT"].to_numpy(np.float32)
    tvt_input = h["TVT_input"].to_numpy(np.float32)
    anchor = pd.Series(tvt_input).ffill().bfill().to_numpy(np.float32)

    gr_valid = np.isfinite(gr).astype(np.float32)
    gr_z = robust_z(gr)
    # Raw-GR self context only: GR level, GR presence, and relative MD position.
    # MD position is positional context, not a geometry prior.
    x = np.stack([gr_z, gr_valid, minmax_rel(md)], axis=1).astype(np.float32)

    valid = np.isfinite(gr) & np.isfinite(tvt) & np.isfinite(anchor)
    eval_mask = valid & ~np.isfinite(tvt_input)
    if eval_mask.sum() == 0:
        eval_mask = valid.copy()
    delta = tvt - anchor
    safe = (np.abs(delta) <= safe_threshold) & valid

    return {
        "well": well,
        "md": md,
        "x": x,
        "tvt": tvt,
        "anchor": anchor,
        "delta": delta.astype(np.float32),
        "safe": safe.astype(np.float32),
        "valid": valid.astype(bool),
        "eval_mask": eval_mask.astype(bool),
    }


def assert_well_sane(w: dict) -> None:
    n = len(w["md"])
    assert w["x"].shape == (n, 3), (w["well"], w["x"].shape, n)
    for k in ["tvt", "anchor", "safe", "eval_mask"]:
        assert len(w[k]) == n, (w["well"], k, len(w[k]), n)
    assert np.isfinite(w["x"]).all(), w["well"]
    assert w["eval_mask"].sum() > 0, w["well"]


class RandomCropDataset(Dataset):
    def __init__(self, wells: list[dict], crop: int, samples: int, seed: int) -> None:
        self.wells = wells
        self.crop = int(crop)
        self.samples = int(samples)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, idx: int) -> dict:
        w = self.wells[int(self.rng.integers(0, len(self.wells)))]
        n = len(w["md"])
        if n <= self.crop:
            lo, hi = 0, n
        else:
            # Bias crops toward the masked/eval part, because that is the real use case.
            eval_idx = np.flatnonzero(w["eval_mask"])
            if len(eval_idx) and self.rng.random() < 0.8:
                center = int(self.rng.choice(eval_idx))
                lo = max(0, min(n - self.crop, center - self.crop // 2))
            else:
                lo = int(self.rng.integers(0, n - self.crop + 1))
            hi = lo + self.crop

        x = w["x"][lo:hi]
        y = w["safe"][lo:hi]
        mask = w["eval_mask"][lo:hi].astype(np.float32)

        pad = self.crop - len(x)
        if pad > 0:
            x = np.pad(x, ((0, pad), (0, 0)), constant_values=0.0)
            y = np.pad(y, (0, pad), constant_values=0.0)
            mask = np.pad(mask, (0, pad), constant_values=0.0)

        return {
            "x": float_tensor(x),
            "y": float_tensor(y),
            "mask": float_tensor(mask),
        }


class GRHSelfAttentionGate(nn.Module):
    def __init__(self, in_ch: int = 3, dim: int = 64, layers: int = 3, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(in_ch, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.local = nn.Sequential(
            nn.Conv1d(dim, dim, 5, padding=2, groups=max(1, dim // 8)),
            nn.GELU(),
            nn.Conv1d(dim, dim, 1),
            nn.GELU(),
        )
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.encoder(h)
        local = self.local(h.transpose(1, 2)).transpose(1, 2)
        return self.head(h + local).squeeze(-1)


@dataclass
class Metrics:
    auc: float
    prevalence: float
    anchor_rmse_all: float
    precision_p80: float
    coverage_p80: float
    anchor_rmse_p80: float
    precision_p90: float
    coverage_p90: float
    anchor_rmse_p90: float
    precision_p95: float
    coverage_p95: float
    anchor_rmse_p95: float


@torch.no_grad()
def predict_well(model: nn.Module, w: dict, device: torch.device, crop: int) -> np.ndarray:
    model.eval()
    x = w["x"]
    n = len(x)
    logits_sum = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    stride = max(64, crop // 2)
    starts = list(range(0, max(1, n - crop + 1), stride))
    if not starts or starts[-1] != max(0, n - crop):
        starts.append(max(0, n - crop))
    for lo in starts:
        hi = min(n, lo + crop)
        chunk = x[lo:hi]
        pad = crop - len(chunk)
        if pad > 0:
            chunk = np.pad(chunk, ((0, pad), (0, 0)), constant_values=0.0)
        xt = float_tensor(chunk[None], device=device)
        pred = tensor_to_numpy(model(xt))[0, : hi - lo]
        logits_sum[lo:hi] += pred
        counts[lo:hi] += 1
    return (logits_sum / np.maximum(counts, 1)).astype(np.float32)


def evaluate(model: nn.Module, wells: list[dict], device: torch.device, crop: int) -> tuple[Metrics, pd.DataFrame]:
    rows = []
    for w in wells:
        logits = predict_well(model, w, device, crop)
        prob = 1.0 / (1.0 + np.exp(-logits))
        m = w["eval_mask"] & np.isfinite(w["delta"])
        for i in np.flatnonzero(m):
            rows.append(
                {
                    "well": w["well"],
                    "row": int(i),
                    "MD": float(w["md"][i]),
                    "TVT_true": float(w["tvt"][i]),
                    "TVT_anchor": float(w["anchor"][i]),
                    "delta": float(w["delta"][i]),
                    "safe": int(w["safe"][i] > 0.5),
                    "p_anchor_safe": float(prob[i]),
                }
            )
    df = pd.DataFrame(rows)
    y = df["safe"].to_numpy(bool)
    p = df["p_anchor_safe"].to_numpy(np.float32)
    delta = df["delta"].to_numpy(np.float32)

    def at(q: float) -> tuple[float, float, float]:
        thr = float(np.quantile(p, q))
        sel = p >= thr
        if not sel.any():
            return float("nan"), 0.0, float("nan")
        precision = float(y[sel].mean())
        coverage = float(sel.mean())
        armse = float(np.sqrt(np.mean(delta[sel] ** 2)))
        return precision, coverage, armse

    p80, c80, r80 = at(0.80)
    p90, c90, r90 = at(0.90)
    p95, c95, r95 = at(0.95)
    metrics = Metrics(
        auc=simple_auc(y, p),
        prevalence=float(y.mean()) if len(y) else float("nan"),
        anchor_rmse_all=float(np.sqrt(np.mean(delta**2))) if len(delta) else float("nan"),
        precision_p80=p80,
        coverage_p80=c80,
        anchor_rmse_p80=r80,
        precision_p90=p90,
        coverage_p90=c90,
        anchor_rmse_p90=r90,
        precision_p95=p95,
        coverage_p95=c95,
        anchor_rmse_p95=r95,
    )
    return metrics, df


def train_fold(args: argparse.Namespace, fold: int) -> dict:
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    wells_all = list_wells(Path(args.data_dir))
    train_ids, val_ids = fold_wells(wells_all, args.n_folds, fold)
    train_wells = [load_well(Path(args.data_dir), w, args.safe_threshold) for w in train_ids]
    val_wells = [load_well(Path(args.data_dir), w, args.safe_threshold) for w in val_ids]
    for w in train_wells[:10] + val_wells[:10]:
        assert_well_sane(w)

    pos = sum(float(w["safe"][w["eval_mask"]].sum()) for w in train_wells)
    neg = sum(float(w["eval_mask"].sum() - w["safe"][w["eval_mask"]].sum()) for w in train_wells)
    pos_weight = torch.tensor([max(1.0, neg / max(pos, 1.0))], dtype=torch.float32, device=device)

    model = GRHSelfAttentionGate(dim=args.dim, layers=args.layers, heads=args.heads, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    ds = RandomCropDataset(train_wells, crop=args.crop, samples=args.steps_per_epoch * args.batch_size, seed=args.seed + fold)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    out_dir = Path(args.out_dir) / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    best = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in dl:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            logits = model(x)
            raw = loss_fn(logits, y)
            loss = (raw * mask).sum() / mask.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        metrics, pred_df = evaluate(model, val_wells, device, args.crop)
        row = {"fold": fold, "epoch": ep, "train_loss": float(np.mean(losses)), **asdict(metrics), "sec": time.time() - t0}
        print("[grh_gate] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if metrics.auc > best_auc:
            best_auc = metrics.auc
            best = row
            torch.save({"model": model.state_dict(), "args": vars(args), "metrics": row}, out_dir / "best.pt")
            pred_df.to_csv(out_dir / "val_predictions.csv", index=False)
        if ep >= args.min_epochs and ep - int(best["epoch"]) >= args.patience:
            break
    pd.DataFrame([best]).to_csv(out_dir / "best_metrics.csv", index=False)
    return best


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", default="outputs/grh_anchor_self_attention_gate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--folds", default="0")
    p.add_argument("--safe-threshold", type=float, default=4.0)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps-per-epoch", type=int, default=80)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--min-epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    seed_everything(args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out_dir) / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    fold_ids = [int(x) for x in args.folds.split(",") if x.strip()]
    rows = [train_fold(args, fold) for fold in fold_ids]
    pd.DataFrame(rows).to_csv(Path(args.out_dir) / "summary.csv", index=False)


if __name__ == "__main__":
    main()
