#!/usr/bin/env python3
"""Train a non-parametric GR_h correction model by signal reconstruction.

Goal
----
Learn a sequence-to-sequence correction

    GR_h_raw/context -> GR_h_corrected

where the supervised target is the typewell GR sampled at the true TVT:

    target_i = GR_typewell(TVT_true_i)

The true TVT is used only to build this target during supervised training and
validation. It is never provided as an input feature. The resulting corrected
GR can then be used by downstream direct Typewell readers / similarity
matrices.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class CFG:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/grh_signal_reconstruction_v1"
    fold: int = 0
    n_folds: int = 5
    seed: int = 1337
    epochs: int = 40
    steps_per_epoch: int = 500
    batch_size: int = 12
    crop_len: int = 768
    channels: int = 64
    depth: int = 5
    kernel: int = 5
    dropout: float = 0.08
    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 2.0
    amp: bool = True
    target_smooth_win: int = 1
    input_smooth_wins: str = "5,21"
    loss_derivative_weight: float = 0.25
    loss_multiscale_weight: float = 0.20
    loss_identity_weight: float = 0.02
    loss_visible_weight: float = 1.0
    loss_eval_weight: float = 1.0
    patience: int = 8
    eval_wells_max: int = 0
    plot_wells: int = 12
    device: str = "auto"
    log_every: int = 50


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_ints(value: str) -> tuple[int, ...]:
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return tuple(out)


def robust_center_scale(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1.0e-6:
        scale = float(np.std(x))
    if not np.isfinite(scale) or scale < 1.0e-6:
        scale = 1.0
    return med, scale


def finite_fill(x: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    ok = np.isfinite(x)
    if ok.all():
        return x.astype(np.float32)
    if ok.sum() == 0:
        return np.full_like(x, fallback, dtype=np.float32)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]).astype(np.float32)


def smooth1d(x: np.ndarray, win: int) -> np.ndarray:
    x = finite_fill(x)
    win = max(1, int(win) | 1)
    if win <= 1:
        return x.astype(np.float32)
    pad = win // 2
    kernel = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), kernel, mode="valid")[: len(x)].astype(np.float32)


def robust_z_with(x: np.ndarray, center: float, scale: float) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - float(center)) / max(float(scale), 1.0e-6)).astype(np.float32)


def gradient_by_axis(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = finite_fill(axis)
    values = finite_fill(values)
    if len(values) < 3:
        return np.zeros_like(values, dtype=np.float32)
    axis = np.maximum.accumulate(axis.astype(np.float32))
    eps = np.linspace(0.0, 1.0e-3, len(axis), dtype=np.float32)
    return np.gradient(values, axis + eps).astype(np.float32)


def interp_typewell_gr(tvt_values: np.ndarray, t_tvt: np.ndarray, t_gr_z: np.ndarray) -> np.ndarray:
    tvt_values = np.asarray(tvt_values, dtype=np.float32)
    t_tvt = np.asarray(t_tvt, dtype=np.float32)
    t_gr_z = np.asarray(t_gr_z, dtype=np.float32)
    ok = np.isfinite(t_tvt) & np.isfinite(t_gr_z)
    out = np.full_like(tvt_values, np.nan, dtype=np.float32)
    if ok.sum() < 2:
        return out
    order = np.argsort(t_tvt[ok])
    xp = t_tvt[ok][order]
    fp = t_gr_z[ok][order]
    m = np.isfinite(tvt_values)
    out[m] = np.interp(tvt_values[m], xp, fp, left=np.nan, right=np.nan).astype(np.float32)
    return out


@dataclass
class Well:
    well_id: str
    features: np.ndarray
    target: np.ndarray
    raw_h_z: np.ndarray
    md: np.ndarray
    tvt: np.ndarray
    visible_mask: np.ndarray
    eval_mask: np.ndarray
    valid_mask: np.ndarray


def load_npz_well(path: Path, smooth_wins: tuple[int, ...], target_smooth_win: int) -> Well | None:
    with np.load(path, allow_pickle=False) as z:
        well_id = str(z["well_id"])
        md = finite_fill(z["h_MD"])
        x = finite_fill(z["h_X"])
        y = finite_fill(z["h_Y"])
        zz = finite_fill(z["h_Z"])
        h_gr_raw = finite_fill(z["h_GR"], fallback=float(np.nanmedian(z["h_GR"])))
        tvt = np.asarray(z["h_TVT"], dtype=np.float32)
        tvt_input = np.asarray(z["h_TVT_input"], dtype=np.float32)
        t_tvt = np.asarray(z["t_TVT"], dtype=np.float32)
        t_gr = finite_fill(z["t_GR"], fallback=float(np.nanmedian(z["t_GR"])))
        eval_mask = np.asarray(z["h_eval_mask"], dtype=bool) & np.isfinite(tvt)
        visible_mask = np.asarray(z["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)

    if len(h_gr_raw) < 128 or len(t_gr) < 32 or np.isfinite(tvt).sum() < 64:
        return None

    t_center, t_scale = robust_center_scale(t_gr)
    h_center, h_scale = robust_center_scale(h_gr_raw)
    h_z = robust_z_with(h_gr_raw, h_center, h_scale)
    t_gr_s = smooth1d(t_gr, target_smooth_win)
    t_gr_z = robust_z_with(t_gr_s, t_center, t_scale)
    target = interp_typewell_gr(tvt, t_tvt, t_gr_z)
    valid_mask = np.isfinite(target) & np.isfinite(h_z)
    if valid_mask.sum() < 64:
        return None

    visible = np.isfinite(tvt_input)
    anchor_idx = int(np.flatnonzero(visible)[-1]) if visible.any() else 0
    rel_md = (md - float(md[anchor_idx])) / 5000.0
    rel_x = robust_z_with(x - float(x[anchor_idx]), 0.0, max(np.nanstd(x - float(x[anchor_idx])), 1.0))
    rel_y = robust_z_with(y - float(y[anchor_idx]), 0.0, max(np.nanstd(y - float(y[anchor_idx])), 1.0))
    rel_z = (zz - float(zz[anchor_idx])) / 1000.0
    dx = gradient_by_axis(md, x)
    dy = gradient_by_axis(md, y)
    dz = gradient_by_axis(md, zz)
    speed = np.sqrt(dx * dx + dy * dy + dz * dz).astype(np.float32)
    inc = np.abs(dz) / np.maximum(speed, 1.0e-6)
    grad = gradient_by_axis(md, h_z)
    curv = gradient_by_axis(md, grad)
    amp_31 = smooth1d(np.abs(h_z - smooth1d(h_z, 31)), 31)

    channels = [
        h_z,
        gradient_by_axis(md, h_z),
        robust_z_with(curv, 0.0, max(np.nanstd(curv), 1.0e-6)),
        robust_z_with(amp_31, 0.0, max(np.nanstd(amp_31), 1.0e-6)),
        rel_md.astype(np.float32),
        rel_z.astype(np.float32),
        rel_x.astype(np.float32),
        rel_y.astype(np.float32),
        robust_z_with(dx, 0.0, max(np.nanstd(dx), 1.0e-6)),
        robust_z_with(dy, 0.0, max(np.nanstd(dy), 1.0e-6)),
        robust_z_with(dz, 0.0, max(np.nanstd(dz), 1.0e-6)),
        robust_z_with(inc, 0.0, max(np.nanstd(inc), 1.0e-6)),
        visible_mask.astype(np.float32),
    ]
    for win in smooth_wins:
        hs = smooth1d(h_z, win)
        channels.append(hs)
        channels.append(robust_z_with(h_z - hs, 0.0, max(np.nanstd(h_z - hs), 1.0e-6)))
    features = np.stack([np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0) for c in channels]).astype(np.float32)
    return Well(
        well_id=well_id,
        features=features,
        target=np.nan_to_num(target, nan=0.0).astype(np.float32),
        raw_h_z=h_z.astype(np.float32),
        md=md.astype(np.float32),
        tvt=tvt.astype(np.float32),
        visible_mask=visible_mask.astype(bool),
        eval_mask=eval_mask.astype(bool),
        valid_mask=valid_mask.astype(bool),
    )


def load_wells(data_dir: Path, cfg: CFG) -> list[Well]:
    smooth_wins = parse_ints(cfg.input_smooth_wins)
    wells = []
    for path in sorted(data_dir.glob("*.npz")):
        w = load_npz_well(path, smooth_wins, cfg.target_smooth_win)
        if w is not None:
            wells.append(w)
    if not wells:
        raise RuntimeError(f"No valid wells found in {data_dir}")
    return wells


def split_wells(wells: list[Well], n_folds: int, fold: int) -> tuple[list[Well], list[Well]]:
    ordered = sorted(wells, key=lambda w: w.well_id)
    val = [w for i, w in enumerate(ordered) if i % int(n_folds) == int(fold)]
    train = [w for i, w in enumerate(ordered) if i % int(n_folds) != int(fold)]
    return train, val


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int, dropout: float):
        super().__init__()
        pad = kernel // 2
        groups = 8 if cout % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, kernel, padding=pad),
            nn.GroupNorm(groups, cout),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(cout, cout, kernel, padding=pad),
            nn.GroupNorm(groups, cout),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GRCorrectionUNet1D(nn.Module):
    def __init__(self, in_channels: int, channels: int = 64, depth: int = 5, kernel: int = 5, dropout: float = 0.08):
        super().__init__()
        self.depth = int(depth)
        downs = []
        pools = []
        cin = in_channels
        c = int(channels)
        for i in range(self.depth):
            cout = c * (2**i)
            downs.append(ConvBlock(cin, cout, kernel, dropout))
            pools.append(nn.AvgPool1d(2, ceil_mode=True))
            cin = cout
        self.downs = nn.ModuleList(downs)
        self.pools = nn.ModuleList(pools)
        self.mid = ConvBlock(cin, cin * 2, kernel, dropout)
        up_blocks = []
        up_proj = []
        cur = cin * 2
        for i in reversed(range(self.depth)):
            skip = c * (2**i)
            up_proj.append(nn.Conv1d(cur, skip, 1))
            up_blocks.append(ConvBlock(skip * 2, skip, kernel, dropout))
            cur = skip
        self.up_proj = nn.ModuleList(up_proj)
        self.up_blocks = nn.ModuleList(up_blocks)
        self.head = nn.Sequential(
            nn.Conv1d(cur, cur, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(cur, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        y = x
        for block, pool in zip(self.downs, self.pools):
            y = block(y)
            skips.append(y)
            y = pool(y)
        y = self.mid(y)
        for proj, block, skip in zip(self.up_proj, self.up_blocks, reversed(skips)):
            y = F.interpolate(y, size=skip.shape[-1], mode="linear", align_corners=False)
            y = proj(y)
            y = block(torch.cat([y, skip], dim=1))
        return self.head(y).squeeze(1)


def sample_batch(wells: list[Well], cfg: CFG, rng: np.random.Generator, device: torch.device) -> dict[str, torch.Tensor]:
    xs, ys, masks, raw, eval_masks, visible_masks = [], [], [], [], [], []
    for _ in range(int(cfg.batch_size)):
        w = wells[int(rng.integers(len(wells)))]
        valid_idx = np.flatnonzero(w.valid_mask)
        if valid_idx.size:
            center = int(rng.choice(valid_idx))
        else:
            center = int(rng.integers(len(w.target)))
        if len(w.target) <= cfg.crop_len:
            start = 0
        else:
            start = int(np.clip(center - cfg.crop_len // 2, 0, len(w.target) - cfg.crop_len))
        end = min(start + cfg.crop_len, len(w.target))
        if end - start < cfg.crop_len:
            start = max(0, end - cfg.crop_len)
        sl = slice(start, end)
        x = w.features[:, sl]
        y = w.target[sl]
        m = w.valid_mask[sl]
        r = w.raw_h_z[sl]
        ev = w.eval_mask[sl]
        vi = w.visible_mask[sl]
        pad = cfg.crop_len - x.shape[-1]
        if pad > 0:
            x = np.pad(x, ((0, 0), (0, pad)), mode="edge")
            y = np.pad(y, (0, pad), mode="edge")
            m = np.pad(m, (0, pad), constant_values=False)
            r = np.pad(r, (0, pad), mode="edge")
            ev = np.pad(ev, (0, pad), constant_values=False)
            vi = np.pad(vi, (0, pad), constant_values=False)
        xs.append(x)
        ys.append(y)
        masks.append(m)
        raw.append(r)
        eval_masks.append(ev)
        visible_masks.append(vi)
    return {
        "x": torch.as_tensor(np.stack(xs), dtype=torch.float32, device=device),
        "y": torch.as_tensor(np.stack(ys), dtype=torch.float32, device=device),
        "mask": torch.as_tensor(np.stack(masks), dtype=torch.bool, device=device),
        "raw": torch.as_tensor(np.stack(raw), dtype=torch.float32, device=device),
        "eval_mask": torch.as_tensor(np.stack(eval_masks), dtype=torch.bool, device=device),
        "visible_mask": torch.as_tensor(np.stack(visible_masks), dtype=torch.bool, device=device),
    }


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.any():
        return x[mask].mean()
    return x.mean() * 0.0


def reconstruction_loss(pred: torch.Tensor, batch: dict[str, torch.Tensor], cfg: CFG) -> tuple[torch.Tensor, dict[str, float]]:
    mask = batch["mask"]
    point = F.huber_loss(pred[mask], batch["y"][mask], delta=1.0) if mask.any() else pred.sum() * 0.0
    loss = point
    der = pred[:, 1:] - pred[:, :-1]
    target_der = batch["y"][:, 1:] - batch["y"][:, :-1]
    dmask = mask[:, 1:] & mask[:, :-1]
    dloss = F.huber_loss(der[dmask], target_der[dmask], delta=0.5) if dmask.any() else pred.sum() * 0.0
    loss = loss + float(cfg.loss_derivative_weight) * dloss
    ms_loss = pred.sum() * 0.0
    for stride in (4, 16):
        if pred.shape[-1] >= stride * 2:
            p = F.avg_pool1d(pred[:, None], stride, stride).squeeze(1)
            y = F.avg_pool1d(batch["y"][:, None], stride, stride).squeeze(1)
            m = F.avg_pool1d(mask.float()[:, None], stride, stride).squeeze(1) > 0.75
            ms_loss = ms_loss + (F.huber_loss(p[m], y[m], delta=1.0) if m.any() else pred.sum() * 0.0)
    loss = loss + float(cfg.loss_multiscale_weight) * ms_loss
    identity = masked_mean((pred - batch["raw"]).abs(), mask)
    loss = loss + float(cfg.loss_identity_weight) * identity
    return loss, {
        "point": float(point.detach().cpu()),
        "derivative": float(dloss.detach().cpu()),
        "multiscale": float(ms_loss.detach().cpu()),
        "identity": float(identity.detach().cpu()),
    }


@torch.no_grad()
def predict_well(model: nn.Module, well: Well, device: torch.device, chunk_len: int = 2048) -> np.ndarray:
    model.eval()
    out = np.full(len(well.target), np.nan, dtype=np.float32)
    for lo in range(0, len(well.target), chunk_len):
        hi = min(len(well.target), lo + chunk_len)
        x = well.features[:, lo:hi]
        orig = x.shape[-1]
        min_len = 32
        if orig < min_len:
            x = np.pad(x, ((0, 0), (0, min_len - orig)), mode="edge")
        with torch.no_grad():
            pred = model(torch.as_tensor(x[None], dtype=torch.float32, device=device))[0, :orig]
        # Use tolist() instead of Tensor.numpy() so the script also runs in
        # environments where PyTorch was built against an older NumPy ABI.
        out[lo:hi] = np.asarray(pred.detach().cpu().float().tolist(), dtype=np.float32)
    return out


def calc_metrics(pred: np.ndarray, well: Well, mask: np.ndarray) -> dict[str, float]:
    ok = mask & well.valid_mask & np.isfinite(pred) & np.isfinite(well.target)
    if ok.sum() == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "median_abs": float("nan"),
            "corr": float("nan"),
            "raw_rmse": float("nan"),
            "raw_mae": float("nan"),
            "raw_corr": float("nan"),
            "zero_rmse": float("nan"),
            "zero_mae": float("nan"),
            "n": 0,
        }
    err = pred[ok] - well.target[ok]
    raw_err = well.raw_h_z[ok] - well.target[ok]
    zero_err = well.target[ok]
    corr = float(np.corrcoef(pred[ok], well.target[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    raw_corr = float(np.corrcoef(well.raw_h_z[ok], well.target[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    return {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
        "median_abs": float(np.median(np.abs(err))),
        "corr": corr,
        "raw_rmse": float(np.sqrt(np.mean(raw_err * raw_err))),
        "raw_mae": float(np.mean(np.abs(raw_err))),
        "raw_corr": raw_corr,
        "zero_rmse": float(np.sqrt(np.mean(zero_err * zero_err))),
        "zero_mae": float(np.mean(np.abs(zero_err))),
        "n": int(ok.sum()),
    }


@torch.no_grad()
def evaluate(model: nn.Module, wells: list[Well], device: torch.device, max_wells: int = 0) -> tuple[dict[str, float], pd.DataFrame]:
    rows = []
    use = wells[: int(max_wells)] if max_wells and max_wells > 0 else wells
    for w in use:
        pred = predict_well(model, w, device)
        for name, mask in (("all", w.valid_mask), ("eval", w.eval_mask), ("visible", w.visible_mask)):
            m = calc_metrics(pred, w, mask)
            rows.append({"well_id": w.well_id, "split": name, **m})
    df = pd.DataFrame(rows)
    summary: dict[str, float] = {}
    for split in ("all", "eval", "visible"):
        sub = df[df["split"] == split]
        if len(sub):
            for col in ("rmse", "mae", "median_abs", "corr", "raw_rmse", "raw_mae", "raw_corr", "zero_rmse", "zero_mae"):
                summary[f"{split}_{col}_mean"] = float(sub[col].mean())
                summary[f"{split}_{col}_median"] = float(sub[col].median())
            summary[f"{split}_beats_raw_frac"] = float((sub["rmse"] < sub["raw_rmse"]).mean())
            summary[f"{split}_beats_zero_frac"] = float((sub["rmse"] < sub["zero_rmse"]).mean())
    return summary, df


def plot_examples(model: nn.Module, wells: list[Well], out_dir: Path, device: torch.device, n: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for w in wells:
        pred = predict_well(model, w, device)
        m = calc_metrics(pred, w, w.eval_mask)
        rows.append((m["rmse"] - m["raw_rmse"], w, pred, m))
    rows = sorted(rows, key=lambda x: (np.nan_to_num(x[0], nan=0.0)))
    selected = rows[: max(1, n // 2)] + rows[-max(1, n - max(1, n // 2)) :]
    for rank, (_, w, pred, m) in enumerate(selected, 1):
        fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
        ax[0].plot(w.md, w.raw_h_z, color="tab:gray", lw=0.9, label="raw GR_h z")
        ax[0].plot(w.md, w.target, color="black", lw=1.0, label="target GR_type(TVT_true) z")
        ax[0].plot(w.md, pred, color="tab:red", lw=1.0, label="corrected pred")
        ax[0].legend(ncol=3, fontsize=8)
        ax[0].set_title(
            f"{w.well_id} eval_rmse={m['rmse']:.3f} raw={m['raw_rmse']:.3f} "
            f"zero={m['zero_rmse']:.3f} corr={m['corr']:.3f} raw_corr={m['raw_corr']:.3f}"
        )
        ax[1].plot(w.md, pred - w.target, color="tab:red", lw=0.8, label="pred-target")
        ax[1].plot(w.md, w.raw_h_z - w.target, color="tab:gray", lw=0.8, alpha=0.7, label="raw-target")
        ax[1].legend(fontsize=8)
        ax[2].plot(w.md, w.tvt, color="black", lw=1.0, label="TVT true")
        ax[2].fill_between(w.md, 0, 1, where=w.visible_mask, transform=ax[2].get_xaxis_transform(), color="tab:green", alpha=0.12, label="visible")
        ax[2].fill_between(w.md, 0, 1, where=w.eval_mask, transform=ax[2].get_xaxis_transform(), color="tab:orange", alpha=0.12, label="eval")
        ax[2].legend(fontsize=8)
        ax[2].set_xlabel("MD")
        fig.tight_layout()
        fig.savefig(out_dir / f"{rank:02d}_{w.well_id}.png", dpi=140)
        plt.close(fig)


def parse_args() -> CFG:
    p = argparse.ArgumentParser(description=__doc__)
    for field, value in asdict(CFG()).items():
        name = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(name, action=argparse.BooleanOptionalAction, default=value)
        else:
            p.add_argument(name, type=type(value), default=value)
    return CFG(**vars(p.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed + cfg.fold)
    out_dir = Path(cfg.out_dir) / f"fold{cfg.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    wells = load_wells(Path(cfg.data_dir), cfg)
    train_wells, val_wells = split_wells(wells, cfg.n_folds, cfg.fold)
    in_channels = int(train_wells[0].features.shape[0])
    model = GRCorrectionUNet1D(in_channels, cfg.channels, cfg.depth, cfg.kernel, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.amp and device.type == "cuda"))
    rng = np.random.default_rng(cfg.seed + 1000 * cfg.fold)
    print(
        json.dumps(
            {
                "device": str(device),
                "wells": len(wells),
                "train_wells": len(train_wells),
                "val_wells": len(val_wells),
                "in_channels": in_channels,
                "params": int(sum(p.numel() for p in model.parameters())),
            }
        ),
        flush=True,
    )
    best = float("inf")
    best_epoch = -1
    bad = 0
    history = []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        parts_acc: dict[str, list[float]] = {}
        nonfinite = False
        for step in range(1, cfg.steps_per_epoch + 1):
            batch = sample_batch(train_wells, cfg, rng, device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg.amp and device.type == "cuda")):
                pred = model(batch["x"])
                loss, parts = reconstruction_loss(pred, batch, cfg)
            if not torch.isfinite(loss):
                print(
                    f"[grcorr] nonfinite_loss epoch={ep} step={step} "
                    f"loss={float(loss.detach().cpu())}",
                    flush=True,
                )
                nonfinite = True
                break
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            for k, v in parts.items():
                parts_acc.setdefault(k, []).append(v)
            if cfg.log_every and step % cfg.log_every == 0:
                print(
                    f"[grcorr] ep={ep:03d} step={step:04d}/{cfg.steps_per_epoch} "
                    f"loss={np.mean(losses):.4f} point={np.mean(parts_acc.get('point',[np.nan])):.4f} "
                    f"sec={time.time()-t0:.1f}",
                    flush=True,
                )
        if nonfinite:
            break
        val_metrics, val_df = evaluate(model, val_wells, device, cfg.eval_wells_max)
        row = {
            "epoch": ep,
            "train_loss": float(np.mean(losses)),
            "sec": time.time() - t0,
            **{f"train_{k}": float(np.mean(v)) for k, v in parts_acc.items()},
            **val_metrics,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
        val_df.to_csv(out_dir / "val_per_well_latest.csv", index=False)
        print(json.dumps(row), flush=True)
        score = row.get("eval_rmse_mean", float("nan"))
        if np.isfinite(score) and score < best:
            best = float(score)
            best_epoch = ep
            bad = 0
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "in_channels": in_channels}, out_dir / "best_grcorr.pt")
            val_df.to_csv(out_dir / "val_per_well_best.csv", index=False)
            plot_examples(model, val_wells, out_dir / "figures_best", device, cfg.plot_wells)
        else:
            bad += 1
            if cfg.patience > 0 and bad >= cfg.patience:
                print(f"[grcorr] early_stop epoch={ep} best_epoch={best_epoch} best={best:.4f}", flush=True)
                break
    summary = {"best_epoch": best_epoch, "best_eval_rmse_mean": best, "config": asdict(cfg)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
