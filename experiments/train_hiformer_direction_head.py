#!/usr/bin/env python3
"""Train a direction head on frozen HiFormer rupture/event features.

The objective is deliberately narrow:

  1. Freeze a trained HiFormer aligner.
  2. Detect h.block1 energy peaks as rupture candidates.
  3. Label each event from the local change in TVT_true - anchor:
       down / neutral / up.
  4. Train a small classifier on frozen block features around each event.

This tests whether the existing HiFormer blocks contain the information needed
to decide direction without changing the alignment model yet.

Checkpoint contents are audit-oriented:

  - direction head weights;
  - feature scaler;
  - feature names and block groups;
  - first-layer weight norms by block group;
  - activation/feature preservation stats;
  - validation predictions and confusion matrix.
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
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from analyze_hiformer_energy_peak_directions import (  # noqa: E402
    detect_local_peaks,
    label_event,
    moving_average,
)
from inspect_hiformer_conv_blocks_across_checkpoints import (  # noqa: E402
    activation_energy,
    build_model_for_checkpoint,
    forward_with_captures,
    load_modules,
    load_well,
    slice_model_outputs,
)


DEFAULT_CKPT = (
    ROOT
    / "outputs/runpod_hiformer_snapshot_20260707/hiformer_out_gr_causal_xyz_f1/fold1/best.pt"
)
DEFAULT_OUT = ROOT / "outputs/hiformer_direction_head_oof2_fold1"
CLASS_TO_ID = {"down": 0, "neutral": 1, "up": 2}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}


@dataclass
class FeatureBundle:
    X: np.ndarray
    y: np.ndarray
    rows: list[dict[str, Any]]
    feature_names: list[str]
    feature_groups: dict[str, list[int]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_train_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in (data_dir / "train").glob("*__horizontal_well.csv"))


def fold_wells(wells: list[str], n_folds: int, fold: int) -> tuple[list[str], list[str]]:
    val = [w for i, w in enumerate(wells) if i % n_folds == fold]
    train = [w for i, w in enumerate(wells) if i % n_folds != fold]
    return train, val


def tensor_lc(x: torch.Tensor, target_len: int) -> np.ndarray:
    """Convert captured [B,C,L] or [B,L,C] activation to [L,C]."""
    y = x.float()
    if y.ndim != 3:
        raise ValueError(f"expected 3D tensor, got {tuple(y.shape)}")
    if y.shape[1] <= y.shape[2]:  # [B,C,L]
        z = y
    else:  # [B,L,C]
        z = y.transpose(1, 2)
    if z.shape[-1] != target_len:
        z = F.interpolate(z, size=target_len, mode="linear", align_corners=False)
    return np.asarray(z[0].transpose(0, 1).detach().cpu().tolist(), dtype=np.float32)


def robust_channel_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(x, axis=0)
    mad = np.nanmedian(np.abs(x - med), axis=0)
    scale = 1.4826 * mad
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    return med.astype(np.float32), scale.astype(np.float32)


def summarize_window(arr: np.ndarray, md: np.ndarray, center_idx: int, lo: float, hi: float) -> np.ndarray:
    center = float(md[center_idx])
    mask = (md >= center + lo) & (md <= center + hi)
    if mask.sum() == 0:
        return np.zeros(arr.shape[1], dtype=np.float32)
    return np.nanmean(arr[mask], axis=0).astype(np.float32)


def layer_features(
    name: str,
    arr: np.ndarray,
    md: np.ndarray,
    idx: int,
    before_ft: float,
    after_ft: float,
    gap_ft: float,
) -> tuple[np.ndarray, list[str]]:
    """Feature vector for one layer around an event."""
    center = arr[idx]
    before = summarize_window(arr, md, idx, -before_ft, -gap_ft)
    after = summarize_window(arr, md, idx, gap_ft, after_ft)
    diff = after - before
    contrast = center - 0.5 * (before + after)
    vec = np.concatenate([center, before, after, diff, contrast]).astype(np.float32)
    names = []
    n_ch = arr.shape[1]
    for part in ("center", "before", "after", "after_minus_before", "center_minus_context"):
        names.extend([f"{name}.{part}.c{i}" for i in range(n_ch)])
    return vec, names


@torch.no_grad()
def extract_events_for_well(
    hiformer,
    train_module,
    well_id: str,
    data_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
    split_name: str,
) -> tuple[list[np.ndarray], list[int], list[dict[str, Any]], list[str], dict[str, list[int]]]:
    well = load_well(train_module, well_id, data_dir)
    out, captures, orig_len = forward_with_captures(hiformer, train_module, well, device)
    out = slice_model_outputs(out, orig_len)

    md = np.asarray(well["md"], dtype=np.float32)
    tvt = np.asarray(well["true_tvt"], dtype=np.float32)
    anchor = np.asarray(well["anchor_tvt"], dtype=np.float32)
    delta = tvt - anchor
    eval_mask = np.asarray(well["eval_mask"], dtype=bool) & np.isfinite(delta)
    if eval_mask.sum() < args.min_eval_rows:
        return [], [], [], [], {}

    required = {
        "stem": "horizontal_encoder.stem",
        "block1": "horizontal_encoder.block1",
        "block2": "horizontal_encoder.block2",
        "out": "horizontal_encoder.out_proj",
    }
    arrays = {}
    for group, layer_name in required.items():
        if layer_name not in captures:
            raise RuntimeError(f"missing capture {layer_name}")
        arrays[group] = tensor_lc(captures[layer_name], len(md))
    if "h_feats" in out:
        arrays["h_feats"] = tensor_lc(out["h_feats"].detach().cpu(), len(md))

    energy_raw = activation_energy(captures["horizontal_encoder.block1"], len(md))
    energy = moving_average(energy_raw, args.energy_smooth_radius)
    peaks = detect_local_peaks(energy, md, eval_mask, args.peak_quantile, args.min_peak_distance_ft)

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    meta_rows: list[dict[str, Any]] = []
    feature_names: list[str] = []
    feature_groups: dict[str, list[int]] = {}

    for idx in peaks:
        lab = label_event(
            md,
            delta,
            eval_mask,
            idx,
            args.before_ft,
            args.after_ft,
            args.gap_ft,
            args.direction_threshold_ft,
        )
        direction = lab["direction"]
        if direction not in CLASS_TO_ID:
            continue
        parts = []
        names = []
        groups: dict[str, list[int]] = {}
        cursor = 0
        for group in ("stem", "block1", "block2", "out", "h_feats"):
            if group not in arrays:
                continue
            vec, fn = layer_features(group, arrays[group], md, idx, args.before_ft, args.after_ft, args.gap_ft)
            parts.append(vec)
            names.extend(fn)
            groups[group] = list(range(cursor, cursor + len(vec)))
            cursor += len(vec)
        # Add scalar event context derived from the frozen block energy and GR.
        scalar = np.asarray(
            [
                energy[idx],
                energy_raw[idx],
                np.nanmedian(energy[max(0, idx - 20) : idx + 21]),
                np.nanpercentile(energy[eval_mask], 95) if eval_mask.any() else np.nan,
            ],
            dtype=np.float32,
        )
        scalar_names = ["event.energy", "event.energy_raw", "event.energy_local_median", "event.energy_eval_p95"]
        groups["event_scalar"] = list(range(cursor, cursor + len(scalar)))
        cursor += len(scalar)
        parts.append(scalar)
        names.extend(scalar_names)

        if not feature_names:
            feature_names = names
            feature_groups = groups
        X_rows.append(np.concatenate(parts).astype(np.float32))
        y_rows.append(CLASS_TO_ID[direction])
        meta_rows.append(
            {
                "split": split_name,
                "well": well_id,
                "idx": int(idx),
                "MD": float(md[idx]),
                "energy": float(energy[idx]),
                "direction": direction,
                "label": int(CLASS_TO_ID[direction]),
                "delta_at_peak": float(delta[idx]) if np.isfinite(delta[idx]) else np.nan,
                **lab,
            }
        )
    return X_rows, y_rows, meta_rows, feature_names, feature_groups


def extract_dataset(
    hiformer,
    train_module,
    wells: list[str],
    data_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
    split_name: str,
) -> FeatureBundle:
    all_X: list[np.ndarray] = []
    all_y: list[int] = []
    all_rows: list[dict[str, Any]] = []
    feature_names: list[str] = []
    feature_groups: dict[str, list[int]] = {}
    t0 = time.time()
    for i, well in enumerate(wells, 1):
        if i % 25 == 0 or i == 1:
            print(f"[extract:{split_name}] {i}/{len(wells)} events={len(all_y)} sec={time.time()-t0:.1f}", flush=True)
        try:
            X, y, rows, names, groups = extract_events_for_well(hiformer, train_module, well, data_dir, device, args, split_name)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed {split_name} {well}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if X:
            all_X.extend(X)
            all_y.extend(y)
            all_rows.extend(rows)
            if not feature_names:
                feature_names = names
                feature_groups = groups
    if not all_X:
        return FeatureBundle(np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int64), [], [], {})
    return FeatureBundle(
        np.stack(all_X).astype(np.float32),
        np.asarray(all_y, dtype=np.int64),
        all_rows,
        feature_names,
        feature_groups,
    )


class DirectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(X, axis=0).astype(np.float32)
    std = np.nanstd(X, axis=0).astype(np.float32)
    mean[~np.isfinite(mean)] = 0.0
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    return mean, std


def transform(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for c in range(3):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(scores))


def metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    pred = logits.argmax(axis=1)
    conf = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(y_true, pred):
        conf[int(t), int(p)] += 1
    return {
        "acc": float(np.mean(pred == y_true)) if len(y_true) else float("nan"),
        "macro_f1": macro_f1(y_true, pred) if len(y_true) else float("nan"),
        "confusion": conf,
        "pred": pred,
    }


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=3).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.as_tensor(weights, dtype=torch.float32)


def group_weight_norms(model: DirectionHead, feature_groups: dict[str, list[int]]) -> dict[str, float]:
    first = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            first = mod.weight.detach().float().cpu().numpy()
            break
    if first is None:
        return {}
    out = {}
    for group, idxs in feature_groups.items():
        if not idxs:
            continue
        out[group] = float(np.linalg.norm(first[:, idxs]) / math.sqrt(max(1, len(idxs))))
    return out


def feature_group_stats(X: np.ndarray, feature_groups: dict[str, list[int]]) -> pd.DataFrame:
    rows = []
    for group, idxs in feature_groups.items():
        if not idxs:
            continue
        z = X[:, idxs]
        rows.append(
            {
                "group": group,
                "n_features": len(idxs),
                "mean_abs": float(np.nanmean(np.abs(z))),
                "std_mean": float(np.nanmean(np.nanstd(z, axis=0))),
                "dead_feature_frac": float(np.mean(np.nanstd(z, axis=0) < 1e-6)),
            }
        )
    return pd.DataFrame(rows)


def train_head(
    train: FeatureBundle,
    val: FeatureBundle,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[DirectionHead, np.ndarray, np.ndarray, dict[str, Any]]:
    mean, std = fit_scaler(train.X)
    Xtr = transform(train.X, mean, std)
    Xva = transform(val.X, mean, std)
    ytr = train.y
    yva = val.y
    device = torch.device(args.head_device)
    model = DirectionHead(Xtr.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = class_weights(ytr).to(device)
    log_rows = []
    best = {"macro_f1": -1.0, "epoch": 0, "state": None, "val_logits": None}
    rng = np.random.default_rng(args.seed)
    patience_bad = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(Xtr))
        losses = []
        for lo in range(0, len(order), args.batch_size):
            idx = order[lo : lo + args.batch_size]
            xb = torch.as_tensor(Xtr[idx], dtype=torch.float32, device=device)
            yb = torch.as_tensor(ytr[idx], dtype=torch.long, device=device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            tr_logits = model(torch.as_tensor(Xtr, dtype=torch.float32, device=device)).detach().cpu().numpy()
            va_logits = model(torch.as_tensor(Xva, dtype=torch.float32, device=device)).detach().cpu().numpy()
        tr_m = metrics(ytr, tr_logits)
        va_m = metrics(yva, va_logits)
        row = {
            "epoch": ep,
            "train_loss": float(np.mean(losses)),
            "train_acc": tr_m["acc"],
            "train_macro_f1": tr_m["macro_f1"],
            "val_acc": va_m["acc"],
            "val_macro_f1": va_m["macro_f1"],
        }
        log_rows.append(row)
        if ep == 1 or ep % args.log_every == 0:
            print(
                f"[direction] ep={ep:03d} loss={row['train_loss']:.4f} "
                f"train_f1={row['train_macro_f1']:.3f} val_f1={row['val_macro_f1']:.3f} "
                f"val_acc={row['val_acc']:.3f}",
                flush=True,
            )
        if va_m["macro_f1"] > best["macro_f1"]:
            best = {
                "macro_f1": va_m["macro_f1"],
                "epoch": ep,
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "val_logits": va_logits,
            }
            patience_bad = 0
        else:
            patience_bad += 1
            if args.patience > 0 and patience_bad >= args.patience:
                break
    model.load_state_dict(best["state"])
    pd.DataFrame(log_rows).to_csv(out_dir / "train_log.csv", index=False)
    return model, mean, std, best


def save_predictions(bundle: FeatureBundle, logits: np.ndarray, out_path: Path) -> pd.DataFrame:
    prob = torch.softmax(torch.as_tensor(logits), dim=1).numpy()
    pred = prob.argmax(axis=1)
    rows = []
    for row, p, pr in zip(bundle.rows, pred, prob):
        r = dict(row)
        r["pred_label"] = int(p)
        r["pred_direction"] = ID_TO_CLASS[int(p)]
        for i in range(3):
            r[f"prob_{ID_TO_CLASS[i]}"] = float(pr[i])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def plot_confusion(conf: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    im = ax.imshow(conf, cmap="Blues")
    ax.set_xticks(range(3), [ID_TO_CLASS[i] for i in range(3)])
    ax.set_yticks(range(3), [ID_TO_CLASS[i] for i in range(3)])
    ax.set_xlabel("pred")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(conf[i, j])), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--data-dir", default=str(ROOT / "data/raw/rogii-wellbore-geology-prediction"))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--n-folds", type=int, default=2)
    p.add_argument("--limit-train-wells", type=int, default=0)
    p.add_argument("--limit-val-wells", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--head-device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--peak-quantile", type=float, default=0.96)
    p.add_argument("--min-peak-distance-ft", type=float, default=180.0)
    p.add_argument("--before-ft", type=float, default=220.0)
    p.add_argument("--after-ft", type=float, default=220.0)
    p.add_argument("--gap-ft", type=float, default=30.0)
    p.add_argument("--direction-threshold-ft", type=float, default=3.0)
    p.add_argument("--energy-smooth-radius", type=int, default=2)
    p.add_argument("--min-eval-rows", type=int, default=80)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--log-every", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    data_dir = Path(args.data_dir)
    wells = list_train_wells(data_dir)
    train_wells, val_wells = fold_wells(wells, args.n_folds, args.fold)
    if args.limit_train_wells > 0:
        train_wells = train_wells[: args.limit_train_wells]
    if args.limit_val_wells > 0:
        val_wells = val_wells[: args.limit_val_wells]

    modules = load_modules()
    hiformer_device = torch.device(args.device)
    hiformer, _hargs, _ckpt, module_key = build_model_for_checkpoint(Path(args.checkpoint), modules, hiformer_device)
    hiformer.eval()
    train_module = modules[module_key]
    print(
        f"[direction] checkpoint={args.checkpoint} module={module_key} "
        f"train_wells={len(train_wells)} val_wells={len(val_wells)} hiformer_device={hiformer_device}",
        flush=True,
    )

    train_bundle = extract_dataset(hiformer, train_module, train_wells, data_dir, hiformer_device, args, "train")
    val_bundle = extract_dataset(hiformer, train_module, val_wells, data_dir, hiformer_device, args, "val")
    if len(train_bundle.y) == 0 or len(val_bundle.y) == 0:
        raise RuntimeError(f"empty dataset train={len(train_bundle.y)} val={len(val_bundle.y)}")
    pd.DataFrame(train_bundle.rows + val_bundle.rows).to_csv(out_dir / "event_table.csv", index=False)
    print(
        f"[direction] events train={len(train_bundle.y)} val={len(val_bundle.y)} "
        f"train_counts={np.bincount(train_bundle.y, minlength=3).tolist()} "
        f"val_counts={np.bincount(val_bundle.y, minlength=3).tolist()}",
        flush=True,
    )

    feature_group_stats(train_bundle.X, train_bundle.feature_groups).to_csv(out_dir / "feature_group_stats_train_raw.csv", index=False)
    feature_group_stats(val_bundle.X, val_bundle.feature_groups).to_csv(out_dir / "feature_group_stats_val_raw.csv", index=False)
    model, mean, std, best = train_head(train_bundle, val_bundle, args, out_dir)

    Xtr = transform(train_bundle.X, mean, std)
    Xva = transform(val_bundle.X, mean, std)
    head_device = torch.device(args.head_device)
    model.to(head_device).eval()
    with torch.no_grad():
        tr_logits = model(torch.as_tensor(Xtr, dtype=torch.float32, device=head_device)).detach().cpu().numpy()
        va_logits = model(torch.as_tensor(Xva, dtype=torch.float32, device=head_device)).detach().cpu().numpy()
    train_metrics = metrics(train_bundle.y, tr_logits)
    val_metrics = metrics(val_bundle.y, va_logits)
    save_predictions(train_bundle, tr_logits, out_dir / "train_event_predictions.csv")
    save_predictions(val_bundle, va_logits, out_dir / "val_event_predictions.csv")
    plot_confusion(train_metrics["confusion"], out_dir / "train_confusion.png", "train direction confusion")
    plot_confusion(val_metrics["confusion"], out_dir / "val_confusion.png", "val direction confusion")

    group_norms = group_weight_norms(model, train_bundle.feature_groups)
    pd.DataFrame([{"group": k, "first_layer_weight_norm": v} for k, v in group_norms.items()]).to_csv(
        out_dir / "first_layer_group_weight_norms.csv", index=False
    )
    summary = {
        "best_epoch": int(best["epoch"]),
        "best_val_macro_f1": float(best["macro_f1"]),
        "train_acc": train_metrics["acc"],
        "train_macro_f1": train_metrics["macro_f1"],
        "val_acc": val_metrics["acc"],
        "val_macro_f1": val_metrics["macro_f1"],
        "train_counts": np.bincount(train_bundle.y, minlength=3).tolist(),
        "val_counts": np.bincount(val_bundle.y, minlength=3).tolist(),
        "feature_groups": train_bundle.feature_groups,
        "first_layer_group_weight_norms": group_norms,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    torch.save(
        {
            "model": model.cpu().state_dict(),
            "mean": mean,
            "std": std,
            "feature_names": train_bundle.feature_names,
            "feature_groups": train_bundle.feature_groups,
            "class_to_id": CLASS_TO_ID,
            "id_to_class": ID_TO_CLASS,
            "args": vars(args),
            "metrics": summary,
        },
        out_dir / "best_direction_head.pt",
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[direction] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
