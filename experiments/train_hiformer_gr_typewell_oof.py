#!/usr/bin/env python3
"""Fast OOF training for the Geology-Informed HiFormer GR/typewell aligner.

This script intentionally keeps the formulation from the attached module:
dual 1D encoders, full MD x TVT_typewell alignment logits, Gaussian TVT
targets, expectation decoding, and path regularization.  The only speed trick
is random horizontal crops during training; validation decodes the full well in
chunks against the full typewell.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.geology_informed_hiformer import (  # noqa: E402
    AlignmentLossWeights,
    GeologyConstraintSegmentationLoss,
    GIHiFormerConfig,
    GIHiFormerGRTypewellAligner,
    GRTypewellAlignmentLoss,
)

SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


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


def finite_fill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    ok = np.isfinite(x)
    if ok.all():
        return x.astype(np.float32)
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=np.float32)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]).astype(np.float32)


def safe_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = finite_fill(np.asarray(y, dtype=np.float32))
    x = finite_fill(np.asarray(x, dtype=np.float32))
    if len(y) < 3:
        return np.zeros_like(y, dtype=np.float32)
    return np.gradient(y, x).astype(np.float32)


def direction_labels(tvt: np.ndarray, md: np.ndarray, eps: float) -> np.ndarray:
    slope = safe_gradient(tvt, md)
    labels = np.full(len(slope), -100, dtype=np.int64)
    ok = np.isfinite(slope)
    labels[ok & (slope < -float(eps))] = 0
    labels[ok & (np.abs(slope) <= float(eps))] = 1
    labels[ok & (slope > float(eps))] = 2
    return labels


def list_wells(data_dir: Path, split: str = "train") -> list[str]:
    root = data_dir / split
    wells = sorted(p.name.split("__")[0] for p in root.glob("*__horizontal_well.csv"))
    return wells


def fold_wells(wells: list[str], n_folds: int, fold: int) -> tuple[list[str], list[str]]:
    val = [w for i, w in enumerate(wells) if i % n_folds == fold]
    train = [w for i, w in enumerate(wells) if i % n_folds != fold]
    return train, val


def build_trajectory_features(h: pd.DataFrame, md: np.ndarray, tvt_input: np.ndarray) -> list[np.ndarray]:
    if not all(col in h.columns for col in ["X", "Y", "Z"]):
        return []
    x = h["X"].to_numpy(np.float32)
    y = h["Y"].to_numpy(np.float32)
    z = h["Z"].to_numpy(np.float32)
    visible = np.isfinite(tvt_input)
    anchor_idx = int(np.flatnonzero(visible)[-1]) if visible.any() else 0
    dx = x - float(x[anchor_idx])
    dy = y - float(y[anchor_idx])
    dz = z - float(z[anchor_idx])
    dmd = md - float(md[anchor_idx])
    dx_dmd = safe_gradient(x, md)
    dy_dmd = safe_gradient(y, md)
    dz_dmd = safe_gradient(z, md)
    xy_speed = np.sqrt(dx_dmd**2 + dy_dmd**2).astype(np.float32)
    speed_3d = np.sqrt(dx_dmd**2 + dy_dmd**2 + dz_dmd**2).astype(np.float32)
    inc_proxy = (np.abs(dz_dmd) / np.maximum(speed_3d, 1e-6)).astype(np.float32)
    azimuth = np.unwrap(np.arctan2(dy_dmd, dx_dmd)).astype(np.float32)
    dogleg_proxy = np.abs(safe_gradient(azimuth, md)).astype(np.float32)
    xy_dist = np.sqrt(dx**2 + dy**2).astype(np.float32)
    return [
        minmax_rel(dmd),
        robust_z(dx),
        robust_z(dy),
        robust_z(dz),
        robust_z(xy_dist),
        robust_z(dx_dmd),
        robust_z(dy_dmd),
        robust_z(dz_dmd),
        robust_z(xy_speed),
        robust_z(inc_proxy),
        robust_z(dogleg_proxy),
    ]


def load_well(
    data_dir: Path,
    well: str,
    split: str = "train",
    trajectory_features: bool = False,
    grcorr_npz_dir: Path | None = None,
    direction_eps: float = 0.002,
) -> dict:
    root = data_dir / split
    h = pd.read_csv(root / f"{well}__horizontal_well.csv")
    t = pd.read_csv(root / f"{well}__typewell.csv")

    h_gr = h["GR"].to_numpy(np.float32)
    t_gr = t["GR"].to_numpy(np.float32)
    md = h["MD"].to_numpy(np.float32)
    tvt = h["TVT"].to_numpy(np.float32)
    tvt_type = t["TVT"].to_numpy(np.float32)
    tvt_input = h["TVT_input"].to_numpy(np.float32) if "TVT_input" in h.columns else np.full(len(h), np.nan, np.float32)
    anchor_tvt = pd.Series(tvt_input).ffill().bfill().to_numpy(np.float32)
    strata = np.full(len(h), -100, dtype=np.int64)
    if "Z" in h.columns and all(col in h.columns for col in SURFACES):
        z = h["Z"].to_numpy(np.float64)
        surf = np.stack([h[col].to_numpy(np.float64) for col in SURFACES], axis=1)
        ok = np.isfinite(z) & np.all(np.isfinite(surf), axis=1)
        # Seven units from six ordered surfaces. This is loss-only supervision:
        # surfaces/Z are never appended to horizontal_x.
        strata[ok] = (z[ok, None] > surf[ok]).sum(axis=1).astype(np.int64)

    h_feats = [
        robust_z(h_gr),
        minmax_rel(md),
        np.isfinite(h_gr).astype(np.float32),
        np.isfinite(tvt_input).astype(np.float32),
    ]
    if grcorr_npz_dir is not None:
        corr_path = grcorr_npz_dir / f"{well}.npz"
        if corr_path.exists():
            with np.load(corr_path, allow_pickle=False) as z:
                corrected = np.asarray(z["h_GR_corrected_z"], dtype=np.float32)
            if corrected.shape[0] != h_gr.shape[0]:
                raise ValueError(f"{well}: h_GR_corrected_z length {corrected.shape[0]} != GR length {h_gr.shape[0]}")
            h_feats.insert(1, np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
        else:
            # Keep channel count stable if a corrected file is missing.
            h_feats.insert(1, robust_z(h_gr))
    if trajectory_features:
        h_feats.extend(build_trajectory_features(h, md, tvt_input))

    t_feats = [
        robust_z(t_gr),
        minmax_rel(tvt_type),
        np.isfinite(t_gr).astype(np.float32),
    ]

    train_mask = np.isfinite(h_gr) & np.isfinite(tvt)
    eval_mask = train_mask & ~np.isfinite(tvt_input)
    if eval_mask.sum() == 0:
        eval_mask = train_mask.copy()

    return {
        "well": well,
        "h": h,
        "typewell": t,
        "horizontal_x": np.stack(h_feats).astype(np.float32),
        "typewell_x": np.stack(t_feats).astype(np.float32),
        "md": md.astype(np.float32),
        "true_tvt": tvt.astype(np.float32),
        "tvt_type": tvt_type.astype(np.float32),
        "train_mask": train_mask.astype(bool),
        "eval_mask": eval_mask.astype(bool),
        "anchor_tvt": anchor_tvt.astype(np.float32),
        "strata": strata.astype(np.int64),
        "direction": direction_labels(tvt, md, eps=direction_eps),
    }


def tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def pad_sequence_len(x: np.ndarray, min_len: int = 32, multiple: int = 8) -> tuple[np.ndarray, int]:
    """Pad a [C, L] sequence for the HiFormer pooling hierarchy.

    The CMT backbone downsamples by stem stride 2 and two max-pools. Very short
    validation tail chunks can therefore collapse to length zero. We pad only for
    the forward pass and slice predictions back to the original length.
    """
    orig_len = int(x.shape[-1])
    target = max(orig_len, min_len)
    if multiple > 1:
        target = int(math.ceil(target / multiple) * multiple)
    if target == orig_len:
        return x, orig_len
    padn = target - orig_len
    return np.pad(x, ((0, 0), (0, padn)), mode="edge"), orig_len


def sample_crop(w: dict, crop_len: int, rng: np.random.Generator) -> tuple[slice, np.ndarray]:
    idx = np.flatnonzero(w["train_mask"])
    if len(idx) == 0:
        return slice(0, min(crop_len, len(w["md"]))), np.zeros(min(crop_len, len(w["md"])), dtype=bool)
    center = int(rng.choice(idx))
    lo = max(0, center - crop_len // 2)
    hi = min(len(w["md"]), lo + crop_len)
    lo = max(0, hi - crop_len)
    sl = slice(lo, hi)
    return sl, w["train_mask"][sl]


def make_model(args, h_channels: int, t_channels: int, device: torch.device) -> nn.Module:
    hcfg = GIHiFormerConfig(
        in_channels=h_channels,
        embed_dim=args.embed_dim,
        out_dim=args.out_dim,
        num_heads=args.heads,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        drop_path=args.drop_path,
        kv_reduction=args.kv_reduction,
    )
    tcfg = GIHiFormerConfig(
        in_channels=t_channels,
        embed_dim=args.embed_dim,
        out_dim=args.out_dim,
        num_heads=args.heads,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        drop_path=args.drop_path,
        kv_reduction=args.kv_reduction,
    )
    model = GIHiFormerGRTypewellAligner(
        hcfg,
        tcfg,
        align_dim=args.align_dim,
        temperature=args.temperature,
        n_seg_classes=args.seg_classes if args.w_seg > 0 else 0,
        n_direction_classes=3 if args.w_direction > 0 else 0,
        trajectory_bias_correction=args.trajectory_bias_correction,
        trajectory_bias_max_ft=args.trajectory_bias_max_ft,
    )
    return model.to(device)


@torch.no_grad()
def decode_well(model: nn.Module, w: dict, device: torch.device, chunk_len: int) -> pd.DataFrame:
    model.eval()
    type_x = tensor(w["typewell_x"][None], device)
    tvt_type = tensor(w["tvt_type"][None], device)
    preds = np.full(len(w["md"]), np.nan, dtype=np.float32)
    best_tvt = np.full(len(w["md"]), np.nan, dtype=np.float32)
    best_weight = np.full(len(w["md"]), np.nan, dtype=np.float32)
    trajectory_bias = np.full(len(w["md"]), np.nan, dtype=np.float32)
    seg_pred = np.full(len(w["md"]), -100, dtype=np.int64)
    direction_pred = np.full(len(w["md"]), -100, dtype=np.int64)
    for lo in range(0, len(w["md"]), chunk_len):
        hi = min(len(w["md"]), lo + chunk_len)
        hx_np, orig_len = pad_sequence_len(w["horizontal_x"][:, lo:hi], min_len=32, multiple=8)
        hx = tensor(hx_np[None], device)
        out = model(hx, type_x, tvt_type)
        p = out["align_prob"][0, :orig_len]
        preds[lo:hi] = np.asarray(out["tvt_hat"][0, :orig_len].detach().cpu().tolist(), dtype=np.float32)
        arg = p.argmax(dim=-1)
        best_tvt[lo:hi] = np.asarray(tvt_type[0, arg].detach().cpu().tolist(), dtype=np.float32)
        best_weight[lo:hi] = np.asarray(p.max(dim=-1).values.detach().cpu().tolist(), dtype=np.float32)
        if "seg_logits" in out:
            seg_pred[lo:hi] = np.asarray(out["seg_logits"][0, :orig_len].argmax(dim=-1).detach().cpu().tolist(), dtype=np.int64)
        if "direction_logits" in out:
            direction_pred[lo:hi] = np.asarray(out["direction_logits"][0, :orig_len].argmax(dim=-1).detach().cpu().tolist(), dtype=np.int64)
        if "trajectory_bias_ft" in out:
            trajectory_bias[lo:hi] = np.asarray(out["trajectory_bias_ft"][0, :orig_len].detach().cpu().tolist(), dtype=np.float32)
    mask = w["eval_mask"]
    anchor = w["anchor_tvt"].copy()
    if not np.isfinite(anchor).any():
        anchor[:] = np.nan
    return pd.DataFrame(
        {
            "well": w["well"],
            "row_id": np.arange(len(w["md"])),
            "MD": w["md"],
            "TVT_true": w["true_tvt"],
            "TVT_pred": preds,
            "TVT_best": best_tvt,
            "best_weight": best_weight,
            "trajectory_bias_ft": trajectory_bias,
            "TVT_anchor": anchor,
            "strata_true": w["strata"],
            "strata_pred": seg_pred,
            "direction_true": w["direction"],
            "direction_pred": direction_pred,
            "eval_mask": mask,
        }
    )


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    return float(np.sqrt(np.mean((yhat[m] - y[m]) ** 2))) if m.any() else float("nan")


def evaluate_frames(frames: list[pd.DataFrame]) -> dict:
    all_df = pd.concat(frames, ignore_index=True)
    all_eval = all_df[all_df["eval_mask"].astype(bool)].copy()
    per = []
    for well, g in all_eval.groupby("well"):
        r_pred = rmse(g["TVT_true"].to_numpy(), g["TVT_pred"].to_numpy())
        r_best = rmse(g["TVT_true"].to_numpy(), g["TVT_best"].to_numpy())
        r_anchor = rmse(g["TVT_true"].to_numpy(), g["TVT_anchor"].to_numpy())
        per.append({"well": well, "rmse_expected": r_pred, "rmse_argmax": r_best, "rmse_anchor": r_anchor, "n": len(g)})
    per_df = pd.DataFrame(per)
    out = {
        "line_rmse_expected": rmse(all_eval["TVT_true"].to_numpy(), all_eval["TVT_pred"].to_numpy()),
        "line_rmse_argmax": rmse(all_eval["TVT_true"].to_numpy(), all_eval["TVT_best"].to_numpy()),
        "line_rmse_anchor": rmse(all_eval["TVT_true"].to_numpy(), all_eval["TVT_anchor"].to_numpy()),
        "mean_rmse_expected": float(per_df["rmse_expected"].mean()) if len(per_df) else float("nan"),
        "median_rmse_expected": float(per_df["rmse_expected"].median()) if len(per_df) else float("nan"),
        "mean_rmse_argmax": float(per_df["rmse_argmax"].mean()) if len(per_df) else float("nan"),
        "mean_rmse_anchor": float(per_df["rmse_anchor"].mean()) if len(per_df) else float("nan"),
        "per_well": per_df,
    }
    if "strata_true" in all_eval.columns and "strata_pred" in all_eval.columns:
        y = all_eval["strata_true"].to_numpy()
        yh = all_eval["strata_pred"].to_numpy()
        ok = (y >= 0) & (yh >= 0)
        if ok.any():
            out["seg_acc"] = float((y[ok] == yh[ok]).mean())
            f1s = []
            for c in np.unique(y[ok]):
                tp = float(((yh[ok] == c) & (y[ok] == c)).sum())
                fp = float(((yh[ok] == c) & (y[ok] != c)).sum())
                fn = float(((yh[ok] != c) & (y[ok] == c)).sum())
                if tp + fp > 0 and tp + fn > 0:
                    precision = tp / (tp + fp)
                    recall = tp / (tp + fn)
                    f1s.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
            out["seg_macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    if "direction_true" in all_eval.columns and "direction_pred" in all_eval.columns:
        y = all_eval["direction_true"].to_numpy()
        yh = all_eval["direction_pred"].to_numpy()
        ok = (y >= 0) & (yh >= 0)
        nonflat = ok & (y != 1) & (yh != 1)
        if ok.any():
            out["direction_acc_3class"] = float((y[ok] == yh[ok]).mean())
        if nonflat.any():
            out["direction_sign_acc"] = float((y[nonflat] == yh[nonflat]).mean())
            pos = nonflat & (y == 2)
            neg = nonflat & (y == 0)
            vals = []
            if pos.any():
                vals.append(float((yh[pos] == y[pos]).mean()))
            if neg.any():
                vals.append(float((yh[neg] == y[neg]).mean()))
            out["direction_sign_bal_acc"] = float(np.mean(vals)) if vals else float("nan")
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def train_one_fold(args) -> None:
    seed_everything(args.seed + args.fold)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir) / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    wells = list_wells(data_dir, "train")
    if args.limit_wells:
        wells = wells[: args.limit_wells]
    train_ids, val_ids = fold_wells(wells, args.n_folds, args.fold)
    grcorr_npz_dir = Path(args.grcorr_npz_dir) if args.grcorr_npz_dir else None
    train_wells = [
        load_well(data_dir, w, "train", trajectory_features=args.trajectory_features, grcorr_npz_dir=grcorr_npz_dir, direction_eps=args.direction_eps)
        for w in train_ids
    ]
    val_wells = [
        load_well(data_dir, w, "train", trajectory_features=args.trajectory_features, grcorr_npz_dir=grcorr_npz_dir, direction_eps=args.direction_eps)
        for w in val_ids
    ]
    train_wells = [w for w in train_wells if int(w["train_mask"].sum()) > 16]

    h_channels = train_wells[0]["horizontal_x"].shape[0]
    t_channels = train_wells[0]["typewell_x"].shape[0]
    model = make_model(args, h_channels, t_channels, device)
    weights = AlignmentLossWeights(
        align=args.w_align,
        smooth=args.w_smooth,
        slope=args.w_slope,
        entropy=args.w_entropy,
        coverage=args.w_coverage,
    )
    loss_fn = GRTypewellAlignmentLoss(sigma_tvt=args.sigma_tvt, smax=args.smax, weights=weights, min_coverage_std=args.min_coverage_std)
    seg_loss_fn = GeologyConstraintSegmentationLoss(
        alpha_ce=args.seg_alpha,
        beta_gc=args.seg_beta,
        boundary_radius=args.seg_radius,
    )
    direction_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    rng = np.random.default_rng(args.seed + 1000 * args.fold)
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    print(
        f"[hiformer] fold={args.fold} train={len(train_wells)} val={len(val_wells)} "
        f"device={device} crop={args.crop_len} steps/ep={args.steps_per_epoch}",
        flush=True,
    )

    best = math.inf
    bad = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_meter = []
        align_meter = []
        bias_meter = []
        direction_meter = []
        for step in range(1, args.steps_per_epoch + 1):
            w = train_wells[int(rng.integers(len(train_wells)))]
            sl, md_mask_np = sample_crop(w, args.crop_len, rng)
            if md_mask_np.sum() < 4:
                continue
            hx = tensor(w["horizontal_x"][None, :, sl], device)
            tx = tensor(w["typewell_x"][None], device)
            tvt_type = tensor(w["tvt_type"][None], device)
            true_tvt = tensor(w["true_tvt"][None, sl], device)
            md = tensor(w["md"][None, sl], device)
            md_mask = torch.as_tensor(md_mask_np[None], dtype=torch.bool, device=device)
            strata = torch.as_tensor(w["strata"][None, sl], dtype=torch.long, device=device)
            direction = torch.as_tensor(w["direction"][None, sl], dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                out = model(hx, tx, tvt_type)
                losses = loss_fn(out, true_tvt=true_tvt, tvt_grid=tvt_type, md_grid=md, md_mask=md_mask)
                loss = losses["loss"]
                seg_loss_value = None
                if args.w_seg > 0 and "seg_logits" in out:
                    seg_losses = seg_loss_fn(out["seg_logits"], strata)
                    seg_loss_value = seg_losses["loss"]
                    loss = loss + args.w_seg * seg_loss_value
                if args.w_trajectory_bias > 0 and "trajectory_bias_ft" in out:
                    bias_loss = out["trajectory_bias_ft"].pow(2).mean() / max(args.trajectory_bias_max_ft**2, 1e-6)
                    loss = loss + args.w_trajectory_bias * bias_loss
                direction_loss_value = None
                if args.w_direction > 0 and "direction_logits" in out:
                    direction_targets = direction.masked_fill(~md_mask, -100)
                    direction_loss_value = direction_loss_fn(
                        out["direction_logits"].reshape(-1, 3),
                        direction_targets.reshape(-1),
                    )
                    loss = loss + args.w_direction * direction_loss_value
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            loss_meter.append(float(loss.detach().cpu()))
            align_meter.append(float(losses["align"].detach().cpu()))
            if "trajectory_bias_ft" in out:
                bias_meter.append(float(out["trajectory_bias_ft"].detach().abs().mean().cpu()))
            if direction_loss_value is not None:
                direction_meter.append(float(direction_loss_value.detach().cpu()))

            if args.log_every and step % args.log_every == 0:
                print(
                    f"[hiformer] fold={args.fold} ep={ep:03d} step={step:04d}/{args.steps_per_epoch} "
                    f"loss={np.mean(loss_meter):.4f} align={np.mean(align_meter):.4f} "
                    f"bias={np.mean(bias_meter) if bias_meter else float('nan'):.2f} "
                    f"dir={np.mean(direction_meter) if direction_meter else float('nan'):.4f} sec={time.time()-t0:.1f}",
                    flush=True,
                )

        frames = [decode_well(model, w, device, args.val_chunk_len) for w in val_wells]
        metrics = evaluate_frames(frames)
        row = {
            "fold": args.fold,
            "epoch": ep,
            "train_loss": float(np.mean(loss_meter)) if loss_meter else float("nan"),
            "train_align": float(np.mean(align_meter)) if align_meter else float("nan"),
            "train_abs_bias_ft": float(np.mean(bias_meter)) if bias_meter else float("nan"),
            "train_direction": float(np.mean(direction_meter)) if direction_meter else float("nan"),
            "sec": time.time() - t0,
        }
        for k, v in metrics.items():
            if k != "per_well":
                row[k] = v
        append_jsonl(log_path, row)
        print(
            f"[hiformer] fold={args.fold} ep={ep:03d}/{args.epochs} "
            f"loss={row['train_loss']:.4f} expected={row['mean_rmse_expected']:.3f} "
            f"argmax={row['mean_rmse_argmax']:.3f} anchor={row['mean_rmse_anchor']:.3f} "
            f"bias={row['train_abs_bias_ft']:.2f} "
            f"seg_acc={row.get('seg_acc', float('nan')):.3f} "
            f"dir_bal={row.get('direction_sign_bal_acc', float('nan')):.3f} "
            f"best={best if np.isfinite(best) else float('nan'):.3f} sec={row['sec']:.1f}",
            flush=True,
        )

        score = row.get(args.select_metric, float("nan"))
        if np.isfinite(score) and score < best:
            best = score
            bad = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "h_channels": h_channels, "t_channels": t_channels}, out_dir / "best.pt")
            pd.concat(frames, ignore_index=True).to_csv(out_dir / "oof_predictions.csv", index=False)
            metrics["per_well"].to_csv(out_dir / "per_well_metrics.csv", index=False)
        else:
            bad += 1
            if args.patience > 0 and bad >= args.patience:
                print(f"[hiformer] fold={args.fold} early_stop epoch={ep} best={best:.3f}", flush=True)
                break

    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--grcorr-npz-dir", default="")
    p.add_argument("--out-dir", default="outputs/hiformer_gr_typewell_oof")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=2)
    p.add_argument("--limit-wells", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=600)
    p.add_argument("--crop-len", type=int, default=384)
    p.add_argument("--val-chunk-len", type=int, default=768)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument("--out-dim", type=int, default=32)
    p.add_argument("--align-dim", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kv-reduction", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--attn-dropout", type=float, default=0.05)
    p.add_argument("--drop-path", type=float, default=0.02)
    p.add_argument("--sigma-tvt", type=float, default=2.0)
    p.add_argument("--smax", type=float, default=0.08)
    p.add_argument("--w-align", type=float, default=1.0)
    p.add_argument("--w-smooth", type=float, default=0.02)
    p.add_argument("--w-slope", type=float, default=0.02)
    p.add_argument("--w-entropy", type=float, default=0.0)
    p.add_argument("--w-coverage", type=float, default=0.0)
    p.add_argument("--min-coverage-std", type=float, default=1.0)
    p.add_argument("--w-seg", type=float, default=0.0)
    p.add_argument("--seg-classes", type=int, default=7)
    p.add_argument("--seg-alpha", type=float, default=0.8)
    p.add_argument("--seg-beta", type=float, default=0.2)
    p.add_argument("--seg-radius", type=int, default=2)
    p.add_argument("--w-direction", type=float, default=0.0)
    p.add_argument("--direction-eps", type=float, default=0.002)
    p.add_argument("--trajectory-features", action="store_true")
    p.add_argument("--trajectory-bias-correction", action="store_true")
    p.add_argument("--trajectory-bias-max-ft", type=float, default=400.0)
    p.add_argument("--w-trajectory-bias", type=float, default=0.0)
    p.add_argument("--select-metric", default="mean_rmse_expected")
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


if __name__ == "__main__":
    train_one_fold(parse_args())
