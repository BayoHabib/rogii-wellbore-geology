#!/usr/bin/env python3
"""OOF training for the shared multi-scale GR extractor and direct delta-S head."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))

import run_hiformer_tvt_plus_z_oof as base  # noqa: E402
from models.hiformer_gr_multiscale_regressor import (  # noqa: E402
    HiFormerGRMultiScaleConfig,
    HiFormerGRMultiScaleRegressor,
)


def parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item.strip())


def parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in value.split(",") if item.strip())


def fixed_indices(length: int, count: int) -> np.ndarray:
    if length <= 0:
        raise ValueError("Cannot sample an empty Typewell")
    ids = np.rint(np.linspace(0, length - 1, min(length, count))).astype(np.int64)
    if len(ids) < count:
        ids = np.pad(ids, (0, count - len(ids)), mode="edge")
    return ids


def _filled(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(axis) & np.isfinite(values)
    if ok.sum() < 2:
        return np.full(len(axis), float(values[ok][0]) if ok.any() else 0.0, np.float32)
    order = np.argsort(axis[ok]); xp, fp = axis[ok][order], values[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-9]
    return np.interp(axis, xp[keep], fp[keep], left=fp[keep][0], right=fp[keep][-1]).astype(np.float32)


def _window_rows(axis: np.ndarray, width: float) -> int:
    delta = np.diff(axis[np.isfinite(axis)]); delta = delta[delta > 0]
    step = max(float(np.median(delta)), 1e-6) if len(delta) else 1.0
    rows = max(3, int(round(width / step)))
    return rows + 1 if rows % 2 == 0 else rows


def build_gr_context_features(axis: np.ndarray, gr: np.ndarray, amp_windows: tuple[float, ...],
                              smooth_width: float, standardize: bool = True) -> np.ndarray:
    axis = np.asarray(axis, np.float32); gr = _filled(axis, np.asarray(gr, np.float32))
    smooth_rows = _window_rows(axis, smooth_width)
    smooth = pd.Series(gr).rolling(smooth_rows, center=True, min_periods=max(2, smooth_rows // 5)).mean().bfill().ffill().to_numpy(np.float32)
    channels = [gr, smooth]
    for width in amp_windows:
        rows = _window_rows(axis, width); series = pd.Series(smooth)
        minimum = max(2, rows // 5)
        low = series.rolling(rows, center=True, min_periods=minimum).quantile(0.10).bfill().ffill().to_numpy(np.float32)
        high = series.rolling(rows, center=True, min_periods=minimum).quantile(0.90).bfill().ffill().to_numpy(np.float32)
        amplitude = high - low; center = 0.5 * (high + low)
        channels.extend([amplitude, np.gradient(amplitude, axis).astype(np.float32), center])
    features = np.stack(channels).astype(np.float32)
    if standardize:
        median = np.median(features, axis=1, keepdims=True)
        mad = np.median(np.abs(features - median), axis=1, keepdims=True)
        features = (features - median) / np.maximum(1.4826 * mad, 1e-3)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_well(args: argparse.Namespace, well: str) -> dict:
    raw = base.load_raw(args, well)
    w = base.make_well(args, well)
    windows = parse_float_tuple(args.gr_windows)
    h_gr = build_gr_context_features(
        raw["md"], raw["gr"], amp_windows=windows,
        smooth_width=args.gr_smooth_width, standardize=True,
    )

    valid = np.isfinite(raw["type_tvt"]) & np.isfinite(raw["type_gr"])
    order = np.flatnonzero(valid)[np.argsort(raw["type_tvt"][valid])]
    type_tvt_all = raw["type_tvt"][order]
    type_gr_all = raw["type_gr"][order]
    unique = np.r_[True, np.diff(type_tvt_all) > 1e-6]
    type_tvt_all, type_gr_all = type_tvt_all[unique], type_gr_all[unique]
    type_features_all = build_gr_context_features(
        type_tvt_all, type_gr_all, amp_windows=windows,
        smooth_width=args.gr_smooth_width, standardize=True,
    )
    ids = fixed_indices(len(type_tvt_all), args.typewell_tokens)
    type_tvt = type_tvt_all[ids].astype(np.float32)
    span = max(float(type_tvt[-1] - type_tvt[0]), 1.0)
    type_axis = ((type_tvt - type_tvt[0]) / span * 2.0 - 1.0)[None]

    # GR morphology is isolated from the eleven non-GR trajectory channels.
    w["h_x"] = np.concatenate([h_gr, w["h_x"][1:]], axis=0).astype(np.float32)
    w["t_x"] = np.concatenate([type_features_all[:, ids], type_axis], axis=0).astype(np.float32)
    w["type_tvt"] = type_tvt
    return w


class Store:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cache: dict[str, dict] = {}

    def get(self, well: str) -> dict:
        if well not in self.cache:
            self.cache[well] = make_well(self.args, well)
        return self.cache[well]


def training_batch(store: Store, wells: list[str], args: argparse.Namespace,
                   rng: np.random.Generator, device: torch.device) -> dict[str, torch.Tensor]:
    hs, ts, ys, tvts, type_tvts, mds, masks = [], [], [], [], [], [], []
    for _ in range(args.batch_size):
        w = store.get(wells[int(rng.integers(len(wells)))])
        valid = np.flatnonzero(w["eval_mask"])
        center = int(rng.choice(valid))
        lo = int(np.clip(center - args.crop_len // 2, 0, max(0, len(w["md"]) - args.crop_len)))
        hi = min(len(w["md"]), lo + args.crop_len); lo = max(0, hi - args.crop_len)
        pad = args.crop_len - (hi - lo)
        hs.append(np.pad(w["h_x"][:, lo:hi], ((0, 0), (0, pad)), mode="edge"))
        ts.append(w["t_x"]); type_tvts.append(w["type_tvt"])
        ys.append(np.pad(w["delta_s"][lo:hi], (0, pad), mode="edge"))
        tvts.append(np.pad(w["tvt"][lo:hi], (0, pad), mode="edge"))
        mds.append(np.pad(w["md"][lo:hi], (0, pad), mode="edge"))
        masks.append(np.pad(w["eval_mask"][lo:hi], (0, pad), constant_values=False))
    tensor = lambda values: torch.tensor(np.stack(values), device=device)
    return {"h": tensor(hs), "t": tensor(ts), "y": tensor(ys), "tvt": tensor(tvts),
            "type_tvt": tensor(type_tvts), "md": tensor(mds), "mask": tensor(masks)}


def matching_loss(logits: torch.Tensor, tvt: torch.Tensor, type_tvt: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    target = (tvt[:, :, None] - type_tvt[:, None, :]).abs().argmin(dim=-1)
    in_range = (tvt >= type_tvt[:, :1]) & (tvt <= type_tvt[:, -1:])
    valid = mask & in_range
    if not valid.any():
        return logits.sum() * 0.0
    return nn.functional.cross_entropy(logits[valid], target[valid], label_smoothing=0.02)


@torch.no_grad()
def predict_well(model: nn.Module, w: dict, args: argparse.Namespace,
                 device: torch.device) -> np.ndarray:
    model.eval(); n = len(w["md"])
    total = np.zeros(n, np.float64); weight = np.zeros(n, np.float64)
    stride = max(1, args.val_chunk_len - args.val_overlap)
    starts = list(range(0, max(n - args.val_chunk_len + 1, 1), stride))
    starts.append(max(0, n - args.val_chunk_len))
    for lo in sorted(set(starts)):
        hi = min(n, lo + args.val_chunk_len)
        hx = torch.tensor(w["h_x"][:, lo:hi][None], device=device)
        tx = torch.tensor(w["t_x"][None], device=device)
        pred = model(hx, tx)["delta_s"][0].float().cpu().numpy()
        win = np.ones(hi - lo); edge = min(args.val_overlap // 2, (hi - lo) // 4)
        if edge:
            ramp = np.linspace(0.1, 1.0, edge)
            if lo > 0: win[:edge] = ramp
            if hi < n: win[-edge:] = ramp[::-1]
        total[lo:hi] += pred * win; weight[lo:hi] += win
    return (total / np.maximum(weight, 1e-8)).astype(np.float32)


@torch.no_grad()
def validate(model: nn.Module, store: Store, wells: list[str], args: argparse.Namespace,
             device: torch.device, export: bool = False, max_wells: int | None = None):
    rows, frames = [], []
    selected = wells[:max_wells]
    for index, well in enumerate(selected):
        w = store.get(well); delta = predict_well(model, w, args, device)
        pred = w["anchor_s"] + delta - w["z"]
        hiformer = w["anchor_s"] + w["delta_s"] * 0.0 - w["z"]
        anchor = np.full(len(w["tvt"]), w["anchor_tvt"]); mask = w["eval_mask"]
        rows.append({"well": well, "n_eval": int(mask.sum()),
                     "rmse_model": base.rmse(pred[mask] - w["tvt"][mask]),
                     "rmse_constant_s": base.rmse(hiformer[mask] - w["tvt"][mask]),
                     "rmse_anchor": base.rmse(anchor[mask] - w["tvt"][mask])})
        if export:
            frames.append(pd.DataFrame({"well": well, "MD": w["md"], "TVT_true": w["tvt"],
                                        "TVT_pred": pred, "TVT_anchor": anchor,
                                        "eval_mask": mask.astype(np.int8)}))
        if (index + 1) % 20 == 0:
            print(f"[hiformer-gr] validated {index + 1}/{len(selected)}", flush=True)
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(args: argparse.Namespace) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wells = base.available_wells(args); folds = base.load_fold_map(args, wells)
    train_wells = [well for well in wells if folds.get(well) != args.fold]
    val_wells = [well for well in wells if folds.get(well) == args.fold]
    if args.limit_wells:
        train_wells = train_wells[:args.limit_wells]; val_wells = val_wells[:max(2, args.limit_wells // 4)]
    print(f"[hiformer-gr] device={device} train={len(train_wells)} val={len(val_wells)}", flush=True)
    store = Store(args); sample = store.get(train_wells[0])
    gr_channels = 2 + 3 * len(parse_float_tuple(args.gr_windows))
    cfg = HiFormerGRMultiScaleConfig(
        gr_channels=gr_channels, geometry_channels=sample["h_x"].shape[0] - gr_channels,
        hidden=args.hidden, gr_hidden=args.gr_hidden, out_dim=args.out_dim,
        reader_heads=args.reader_heads, reader_layers=args.reader_layers, dropout=args.dropout,
        gr_dilations=parse_int_tuple(args.gr_dilations),
        geometry_dilations=parse_int_tuple(args.geometry_dilations),
        match_dim=args.match_dim, output_scale_ft=args.output_scale_ft,
        use_type_axis=not args.disable_type_axis,
    )
    model = HiFormerGRMultiScaleRegressor(cfg).to(device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(initial["model_state_dict"])
        print(f"[hiformer-gr] initialized from {args.init_checkpoint}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp = bool(args.amp and device.type == "cuda"); scaler = torch.cuda.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(args.seed + 2207)
    out = Path(args.out_dir) / f"fold{args.fold}"; out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "model": asdict(cfg)}, indent=2), encoding="utf-8")
    best, stale = float("inf"), 0
    if args.init_checkpoint:
        initial_metrics, _ = validate(
            model, store, val_wells, args, device, max_wells=args.max_val_wells or None
        )
        best = float(initial_metrics.rmse_model.mean())
        initial_saved = {"model_state_dict": model.state_dict(), "model_config": asdict(cfg),
                         "args": vars(args), "epoch": 0, "score": best}
        torch.save(initial_saved, out / "best.pt")
        print(f"[hiformer-gr] initial val model={best:.3f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); meters = []
        for step in range(1, args.steps_per_epoch + 1):
            batch = training_batch(store, train_wells, args, rng, device)
            model_h = batch["h"].clone()
            geometry_drop = torch.rand(model_h.shape[0], device=device) < args.geometry_dropout
            model_h[geometry_drop, gr_channels:] = 0.0
            reconstruction_mask = torch.rand(model_h.shape[0], model_h.shape[-1], device=device) < args.gr_mask_prob
            masked_gr = batch["h"][:, :gr_channels].clone().masked_fill(
                reconstruction_mask[:, None, :], 0.0
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                pred = model(model_h, batch["t"])
                reg = nn.functional.smooth_l1_loss(
                    pred["delta_s"][batch["mask"]], batch["y"][batch["mask"]], beta=args.huber_beta
                )
                labels = base.slope_labels(batch["tvt"], batch["md"], args.slope_deadzone)
                sign = nn.functional.cross_entropy(pred["slope_sign_logits"][batch["mask"]], labels[batch["mask"]])
                dp = (pred["delta_s"][:, 1:] - pred["delta_s"][:, :-1]) / (batch["md"][:, 1:] - batch["md"][:, :-1]).clamp_min(1.0)
                dy = (batch["y"][:, 1:] - batch["y"][:, :-1]) / (batch["md"][:, 1:] - batch["md"][:, :-1]).clamp_min(1.0)
                slope_mask = batch["mask"][:, 1:] & batch["mask"][:, :-1]
                slope = nn.functional.smooth_l1_loss(dp[slope_mask] * 100, dy[slope_mask] * 100, beta=0.5)
                match = matching_loss(pred["match_logits"], batch["tvt"], batch["type_tvt"], batch["mask"])
                reconstructed_gr = model.reconstruct_horizontal_gr(masked_gr)
                reconstruction = nn.functional.smooth_l1_loss(
                    reconstructed_gr[reconstruction_mask], batch["h"][:, 0][reconstruction_mask], beta=0.5
                )
                loss = (reg + args.w_sign * sign + args.w_slope * slope
                        + args.w_match * match + args.w_gr_reconstruction * reconstruction)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer); scaler.update()
            meters.append([float(value.detach()) for value in (loss, reg, match, reconstruction)])
            if step % args.log_every == 0:
                values = np.mean(meters[-args.log_every:], axis=0)
                print(f"[hiformer-gr] epoch={epoch} step={step}/{args.steps_per_epoch} loss={values[0]:.3f} reg={values[1]:.3f} match={values[2]:.3f} recon={values[3]:.3f}", flush=True)
        metrics, _ = validate(model, store, val_wells, args, device, max_wells=args.max_val_wells or None)
        score = float(metrics.rmse_model.mean())
        print(f"[hiformer-gr] val epoch={epoch} model={score:.3f} constantS={metrics.rmse_constant_s.mean():.3f} anchor={metrics.rmse_anchor.mean():.3f}", flush=True)
        saved = {"model_state_dict": model.state_dict(), "model_config": asdict(cfg),
                 "args": vars(args), "epoch": epoch, "score": score}
        torch.save(saved, out / "last.pt")
        if score < best:
            best, stale = score, 0; torch.save(saved, out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"[hiformer-gr] early stop epoch={epoch}", flush=True); break
    saved = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    metrics, predictions = validate(model, store, val_wells, args, device, export=True)
    metrics.to_csv(out / "per_well_metrics.csv", index=False); predictions.to_csv(out / "oof_predictions.csv", index=False)
    summary = {"fold": args.fold, "epoch": saved["epoch"], "n_wells": len(metrics),
               "mean_rmse_model": float(metrics.rmse_model.mean()),
               "median_rmse_model": float(metrics.rmse_model.median()),
               "mean_rmse_constant_s": float(metrics.rmse_constant_s.mean()),
               "mean_rmse_anchor": float(metrics.rmse_anchor.mean()),
               "wins_vs_anchor": int((metrics.rmse_model < metrics.rmse_anchor).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def parser() -> argparse.ArgumentParser:
    parser = base.parser()
    parser.set_defaults(out_dir="outputs/hiformer_gr_multiscale_oof_v1")
    parser.add_argument("--gr-windows", default="32,64,128,256")
    parser.add_argument("--gr-smooth-width", type=float, default=24.0)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--gr-hidden", type=int, default=64)
    parser.add_argument("--gr-dilations", default="1,2,4,8,16")
    parser.add_argument("--geometry-dilations", default="1,2,4,8")
    parser.add_argument("--match-dim", type=int, default=48)
    parser.add_argument("--gr-mask-prob", type=float, default=0.15)
    parser.add_argument("--geometry-dropout", type=float, default=0.25)
    parser.add_argument("--disable-type-axis", action="store_true")
    parser.add_argument("--w-match", type=float, default=0.1)
    parser.add_argument("--w-gr-reconstruction", type=float, default=0.2)
    parser.add_argument("--init-checkpoint", default="")
    return parser


if __name__ == "__main__":
    run(parser().parse_args())
