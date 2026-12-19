#!/usr/bin/env python3
"""Train HiFormer to predict the smooth coordinate S = TVT + Z.

The model reads horizontal GR and a GR Typewell memory, but predicts delta-S
directly.  This avoids pretending that S lives on the Typewell TVT grid.
"""

from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT))

from models.hiformer_tvt_plus_z_regressor import (  # noqa: E402
    HiFormerTVTPlusZConfig,
    HiFormerTVTPlusZRegressor,
)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-6 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return np.nan_to_num((x - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def finite_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 3:
        return np.zeros_like(y)
    filled = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    return np.gradient(filled, x).astype(np.float32)


def evenly_sample(n: int, count: int) -> np.ndarray:
    if n <= count:
        return np.arange(n)
    return np.unique(np.rint(np.linspace(0, n - 1, count)).astype(int))


def typewell_group(path: Path) -> str:
    well = path.name.split("__")[0]
    typewell = path.with_name(f"{well}__typewell.csv")
    if not typewell.exists():
        return f"well:{well}"
    digest = hashlib.sha1()
    with typewell.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"typewell:{digest.hexdigest()}"


def grouped_folds(data_dir: Path, n_folds: int, seed: int) -> dict[str, int]:
    paths = sorted((data_dir / "train").glob("*__horizontal_well.csv"))
    groups: dict[str, list[str]] = {}
    for path in paths:
        groups.setdefault(typewell_group(path), []).append(path.name.split("__")[0])
    rng = np.random.default_rng(seed)
    items = list(groups.values())
    rng.shuffle(items)
    items.sort(key=len, reverse=True)
    loads = np.zeros(n_folds, dtype=int)
    out: dict[str, int] = {}
    for wells in items:
        fold = int(np.argmin(loads))
        for well in wells:
            out[well] = fold
        loads[fold] += len(wells)
    return out


def load_fold_map(args: argparse.Namespace, wells: list[str]) -> dict[str, int]:
    if args.fold_map:
        raw = json.loads(Path(args.fold_map).read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in raw.items() if str(k) in wells}
    mapping = grouped_folds(Path(args.data_dir), args.n_folds, args.seed)
    if not mapping:
        return {well: i % args.n_folds for i, well in enumerate(sorted(wells))}
    return mapping


def available_wells(args: argparse.Namespace) -> list[str]:
    if args.cache_dir:
        return sorted(p.stem.removeprefix("train__").removesuffix("_article_v3_xyz") for p in Path(args.cache_dir).glob("train__*_article_v3_xyz.npz"))
    return sorted(p.name.split("__")[0] for p in (Path(args.data_dir) / "train").glob("*__horizontal_well.csv"))


def load_raw(args: argparse.Namespace, well: str) -> dict[str, np.ndarray]:
    cache = Path(args.cache_dir) / f"train__{well}_article_v3_xyz.npz" if args.cache_dir else None
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            return {
                "gr": z["h_gr"].astype(np.float32), "type_gr": z["t_gr"].astype(np.float32),
                "md": z["md"].astype(np.float32), "tvt": z["tvt"].astype(np.float32),
                "type_tvt": z["tvt_type"].astype(np.float32), "tvt_input": z["tvt_input"].astype(np.float32),
                "xyz": z["xyz"].astype(np.float32),
            }
    root = Path(args.data_dir) / "train"
    h = pd.read_csv(root / f"{well}__horizontal_well.csv")
    t = pd.read_csv(root / f"{well}__typewell.csv")
    return {
        "gr": h["GR"].to_numpy(np.float32), "type_gr": t["GR"].to_numpy(np.float32),
        "md": h["MD"].to_numpy(np.float32), "tvt": h["TVT"].to_numpy(np.float32),
        "type_tvt": t["TVT"].to_numpy(np.float32), "tvt_input": h["TVT_input"].to_numpy(np.float32),
        "xyz": h[["X", "Y", "Z"]].to_numpy(np.float32).T,
    }


def make_well(args: argparse.Namespace, well: str) -> dict:
    raw = load_raw(args, well)
    gr, md, tvt, tvt_input = raw["gr"], raw["md"], raw["tvt"], raw["tvt_input"]
    x, y, z = raw["xyz"]
    visible = np.isfinite(tvt_input)
    if not visible.any():
        raise ValueError(f"{well}: no TVT_input anchor")
    anchor = int(np.flatnonzero(visible)[-1])
    surface = tvt + z
    anchor_s = float(tvt_input[anchor] + z[anchor])
    delta_s = surface - anchor_s
    scale_xy = max(float(args.xy_scale_ft), 1.0)
    known_delta = np.where(visible, tvt_input + z - anchor_s, 0.0)
    h_x = np.stack([
        robust_z(gr),
        np.clip((md - md[anchor]) / args.md_scale_ft, -3, 3),
        np.clip((x - x[anchor]) / scale_xy, -3, 3),
        np.clip((y - y[anchor]) / scale_xy, -3, 3),
        np.clip((z - z[anchor]) / args.z_scale_ft, -3, 3),
        np.clip((x - args.x_origin) / args.global_xy_scale_ft, -5, 5),
        np.clip((y - args.y_origin) / args.global_xy_scale_ft, -5, 5),
        np.clip(finite_gradient(x, md), -2, 2),
        np.clip(finite_gradient(y, md), -2, 2),
        np.isfinite(gr).astype(np.float32),
        visible.astype(np.float32),
        np.nan_to_num(known_delta / args.output_scale_ft, nan=0.0),
    ]).astype(np.float32)
    valid_t = np.isfinite(raw["type_gr"]) & np.isfinite(raw["type_tvt"])
    order = np.flatnonzero(valid_t)[np.argsort(raw["type_tvt"][valid_t])]
    ids = order[evenly_sample(len(order), args.typewell_tokens)]
    type_tvt = raw["type_tvt"][ids]
    t_span = max(float(type_tvt[-1] - type_tvt[0]), 1.0)
    t_x = np.stack([
        robust_z(raw["type_gr"][ids]),
        (type_tvt - type_tvt[0]) / t_span * 2 - 1,
        np.ones(len(ids), dtype=np.float32),
    ]).astype(np.float32)
    eval_mask = (~visible) & np.isfinite(delta_s) & np.isfinite(gr)
    return {"well": well, "h_x": h_x, "t_x": t_x, "md": md, "x": x, "y": y, "z": z, "tvt": tvt,
            "delta_s": delta_s.astype(np.float32), "anchor_s": anchor_s, "anchor_tvt": float(tvt_input[anchor]),
            "anchor_idx": anchor, "eval_mask": eval_mask}


class Store:
    def __init__(self, args: argparse.Namespace):
        self.args, self.cache = args, {}
    def get(self, well: str) -> dict:
        if well not in self.cache:
            self.cache[well] = make_well(self.args, well)
        return self.cache[well]


def slope_labels(delta_s: torch.Tensor, md: torch.Tensor, deadzone: float) -> torch.Tensor:
    slope = torch.zeros_like(delta_s)
    slope[:, 1:] = (delta_s[:, 1:] - delta_s[:, :-1]) / (md[:, 1:] - md[:, :-1]).clamp_min(1.0)
    labels = torch.ones_like(delta_s, dtype=torch.long)
    labels[slope < -deadzone] = 0
    labels[slope > deadzone] = 2
    return labels


def training_batch(store: Store, wells: list[str], args: argparse.Namespace, rng: np.random.Generator, device: torch.device) -> dict:
    hs, ts, ys, tvts, mds, masks = [], [], [], [], [], []
    for _ in range(args.batch_size):
        w = store.get(wells[int(rng.integers(len(wells)))])
        valid = np.flatnonzero(w["eval_mask"])
        center = int(rng.choice(valid))
        lo = int(np.clip(center - args.crop_len // 2, 0, max(0, len(w["md"]) - args.crop_len)))
        hi = min(len(w["md"]), lo + args.crop_len)
        lo = max(0, hi - args.crop_len)
        pad = args.crop_len - (hi - lo)
        hs.append(np.pad(w["h_x"][:, lo:hi], ((0, 0), (0, pad)), mode="edge"))
        ts.append(w["t_x"])
        ys.append(np.pad(w["delta_s"][lo:hi], (0, pad)))
        # TVT is used only for the physically relevant dTVT/dMD sign target.
        # The regression target remains delta-S.
        tvt_crop = np.pad(w["tvt"][lo:hi], (0, pad), mode="edge")
        mds.append(np.pad(w["md"][lo:hi], (0, pad), mode="edge"))
        masks.append(np.pad(w["eval_mask"][lo:hi], (0, pad), constant_values=False))
        tvts.append(tvt_crop)
    return {"h": torch.tensor(np.stack(hs), device=device), "t": torch.tensor(np.stack(ts), device=device),
            "y": torch.tensor(np.stack(ys), device=device), "tvt": torch.tensor(np.stack(tvts), device=device),
            "md": torch.tensor(np.stack(mds), device=device),
            "mask": torch.tensor(np.stack(masks), device=device)}


@torch.no_grad()
def predict_well(model: nn.Module, w: dict, args: argparse.Namespace, device: torch.device) -> np.ndarray:
    model.eval()
    n = len(w["md"])
    total = np.zeros(n, dtype=np.float64)
    weight = np.zeros(n, dtype=np.float64)
    stride = max(1, args.val_chunk_len - args.val_overlap)
    starts = list(range(0, max(n - args.val_chunk_len + 1, 1), stride))
    starts.append(max(0, n - args.val_chunk_len))
    for lo in sorted(set(starts)):
        hi = min(n, lo + args.val_chunk_len)
        hx = torch.tensor(w["h_x"][:, lo:hi][None], device=device)
        tx = torch.tensor(w["t_x"][None], device=device)
        pred = model(hx, tx)["delta_s"][0].float().cpu().numpy()
        win = np.ones(hi - lo)
        edge = min(args.val_overlap // 2, (hi - lo) // 4)
        if edge > 0:
            ramp = np.linspace(0.1, 1.0, edge)
            if lo > 0: win[:edge] = ramp
            if hi < n: win[-edge:] = ramp[::-1]
        total[lo:hi] += pred * win
        weight[lo:hi] += win
    return (total / np.maximum(weight, 1e-8)).astype(np.float32)


def rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


@torch.no_grad()
def validate(model: nn.Module, store: Store, wells: list[str], args: argparse.Namespace, device: torch.device,
             export: bool = False, max_wells: int | None = None):
    rows, frames = [], []
    for well in wells[:max_wells]:
        w = store.get(well)
        pred_delta = predict_well(model, w, args, device)
        pred_s = w["anchor_s"] + pred_delta
        pred_tvt = pred_s - w["z"]
        constant_s_tvt = w["anchor_s"] - w["z"]
        anchor_tvt = np.full(len(w["tvt"]), w["anchor_tvt"])
        m = w["eval_mask"]
        rows.append({"well": well, "n_eval": int(m.sum()), "rmse_hiformer": rmse(pred_tvt[m] - w["tvt"][m]),
                     "rmse_constant_s": rmse(constant_s_tvt[m] - w["tvt"][m]),
                     "rmse_anchor_tvt": rmse(anchor_tvt[m] - w["tvt"][m])})
        if export:
            frames.append(pd.DataFrame({"well": well, "MD": w["md"], "TVT_true": w["tvt"],
                                        "TVT_pred": pred_tvt, "TVT_constant_s": constant_s_tvt,
                                        "eval_mask": m.astype(int), "S_true": w["tvt"] + w["z"], "S_pred": pred_s}))
    metrics = pd.DataFrame(rows)
    return metrics, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(args: argparse.Namespace) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wells = available_wells(args)
    folds = load_fold_map(args, wells)
    train_wells = [w for w in wells if folds.get(w) != args.fold]
    val_wells = [w for w in wells if folds.get(w) == args.fold]
    if args.limit_wells:
        train_wells, val_wells = train_wells[:args.limit_wells], val_wells[:max(2, args.limit_wells // 4)]
    print(f"[hiformer-s] device={device} train={len(train_wells)} val={len(val_wells)}", flush=True)
    store = Store(args)
    sample = store.get(train_wells[0])
    cfg = HiFormerTVTPlusZConfig(h_in_channels=sample["h_x"].shape[0], t_in_channels=sample["t_x"].shape[0],
        embed_dim=args.embed_dim, out_dim=args.out_dim, heads=args.heads, dropout=args.dropout,
        attn_dropout=args.attn_dropout, drop_path=args.drop_path, kv_reduction=args.kv_reduction,
        reader_heads=args.reader_heads, reader_layers=args.reader_layers, output_scale_ft=args.output_scale_ft)
    model = HiFormerTVTPlusZRegressor(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    rng = np.random.default_rng(args.seed + 1707)
    out = Path(args.out_dir) / f"fold{args.fold}"; out.mkdir(parents=True, exist_ok=True)
    Path(out / "config.json").write_text(json.dumps({**vars(args), "model": asdict(cfg)}, indent=2), encoding="utf-8")
    best, stale = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train(); meters = []
        for step in range(1, args.steps_per_epoch + 1):
            b = training_batch(store, train_wells, args, rng, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                pred = model(b["h"], b["t"])
                reg = nn.functional.smooth_l1_loss(pred["delta_s"][b["mask"]], b["y"][b["mask"]], beta=args.huber_beta)
                labels = slope_labels(b["tvt"], b["md"], args.slope_deadzone)
                sign = nn.functional.cross_entropy(pred["slope_sign_logits"][b["mask"]], labels[b["mask"]])
                dp = (pred["delta_s"][:, 1:] - pred["delta_s"][:, :-1]) / (b["md"][:, 1:] - b["md"][:, :-1]).clamp_min(1.0)
                dy = (b["y"][:, 1:] - b["y"][:, :-1]) / (b["md"][:, 1:] - b["md"][:, :-1]).clamp_min(1.0)
                smask = b["mask"][:, 1:] & b["mask"][:, :-1]
                slope = nn.functional.smooth_l1_loss(dp[smask] * 100, dy[smask] * 100, beta=0.5)
                loss = reg + args.w_sign * sign + args.w_slope * slope
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer); scaler.update()
            meters.append((float(loss.detach()), float(reg.detach()), float(sign.detach()), float(slope.detach())))
            if step % args.log_every == 0:
                m = np.mean(meters[-args.log_every:], axis=0)
                print(f"[hiformer-s] epoch={epoch} step={step}/{args.steps_per_epoch} loss={m[0]:.3f} reg={m[1]:.3f} sign={m[2]:.3f} slope={m[3]:.3f}", flush=True)
        metrics, _ = validate(model, store, val_wells, args, device, max_wells=args.max_val_wells or None)
        score = float(metrics.rmse_hiformer.mean())
        print(f"[hiformer-s] val epoch={epoch} model={score:.3f} constantS={metrics.rmse_constant_s.mean():.3f} anchor={metrics.rmse_anchor_tvt.mean():.3f}", flush=True)
        torch.save({"model_state_dict": model.state_dict(), "model_config": asdict(cfg), "args": vars(args), "epoch": epoch, "score": score}, out / "last.pt")
        if score < best:
            best, stale = score, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": asdict(cfg), "args": vars(args), "epoch": epoch, "score": score}, out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience: break
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, predictions = validate(model, store, val_wells, args, device, export=True, max_wells=None)
    metrics.to_csv(out / "per_well_metrics.csv", index=False); predictions.to_csv(out / "oof_predictions.csv", index=False)
    summary = {"fold": args.fold, "epoch": checkpoint["epoch"], "n_wells": len(metrics),
               "mean_rmse_hiformer": float(metrics.rmse_hiformer.mean()), "median_rmse_hiformer": float(metrics.rmse_hiformer.median()),
               "mean_rmse_constant_s": float(metrics.rmse_constant_s.mean()), "mean_rmse_anchor_tvt": float(metrics.rmse_anchor_tvt.mean()),
               "wins_vs_constant_s": int((metrics.rmse_hiformer < metrics.rmse_constant_s).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--cache-dir", default="")
    p.add_argument("--fold-map", default="")
    p.add_argument("--out-dir", default="outputs/hiformer_tvt_plus_z_oof_v1")
    p.add_argument("--fold", type=int, default=0); p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--device", default="")
    p.add_argument("--limit-wells", type=int, default=0); p.add_argument("--max-val-wells", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20); p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=2); p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--val-chunk-len", type=int, default=768); p.add_argument("--val-overlap", type=int, default=128)
    p.add_argument("--typewell-tokens", type=int, default=512)
    p.add_argument("--embed-dim", type=int, default=64); p.add_argument("--out-dim", type=int, default=64)
    p.add_argument("--heads", type=int, default=4); p.add_argument("--reader-heads", type=int, default=4); p.add_argument("--reader-layers", type=int, default=2)
    p.add_argument("--kv-reduction", type=int, default=4); p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--attn-dropout", type=float, default=0.05); p.add_argument("--drop-path", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0); p.add_argument("--amp", action="store_true")
    p.add_argument("--huber-beta", type=float, default=5.0); p.add_argument("--w-sign", type=float, default=0.2); p.add_argument("--w-slope", type=float, default=0.002)
    p.add_argument("--slope-deadzone", type=float, default=0.002); p.add_argument("--patience", type=int, default=5); p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--output-scale-ft", type=float, default=100.0); p.add_argument("--md-scale-ft", type=float, default=5000.0)
    p.add_argument("--xy-scale-ft", type=float, default=5000.0); p.add_argument("--z-scale-ft", type=float, default=1000.0)
    p.add_argument("--x-origin", type=float, default=3000000.0); p.add_argument("--y-origin", type=float, default=1000000.0)
    p.add_argument("--global-xy-scale-ft", type=float, default=100000.0)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
