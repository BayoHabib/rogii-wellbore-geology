#!/usr/bin/env python3
"""Train and audit an unsupervised typewell-only TVT ruler."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.unsupervised_typewell_ruler import RulerEncoder, ruler_unsupervised_loss


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-6 else np.nanstd(x)
    scale = scale if np.isfinite(scale) and scale > 1e-6 else 1.0
    y = np.nan_to_num((x - med) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    return y.astype(np.float32)


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        gr = z["t_GR"].astype(np.float32)
        tvt = z["t_TVT"].astype(np.float32)
    valid = np.isfinite(gr) & np.isfinite(tvt)
    gr, tvt = gr[valid], tvt[valid]
    order = np.argsort(tvt)
    gr, tvt = gr[order], tvt[order]
    return robust_z(gr), tvt


def tensorize(gr: np.ndarray, device: torch.device) -> torch.Tensor:
    valid = np.isfinite(gr).astype(np.float32)
    x = np.stack([np.nan_to_num(gr), valid], axis=0)
    return torch.as_tensor(x[None], dtype=torch.float32, device=device)


@torch.no_grad()
def audit(model: RulerEncoder, paths: list[Path], device: torch.device) -> dict:
    rows = []
    model.eval()
    for path in paths:
        gr, tvt = load(path)
        out = model(tensorize(gr, device))
        p = out["zone_prob"][0].cpu().numpy()
        labels = p.argmax(axis=1)
        expected = (p * np.arange(p.shape[1])[None]).sum(axis=1)
        transitions = np.count_nonzero(np.diff(labels))
        negative = np.count_nonzero(np.diff(expected) < -1e-3)
        entropy = float(-(p * np.log(np.clip(p, 1e-7, 1.0))).sum(axis=1).mean())
        used = int(np.unique(labels).size)
        rows.append({
            "well": path.stem,
            "tvt_width": float(tvt[-1] - tvt[0]),
            "zones_used": used,
            "zone_transitions": int(transitions),
            "order_violations": int(negative),
            "mean_zone_entropy": entropy,
            "mean_top1_margin": float(np.sort(p, axis=1)[:, -1].mean() - np.sort(p, axis=1)[:, -2].mean()),
        })
    return rows


def main(args) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    paths = sorted((Path(args.npz_dir)).glob("*.npz"))
    if args.limit_wells:
        paths = paths[:args.limit_wells]
    model = RulerEncoder(args.hidden, args.zones, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    history = []
    rng = np.random.default_rng(args.seed)
    print(f"[ruler-unsup] device={device} wells={len(paths)} zones={args.zones}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); values = []
        for _ in range(args.steps_per_epoch):
            gr, _ = load(paths[int(rng.integers(len(paths)))])
            if len(gr) > args.crop_len:
                lo = int(rng.integers(0, len(gr) - args.crop_len + 1)); gr = gr[lo:lo + args.crop_len]
            x = tensorize(gr, device)
            noisy = x.clone()
            noisy[:, :1] = noisy[:, :1] + torch.randn_like(noisy[:, :1]) * args.noise_std
            clean_out, aug_out = model(x), model(noisy)
            losses = ruler_unsupervised_loss(clean_out, aug_out, x)
            opt.zero_grad(set_to_none=True); losses["loss"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            values.append({k: float(v.detach().cpu()) for k, v in losses.items()})
        row = {"epoch": epoch, **{k: float(np.mean([v[k] for v in values])) for k in values[0]}}
        history.append(row); print(f"[ruler-unsup] ep={epoch:03d} loss={row['loss']:.4f} recon={row['reconstruction']:.4f} order={row['order']:.4f} usage={row['usage_entropy']:.4f}", flush=True)
    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "best.pt")
    rows = audit(model, paths, device); json.dump(history, (out / "metrics.json").open("w"), indent=2); json.dump(rows, (out / "audit.json").open("w"), indent=2)
    print(json.dumps({"median_zones_used": float(np.median([r["zones_used"] for r in rows])), "median_order_violations": float(np.median([r["order_violations"] for r in rows])), "median_entropy": float(np.median([r["mean_zone_entropy"] for r in rows]))}, indent=2), flush=True)


def parse_args():
    p = argparse.ArgumentParser(); p.add_argument("--npz-dir", default="data/npz/rogii/train"); p.add_argument("--out-dir", default="outputs/unsupervised_typewell_ruler_v1"); p.add_argument("--limit-wells", type=int, default=0); p.add_argument("--epochs", type=int, default=20); p.add_argument("--steps-per-epoch", type=int, default=400); p.add_argument("--crop-len", type=int, default=512); p.add_argument("--hidden", type=int, default=64); p.add_argument("--zones", type=int, default=16); p.add_argument("--dropout", type=float, default=.05); p.add_argument("--noise-std", type=float, default=.05); p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--weight-decay", type=float, default=1e-4); p.add_argument("--seed", type=int, default=42); p.add_argument("--device", default=""); return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
