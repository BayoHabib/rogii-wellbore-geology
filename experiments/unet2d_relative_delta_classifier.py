#!/usr/bin/env python3
"""U2D relative-delta classifier.

This experiment tests a different formulation:

  input  : raw MD x TVT-state tensor
  target : class bin of delta = TVT_true - anchor_tvt

The model is not asked to select an absolute TVT state directly. It extracts a
2D representation, pools evidence over the TVT-state axis, and predicts a
relative anchor class for each MD row.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from unet2d_step2_overfit import UNet, tensor_from_array


DEFAULT_BINS = "-32,-16,-8,-4,-2,2,4,8,16,32"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


def parse_bins(text: str) -> np.ndarray:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    vals = sorted(set(vals))
    return np.asarray([-1e9, *vals, 1e9], dtype=np.float32)


def bin_centers(edges: np.ndarray, tail_center: float = 48.0) -> np.ndarray:
    centers = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo < -1e8:
            centers.append(-tail_center)
        elif hi > 1e8:
            centers.append(tail_center)
        else:
            centers.append(0.5 * (lo + hi))
    return np.asarray(centers, dtype=np.float32)


def rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def sign3(x: np.ndarray, eps: float = 2.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x, dtype=np.int64)
    out[x > eps] = 1
    out[x < -eps] = -1
    return out


def load_npz_wells(in_dir: Path, pad_k: int) -> list[dict]:
    out = []
    for fp in sorted(in_dir.glob("*.npz")):
        z = np.load(fp, allow_pickle=True)
        ch = z["channels"].astype(np.float16)
        K = ch.shape[2]
        if K < pad_k:
            ch = np.pad(ch, ((0, 0), (0, 0), (0, pad_k - K)))
        out.append(
            {
                "well": fp.stem,
                "channels": ch,
                "K_valid": int(K),
                "states": z["states"].astype(np.float32),
                "true_tvt": z["true_tvt"].astype(np.float32),
                "md_eval": z["md_eval"].astype(np.float32),
                "dip_tvt": z["dip_tvt"].astype(np.float32) if "dip_tvt" in z.files else np.full(ch.shape[1], np.nan),
                "anchor_tvt": float(z["anchor_tvt"]) if "anchor_tvt" in z.files else float(z["states"][len(z["states"]) // 2]),
                "channel_names": z["channel_names"].astype(str) if "channel_names" in z.files else np.asarray([f"c{i}" for i in range(ch.shape[0])]),
            }
        )
    return out


class DeltaUNetClassifier(nn.Module):
    def __init__(self, cin: int, n_classes: int, base: int = 12, depth: int = 3, hidden: int = 64):
        super().__init__()
        self.backbone = UNet(cin=cin, base=base, depth=depth)
        self.head = nn.Sequential(
            nn.Conv1d(base * 2, hidden, 3, padding=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, n_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)  # [B, C, H, K]
        mean_pool = feat.mean(dim=-1)
        max_pool = feat.amax(dim=-1)
        row_feat = torch.cat([mean_pool, max_pool], dim=1)
        return self.head(row_feat).transpose(1, 2).contiguous()  # [B, H, classes]


def labels_from_delta(true_tvt: np.ndarray, anchor_tvt: float, edges: np.ndarray) -> np.ndarray:
    delta = true_tvt.astype(np.float32) - float(anchor_tvt)
    labels = np.searchsorted(edges[1:-1], delta, side="right").astype(np.int64)
    labels[~np.isfinite(delta)] = -100
    return labels


def crop_start(d: dict, crop: int, rng: np.random.Generator, args) -> int:
    N = d["channels"].shape[1]
    if N <= crop:
        return 0
    if args.crop_mode == "uniform":
        return int(rng.integers(0, N - crop + 1))
    md_ch = int(args.md_distance_channel)
    dist = np.abs(np.asarray(d["channels"][md_ch, :, 0], dtype=np.float32)) * float(args.md_distance_scale)
    span = max(args.far_full_ft - args.far_start_ft, 1.0)
    if args.crop_mode == "near_anchor":
        weights = np.exp(-0.5 * (dist / max(args.near_ft, 1.0)) ** 2)
    elif args.crop_mode == "far_field":
        weights = 0.05 + np.clip((dist - args.far_start_ft) / span, 0.0, 1.0)
    elif args.crop_mode == "mixed_anchor_far":
        if float(rng.random()) < args.mixed_near_prob:
            weights = np.exp(-0.5 * (dist / max(args.near_ft, 1.0)) ** 2)
        else:
            weights = 0.05 + np.clip((dist - args.far_start_ft) / span, 0.0, 1.0)
    else:
        raise ValueError(args.crop_mode)
    centers = np.arange(N)
    lo = crop // 2
    hi = N - (crop - lo)
    weights = np.where((centers >= lo) & (centers <= hi), weights, 0.0)
    if weights.sum() <= 0 or not np.isfinite(weights).all():
        center = int(rng.integers(lo, hi + 1))
    else:
        center = int(rng.choice(centers, p=weights / weights.sum()))
    return int(np.clip(center - lo, 0, N - crop))


def sample_batch(data: list[dict], batch: int, crop: int, rng: np.random.Generator, edges: np.ndarray, device, args):
    xs, ys = [], []
    for _ in range(batch):
        d = data[rng.integers(len(data))]
        N = d["channels"].shape[1]
        labels = labels_from_delta(d["true_tvt"], d["anchor_tvt"], edges)
        if N <= crop:
            x = d["channels"]
            y = labels
            padn = crop - N
            if padn > 0:
                x = np.pad(x, ((0, 0), (0, padn), (0, 0)))
                y = np.pad(y, (0, padn), constant_values=-100)
        else:
            i0 = crop_start(d, crop, rng, args)
            x = d["channels"][:, i0 : i0 + crop, :]
            y = labels[i0 : i0 + crop]
        xs.append(x)
        ys.append(y)
    X = tensor_from_array(np.stack(xs).astype(np.float32), device=device)
    Y = torch.tensor(np.stack(ys).astype(np.int64).tolist(), dtype=torch.long, device=device)
    return X, Y


@torch.no_grad()
def infer_logits(model: nn.Module, d: dict, device, pad_mult: int = 16) -> torch.Tensor:
    ch = d["channels"]
    N = ch.shape[1]
    padn = (pad_mult - N % pad_mult) % pad_mult
    x = (np.pad(ch, ((0, 0), (0, padn), (0, 0))) if padn else ch).astype(np.float32)
    logits = model(tensor_from_array(x[None], device=device))[0, :N]
    return logits.detach().cpu()


def evaluate(model: nn.Module, data: list[dict], edges: np.ndarray, centers: np.ndarray, device) -> tuple[pd.DataFrame, dict]:
    rows = []
    all_dist, all_err_dec, all_err_hold, all_true_delta, all_pred_delta = [], [], [], [], []
    for d in data:
        logits = infer_logits(model, d, device)
        prob = np.asarray(torch.softmax(logits, dim=-1).detach().cpu().tolist(), dtype=np.float32)
        cls = prob.argmax(axis=-1)
        pred_delta = centers[cls]
        true_delta = d["true_tvt"] - d["anchor_tvt"]
        pred_tvt = d["anchor_tvt"] + pred_delta
        hold_tvt = np.full_like(d["true_tvt"], d["anchor_tvt"])
        md_dist = d["md_eval"] - d["md_eval"][0]
        err_dec = pred_tvt - d["true_tvt"]
        err_hold = hold_tvt - d["true_tvt"]
        labels = labels_from_delta(d["true_tvt"], d["anchor_tvt"], edges)
        valid = labels >= 0
        sign_acc = float(np.mean(sign3(pred_delta[valid]) == sign3(true_delta[valid]))) if valid.any() else float("nan")
        exact = float(np.mean(cls[valid] == labels[valid])) if valid.any() else float("nan")
        near = np.abs(true_delta[valid]) <= 2.0
        near_recall = float(np.mean(np.abs(pred_delta[valid][near]) <= 2.0)) if near.any() else float("nan")
        rows.append(
            {
                "well": d["well"],
                "rmse_delta_cls": rmse(err_dec),
                "rmse_anchor_hold": rmse(err_hold),
                "exact_bin_acc": exact,
                "sign_acc_eps2": sign_acc,
                "near_recall_eps2": near_recall,
                "mean_entropy": float(np.mean(-(prob * np.log(prob + 1e-9)).sum(axis=-1))),
            }
        )
        all_dist.append(md_dist)
        all_err_dec.append(err_dec)
        all_err_hold.append(err_hold)
        all_true_delta.append(true_delta)
        all_pred_delta.append(pred_delta)
    cat = {
        "dist": np.concatenate(all_dist),
        "err_dec": np.concatenate(all_err_dec),
        "err_hold": np.concatenate(all_err_hold),
        "true_delta": np.concatenate(all_true_delta),
        "pred_delta": np.concatenate(all_pred_delta),
    }
    return pd.DataFrame(rows), cat


def write_report(out_dir: Path, metrics: pd.DataFrame, cat: dict, edges: np.ndarray, centers: np.ndarray, best_val: float) -> None:
    lines = [
        f"# Relative delta classifier best_val_ce={best_val:.4f}",
        "",
        f"bins: {edges.tolist()}",
        f"centers: {centers.tolist()}",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>9}{'cls_rmse':>11}{'hold_rmse':>11}",
    ]
    dist = cat["dist"]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if not m.any():
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}{rmse(cat['err_dec'][m]):>11.2f}{rmse(cat['err_hold'][m]):>11.2f}")
    lines.append(f"{'GLOBAL':14}{len(dist):>9}{rmse(cat['err_dec']):>11.2f}{rmse(cat['err_hold']):>11.2f}")
    lines += [
        "```",
        "",
        f"median_rmse_cls={metrics['rmse_delta_cls'].median():.2f}",
        f"median_rmse_hold={metrics['rmse_anchor_hold'].median():.2f}",
        f"mean_exact_bin_acc={metrics['exact_bin_acc'].mean():.4f}",
        f"mean_sign_acc_eps2={metrics['sign_acc_eps2'].mean():.4f}",
        f"mean_near_recall_eps2={metrics['near_recall_eps2'].mean():.4f}",
        f"mean_entropy={metrics['mean_entropy'].mean():.4f}",
    ]
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/unet2d_raw_label_mixture_grid/matrices_anchor003_sigma1p5")
    ap.add_argument("--out-dir", default="outputs/unet2d_relative_delta_classifier")
    ap.add_argument("--split-json", default="")
    ap.add_argument("--bins", default=DEFAULT_BINS)
    ap.add_argument("--tail-center", type=float, default=48.0)
    ap.add_argument("--iters", type=int, default=2400)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pad-k", type=int, default=192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--crop-mode", default="mixed_anchor_far", choices=["uniform", "near_anchor", "far_field", "mixed_anchor_far"])
    ap.add_argument("--mixed-near-prob", type=float, default=0.35)
    ap.add_argument("--near-ft", type=float, default=300.0)
    ap.add_argument("--far-start-ft", type=float, default=1000.0)
    ap.add_argument("--far-full-ft", type=float, default=2500.0)
    ap.add_argument("--md-distance-channel", type=int, default=2)
    ap.add_argument("--md-distance-scale", type=float, default=5000.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    edges = parse_bins(args.bins)
    centers = bin_centers(edges, args.tail_center)

    data = load_npz_wells(Path(args.in_dir), args.pad_k)
    if args.split_json:
        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        by_well = {d["well"]: d for d in data}
        train_set = [by_well[w] for w in split["train"] if w in by_well]
        val_set = [by_well[w] for w in split["val"] if w in by_well]
    else:
        idx = rng.permutation(len(data))
        n_val = max(1, int(round(args.val_frac * len(data))))
        val_set = [data[i] for i in idx[:n_val]]
        train_set = [data[i] for i in idx[n_val:]]
    if not train_set or not val_set:
        raise SystemExit("empty train/val split")
    (out_dir / "split.json").write_text(json.dumps({"train": [d["well"] for d in train_set], "val": [d["well"] for d in val_set]}, indent=2), encoding="utf-8")

    cin = int(train_set[0]["channels"].shape[0])
    model = DeltaUNetClassifier(cin=cin, n_classes=len(centers), base=args.base, depth=args.depth, hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[rel-delta] train={len(train_set)} val={len(val_set)} classes={len(centers)} device={device}")
    print(f"[rel-delta] channels={cin} {list(train_set[0]['channel_names'])}")

    best_val, best_state, bad = float("inf"), None, 0
    logs = []
    t0 = time.time()
    for it in range(1, args.iters + 1):
        model.train()
        X, Y = sample_batch(train_set, args.batch, args.crop, rng, edges, device, args)
        logits = model(X)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % args.val_every == 0:
            model.eval()
            total, n = 0.0, 0
            with torch.no_grad():
                for d in val_set:
                    logits_v = infer_logits(model, d, device)
                    y = torch.tensor(
                        labels_from_delta(d["true_tvt"], d["anchor_tvt"], edges).tolist(),
                        dtype=torch.long,
                    )
                    vl = F.cross_entropy(logits_v, y, ignore_index=-100)
                    total += float(vl) * len(y)
                    n += len(y)
            val = total / max(n, 1)
            if val < best_val - 1e-4:
                best_val, bad = val, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                flag = " *best*"
            else:
                bad += 1
                flag = ""
            rec = {"it": it, "train_loss": float(loss.item()), "val_loss": float(val), "bad": bad, "elapsed_sec": time.time() - t0}
            logs.append(rec)
            pd.DataFrame(logs).to_csv(out_dir / "train_log.csv", index=False)
            print(f"[rel-delta] it={it} train={loss.item():.4f} val={val:.4f}{flag} ({time.time()-t0:.0f}s)", flush=True)
            if bad >= args.patience:
                print("[rel-delta] early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "relative_delta_classifier.pt")
    metrics, cat = evaluate(model, val_set, edges, centers, device)
    metrics.to_csv(out_dir / "val_metrics.csv", index=False)
    np.savez_compressed(out_dir / "val_arrays.npz", **cat, edges=edges, centers=centers)
    write_report(out_dir, metrics, cat, edges, centers, best_val)


if __name__ == "__main__":
    main()
