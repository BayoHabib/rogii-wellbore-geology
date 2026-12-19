#!/usr/bin/env python3
"""U-Net 2D — Step 2: sanity overfit on a handful of wells.

Purpose: validate architecture + per-column decoding before any OOF.
Train a small U-Net on the step-1 tensors (same wells train == eval,
memorization is the POINT here), decode the path by per-column soft-argmax,
and check that the decoded path error approaches the target sigma (~3 ft).

Loss: per-MD-column cross-entropy over the state axis (softmax vs the
normalized Gaussian target column) — matches the decoder exactly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def tensor_from_array(x: np.ndarray, device=None, dtype=torch.float32) -> torch.Tensor:
    arr = np.asarray(x)
    try:
        t = torch.from_numpy(arr).to(dtype=dtype)
    except RuntimeError:
        # Local Windows env may pair torch built against NumPy 1.x with NumPy
        # 2.x.  Keep the slow path only as a compatibility fallback.
        t = torch.tensor(arr.tolist(), dtype=dtype)
    return t.to(device) if device is not None else t


# ---------------------------------------------------------------- model

class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, cin: int = 4, base: int = 16, depth: int = 4):
        super().__init__()
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        c = cin
        chs = []
        for d in range(depth):
            cout = base * (2 ** d)
            self.downs.append(DoubleConv(c, cout))
            self.pools.append(nn.MaxPool2d(2))
            chs.append(cout)
            c = cout
        self.mid = DoubleConv(c, c * 2)
        self.ups = nn.ModuleList()
        self.upc = nn.ModuleList()
        c = c * 2
        for d in reversed(range(depth)):
            cout = base * (2 ** d)
            self.ups.append(nn.ConvTranspose2d(c, cout, 2, stride=2))
            self.upc.append(DoubleConv(cout * 2, cout))
            c = cout
        self.head = nn.Conv2d(c, 1, 1)

    def forward_features(self, x):
        skips = []
        for down, pool in zip(self.downs, self.pools):
            x = down(x)
            skips.append(x)
            x = pool(x)
        x = self.mid(x)
        for up, conv, skip in zip(self.ups, self.upc, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.pad(x, (0, skip.shape[-1] - x.shape[-1], 0, skip.shape[-2] - x.shape[-2]))
            x = conv(torch.cat([skip, x], dim=1))
        return x

    def forward(self, x):
        x = self.forward_features(x)
        return self.head(x).squeeze(1)  # [B, H(md), W(state)]


# ---------------------------------------------------------------- data

def load_wells(in_dir: Path, wells: list[str], pad_k: int) -> list[dict]:
    out = []
    for w in wells:
        f = in_dir / f"{w}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ch = z["channels"].astype(np.float16)          # [4, N, K] (RAM-lean)
        tg = z["target"].astype(np.float16)            # [N, K]
        K = ch.shape[2]
        states = z["states"].astype(np.float32)
        if "state_tvt" in z.files:
            state_grid = z["state_tvt"].astype(np.float32)
        else:
            state_grid = np.broadcast_to(states[None, :K], (ch.shape[1], K)).astype(np.float32).copy()
        if K < pad_k:
            ch = np.pad(ch, ((0, 0), (0, 0), (0, pad_k - K)))
            tg = np.pad(tg, ((0, 0), (0, pad_k - K)))
            state_grid = np.pad(state_grid, ((0, 0), (0, pad_k - K)), mode="edge")
        out.append({
            "well": w, "channels": ch, "target": tg, "K_valid": K,
            "states": states,
            "state_grid": state_grid,
            "true_tvt": z["true_tvt"].astype(np.float32),
            "md_eval": z["md_eval"].astype(np.float32),
            "dip_tvt": z["dip_tvt"].astype(np.float32),
            "channel_names": z["channel_names"].astype(str) if "channel_names" in z.files else np.asarray([f"c{i}" for i in range(ch.shape[0])]),
        })
    return out


def sample_batch(data: list[dict], batch: int, crop: int, rng: np.random.Generator, device):
    xs, ys = [], []
    for _ in range(batch):
        d = data[rng.integers(len(data))]
        N = d["channels"].shape[1]
        if N <= crop:
            i0 = 0
            x = d["channels"][:, :, :]
            y = d["target"]
            padn = crop - N
            if padn > 0:
                x = np.pad(x, ((0, 0), (0, padn), (0, 0)))
                y = np.pad(y, ((0, padn), (0, 0)))
        else:
            i0 = int(rng.integers(N - crop))
            x = d["channels"][:, i0:i0 + crop, :]
            y = d["target"][i0:i0 + crop, :]
        xs.append(x)
        ys.append(y)
    X = tensor_from_array(np.stack(xs).astype(np.float32), device=device)
    Y = tensor_from_array(np.stack(ys).astype(np.float32), device=device)
    return X, Y


def column_ce(logits: torch.Tensor, target: torch.Tensor, k_valid: int) -> torch.Tensor:
    """Cross-entropy per MD column over the state axis."""
    logits = logits[..., :k_valid]
    target = target[..., :k_valid]
    tsum = target.sum(dim=-1, keepdim=True)
    valid = (tsum.squeeze(-1) > 1e-4)
    t = target / tsum.clamp_min(1e-8)
    logp = F.log_softmax(logits, dim=-1)
    ce = -(t * logp).sum(dim=-1)
    return ce[valid].mean() if valid.any() else ce.mean() * 0.0


@torch.no_grad()
def decode_well(model: nn.Module, d: dict, device, pad_mult: int = 16) -> dict:
    ch = d["channels"]
    N = ch.shape[1]
    padn = (pad_mult - N % pad_mult) % pad_mult
    x = (np.pad(ch, ((0, 0), (0, padn), (0, 0))) if padn else ch).astype(np.float32)
    X = tensor_from_array(x[None], device=device)
    logits = model(X)[0, :N, : d["K_valid"]]
    prob = np.asarray(F.softmax(logits, dim=-1).detach().cpu().tolist(), dtype=np.float32)
    states = d["states"][: d["K_valid"]]
    state_grid = d.get("state_grid")
    if state_grid is not None:
        state_grid = state_grid[:N, : d["K_valid"]]
        soft = np.sum(prob * state_grid, axis=-1)
        hard = state_grid[np.arange(N), np.argmax(prob, axis=-1)]
    else:
        soft = prob @ states
        hard = states[np.argmax(prob, axis=-1)]
    err_soft = soft - d["true_tvt"]
    err_hard = hard - d["true_tvt"]
    return {
        "well": d["well"],
        "rmse_soft": float(np.sqrt(np.mean(err_soft ** 2))),
        "rmse_hard": float(np.sqrt(np.mean(err_hard ** 2))),
        "rmse_dip": float(np.sqrt(np.mean((d["dip_tvt"] - d["true_tvt"]) ** 2))),
        "pred_soft": soft,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/unet2d_step1")
    ap.add_argument("--out-dir", default="outputs/unet2d_step2_overfit")
    ap.add_argument("--wells", default="283269ac,ff8bb73a,543198e8,8995c945,a4f989c2,d9eca87b")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pad-k", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    wells = [w.strip() for w in args.wells.split(",") if w.strip()]
    data = load_wells(Path(args.in_dir), wells, args.pad_k)
    if not data:
        raise SystemExit("no npz found — run step 1 first")
    print(f"[step2] {len(data)} wells on {device}")

    cin = int(data[0]["channels"].shape[0])
    print(f"[step2] input channels: {cin} {list(data[0].get('channel_names', []))}")
    model = UNet(cin=cin, base=args.base, depth=args.depth).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[step2] params: {n_params/1e6:.2f}M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.time()
    model.train()
    for it in range(1, args.iters + 1):
        X, Y = sample_batch(data, args.batch, args.crop, rng, device)
        logits = model(X)
        loss = column_ce(logits, Y, args.pad_k)  # pad columns have zero target -> masked by valid
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print(f"[step2] it={it}  loss={loss.item():.4f}  ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    rows = []
    for d in data:
        r = decode_well(model, d, device)
        rows.append({k: v for k, v in r.items() if k != "pred_soft"})
        np.save(out_dir / f"{d['well']}_pred_soft.npy", r["pred_soft"])
        print(f"[step2] {d['well']}: soft={r['rmse_soft']:.2f}  hard={r['rmse_hard']:.2f}  dip={r['rmse_dip']:.2f}")

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "overfit_metrics.csv", index=False)
    summary = {
        "n_params": int(n_params),
        "iters": args.iters,
        "median_rmse_soft": float(df["rmse_soft"].median()),
        "median_rmse_hard": float(df["rmse_hard"].median()),
        "median_rmse_dip": float(df["rmse_dip"].median()),
        "train_seconds": float(time.time() - t0),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    torch.save(model.state_dict(), out_dir / "unet_overfit.pt")


if __name__ == "__main__":
    main()
