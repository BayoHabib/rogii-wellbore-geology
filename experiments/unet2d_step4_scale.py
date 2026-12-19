#!/usr/bin/env python3
"""U-Net 2D — Step 4: scale training data + continuity decoder.

Changes vs step 3:
  1. train on ALL built wells except the FIXED step-3 val set (same 30 wells,
     honest comparison across steps);
  2. decoding variants on the learned prob maps:
       soft     per-column soft-argmax (step-3 decoder)
       viterbi  first-order DP on log-prob with slope prior toward the local
                dip rate (learned, calibrated probs — unlike the raw-corr
                Viterbi that failed, the emission here is trained)
       hybrid   compact-PF for dist < hybrid_ft, viterbi beyond (PF owns the
                near-field per memory; U-Net owns the drift zone)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from unet2d_step2_overfit import UNet, column_ce, load_wells, sample_batch  # noqa: E402
from unet2d_step3_oof import compact_pf_for_well, infer_prob, rmse, val_loss  # noqa: E402

DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


def viterbi_logprob(prob: np.ndarray, states: np.ndarray, md_eval: np.ndarray,
                    dip_tvt: np.ndarray, lam_step: float, lam_dip: float,
                    max_jump_ft: float) -> np.ndarray:
    """First-order DP on learned log-probs with a slope prior toward dip."""
    logp = np.log(prob + 1e-9)
    N, K = logp.shape
    dstep = float(states[1] - states[0])
    mj = max(1, int(round(max_jump_ft / dstep)))
    V = logp[0].copy()
    bp = np.zeros((N, K), dtype=np.int32)
    for i in range(1, N):
        dm = max(float(md_eval[i] - md_eval[i - 1]), 1.0)
        exp_d = float(dip_tvt[i] - dip_tvt[i - 1])  # expected TVT step from dip line
        newV = np.full(K, -1e18)
        newbp = np.zeros(K, dtype=np.int32)
        for k in range(K):
            lo, hi = max(0, k - mj), min(K, k + mj + 1)
            d = states[k] - states[lo:hi]
            trans = -lam_step * (d / dm) ** 2 - lam_dip * ((d - exp_d) / max(dm, 1.0)) ** 2 * 100.0
            vals = V[lo:hi] + trans
            m = int(np.argmax(vals))
            newV[k] = vals[m] + logp[i, k]
            newbp[k] = lo + m
        V, bp[i] = newV, newbp
    path = np.zeros(N, dtype=np.int32)
    path[-1] = int(np.argmax(V))
    for i in range(N - 1, 0, -1):
        path[i - 1] = bp[i, path[i]]
    return states[path]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/unet2d_data_full")
    ap.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction/train")
    ap.add_argument("--split-json", default="outputs/unet2d_step3_oof/split.json")
    ap.add_argument("--out-dir", default="outputs/unet2d_step4_scale")
    ap.add_argument("--iters", type=int, default=12000)
    ap.add_argument("--val-every", type=int, default=300)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pad-k", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-step", type=float, default=2.0)
    ap.add_argument("--lam-dip", type=float, default=0.5)
    ap.add_argument("--max-jump-ft", type=float, default=3.0)
    ap.add_argument("--hybrid-ft", type=float, default=400.0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    val_wells = set(json.loads(Path(args.split_json).read_text())["val"])
    in_dir = Path(args.in_dir)
    all_wells = sorted(f.stem for f in in_dir.glob("*.npz"))
    train_wells = [w for w in all_wells if w not in val_wells]
    print(f"[step4] loading {len(train_wells)} train + {len(val_wells)} val ...", flush=True)
    train_set = load_wells(in_dir, train_wells, args.pad_k)
    val_set = load_wells(in_dir, sorted(val_wells), args.pad_k)
    print(f"[step4] train={len(train_set)} val={len(val_set)} device={device}", flush=True)

    cin = int(train_set[0]["channels"].shape[0])
    print(f"[step4] input channels: {cin} {list(train_set[0].get('channel_names', []))}", flush=True)
    model = UNet(cin=cin, base=args.base, depth=args.depth).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_vl, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    for it in range(1, args.iters + 1):
        model.train()
        X, Y = sample_batch(train_set, args.batch, args.crop, rng, device)
        loss = column_ce(model(X), Y, args.pad_k)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % args.val_every == 0:
            model.eval()
            vl = val_loss(model, val_set, device, args.pad_k)
            flag = ""
            if vl < best_vl - 1e-4:
                best_vl, bad = vl, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                flag = "  *best*"
            else:
                bad += 1
            print(f"[step4] it={it}  train={loss.item():.4f}  val={vl:.4f}{flag}  ({time.time()-t0:.0f}s)", flush=True)
            if bad >= args.patience:
                print("[step4] early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "unet_step4.pt")

    # --- decode val wells ---
    model.eval()
    names = ["unet_soft", "unet_vit", "pf", "hybrid", "hold", "dip"]
    rows, dists = [], []
    errs = {n: [] for n in names}
    for d in val_set:
        prob = infer_prob(model, d, device)
        states = d["states"][: d["K_valid"]]
        soft = prob @ states
        vit = viterbi_logprob(prob, states, d["md_eval"], d["dip_tvt"],
                              args.lam_step, args.lam_dip, args.max_jump_ft)
        pfres = compact_pf_for_well(d["well"], args.data_dir)
        md_e = d["md_eval"]
        pf = np.interp(md_e, pfres["md"], pfres["pf"]) if pfres else np.full(len(md_e), np.nan)
        dist = md_e - md_e[0]
        hyb = np.where(dist < args.hybrid_ft, pf, vit)
        hold = np.full(len(md_e), d["dip_tvt"][0])
        true = d["true_tvt"]
        preds = {"unet_soft": soft, "unet_vit": vit, "pf": pf, "hybrid": hyb,
                 "hold": hold, "dip": d["dip_tvt"]}
        row = {"well": d["well"]}
        for n, pr in preds.items():
            row[f"rmse_{n}"] = rmse(pr - true)
            errs[n].append((pr - true).astype(np.float32))
        rows.append(row)
        dists.append(dist.astype(np.float32))

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "val_metrics.csv", index=False)
    dist = np.concatenate(dists)
    errc = {n: np.concatenate(v) for n, v in errs.items()}
    lines = [f"# U-Net 2D step 4 — train={len(train_set)} val={len(val_set)}  best_val_ce={best_vl:.4f}", "",
             "```", f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>11}" for n in names)]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if m.sum() == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errc[n][m]):>11.2f}" for n in names))
    lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errc[n]):>11.2f}" for n in names))
    lines += ["```", "", "per-well median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names),
              f"unet_vit<pf: {int((meta['rmse_unet_vit'] < meta['rmse_pf']).sum())}/{len(meta)}",
              f"hybrid<pf: {int((meta['rmse_hybrid'] < meta['rmse_pf']).sum())}/{len(meta)}"]
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
