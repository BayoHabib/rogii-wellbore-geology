# -*- coding: ascii -*-
"""Deterministic cluster-mode selection over the ranker's top-64.

Per the 2026-07-26 formulation: the top-64 is a cloud of GR-reconstruction
hypotheses; scalar score ranks but cannot separate branches. We keep the
LOCAL matching signature, cluster candidates into stratigraphic modes, score
each mode by how well it explains GR_h, and return the medoid of the best
mode. No new network; no truth used except for MEASUREMENT.

Signature per candidate k, over overlapping MD blocks B_j on the eval zone:
  rho_kj        : local NCC(h, g_k)
  e_kj^amp      : robust residual after regularized local affine (a~1,b~0)
  e_kj^grad     : RMSE of gradients
  rho_kj^(r)    : multiscale NCC at smoothings r in {4,8,16,32} ft
Weights w_j = local GR informativeness (models.gr_local_informativeness).
Distance d = d_signal + lambda_path * d_path (anchor-relative TVT).
Clusters : mutual-kNN graph connected components.
Cluster score Q(C) = TrimmedMean(q_k) + alpha*max neural - beta*Dispersion.
Final    : medoid of C*.

Ablation of the signal distance: ncc | ncc+rmse | multiscale | multiscale+path.

Usage (pod):
  python -u experiments/audit_cluster_mode_selection.py \
    --cache outputs/combined_bank_cache_v1 \
    --checkpoint outputs/global_pf_curve_ranker_oof250_v3/best.pt \
    --npz-root data/npz/rogii/train --out-dir outputs/cluster_mode_oof50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset, collate_global_curve_banks)
from models.gr_local_informativeness import local_informativeness  # noqa: E402
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402

SCALES_FT = (4.0, 8.0, 16.0, 32.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--npz-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--block-ft", type=float, default=96.0)
    p.add_argument("--block-overlap", type=float, default=0.5)
    p.add_argument("--knn", type=int, default=6)
    p.add_argument("--lambda-path", type=float, default=0.25)
    p.add_argument("--alpha-neural", type=float, default=0.15)
    p.add_argument("--beta-disp", type=float, default=0.30)
    p.add_argument("--max-wells", type=int, default=0)
    args = p.parse_args()
    return args


# --- signal helpers ---------------------------------------------------------

def smooth(x, win):
    win = max(int(win) | 1, 1)
    if win <= 1:
        return x
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    c = np.cumsum(np.insert(xp, 0, 0.0))
    return (c[win:] - c[:-win]) / win


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    na = np.sqrt((a * a).sum()); nb = np.sqrt((b * b).sum())
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float((a * b).sum() / (na * nb))


def affine_residual(h, g, ridge=0.1):
    # regularized around a=1,b=0
    G = np.c_[g, np.ones_like(g)]
    A = G.T @ G + ridge * np.eye(2) * len(g)
    rhs = G.T @ h + ridge * len(g) * np.array([1.0, 0.0])
    a, b = np.linalg.solve(A, rhs)
    r = h - a * g - b
    return float(np.sqrt(np.mean(r * r)))


def build_signature(h, g, blocks, step):
    """Return the per-candidate signature vector over blocks."""
    feats = []
    hh = {r: smooth(h, r / step) for r in SCALES_FT}
    gg = {r: smooth(g, r / step) for r in SCALES_FT}
    dh = np.gradient(h); dg = np.gradient(g)
    for (s, e) in blocks:
        hb, gb = h[s:e], g[s:e]
        feats.append(ncc(hb, gb))                                  # rho
        feats.append(affine_residual(hb, gb))                      # e_amp
        feats.append(float(np.sqrt(np.mean((dh[s:e] - dg[s:e]) ** 2))))  # e_grad
        for r in SCALES_FT:
            feats.append(ncc(hh[r][s:e], gg[r][s:e]))              # multiscale
    return np.asarray(feats, dtype=np.float64)


def signature_layout(nblocks):
    # per block: [rho, e_amp, e_grad, ms4, ms8, ms16, ms32] = 7 features
    per = 7
    idx = {"ncc": [], "amp": [], "grad": [], "ms": []}
    for j in range(nblocks):
        base = j * per
        idx["ncc"].append(base + 0)
        idx["amp"].append(base + 1)
        idx["grad"].append(base + 2)
        idx["ms"].extend([base + 3, base + 4, base + 5, base + 6])
    return idx


def zscore_cols(Z):
    mu = Z.mean(0); sd = Z.std(0) + 1e-9
    return (Z - mu) / sd


def knn_components(D, q, mutual=False):
    n = D.shape[0]
    nbr = [set(np.argsort(D[i])[1:q + 1]) for i in range(n)]
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in nbr[i]:
            # union-kNN by default (connect if EITHER lists the other) -> fewer,
            # larger modes; mutual is stricter and over-fragments at K=64
            if (i in nbr[j]) or (not mutual):
                adj[i].append(j); adj[j].append(i)
    comp = -np.ones(n, dtype=int); c = 0
    for i in range(n):
        if comp[i] >= 0:
            continue
        stack = [i]; comp[i] = c
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = c; stack.append(v)
        c += 1
    return comp


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    model, _ = _load_model(args.checkpoint, dev)
    ds = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation",
        shuffle_candidates=False, cache_wells=2)

    variants = ["ncc", "ncc_rmse", "multiscale", "multiscale_path"]
    rows = []
    t0 = time.time()
    for i in range(len(ds)):
        rec = ds.records[i]
        wid = str(rec.get("well_id", Path(rec["file"]).stem))
        b = collate_global_curve_banks([ds[i]])
        bd = _move(b, dev)
        with torch.inference_mode():
            score = model(bd)["score"][0].float().cpu().numpy()
        tvt = b["candidate_tvt"][0].numpy()
        err = b["candidate_error_ft"][0].numpy()
        md = b["md"][0].numpy()
        gr_h_full = b["horizontal"][0][0].numpy()
        mask = b["mask"][0].numpy().astype(bool)
        # top-K by neural score
        order = np.argsort(-np.where(np.isfinite(score), score, -1e9))
        top = order[:min(args.topk, len(order))]
        # eval zone = where all candidates deviate from candidate 0 (kriging)
        ev = (np.abs(tvt - tvt[0]).sum(0) > 1e-3) & mask
        if ev.sum() < 32:
            ev = mask
        e_idx = np.where(ev)[0]
        step = float(np.median(np.diff(md)))
        case = load_pf_real_case(args.npz_root / f"{wid}.npz")
        tw_tvt = np.asarray(case["typewell_tvt"], float)
        tw_gr = np.asarray(case["typewell_gr"], float)
        ok = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
        o = np.argsort(tw_tvt[ok]); tt = tw_tvt[ok][o]; tg = tw_gr[ok][o]
        h = gr_h_full[e_idx]
        h = np.nan_to_num(h, nan=float(np.nanmedian(h)))
        # informativeness weights per block
        delta = float(b.get("repeat_delta", torch.tensor(25.0)).item())
        w_pos = local_informativeness(md[e_idx], h, delta)
        # blocks
        L = len(e_idx); bw = max(int(args.block_ft / step), 8)
        stepb = max(int(bw * (1 - args.block_overlap)), 1)
        blocks = [(s, min(s + bw, L)) for s in range(0, L - 8, stepb)]
        w_block = np.array([w_pos[s:e].mean() for (s, e) in blocks])
        w_block = w_block / (w_block.sum() + 1e-9)
        idx = signature_layout(len(blocks))
        # projected GR per top candidate + signature
        Z = []
        for k in top:
            g = np.interp(tvt[k][e_idx], tt, tg)
            Z.append(build_signature(h, g, blocks, step))
        Z = np.stack(Z)
        Zt = tvt[top][:, e_idx] - tvt[top][:, e_idx][:, :1]  # anchor-rel path
        err_top = err[top]; score_top = score[top]

        oracle_k_all = int(np.argmin(err))          # global oracle
        oracle_in_top = oracle_k_all in set(top.tolist())

        # per-column informativeness weight (each feature belongs to a block)
        per = 7
        col_w = np.array([w_block[c // per] for c in range(len(blocks) * per)])

        def run_variant(name):
            cols = idx["ncc"][:]
            if name in ("ncc_rmse",):
                cols += idx["amp"] + idx["grad"]
            if name in ("multiscale", "multiscale_path"):
                cols += idx["amp"] + idx["grad"] + idx["ms"]
            cols = sorted(cols)
            Zc = zscore_cols(Z[:, cols]) * np.sqrt(col_w[cols])[None, :]
            D = np.sqrt(((Zc[:, None, :] - Zc[None, :, :]) ** 2).sum(-1))
            if name == "multiscale_path":
                span = max(np.abs(Zt).max(), 1.0)
                Dp = np.sqrt(np.mean((Zt[:, None, :] - Zt[None, :, :]) ** 2, -1)) / span
                D = D / (D.max() + 1e-9) + args.lambda_path * Dp
            comp = knn_components(D, args.knn, mutual=False)
            # per-candidate quality q_k (higher = better match)
            rho = Z[:, idx["ncc"]] @ w_block
            eamp = Z[:, idx["amp"]] @ w_block
            egr = Z[:, idx["grad"]] @ w_block
            q = rho - 0.5 * (eamp - eamp.mean()) / (eamp.std() + 1e-9) \
                - 0.5 * (egr - egr.mean()) / (egr.std() + 1e-9)
            best_Q, best_c = -1e18, -1
            for c in range(comp.max() + 1):
                mem = np.where(comp == c)[0]
                if len(mem) == 0:
                    continue
                qs = np.sort(q[mem])
                tm = qs[len(qs) // 10: len(qs) - len(qs) // 10 or None].mean() \
                    if len(qs) >= 5 else qs.mean()
                disp = D[np.ix_(mem, mem)].mean() if len(mem) > 1 else 0.0
                Q = tm + args.alpha_neural * score_top[mem].max() \
                    - args.beta_disp * disp
                if Q > best_Q:
                    best_Q, best_c = Q, c
            mem = np.where(comp == best_c)[0]
            # medoid
            sub = D[np.ix_(mem, mem)]
            med = mem[int(np.argmin(-q[mem] + 0.5 * sub.mean(1)))]
            cluster_has_oracle = (oracle_k_all in set(top[mem].tolist()))
            return {
                "sel_err": float(err_top[med]),
                "cluster_oracle_err": float(err_top[mem].min()),
                "cluster_size": int(len(mem)),
                "n_clusters": int(comp.max() + 1),
                "cluster_has_oracle": int(cluster_has_oracle),
                "homog": float(np.std(Zt[mem].mean(1))) if len(mem) > 1 else 0.0,
            }

        row = {"well": wid, "argmax_err": float(err_top[0]),
               "bank_oracle": float(err.min()),
               "oracle_in_top": int(oracle_in_top)}
        for name in variants:
            r = run_variant(name)
            for kk, vv in r.items():
                row["%s_%s" % (name, kk)] = vv
        rows.append(row)
        if (i + 1) % 10 == 0 or i == len(ds) - 1:
            print("[%d/%d] %.0fs" % (i + 1, len(ds), time.time() - t0),
                  flush=True)
        if args.max_wells and (i + 1) >= args.max_wells:
            break

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "per_well.csv", index=False)

    def pooled(col):
        return float(np.sqrt(np.mean(df[col] ** 2)))
    print("\n== cluster-mode selection (%d wells) ==" % len(df))
    print("  argmax (current)   : %.2f" % pooled("argmax_err"))
    print("  bank oracle        : %.2f" % pooled("bank_oracle"))
    for name in variants:
        print("  %-16s : sel %.2f | cluster-oracle %.2f | "
              "cluster-has-oracle %d/%d | clusters~%.1f | picked-cluster %.1f"
              % (name, pooled("%s_sel_err" % name),
                 pooled("%s_cluster_oracle_err" % name),
                 int(df["%s_cluster_has_oracle" % name].sum()), len(df),
                 df["%s_n_clusters" % name].mean(),
                 df["%s_cluster_size" % name].mean()))
    summary = {"wells": len(df),
               "argmax": pooled("argmax_err"),
               "bank_oracle": pooled("bank_oracle"),
               "variants": {n: pooled("%s_sel_err" % n) for n in variants}}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
