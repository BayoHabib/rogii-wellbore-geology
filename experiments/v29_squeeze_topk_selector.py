#!/usr/bin/env python3
"""v29 — Top-K selector on the squeeze-via-Z emission.

Memory context (squeeze_via_Z_unlocks_emission): compressing the horizontal GR
window into TVT via the known Z before correlating against the typewell gives
an emission whose top-20 oracle RMSE (~4 ft) beats the deployed PF (~7.2 ft).
The realized Viterbi on that emission was ~30 ft: the whole gap is SELECTION.

This script builds the complete selection layer prescribed there:

  1. squeeze emission (identical construction to dense_typewell_aligner_squeeze);
  2. top-K candidates per eval row (+ a dip-extrapolation fallback candidate);
  3. second-order (momentum) dynamic program on the surface A = TVT + Z:
     pair-state DP, cost = -w_em * emission
                          + lam_curv * (slope change)^2
                          + lam_rate * decay(dist) * (slope - anchor_rate)^2
     with an anchored start;
  4. baselines on the SAME wells / TRUE eval mask (short heel, long toe):
     anchor-hold, dip-extrapolation, original dense Viterbi, compact PF;
  5. oracles top5/top20 for the ceiling.

Whole-path lesson (whole_path_coherence_cracks_selection): all evaluation is on
the true mask; no tail-mask anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

warnings.filterwarnings("ignore")

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


# ---------------------------------------------------------------- helpers

def smooth5(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x).interpolate(limit_direction="both")
    if s.notna().sum() == 0:
        return np.zeros(len(x), dtype=float)
    s = s.fillna(float(s.mean())).to_numpy(float)
    return uniform_filter1d(s, 5, mode="nearest")


def zscore_rows(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    mu = np.nanmean(M, axis=1, keepdims=True)
    sd = np.nanstd(M, axis=1, keepdims=True)
    sd[~np.isfinite(sd) | (sd < 1e-6)] = 1.0
    return (M - mu) / sd


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if not np.any(m):
        return float("nan")
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


# ---------------------------------------------------------------- squeeze emission

def build_emission(md, gr_cal, Zc, tw_tvt, tw_gr, states, eval_idx, offsets, anchor_rate):
    """Squeeze emission: horizontal window compressed to TVT via known Z."""
    h_w = zscore_rows(np.stack([np.interp(float(md[i]) + offsets, md, gr_cal) for i in eval_idx], axis=0))

    def phi(x):
        return np.interp(x, tw_tvt, tw_gr)

    N, K, W = len(eval_idx), len(states), len(offsets)
    emission = np.empty((N, K), dtype=np.float32)
    for r, i in enumerate(eval_idx):
        zwin = np.interp(md[i] + offsets, md, Zc) - Zc[i]
        TVTwin = states[:, None] + anchor_rate * offsets[None, :] - zwin[None, :]
        Pz = zscore_rows(phi(TVTwin))
        emission[r] = (Pz @ h_w[r]) / max(W, 1)
    return np.clip(emission, -1.0, 1.0)


# ---------------------------------------------------------------- selectors

def segment_knot_dp(
    emission: np.ndarray,    # [N, S] dense emission over the state grid
    states: np.ndarray,      # [S]
    md_eval: np.ndarray,     # [N]
    Z_eval: np.ndarray,      # [N]
    knot_rows: np.ndarray,   # [T] indices into eval rows
    cand_tvt: np.ndarray,    # [T, K] candidate TVT at each knot (dip included)
    anchor_A: float,
    anchor_md: float,
    anchor_rate: float,      # dA/dMD from visible tail
    w_em: float,
    lam_curv: float,
    lam_rate: float,
    rate_horizon_ft: float,
    lam_anchor: float,
) -> np.ndarray:
    """Second-order DP over knot candidates with bridge-integrated emission.

    Smoothness (curvature of A) is evaluated at knot scale (~150 ft), where it
    is physically meaningful; each transition is scored by the MEAN emission
    along the linear-in-A bridge between the two candidates (emission
    consistency), not by point correlations.
    Slopes are in ft per 100 ft MD so lambdas are O(1).
    """
    T, K = cand_tvt.shape
    S = len(states)
    state0, dstep = float(states[0]), float(states[1] - states[0])
    A_knots = cand_tvt + Z_eval[knot_rows][:, None]                 # [T, K]
    md_k = md_eval[knot_rows]
    dist_k = md_k - anchor_md
    rate_u = anchor_rate * 100.0
    rate_w = lam_rate * np.exp(-dist_k / max(rate_horizon_ft, 1.0))

    def bridge_score(t: int) -> np.ndarray:
        """Mean emission along linear A-bridge knot t -> t+1, for all (j, k)."""
        r0, r1 = int(knot_rows[t]), int(knot_rows[t + 1])
        rows = np.arange(r0 + 1, r1 + 1)
        if len(rows) == 0:
            return np.zeros((K, K))
        frac = (md_eval[rows] - md_k[t]) / max(md_k[t + 1] - md_k[t], 1e-6)  # [R]
        A0 = A_knots[t][:, None, None]                                # [j,1,1]
        A1 = A_knots[t + 1][None, :, None]                            # [1,k,1]
        A_r = A0 + (A1 - A0) * frac[None, None, :]                    # [j,k,R]
        tvt_r = A_r - Z_eval[rows][None, None, :]
        idx = np.clip(np.round((tvt_r - state0) / dstep).astype(int), 0, S - 1)
        out_of_grid = (tvt_r < states[0] - 2.0) | (tvt_r > states[-1] + 2.0)
        em_r = emission[rows[None, None, :], idx]                     # [j,k,R]
        em_r = np.where(out_of_grid, -0.5, em_r)
        return em_r.mean(axis=2)                                      # [j,k]

    # --- init ---
    dm0 = max(md_k[0] - anchor_md, 1.0)
    s0 = (A_knots[0] - anchor_A) / dm0 * 100.0                        # [K]
    em_at = lambda t: emission[
        knot_rows[t],
        np.clip(np.round((cand_tvt[t] - state0) / dstep).astype(int), 0, S - 1),
    ]
    V0 = w_em * em_at(0) - lam_anchor * (s0 - rate_u) ** 2
    if T == 1:
        return np.array([int(np.argmax(V0))], dtype=int)

    dm1 = max(md_k[1] - md_k[0], 1.0)
    slope01 = (A_knots[1][None, :] - A_knots[0][:, None]) / dm1 * 100.0   # [j,k]
    B0 = bridge_score(0)
    V = (
        V0[:, None]
        + w_em * B0
        - lam_curv * (slope01 - s0[:, None]) ** 2
        - rate_w[1] * (slope01 - rate_u) ** 2
    )
    bps = []
    prev_slope = slope01

    for t in range(2, T):
        dmt = max(md_k[t] - md_k[t - 1], 1.0)
        slope12 = (A_knots[t][None, :] - A_knots[t - 1][:, None]) / dmt * 100.0  # [k,l]
        curv = slope12[None, :, :] - prev_slope[:, :, None]                      # [j,k,l]
        tot = V[:, :, None] - lam_curv * curv ** 2
        bp = np.argmax(tot, axis=0).astype(np.int16)
        Vkl = np.take_along_axis(tot, bp[None, :, :], axis=0)[0]
        B = bridge_score(t - 1)                                                  # [k,l]
        V = Vkl + w_em * B - rate_w[t] * (slope12 - rate_u) ** 2
        bps.append(bp)
        prev_slope = slope12

    path = np.zeros(T, dtype=int)
    if T == 2:
        j, k = np.unravel_index(int(np.argmax(V)), V.shape)
        return np.array([j, k], dtype=int)
    k_last, l_last = np.unravel_index(int(np.argmax(V)), V.shape)
    path[T - 1] = l_last
    path[T - 2] = k_last
    for t in range(T - 3, -1, -1):
        path[t] = int(bps[t][path[t + 1], path[t + 2]])
    return path


def viterbi_dense(emission, states, md_eval, anchor_tvt, anchor_rate,
                  max_abs_step=3.0, lambda_step=4.0, lambda_anchor=8.0, lambda_rate=1.0):
    """Original archive Viterbi (first-order, dense grid) as baseline."""
    n, k = emission.shape
    step = float(np.median(np.diff(states))) if len(states) > 1 else 1.0
    mj = max(1, int(round(max_abs_step / max(step, 1e-6))))
    bp = np.zeros((n, k), dtype=np.int32)
    V = emission[0].astype(float).copy()
    V -= lambda_anchor * ((states - anchor_tvt) / 10.0) ** 2
    for i in range(1, n):
        dmi = max(float(md_eval[i] - md_eval[i - 1]), 1.0)
        expected = anchor_rate * dmi
        newV = np.full(k, -1e18)
        newbp = np.zeros(k, dtype=np.int32)
        for j in range(k):
            lo, hi = max(0, j - mj), min(k, j + mj + 1)
            delta = states[j] - states[lo:hi]
            trans = -lambda_step * (delta / dmi) ** 2
            trans -= lambda_rate * ((delta - expected) / 3.0) ** 2
            vals = V[lo:hi] + trans
            m = int(np.argmax(vals))
            newV[j] = vals[m] + emission[i, j]
            newbp[j] = lo + m
        V, bp[i] = newV, newbp
    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(V))
    for i in range(n - 1, 0, -1):
        path[i - 1] = bp[i, path[i]]
    return states[path]


def compact_pf_squeeze(md, Z, ti, p, amd, rate0, ev_idx, emission, states, kappa,
                       n_part=300, n_seeds=4):
    """Compact PF with the squeeze-window emission as likelihood.

    Identical transition/resampling to compact_pf; the pointwise Gaussian GR
    likelihood is replaced by exp(kappa * window_corr) looked up in the dense
    squeeze emission grid (rows of `emission` follow ev_idx order).
    """
    state0 = float(states[0])
    dstep = float(states[1] - states[0])
    S = len(states)
    row_of = {int(i): r for r, i in enumerate(ev_idx)}
    ests = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        A = (ti[p] + Z[p]) + rng.standard_normal(n_part)
        rate = rate0 + rng.standard_normal(n_part) * 0.005
        w = np.ones(n_part) / n_part
        prev = amd
        estA = np.full(len(md), np.nan)
        for i in ev_idx:
            dmi = max(md[i] - prev, 1.0)
            prev = md[i]
            rate = rate + rng.standard_normal(n_part) * 0.0008 * np.sqrt(dmi)
            A = A + rate * dmi + rng.standard_normal(n_part) * 0.15 * np.sqrt(dmi)
            tvtp = A - Z[i]
            idx = np.round((tvtp - state0) / dstep).astype(int)
            inside = (idx >= 0) & (idx < S)
            em = np.full(n_part, -0.5)
            em[inside] = emission[row_of[int(i)], np.clip(idx[inside], 0, S - 1)]
            w = w * np.exp(kappa * em)
            s = w.sum()
            w = np.ones(n_part) / n_part if (not np.isfinite(s)) or s <= 0 else w / s
            estA[i] = np.sum(w * A)
            if 1.0 / np.sum(w ** 2) < 0.1 * n_part:
                pos = (rng.random() + np.arange(n_part)) / n_part
                idxr = np.clip(np.searchsorted(np.cumsum(w), pos), 0, n_part - 1)
                A = A[idxr] + rng.standard_normal(n_part) * 0.1
                rate = rate[idxr]
                w = np.ones(n_part) / n_part
        ests.append(estA)
    return np.nanmean(np.stack(ests), axis=0)


def compact_pf(md, Z, ti, p, amd, ghc, tt, TG, sig0, rate0, ev_idx, n_part=300, n_seeds=4):
    """Compact PF on A=TVT+Z (same family as deployed v17), internal baseline."""
    def phi(t):
        return np.interp(t, tt, TG)

    ests = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        A = (ti[p] + Z[p]) + rng.standard_normal(n_part)
        rate = rate0 + rng.standard_normal(n_part) * 0.005
        w = np.ones(n_part) / n_part
        prev = amd
        estA = np.full(len(md), np.nan)
        for i in ev_idx:
            dmi = max(md[i] - prev, 1.0)
            prev = md[i]
            rate = rate + rng.standard_normal(n_part) * 0.0008 * np.sqrt(dmi)
            A = A + rate * dmi + rng.standard_normal(n_part) * 0.15 * np.sqrt(dmi)
            lk = np.exp(-0.5 * ((ghc[i] - phi(A - Z[i])) / (sig0 * 6.0)) ** 2)
            w = w * lk
            s = w.sum()
            w = np.ones(n_part) / n_part if s <= 0 else w / s
            estA[i] = np.sum(w * A)
            if 1.0 / np.sum(w ** 2) < 0.1 * n_part:
                pos = (rng.random() + np.arange(n_part)) / n_part
                idx = np.clip(np.searchsorted(np.cumsum(w), pos), 0, n_part - 1)
                A = A[idx] + rng.standard_normal(n_part) * 0.1
                rate = rate[idx]
                w = np.ones(n_part) / n_part
        ests.append(estA)
    return np.nanmean(np.stack(ests), axis=0)


# ---------------------------------------------------------------- per-well

def run_well(well: str, args_dict: dict) -> dict | None:
    a = argparse.Namespace(**args_dict)
    hfp = os.path.join(a.data_dir, f"{well}__horizontal_well.csv")
    tfp = os.path.join(a.data_dir, f"{well}__typewell.csv")
    if not (os.path.exists(hfp) and os.path.exists(tfp)):
        return None
    h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
    tw = pd.read_csv(tfp).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    if not {"MD", "GR", "TVT_input", "TVT", "Z"}.issubset(h.columns) or len(tw) < 50:
        return None

    md = h["MD"].to_numpy(float)
    y = h["TVT"].to_numpy(float)
    Zc = h["Z"].to_numpy(float)
    ti = h["TVT_input"].to_numpy(float)
    vis = np.isfinite(ti)
    ev = (~vis) & np.isfinite(y)
    if vis.sum() < 40 or ev.sum() < 100:
        return None
    p = int(np.where(vis)[0][-1])
    eval_idx = np.where(ev & (np.arange(len(h)) > p))[0][:: max(1, a.stride)]
    if len(eval_idx) < 50:
        return None

    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = smooth5(tw["GR"].to_numpy(float))
    gh = smooth5(h["GR"].to_numpy(float))
    Avis = np.column_stack([np.ones(vis.sum()), gh[vis]])
    try:
        b0, b1 = np.linalg.lstsq(Avis, np.interp(ti[vis], tw_tvt, tw_gr), rcond=None)[0]
        ghc = b0 + b1 * gh
    except Exception:
        ghc = gh

    anchor_tvt = float(ti[p])
    amd = float(md[p])
    tail = vis & (md >= amd - a.tail_ft)
    if tail.sum() < 5:
        tail = vis
    rate_A = float(np.polyfit(md[tail] - amd, (ti + Zc)[tail], 1)[0])   # dA/dMD
    rate_T = float(np.polyfit(md[tail] - amd, ti[tail], 1)[0])          # dTVT/dMD

    lo = max(float(np.nanmin(tw_tvt)), anchor_tvt - a.state_half_width)
    hi = min(float(np.nanmax(tw_tvt)), anchor_tvt + a.state_half_width)
    states = np.arange(lo, hi + 1e-9, a.state_step, dtype=float)
    if len(states) < 20:
        return None
    offsets = np.linspace(-a.win_ft / 2.0, a.win_ft / 2.0, a.win_n, dtype=float)

    emission = build_emission(md, ghc, Zc, tw_tvt, tw_gr, states, eval_idx, offsets, rate_T)
    N = len(eval_idx)
    true_tvt = y[eval_idx]
    md_eval = md[eval_idx]
    Z_eval = Zc[eval_idx]
    dist = md_eval - amd

    # --- knots + top-K candidates (+ dip-extrap fallback candidate) ---
    K = int(a.topk)
    dip_tvt = anchor_tvt + rate_A * (md_eval - amd) - (Z_eval - Zc[p])  # A-linear extrap in TVT
    knot_step = max(1, int(round(a.knot_ft / max(float(np.median(np.diff(md_eval))), 1.0))))
    knot_rows = np.arange(0, N, knot_step)
    if knot_rows[-1] != N - 1:
        knot_rows = np.append(knot_rows, N - 1)
    T = len(knot_rows)
    order = np.argsort(emission[knot_rows], axis=1)[:, ::-1][:, :K]
    cand_tvt_k = np.column_stack([states[order], dip_tvt[knot_rows]])   # [T, K+1]
    anchor_A = anchor_tvt + Zc[p]

    kpath = segment_knot_dp(
        emission, states, md_eval, Z_eval, knot_rows, cand_tvt_k,
        anchor_A, amd, rate_A,
        w_em=a.w_em, lam_curv=a.lam_curv, lam_rate=a.lam_rate,
        rate_horizon_ft=a.rate_horizon_ft, lam_anchor=a.lam_anchor,
    )
    # piecewise-linear A through selected knot candidates -> per-row TVT
    A_sel_k = cand_tvt_k[np.arange(T), kpath] + Z_eval[knot_rows]
    sel = np.interp(md_eval, md_eval[knot_rows], A_sel_k) - Z_eval
    frac_dip = float(np.mean(kpath == K))

    # per-row top-20 candidates for the oracle (unchanged reference ceiling)
    order_row = np.argsort(emission, axis=1)[:, ::-1][:, :K]
    cand_tvt = np.column_stack([states[order_row], dip_tvt])

    # --- baselines ---
    hold = np.full(N, anchor_tvt)
    vit = viterbi_dense(emission, states, md_eval, anchor_tvt, rate_T)
    sig0 = max(float(np.std(ghc[vis] - np.interp(ti[vis], tw_tvt, tw_gr))), 8.0)
    pf_estA = compact_pf(md, Zc, ti, p, amd, ghc, tw_tvt, tw_gr, sig0, rate_A, eval_idx,
                         n_part=int(a.pf_particles), n_seeds=int(a.pf_seeds))
    pf = pf_estA[eval_idx] - Z_eval
    pfsq_estA = compact_pf_squeeze(md, Zc, ti, p, amd, rate_A, eval_idx, emission, states,
                                   kappa=float(a.kappa),
                                   n_part=int(a.pf_particles), n_seeds=int(a.pf_seeds))
    pf_sq = pfsq_estA[eval_idx] - Z_eval

    orc5 = np.array([np.min(np.abs(states[np.argsort(emission[r])[::-1][:5]] - true_tvt[r])) for r in range(N)])
    orc20 = np.array([np.min(np.abs(cand_tvt[r] - true_tvt[r])) for r in range(N)])

    preds = {"selector": sel, "pf": pf, "pf_sq": pf_sq, "viterbi": vit, "hold": hold, "dip": dip_tvt}
    res = {
        "well": well, "n_eval": int(N),
        "oracle_top5": float(np.sqrt(np.mean(orc5 ** 2))),
        "oracle_top20": float(np.sqrt(np.mean(orc20 ** 2))),
        "frac_dip_candidate": frac_dip,
    }
    for name, pr in preds.items():
        res[f"rmse_{name}"] = rmse(pr, true_tvt)
    res["_dist"] = dist.astype(np.float32)
    for name, pr in preds.items():
        res[f"_err_{name}"] = (pr - true_tvt).astype(np.float32)
    res["_err_oracle20"] = orc20.astype(np.float32)
    return res


def _safe(well, args_dict):
    try:
        return well, run_well(well, args_dict), None
    except Exception:
        return well, None, traceback.format_exc()


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/v29_squeeze_topk_selector")
    ap.add_argument("--wells", default="")
    ap.add_argument("--max-wells", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--state-half-width", type=float, default=90.0)
    ap.add_argument("--state-step", type=float, default=1.0)
    ap.add_argument("--win-ft", type=float, default=60.0)
    ap.add_argument("--win-n", type=int, default=31)
    ap.add_argument("--tail-ft", type=float, default=500.0)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--knot-ft", type=float, default=150.0)
    ap.add_argument("--w-em", type=float, default=1.0)
    ap.add_argument("--lam-curv", type=float, default=0.5)
    ap.add_argument("--lam-rate", type=float, default=0.3)
    ap.add_argument("--rate-horizon-ft", type=float, default=1000.0)
    ap.add_argument("--lam-anchor", type=float, default=2.0)
    ap.add_argument("--dip-em-scale", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=5.0)
    ap.add_argument("--pf-particles", type=int, default=300)
    ap.add_argument("--pf-seeds", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.wells:
        wells = [w.strip() for w in args.wells.split(",") if w.strip()]
    else:
        all_wells = sorted(os.path.basename(f).split("__")[0]
                           for f in os.listdir(args.data_dir) if f.endswith("__horizontal_well.csv"))
        rng = np.random.default_rng(args.seed)
        wells = rng.choice(all_wells, size=min(args.max_wells, len(all_wells)), replace=False).tolist()

    args_dict = vars(args)
    (out_dir / "config.json").write_text(json.dumps(args_dict, indent=2), encoding="utf-8")

    results, errors = [], {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_safe, w, args_dict): w for w in wells}
        for i, fut in enumerate(as_completed(futs)):
            well, res, err = fut.result()
            if err:
                errors[well] = err
            elif res is not None:
                results.append(res)
            if (i + 1) % 10 == 0:
                print(f"[v29] {i + 1}/{len(wells)}", flush=True)

    if not results:
        raise SystemExit(f"no wells done; {len(errors)} errors" + ("\n" + next(iter(errors.values())) if errors else ""))

    names = ["selector", "pf", "pf_sq", "viterbi", "hold", "dip"]
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)

    dist = np.concatenate([r["_dist"] for r in results])
    errs = {n: np.concatenate([r[f"_err_{n}"] for r in results]) for n in names}
    errs["oracle20"] = np.concatenate([r["_err_oracle20"] for r in results])

    lines = [f"# v29 squeeze top-K selector — {len(results)} wells (seed={args.seed}), errors={len(errors)}", ""]
    hdr = f"{'dist(ft)':12}{'n':>9}" + "".join(f"{n:>10}" for n in names + ["oracle20"])
    lines += ["```", hdr]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if m.sum() == 0:
            continue
        row = f"{f'{lo}-{hi:.0f}':12}{int(m.sum()):>9}"
        for n in names + ["oracle20"]:
            e = errs[n][m]
            row += f"{np.sqrt(np.nanmean(e**2)):>10.2f}"
        lines.append(row)
    row = f"{'GLOBAL':12}{len(dist):>9}"
    for n in names + ["oracle20"]:
        row += f"{np.sqrt(np.nanmean(errs[n]**2)):>10.2f}"
    lines += [row, "```", ""]

    med = {n: float(meta[f"rmse_{n}"].median()) for n in names}
    wins = int((meta["rmse_selector"] < meta["rmse_pf"]).sum())
    lines += [
        f"per-well median: " + "  ".join(f"{n}={med[n]:.2f}" for n in names),
        f"selector<pf head-to-head: {wins}/{len(meta)}",
        f"oracle medians: top5={meta['oracle_top5'].median():.2f}  top20={meta['oracle_top20'].median():.2f}",
        f"median frac dip-candidate chosen: {meta['frac_dip_candidate'].median():.2f}",
    ]
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
