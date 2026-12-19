#!/usr/bin/env python3
"""Deployable detector of anchor-crossing MDs from Vsh, and PF with detected pins.

Ceiling (run_anchor_crossing_pin_oracle): PF re-anchored at TRUE crossing MDs
= -22% global / -23% far-field.  This script builds the deployable side:

Detectors (candidate pin MDs, no truth used):
  D1  raw: smoothed Vsh crosses the anchor Vsh reference value (p50 of the
      pre-anchor trailing window)
  D2  D1 + excursion filter (Vsh must depart >= min swing between crossings)
      + min separation
  D3  D2 + typewell alias gate: keep the WELL only if the typewell Vsh
      crosses the anchor value at few other levels within +-alias_win of the
      anchor (n_alias <= alias_max) -> value-return is informative there
  D4  D2 + PF gate: keep detections within pf_gate_ft of a zero crossing of
      the PF's own delta (Vsh event sharpens the PF crossing)

Measured against TRUE crossings (same definition as the oracle script):
precision / recall at 25/50/100 ft MD tolerance, densities.

Then, on --with-pf wells: compact PF with D-pins (hard and soft) vs plain PF
vs oracle pins.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_anchor_crossing_pin_oracle import (  # noqa: E402
    compact_pf,
    find_crossings,
    rmse,
    smooth5,
    smooth_delta,
)

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]
TOLS = [25.0, 50.0, 100.0]


def rolling_median_md(md: np.ndarray, y: np.ndarray, half_ft: float) -> np.ndarray:
    step = float(np.median(np.diff(md))) if len(md) > 2 else 1.0
    win = max(3, int(round(2 * half_ft / max(step, 1e-6))) | 1)
    return pd.Series(y).rolling(win, center=True, min_periods=1).median().to_numpy(float)


def value_crossings(md: np.ndarray, y: np.ndarray, level: float,
                    min_swing: float, min_sep_ft: float) -> np.ndarray:
    """MDs where y crosses `level`, with excursion + separation filters."""
    d = y - level
    sgn = np.sign(d)
    sgn[sgn == 0] = 1
    flips = np.flatnonzero(np.diff(sgn) != 0)
    if len(flips) == 0:
        return np.array([])
    mds = []
    for i in flips:
        f = abs(d[i]) / max(abs(d[i]) + abs(d[i + 1]), 1e-9)
        mds.append(md[i] + f * (md[i + 1] - md[i]))
    mds = np.asarray(mds)
    keep = []
    bounds = np.concatenate([[md[0]], mds, [md[-1]]])
    for j, m in enumerate(mds):
        seg = d[(md >= bounds[j]) & (md <= bounds[j + 2])]
        if len(seg) and np.max(np.abs(seg)) >= min_swing:
            keep.append(m)
    mds = np.asarray(keep)
    if len(mds) < 2:
        return mds
    out = [mds[0]]
    for m in mds[1:]:
        if m - out[-1] >= min_sep_ft:
            out.append(m)
    return np.asarray(out)


def prec_recall(det: np.ndarray, true: np.ndarray, tol: float) -> tuple[float, float]:
    if len(det) == 0:
        return float("nan"), 0.0 if len(true) else float("nan")
    if len(true) == 0:
        return 0.0, float("nan")
    prec = float(np.mean([np.min(np.abs(true - m)) <= tol for m in det]))
    rec = float(np.mean([np.min(np.abs(det - t)) <= tol for t in true]))
    return prec, rec


def run_well(well: str, a_dict: dict) -> dict | None:
    a = argparse.Namespace(**a_dict)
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
    Z = h["Z"].to_numpy(float)
    ti = h["TVT_input"].to_numpy(float)
    vis = np.isfinite(ti)
    ev = (~vis) & np.isfinite(y)
    if vis.sum() < 40 or ev.sum() < 100:
        return None
    p = int(np.where(vis)[0][-1])
    eidx = np.where(ev & (np.arange(len(h)) > p))[0][:: max(1, a.stride)]
    if len(eidx) < 50:
        return None

    anchor_tvt = float(ti[p])
    amd = float(md[p])
    md_e = md[eidx]
    Z_e = Z[eidx]
    y_e = y[eidx]
    delta = y_e - anchor_tvt

    # --- true crossings (same definition as the oracle) ---
    true_cross = find_crossings(md_e, delta, a.min_excursion, a.min_sep_ft)

    # --- Vsh (deployable): typewell-calibrated IGR, anchor band from trailing window ---
    tt = tw["TVT"].to_numpy(float)
    TGs = smooth5(tw["GR"].to_numpy(float))
    tw_near = (tt >= anchor_tvt - a.tw_half_width) & (tt <= anchor_tvt + a.tw_half_width)
    if tw_near.sum() < 20:
        tw_near = np.ones(len(tt), bool)
    clean = float(np.nanquantile(TGs[tw_near], 0.05))
    shale = float(np.nanquantile(TGs[tw_near], 0.95))
    if shale <= clean + 1e-6:
        shale = clean + 1.0
    gh = smooth5(h["GR"].to_numpy(float))
    vsh = (gh - clean) / (shale - clean)
    ref_mask = vis & (md >= amd - a.ref_trailing_ft) & (md <= amd)
    if ref_mask.sum() < 3:
        ref_mask = vis
    ref_p50 = float(np.nanmedian(vsh[ref_mask]))
    vsh_s = rolling_median_md(md_e, vsh[eidx], a.vsh_smooth_half_ft)

    # --- detectors ---
    d1 = value_crossings(md_e, vsh_s, ref_p50, min_swing=0.0, min_sep_ft=0.0)
    d2 = value_crossings(md_e, vsh_s, ref_p50, min_swing=a.min_vsh_swing, min_sep_ft=a.min_sep_ft)

    # alias gate: typewell Vsh crossing the anchor value near the anchor level
    phi_v = (TGs - clean) / (shale - clean)
    near = (tt >= anchor_tvt - a.alias_win) & (tt <= anchor_tvt + a.alias_win)
    dv = phi_v[near] - ref_p50
    sgn = np.sign(dv)
    sgn[sgn == 0] = 1
    n_alias = int((np.diff(sgn) != 0).sum())
    d3 = d2 if n_alias <= a.alias_max else np.array([])

    res: dict = {
        "well": well,
        "n_eval": int(len(eidx)),
        "eval_len_kft": float((md_e[-1] - md_e[0]) / 1000.0),
        "n_true_cross": int(len(true_cross)),
        "n_alias": n_alias,
        "delta_rms": rmse(delta),
    }
    dets = {"d1": d1, "d2": d2, "d3": d3}

    # --- PF + pins (optional) ---
    if a.with_pf:
        Avis = np.column_stack([np.ones(vis.sum()), gh[vis]])
        try:
            b0, b1 = np.linalg.lstsq(Avis, np.interp(ti[vis], tt, TGs), rcond=None)[0]
            ghc = b0 + b1 * gh
        except Exception:
            ghc = gh
        sig0 = max(float(np.std(ghc[vis] - np.interp(ti[vis], tt, TGs))), 8.0)
        tail = vis & (md >= amd - 500.0)
        if tail.sum() < 5:
            tail = vis
        rate_A = float(np.polyfit(md[tail] - amd, (ti + Z)[tail], 1)[0])

        def pf_run(pin_md=None, mode="hard"):
            pin_A = anchor_tvt + np.interp(pin_md, md, Z) if pin_md is not None and len(pin_md) else None
            est = compact_pf(md, Z, ti, p, amd, ghc, tt, TGs, sig0, rate_A, eidx,
                             pin_md=pin_md if pin_A is not None else None, pin_A=pin_A,
                             n_part=int(a.pf_particles), n_seeds=int(a.pf_seeds),
                             pin_mode=mode, pin_sigma=float(a.pin_sigma))
            return est[eidx] - Z_e

        preds = {"pf": pf_run()}
        # D4: detections gated by PF's own zero crossings
        pf_delta = preds["pf"] - anchor_tvt
        pf_cross = find_crossings(md_e, pf_delta, a.min_excursion, a.min_sep_ft)
        if len(d2) and len(pf_cross):
            d4 = np.array([m for m in d2 if np.min(np.abs(pf_cross - m)) <= a.pf_gate_ft])
        else:
            d4 = np.array([])
        dets["d4"] = d4

        # control: uniform pins, same count as d2 -> isolates pure
        # shrinkage-to-anchor from actual crossing detection
        n_u = len(d2)
        du = (np.linspace(md_e[0], md_e[-1], n_u + 2)[1:-1] if n_u else np.array([]))
        dets["du"] = du

        preds["pf_orc_hard"] = pf_run(true_cross, "hard")
        for dn in ["d2", "d3", "d4", "du"]:
            preds[f"pf_{dn}_hard"] = pf_run(dets[dn], "hard")
            preds[f"pf_{dn}_soft"] = pf_run(dets[dn], "soft")
        for n, pr in preds.items():
            res[f"rmse_{n}"] = rmse(pr - y_e)
        res["_dist"] = (md_e - amd).astype(np.float32)
        for n, pr in preds.items():
            res[f"_err_{n}"] = (pr - y_e).astype(np.float32)

    for dn, dm in dets.items():
        res[f"n_{dn}"] = int(len(dm))
        for tol in TOLS:
            pr, rc = prec_recall(dm, true_cross, tol)
            res[f"{dn}_prec_{int(tol)}"] = pr
            res[f"{dn}_rec_{int(tol)}"] = rc
    return res


def _safe(w, a_dict):
    try:
        return w, run_well(w, a_dict), None
    except Exception:
        return w, None, traceback.format_exc()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/vsh_crossing_detector")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-excursion", type=float, default=2.0)
    ap.add_argument("--min-sep-ft", type=float, default=50.0)
    ap.add_argument("--tw-half-width", type=float, default=80.0)
    ap.add_argument("--ref-trailing-ft", type=float, default=50.0)
    ap.add_argument("--vsh-smooth-half-ft", type=float, default=25.0)
    ap.add_argument("--min-vsh-swing", type=float, default=0.08)
    ap.add_argument("--alias-win", type=float, default=40.0)
    ap.add_argument("--alias-max", type=int, default=1)
    ap.add_argument("--pf-gate-ft", type=float, default=100.0)
    ap.add_argument("--with-pf", action="store_true")
    ap.add_argument("--pf-particles", type=int, default=300)
    ap.add_argument("--pf-seeds", type=int, default=4)
    ap.add_argument("--pin-sigma", type=float, default=3.0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wells = sorted(os.path.basename(f).split("__")[0]
                   for f in os.listdir(args.data_dir) if f.endswith("__horizontal_well.csv"))
    if args.max_wells > 0:
        wells = wells[: args.max_wells]
    a_dict = vars(args)
    (out_dir / "config.json").write_text(json.dumps(a_dict, indent=2), encoding="utf-8")

    results, errors = [], {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_safe, w, a_dict): w for w in wells}
        for i, fut in enumerate(as_completed(futs)):
            w, r, err = fut.result()
            if err:
                errors[w] = err
            elif r is not None:
                results.append(r)
            if (i + 1) % 100 == 0:
                print(f"[vsh-cross] {i + 1}/{len(wells)}", flush=True)

    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)

    lines = [f"# Vsh crossing detector — {len(results)} wells, errors={len(errors)}", ""]
    lines.append(f"true crossings/well: median={meta['n_true_cross'].median():.0f}  "
                 f"density={float(meta['n_true_cross'].sum() / meta['eval_len_kft'].sum()):.2f}/kft")
    lines.append(f"alias-gate pass (n_alias<={args.alias_max}): "
                 f"{int((meta['n_alias'] <= args.alias_max).sum())}/{len(meta)}")
    lines += ["", "## Detector precision / recall (pooled per-well means)", "", "```",
              f"{'det':6}{'n/well':>8}{'dens/kft':>10}" +
              "".join(f"{f'P@{int(t)}':>8}{f'R@{int(t)}':>8}" for t in TOLS)]
    det_names = ["d1", "d2", "d3"] + (["d4", "du"] if args.with_pf else [])
    for dn in det_names:
        row = f"{dn:6}{meta[f'n_{dn}'].median():>8.0f}{float(meta[f'n_{dn}'].sum() / meta['eval_len_kft'].sum()):>10.2f}"
        for tol in TOLS:
            row += f"{meta[f'{dn}_prec_{int(tol)}'].mean():>8.2f}{meta[f'{dn}_rec_{int(tol)}'].mean():>8.2f}"
        lines.append(row)
    lines += ["```", ""]

    if args.with_pf:
        names = ["pf", "pf_orc_hard"] + [f"pf_{d}_{m}" for d in ["d2", "d3", "d4", "du"] for m in ["hard", "soft"]]
        ok = [r for r in results if all(f"_err_{n}" in r for n in names)]
        dist = np.concatenate([r["_dist"] for r in ok])
        errs = {n: np.concatenate([r[f"_err_{n}"] for r in ok]) for n in names}
        sub = meta
        lines += ["## PF with detected pins", "", "```",
                  f"{'variant':16}{'pooled':>9}{'perwell_med':>13}{'2500+':>9}"]
        far = dist >= 2500
        for n in names:
            pw = float(sub[f"rmse_{n}"].median())
            lines.append(f"{n:16}{rmse(errs[n]):>9.2f}{pw:>13.2f}{rmse(errs[n][far]):>9.2f}")
        lines += ["```", ""]

    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
