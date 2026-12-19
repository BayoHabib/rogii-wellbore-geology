#!/usr/bin/env python3
"""Oracle ceiling: how much are the anchor-crossing MDs worth?

Habib's reframe (2026-07-06): Vsh events can locate the MDs where the TVT
curve crosses the anchor level (delta = TVT - anchor_tvt = 0).  Before
building a detector, quantify the ceiling: if those crossing MDs were known
EXACTLY, how much error do they remove?

Mechanism tested: each crossing is a re-anchoring pin.  The PF-killer drift is
smooth/linear; pins reset the accumulated drift along the well.

Variants (all on the TRUE eval mask):
  hold        delta = 0 everywhere (anchor hold)
  dip         A-linear extrapolation from the visible tail (global)
  pin_hold    delta = 0 at pins; hold anchor level between/after pins
  pin_dip     re-anchored dip: between pins interpolate A linearly
              (pin values are exact: TVT=anchor at pin); after the last pin,
              continue at tail dip rate from that pin
  pin_sign    pin_dip + oracle mid-segment sign bumps? NO — keep the ceiling
              strictly about crossing LOCATIONS; signs/amplitudes stay unknown.

Outputs: pooled RMSE by distance bin, per-well medians, crossing statistics
(how many wells even have crossings; coverage of eval length by pins).
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


def rmse(e: np.ndarray) -> float:
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def smooth_delta(md: np.ndarray, delta: np.ndarray, half_ft: float = 15.0) -> np.ndarray:
    step = float(np.median(np.diff(md))) if len(md) > 2 else 1.0
    win = max(3, int(round(2 * half_ft / max(step, 1e-6))) | 1)
    return pd.Series(delta).rolling(win, center=True, min_periods=1).median().to_numpy(float)


def find_crossings(md: np.ndarray, delta: np.ndarray, min_excursion: float, min_sep_ft: float) -> np.ndarray:
    """MDs where smoothed delta crosses zero, filtered for chatter."""
    ds = smooth_delta(md, delta)
    sgn = np.sign(ds)
    sgn[sgn == 0] = 1
    flips = np.flatnonzero(np.diff(sgn) != 0)
    if len(flips) == 0:
        return np.array([])
    # linear-interp crossing MD inside the flip interval
    mds = []
    for i in flips:
        d0, d1 = ds[i], ds[i + 1]
        f = abs(d0) / max(abs(d0) + abs(d1), 1e-9)
        mds.append(md[i] + f * (md[i + 1] - md[i]))
    mds = np.asarray(mds)
    # require a real excursion between consecutive crossings (kill chatter)
    keep = []
    bounds = np.concatenate([[md[0]], mds, [md[-1]]])
    for j, m in enumerate(mds):
        lo, hi = bounds[j], bounds[j + 2]
        seg = ds[(md >= lo) & (md <= hi)]
        if len(seg) and np.max(np.abs(seg)) >= min_excursion:
            keep.append(m)
    mds = np.asarray(keep)
    if len(mds) < 2:
        return mds
    out = [mds[0]]
    for m in mds[1:]:
        if m - out[-1] >= min_sep_ft:
            out.append(m)
    return np.asarray(out)


def smooth5(x: np.ndarray) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d

    s = pd.Series(x).interpolate(limit_direction="both")
    if s.notna().sum() == 0:
        return np.zeros(len(x), dtype=float)
    return uniform_filter1d(s.fillna(float(s.mean())).to_numpy(float), 5, mode="nearest")


def compact_pf(md, Z, ti, p, amd, ghc, tt, TG, sig0, rate0, ev_idx,
               pin_md=None, pin_A=None, n_part=300, n_seeds=4,
               pin_mode="hard", pin_sigma=3.0):
    """Compact PF on A=TVT+Z (v17 family).

    Pins: pin_mode="hard" resets particles at the pin MD; "soft" applies a
    Gaussian likelihood pull exp(-0.5*((A-pin_A)/pin_sigma)^2) instead, which
    degrades gracefully under false pins.
    """
    def phi(t):
        return np.interp(t, tt, TG)

    pins = []
    if pin_md is not None and len(pin_md):
        pins = sorted(zip(pin_md, pin_A))
    ests = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        A = (ti[p] + Z[p]) + rng.standard_normal(n_part)
        rate = rate0 + rng.standard_normal(n_part) * 0.005
        w = np.ones(n_part) / n_part
        prev = amd
        next_pin = 0
        estA = np.full(len(md), np.nan)
        for i in ev_idx:
            dmi = max(md[i] - prev, 1.0)
            prev = md[i]
            rate = rate + rng.standard_normal(n_part) * 0.0008 * np.sqrt(dmi)
            A = A + rate * dmi + rng.standard_normal(n_part) * 0.15 * np.sqrt(dmi)
            while next_pin < len(pins) and pins[next_pin][0] <= md[i]:
                if pin_mode == "hard":
                    A = pins[next_pin][1] + rng.standard_normal(n_part) * 0.5
                    w = np.ones(n_part) / n_part
                else:
                    w = w * np.exp(-0.5 * ((A - pins[next_pin][1]) / max(pin_sigma, 0.5)) ** 2)
                    s = w.sum()
                    w = np.ones(n_part) / n_part if s <= 0 else w / s
                next_pin += 1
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


def run_well(well: str, a_dict: dict) -> dict | None:
    a = argparse.Namespace(**a_dict)
    hfp = os.path.join(a.data_dir, f"{well}__horizontal_well.csv")
    tfp = os.path.join(a.data_dir, f"{well}__typewell.csv")
    if not os.path.exists(hfp):
        return None
    h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
    if not {"MD", "TVT_input", "TVT", "Z"}.issubset(h.columns):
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
    tail = vis & (md >= amd - a.tail_ft)
    if tail.sum() < 5:
        tail = vis
    rate_A = float(np.polyfit(md[tail] - amd, (ti + Z)[tail], 1)[0])

    md_e = md[eidx]
    Z_e = Z[eidx]
    y_e = y[eidx]
    delta = y_e - anchor_tvt
    dist = md_e - amd

    cross_md = find_crossings(md_e, delta, a.min_excursion, a.min_sep_ft)

    # --- variants ---
    hold = np.full(len(eidx), anchor_tvt)
    A_anchor = anchor_tvt + Z[p]
    dip = (A_anchor + rate_A * (md_e - amd)) - Z_e

    # pins: (md, A) nodes; A at pin = anchor_tvt + Z(pin md)
    pin_A = anchor_tvt + np.interp(cross_md, md, Z)
    nodes_md = np.concatenate([[amd], cross_md])
    nodes_A = np.concatenate([[A_anchor], pin_A])

    # pin_dip: linear A between nodes; after last node continue at rate_A
    A_pred = np.interp(md_e, nodes_md, nodes_A)
    after = md_e > nodes_md[-1]
    A_pred[after] = nodes_A[-1] + rate_A * (md_e[after] - nodes_md[-1])
    pin_dip = A_pred - Z_e

    # pin_dip_decay: after the last pin the dip rate decays over horizon H
    # (memory: rate validity horizon ~1000 ft); no-crossing wells fall back to
    # a decayed dip from the anchor itself.
    H = float(a.rate_horizon_ft)
    A_dec = np.interp(md_e, nodes_md, nodes_A)
    dmd_after = md_e[after] - nodes_md[-1]
    A_dec[after] = nodes_A[-1] + rate_A * H * (1.0 - np.exp(-dmd_after / H))
    pin_dip_decay = A_dec - Z_e

    # pin_hold_after: linear A between pins, then hold the pin TVT level after
    # the last pin (rate -> 0); no-crossing wells degrade to ~hold.
    A_h = np.interp(md_e, nodes_md, nodes_A)
    A_h[after] = nodes_A[-1] + (np.interp(nodes_md[-1], md, Z) * 0.0)  # constant A
    pin_hold_after = A_h - Z_e
    # in TVT terms holding the pin level is more natural than holding A:
    tvt_at_nodes = nodes_A - np.interp(nodes_md, md, Z)
    t_h = np.interp(md_e, nodes_md, nodes_A) - Z_e
    t_h[after] = tvt_at_nodes[-1]
    pin_hold_after = t_h

    preds = {
        "hold": hold, "dip": dip, "pin_dip": pin_dip,
        "pin_dip_decay": pin_dip_decay, "pin_hold_after": pin_hold_after,
    }

    # --- PF and PF re-anchored at oracle pins ---
    if a.with_pf and os.path.exists(tfp):
        tw = pd.read_csv(tfp).dropna(subset=["TVT", "GR"]).sort_values("TVT")
        if len(tw) >= 50 and "GR" in h.columns:
            tt = tw["TVT"].to_numpy(float)
            TG = smooth5(tw["GR"].to_numpy(float))
            gh = smooth5(h["GR"].to_numpy(float))
            Avis = np.column_stack([np.ones(vis.sum()), gh[vis]])
            try:
                b0, b1 = np.linalg.lstsq(Avis, np.interp(ti[vis], tt, TG), rcond=None)[0]
                ghc = b0 + b1 * gh
            except Exception:
                ghc = gh
            sig0 = max(float(np.std(ghc[vis] - np.interp(ti[vis], tt, TG))), 8.0)
            pf_est = compact_pf(md, Z, ti, p, amd, ghc, tt, TG, sig0, rate_A, eidx,
                                n_part=int(a.pf_particles), n_seeds=int(a.pf_seeds))
            preds["pf"] = pf_est[eidx] - Z_e
            pfp_est = compact_pf(md, Z, ti, p, amd, ghc, tt, TG, sig0, rate_A, eidx,
                                 pin_md=cross_md, pin_A=pin_A,
                                 n_part=int(a.pf_particles), n_seeds=int(a.pf_seeds))
            preds["pf_pins"] = pfp_est[eidx] - Z_e
    res = {
        "well": well,
        "n_eval": int(len(eidx)),
        "n_crossings": int(len(cross_md)),
        "eval_len_ft": float(md_e[-1] - md_e[0]),
        "last_pin_dist": float(cross_md[-1] - amd) if len(cross_md) else 0.0,
        "frac_after_last_pin": float(np.mean(after)),
        "delta_rms": rmse(delta),
    }
    for n, pr in preds.items():
        res[f"rmse_{n}"] = rmse(pr - y_e)
    res["_dist"] = dist.astype(np.float32)
    for n, pr in preds.items():
        res[f"_err_{n}"] = (pr - y_e).astype(np.float32)
    res["_names"] = list(preds.keys())
    return res


def _safe(w, a_dict):
    try:
        return w, run_well(w, a_dict), None
    except Exception:
        return w, None, traceback.format_exc()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/anchor_crossing_pin_oracle")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--tail-ft", type=float, default=500.0)
    ap.add_argument("--min-excursion", type=float, default=2.0)
    ap.add_argument("--min-sep-ft", type=float, default=50.0)
    ap.add_argument("--rate-horizon-ft", type=float, default=1000.0)
    ap.add_argument("--with-pf", action="store_true")
    ap.add_argument("--pf-particles", type=int, default=300)
    ap.add_argument("--pf-seeds", type=int, default=4)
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
                print(f"[pin-oracle] {i + 1}/{len(wells)}", flush=True)

    names = ["hold", "dip", "pin_dip", "pin_dip_decay", "pin_hold_after"]
    if args.with_pf:
        names += ["pf", "pf_pins"]
    results = [r for r in results if all(f"_err_{n}" in r for n in names)]
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    dist = np.concatenate([r["_dist"] for r in results])
    errs = {n: np.concatenate([r[f"_err_{n}"] for r in results]) for n in names}

    lines = [f"# Anchor-crossing pin ORACLE — {len(results)} wells, errors={len(errors)}", ""]
    has = meta["n_crossings"] > 0
    lines += [
        f"wells with >=1 crossing: {int(has.sum())}/{len(meta)} ({has.mean():.1%})",
        f"crossings per well: median={meta['n_crossings'].median():.0f}  p90={meta['n_crossings'].quantile(0.9):.0f}",
        f"frac of eval rows after last pin: median={meta['frac_after_last_pin'].median():.2f}",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>10}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if m.sum() == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errs[n][m]):>10.2f}" for n in names))
    lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errs[n]):>10.2f}" for n in names))
    lines += ["```", ""]
    med = {n: float(meta[f"rmse_{n}"].median()) for n in names}
    lines.append("per-well median: " + "  ".join(f"{n}={med[n]:.2f}" for n in names))
    for sub, lbl in [(meta[has], "crossing wells"), (meta[~has], "no-crossing wells")]:
        if len(sub):
            lines.append(
                f"  {lbl} (n={len(sub)}): " + "  ".join(f"{n}={sub[f'rmse_{n}'].median():.2f}" for n in names)
            )
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
