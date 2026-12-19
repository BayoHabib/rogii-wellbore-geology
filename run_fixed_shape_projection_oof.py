# -*- coding: ascii -*-
"""Experiment E1 OOF: fixed-shape projection, level-only GR selection.

Per train well (leak-safe: target + same-pad wells excluded from surface):
  shape   = kriged ANCC(X,Y) - Z               (imposed, no free params)
  C_est   = median(TVT_input - shape) on the visible zone   (= C_anchor)
  c_best  = argmin over dense c grid of windowed-NCC(GR, GR_tw(shape+c))
            + anchor consistency
Reported per well:
  rmse_c_anchor  : TVT rmse on eval at c = C_est   (deployed-style baseline)
  rmse_c_gr      : TVT rmse on eval at c = c_best  (GR-selected level)
  rmse_c_oracle  : TVT rmse at the grid c minimizing rmse (selection ceiling)
  k_gr           : round((c_best - C_est) / Delta)  (basin moved by GR)

Usage:
  .venv_gpu\\Scripts\\python.exe -u run_fixed_shape_projection_oof.py --smoke-wells 8 -v
  .venv_gpu\\Scripts\\python.exe -u run_fixed_shape_projection_oof.py --out-csv fixed_shape_oof.csv
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from invertible_projection.fit import estimate_repeat_delta
from invertible_projection.fixed_shape import (AnccSurfacePool, ScanConfig,
                                              scan_well_level)

DATA_DIR = os.path.join("data", "raw", "rogii-wellbore-geology-prediction",
                        "train")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(math.sqrt(np.mean(d * d)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--smoke-wells", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--c-half-range", type=float, default=65.0)
    ap.add_argument("--c-step", type=float, default=0.5)
    ap.add_argument("--ncc-win", type=int, default=64)
    ap.add_argument("--w-anchor", type=float, default=4.0)
    ap.add_argument("--gr-metric", default="ncc",
                    choices=["ncc", "ncc-hp", "ncc-med", "ncc-hp-med"])
    ap.add_argument("--hp-win", type=int, default=15)
    ap.add_argument("--pad-ft", type=float, default=1500.0)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-csv", default="fixed_shape_oof.csv")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir,
                                          "*__horizontal_well.csv")))
    wells = [os.path.basename(f).split("__")[0] for f in files]
    if args.smoke_wells > 0:
        wells = wells[: args.smoke_wells]
    print("wells: %d | device=%s | building ANCC pool..."
          % (len(wells), args.device))
    pool = AnccSurfacePool(args.data_dir, pad_ft=args.pad_ft)
    print("pool: %d samples from %d wells" % (len(pool.PX), len(pool.wids)))

    cfg = ScanConfig(c_half_range=args.c_half_range, c_step=args.c_step,
                     ncc_win=args.ncc_win, w_anchor=args.w_anchor,
                     md_stride=args.stride, device=args.device,
                     gr_metric=args.gr_metric, hp_win=args.hp_win)
    rows = []
    t0 = time.time()
    for wi, wid in enumerate(wells):
        try:
            hw = pd.read_csv(os.path.join(args.data_dir,
                                          wid + "__horizontal_well.csv"))
            tw = pd.read_csv(os.path.join(args.data_dir,
                                          wid + "__typewell.csv"))
        except Exception as e:
            print("SKIP %s: load error %r" % (wid, e))
            continue
        need = {"MD", "GR", "X", "Y", "Z", "TVT_input"}
        if not need.issubset(hw.columns):
            print("SKIP %s: missing columns" % wid)
            continue
        hw = hw.sort_values("MD").reset_index(drop=True)
        x = hw.X.values.astype(float)
        y = hw.Y.values.astype(float)
        z = hw.Z.values.astype(float)
        gr = hw.GR.values.astype(float)
        ti = hw.TVT_input.values.astype(float)
        vis = np.isfinite(ti)
        ev = ~vis
        if vis.sum() < 80 or ev.sum() < 200:
            print("SKIP %s: zones too short" % wid)
            continue

        # leak-safe surface at strided eval + anchor-tail rows
        cx, cy = float(np.median(x[vis])), float(np.median(y[vis]))
        bad = pool.bad_wells_for(wid, cx, cy)
        evi = np.where(ev)[0][:: args.stride]
        # drop eval rows without usable GR
        evi = evi[np.isfinite(gr[evi])]
        visi = np.where(vis)[0]
        tail = visi[visi >= np.quantile(visi, 0.75)][:: args.stride]
        if len(evi) < args.ncc_win or len(tail) < 4:
            print("SKIP %s: too few usable rows" % wid)
            continue
        anc_e = pool.predict(np.c_[x[evi], y[evi]], bad)
        anc_a = pool.predict(np.c_[x[tail], y[tail]], bad)
        path_e = anc_e - z[evi]
        path_a = anc_a - z[tail]
        c_est = float(np.median(ti[tail] - path_a))
        delta = estimate_repeat_delta(tw["TVT"].tolist(), tw["GR"].tolist())

        res = scan_well_level(cfg, path_e, gr[evi], path_a, ti[tail],
                              tw["TVT"].tolist(), tw["GR"].tolist(),
                              c_center=c_est)
        c_best = res["c_best"]
        k_gr = int(round((c_best - c_est) / max(delta, 1e-6)))

        row = {"well": wid, "c_est": round(c_est, 2),
               "c_best": round(c_best, 2), "delta": round(delta, 2),
               "k_gr": k_gr, "obj_best": round(res["obj_best"], 5),
               "n_eval": int(len(evi))}
        if "TVT" in hw.columns:
            yt = hw.TVT.values.astype(float)[evi]
            fin = np.isfinite(yt)
            if fin.sum() > 10:
                p, t = path_e[fin], yt[fin]
                row["rmse_c_anchor"] = round(rmse(p + c_est, t), 4)
                row["rmse_c_gr"] = round(rmse(p + c_best, t), 4)
                cg = res["c_grid"].numpy()
                rms_all = np.sqrt(np.mean(
                    (p[None, :] + cg[:, None] - t[None, :]) ** 2, axis=1))
                row["rmse_c_oracle"] = round(float(rms_all.min()), 4)
                row["c_oracle"] = round(float(cg[int(rms_all.argmin())]), 2)
                row["n_score"] = int(fin.sum())
        rows.append(row)
        if args.verbose:
            print("  %s | C_est=%.2f c_gr=%.2f (k=%+d, D=%.1f) | "
                  "rmse anchor=%.2f gr=%.2f oracle=%.2f"
                  % (wid, c_est, c_best, k_gr, delta,
                     row.get("rmse_c_anchor", float("nan")),
                     row.get("rmse_c_gr", float("nan")),
                     row.get("rmse_c_oracle", float("nan"))))
        if (wi + 1) % 20 == 0 or wi == len(wells) - 1:
            print("[%d/%d] %.1fs" % (wi + 1, len(wells), time.time() - t0))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print("saved: %s (%d wells)" % (args.out_csv, len(df)))
    sc = df.dropna(subset=["rmse_c_anchor"]) if "rmse_c_anchor" in df else df
    if len(sc):
        def pooled(col):
            return float(np.sqrt(np.sum(sc[col] ** 2 * sc["n_score"])
                                 / np.sum(sc["n_score"])))
        print("== pooled RMSE (n=%d wells) ==" % len(sc))
        print("  c_anchor : %.3f" % pooled("rmse_c_anchor"))
        print("  c_gr     : %.3f" % pooled("rmse_c_gr"))
        print("  c_oracle : %.3f  (level-selection ceiling)"
              % pooled("rmse_c_oracle"))
        wins = int((sc["rmse_c_gr"] < sc["rmse_c_anchor"]).sum())
        harm = int((sc["rmse_c_gr"] > sc["rmse_c_anchor"] + 1.0).sum())
        print("  GR selection: wins=%d/%d, harms(>1ft)=%d, moved k!=0 on %d"
              % (wins, len(sc), harm, int((sc["k_gr"] != 0).sum())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
