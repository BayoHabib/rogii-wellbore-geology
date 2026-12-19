# -*- coding: ascii -*-
"""Decisive test: does a spatial BASIN FIELD resolve the +-k*Delta level
degeneracy that GR cannot (E1)?

The level identity: C = TVT + Z - S_krige(X,Y). Once the smooth structural
surface S is removed, C should be ~constant per typewell family (a datum);
the +-k*Delta ambiguity is a WRONG-repeat pick at the anchor, i.e. a
C-outlier by a multiple of Delta, detectable as a spatial inconsistency.

Per well, leak-safe (self + same-pad excluded from the kriged surface AND
from the neighbor field):
  C_anchor : median over the visible-tail rows of (TVT_input + Z - S)  [deployed]
  C_true   : median over the eval rows of (TVT_true + Z - S)   [MEASUREMENT only]
  C_field  : robust spatial estimate of C from OTHER wells' C_anchor,
             within a datum window and spatial radius (the basin field)
  C_snap   : C_anchor snapped to the basin nearest C_field
             = C_anchor - round((C_anchor - C_field)/Delta) * Delta

Reports pooled RMSE of each estimator vs C_true, and on the TAIL (wells whose
anchor is in the wrong basin, |C_anchor - C_true| > Delta/2): does snapping
to the field fix them? If yes, the basin field is the missing per-well
evidence and belongs in the generator.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/diagnose_basin_field.py
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from invertible_projection.fit import estimate_repeat_delta  # noqa: E402
from invertible_projection.fixed_shape import AnccSurfacePool  # noqa: E402

DATA = os.path.join("data", "raw", "rogii-wellbore-geology-prediction", "train")
STRIDE = 4
NEIGHBOR_RADIUS_FT = 12000.0
DATUM_WINDOW_FT = 150.0     # span several repeats but stay in one datum family
MIN_NEIGHBORS = 5


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d * d))) if len(d) else float("nan")


def main() -> int:
    pool = AnccSurfacePool(DATA)
    print("ANCC pool: %d samples / %d wells" % (len(pool.PX), len(pool.wids)),
          flush=True)
    wells = pool.wids
    t0 = time.time()
    rows = []
    for wi, wid in enumerate(wells):
        try:
            hw = pd.read_csv(os.path.join(DATA, wid + "__horizontal_well.csv"))
        except Exception:
            continue
        if not {"MD", "X", "Y", "Z", "TVT", "TVT_input"}.issubset(hw.columns):
            continue
        hw = hw.sort_values("MD").reset_index(drop=True)
        x = hw.X.values.astype(float); y = hw.Y.values.astype(float)
        z = hw.Z.values.astype(float)
        ti = hw.TVT_input.values.astype(float); yt = hw.TVT.values.astype(float)
        vis = np.isfinite(ti); ev = (~vis) & np.isfinite(yt)
        if vis.sum() < 40 or ev.sum() < 100:
            continue
        cx, cy = float(np.median(x[vis])), float(np.median(y[vis]))
        bad = pool.bad_wells_for(wid, cx, cy)
        visi = np.where(vis)[0]
        tail = visi[visi >= np.quantile(visi, 0.75)][::STRIDE]
        evi = np.where(ev)[0][::STRIDE]
        s_tail = pool.predict(np.c_[x[tail], y[tail]], bad)
        s_ev = pool.predict(np.c_[x[evi], y[evi]], bad)
        c_anchor = float(np.median(ti[tail] + z[tail] - s_tail))
        c_true = float(np.median(yt[evi] + z[evi] - s_ev))
        try:
            tw = pd.read_csv(os.path.join(DATA, wid + "__typewell.csv"))
            delta = float(estimate_repeat_delta(tw["TVT"].tolist(),
                                                tw["GR"].tolist()))
        except Exception:
            delta = 25.0
        rows.append({"well": wid, "cx": cx, "cy": cy, "delta": delta,
                     "c_anchor": c_anchor, "c_true": c_true})
        if (wi + 1) % 100 == 0:
            print("[%d/%d] %.0fs" % (wi + 1, len(wells), time.time() - t0),
                  flush=True)
    df = pd.DataFrame(rows)
    print("wells with C computed: %d" % len(df), flush=True)

    # --- basin field: predict each well's C from OTHER wells' C_anchor ---
    xy = df[["cx", "cy"]].values
    tree = cKDTree(xy)
    c_field = np.full(len(df), np.nan)
    n_used = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        d, idx = tree.query(xy[i], k=min(60, len(df)))
        idx = np.atleast_1d(idx); d = np.atleast_1d(d)
        keep = (idx != i) & (d < NEIGHBOR_RADIUS_FT)
        nb = idx[keep]
        # stay within the datum family of THIS well's anchor
        nb = nb[np.abs(df.c_anchor.values[nb] - df.c_anchor.values[i])
                < DATUM_WINDOW_FT]
        if len(nb) < MIN_NEIGHBORS:
            nb = idx[(idx != i)][:MIN_NEIGHBORS]
        c_field[i] = float(np.median(df.c_anchor.values[nb]))
        n_used[i] = len(nb)
    df["c_field"] = c_field
    delta = df.delta.values
    k = np.round((df.c_anchor.values - c_field) / np.clip(delta, 1e-6, None))
    df["k_snap"] = k.astype(int)
    df["c_snap"] = df.c_anchor.values - k * delta

    tr = df.dropna(subset=["c_field"])
    print("\n== level RMSE vs C_true (pooled, %d wells) ==" % len(tr))
    print("  C_anchor (deployed) : %.2f ft" % rmse(tr.c_anchor, tr.c_true))
    print("  C_field             : %.2f ft" % rmse(tr.c_field, tr.c_true))
    print("  C_snap (anchor->field basin): %.2f ft" % rmse(tr.c_snap, tr.c_true))

    # tail: wells whose anchor is in the WRONG basin
    wrong = tr[np.abs(tr.c_anchor - tr.c_true) > tr.delta / 2]
    print("\n== wrong-basin wells (|C_anchor-C_true| > Delta/2): %d/%d ==="
          % (len(wrong), len(tr)))
    print("  their C_anchor RMSE : %.2f ft" % rmse(wrong.c_anchor, wrong.c_true))
    print("  their C_snap  RMSE  : %.2f ft" % rmse(wrong.c_snap, wrong.c_true))
    snap_moved = wrong[wrong.k_snap != 0]
    fixed = snap_moved[np.abs(snap_moved.c_snap - snap_moved.c_true)
                       <= snap_moved.delta / 2]
    print("  snap moved basin on %d/%d wrong wells; landed correct on %d"
          % (len(snap_moved), len(wrong), len(fixed)))
    # harm: wells snapping BROKE (were right, snap moved them wrong)
    right = tr[np.abs(tr.c_anchor - tr.c_true) <= tr.delta / 2]
    broke = right[(right.k_snap != 0)
                  & (np.abs(right.c_snap - right.c_true) > right.delta / 2)]
    print("  snap HARMED %d/%d already-correct wells" % (len(broke), len(right)))
    df.to_csv("basin_field_diagnostic.csv", index=False)
    print("\nsaved basin_field_diagnostic.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
