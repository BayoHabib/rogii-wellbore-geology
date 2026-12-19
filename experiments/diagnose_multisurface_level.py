# -*- coding: ascii -*-
"""Decisive test: do the OTHER structural surfaces carry level information the
anchor lacks? I.e. can the formulation do better than C_anchor (5.67 median)?

All 6 surfaces (ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA) + X,Y,Z are populated
along the WHOLE well including eval -> leak-safe features at inference. The
only unknown is TVT. The level is C = TVT + Z - ANCC.

Per well, leak-safe features from the EVAL zone (surfaces known there):
  - inter-surface thicknesses (mean + slope along eval): ANCC-ASTNU, ASTNU-
    ASTNL, EGFDU-EGFDL, ANCC-BUDA, ASTNL-EGFDU, EGFDL-BUDA, ...
  - surface dips (slope vs MD) for each surface
  - Z stats, GR stats, C_anchor (the current per-well level estimate)
Target: C_true (from truth, MEASUREMENT only).

OOF: predict C_true with GradientBoosting under BOTH random 5-fold and
spatial GroupKFold (KMeans on X,Y) to guard spatial leakage. Compare pooled
RMSE and the wrong-basin tail to the anchor baseline. If the surface model
beats the anchor -- especially on the +-k*Delta tail -- the formulation floor
moves; if not, the tail is an information limit.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/diagnose_multisurface_level.py
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scipy.spatial import cKDTree  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

from invertible_projection.fit import estimate_repeat_delta  # noqa: E402


class MultiSurfacePool:
    """Leak-safe kriging of ALL surfaces (plane trend + IDW residual, self +
    same-pad excluded), so eval-zone surface features do not leak TVT."""

    def __init__(self, data_dir, surfs, sample_stride=40, pad_ft=1500.0,
                 k=60):
        self.surfs = surfs
        self.pad_ft = pad_ft
        self.k = k
        wids = [os.path.basename(p).split("__")[0]
                for p in sorted(glob.glob(
                    os.path.join(data_dir, "*__horizontal_well.csv")))]
        self.widx = {w: i for i, w in enumerate(wids)}
        PX, PY, PW, PS = [], [], [], {s: [] for s in surfs}
        cent = {}
        for k_i, w in enumerate(wids):
            try:
                hw = pd.read_csv(os.path.join(
                    data_dir, w + "__horizontal_well.csv"))
            except Exception:
                continue
            if not ({"X", "Y"} | set(surfs)).issubset(hw.columns):
                continue
            x = hw.X.values.astype(float); y = hw.Y.values.astype(float)
            m = np.isfinite(x) & np.isfinite(y)
            for s in surfs:
                m &= np.isfinite(hw[s].values)
            if m.sum() < 50:
                continue
            idx = np.where(m)[0][::sample_stride]
            PX.append(x[idx]); PY.append(y[idx])
            PW.append(np.full(len(idx), k_i))
            cent[k_i] = (np.median(x[m]), np.median(y[m]))
            for s in surfs:
                PS[s].append(hw[s].values.astype(float)[idx])
        self.PX = np.concatenate(PX); self.PY = np.concatenate(PY)
        self.PW = np.concatenate(PW)
        self.cents = np.array([cent.get(i, (1e12, 1e12))
                               for i in range(len(wids))])
        self.tree = cKDTree(np.c_[self.PX, self.PY])
        self.Xm, self.Ym = self.PX.mean(), self.PY.mean()
        G = np.c_[np.ones(len(self.PX)), self.PX - self.Xm, self.PY - self.Ym]
        self.trend = {s: np.linalg.lstsq(G, np.concatenate(PS[s]),
                                         rcond=None)[0] for s in surfs}
        self.RES = {s: np.concatenate(PS[s]) - G @ self.trend[s]
                    for s in surfs}

    def bad_for(self, wid, cx, cy):
        d = np.hypot(self.cents[:, 0] - cx, self.cents[:, 1] - cy)
        bad = np.where(d < self.pad_ft)[0]
        wi = self.widx.get(wid)
        return np.unique(np.r_[bad, wi]) if wi is not None else bad

    def predict(self, xy, bad, surf):
        d, idx = self.tree.query(xy, k=min(500, len(self.PX)))
        tr = (self.trend[surf][0] + self.trend[surf][1] * (xy[:, 0] - self.Xm)
              + self.trend[surf][2] * (xy[:, 1] - self.Ym))
        out = np.empty(len(xy))
        for i in range(len(xy)):
            ii, di = idx[i], d[i]
            keep = ~np.isin(self.PW[ii], bad)
            ii = ii[keep][:self.k]; dk = di[keep][:self.k]
            if len(ii) < 6:
                out[i] = tr[i]; continue
            wgt = 1.0 / (dk ** 2 + 1.0)
            out[i] = tr[i] + np.sum(wgt * self.RES[surf][ii]) / np.sum(wgt)
        return out

DATA = os.path.join("data", "raw", "rogii-wellbore-geology-prediction", "train")
STRIDE = 8
SURFS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
PAIRS = [("ANCC", "ASTNU"), ("ASTNU", "ASTNL"), ("EGFDU", "EGFDL"),
         ("ANCC", "BUDA"), ("ASTNL", "EGFDU"), ("EGFDL", "BUDA"),
         ("ANCC", "EGFDU"), ("ASTNU", "BUDA")]


def rmse(a, b) -> float:
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d * d))) if len(d) else float("nan")


def slope(md, v) -> float:
    m = np.isfinite(md) & np.isfinite(v)
    if m.sum() < 5:
        return 0.0
    x = md[m] - md[m].mean()
    return float((x * (v[m] - v[m].mean())).sum() / max((x * x).sum(), 1e-6))


def coarse(idx, n):
    if len(idx) <= n:
        return idx
    return idx[np.linspace(0, len(idx) - 1, n).astype(int)]


def main() -> int:
    print("building leak-safe multi-surface pool...", flush=True)
    pool = MultiSurfacePool(DATA, SURFS)
    print("pool: %d samples" % len(pool.PX), flush=True)
    files = sorted(glob.glob(os.path.join(DATA, "*__horizontal_well.csv")))
    rows, feats = [], []
    t0 = time.time()
    for fi, f in enumerate(files):
        wid = os.path.basename(f).split("__")[0]
        hw = pd.read_csv(f)
        if not ({"MD", "X", "Y", "Z", "TVT", "TVT_input"} | set(SURFS)
                ).issubset(hw.columns):
            continue
        hw = hw.sort_values("MD").reset_index(drop=True)
        md = hw.MD.values.astype(float)
        x = hw.X.values.astype(float); y = hw.Y.values.astype(float)
        z = hw.Z.values.astype(float)
        gr = hw.GR.values.astype(float)
        ti = hw.TVT_input.values.astype(float)
        yt = hw.TVT.values.astype(float)
        vis = np.isfinite(ti)
        ev = (~vis) & np.isfinite(yt)
        if vis.sum() < 40 or ev.sum() < 100:
            continue
        e = coarse(np.where(ev)[0], 24)
        v = np.where(vis)[0]
        tail = coarse(v[v >= np.quantile(v, 0.75)], 10)
        cx, cy = float(np.median(x[vis])), float(np.median(y[vis]))
        bad = pool.bad_for(wid, cx, cy)
        # KRIGED surfaces (leak-safe) at tail and eval sample points
        Ke = {s: pool.predict(np.c_[x[e], y[e]], bad, s) for s in SURFS}
        Kt = {s: pool.predict(np.c_[x[tail], y[tail]], bad, s)
              for s in ["ANCC"]}
        c_anchor = float(np.median(ti[tail] + z[tail] - Kt["ANCC"]))
        c_true = float(np.median(yt[e] + z[e] - Ke["ANCC"]))
        try:
            tw = pd.read_csv(os.path.join(DATA, wid + "__typewell.csv"))
            delta = float(estimate_repeat_delta(tw["TVT"].tolist(),
                                                tw["GR"].tolist()))
        except Exception:
            delta = 25.0
        fe = {"c_anchor": c_anchor}
        for a, b in PAIRS:
            th = Ke[a] - Ke[b]
            fe["th_%s_%s_mean" % (a, b)] = float(np.mean(th))
            fe["th_%s_%s_slope" % (a, b)] = slope(md[e], th)
        for s in SURFS:
            fe["dip_%s" % s] = slope(md[e], Ke[s])
            fe["%s_minus_Z_mean" % s] = float(np.mean(Ke[s] - z[e]))
        fe["Z_mean"] = float(np.mean(z[e]))
        fe["Z_slope"] = slope(md[e], z[e])
        grf = gr[e][np.isfinite(gr[e])]
        fe["gr_mean"] = float(np.mean(grf)) if len(grf) else 0.0
        fe["gr_std"] = float(np.std(grf)) if len(grf) else 0.0
        rows.append({"well": wid, "cx": cx, "cy": cy,
                     "delta": delta, "c_anchor": c_anchor, "c_true": c_true})
        feats.append(fe)
        if (fi + 1) % 100 == 0:
            print("[%d/%d] %.0fs" % (fi + 1, len(files), time.time() - t0),
                  flush=True)
    df = pd.DataFrame(rows)
    X = pd.DataFrame(feats).fillna(0.0)
    ok = np.isfinite(df.c_true.values) & np.isfinite(df.c_anchor.values)
    df = df[ok].reset_index(drop=True)
    X = X[ok].reset_index(drop=True)
    y = df.c_true.values
    print("wells: %d | features: %d" % (len(df), X.shape[1]), flush=True)

    def eval_oof(splitter, groups=None, tag=""):
        pred = np.full(len(df), np.nan)
        it = (splitter.split(X, y, groups) if groups is not None
              else splitter.split(X))
        for tr, te in it:
            m = HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.05, max_iter=400,
                l2_regularization=1.0, random_state=0)
            m.fit(X.iloc[tr], y[tr])
            pred[te] = m.predict(X.iloc[te])
        wrong = np.abs(df.c_anchor - df.c_true) > df.delta / 2
        print("== %s ==" % tag)
        print("  anchor  RMSE %.2f | surface-GBM RMSE %.2f"
              % (rmse(df.c_anchor, y), rmse(pred, y)))
        print("  wrong-basin (%d): anchor %.2f | GBM %.2f"
              % (int(wrong.sum()), rmse(df.c_anchor[wrong], y[wrong]),
                 rmse(pred[wrong], y[wrong])))
        # does GBM snap to the right basin on wrong wells?
        k = np.round((df.c_anchor.values - pred) / df.delta.values)
        moved = wrong & (k != 0)
        landed = moved & (np.abs(df.c_anchor.values - k * df.delta.values
                                 - df.c_true.values) <= df.delta.values / 2)
        print("  GBM implies basin move on %d wrong wells; correct on %d"
              % (int(moved.sum()), int(landed.sum())))
        return pred

    groups = KMeans(n_clusters=10, n_init=5, random_state=0).fit_predict(
        df[["cx", "cy"]].values)
    eval_oof(KFold(5, shuffle=True, random_state=0), None,
             "random 5-fold")
    eval_oof(GroupKFold(5), groups, "spatial GroupKFold (leak-safe)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
