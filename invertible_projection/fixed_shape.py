# -*- coding: ascii -*-
"""Experiment E1: fixed-shape stratigraphic projection, level-only selection.

The warp shape is IMPOSED by the leak-safe kriged ANCC surface:
    TVT_w(MD) = S_krige(X_w, Y_w) - Z_w + c
and c is the ONLY free parameter. c is chosen by a dense grid scan of the
GR alignment objective (windowed NCC of GR_w vs GR_typewell(TVT_w)) plus
anchor consistency -- no gradient descent needed for one scalar.

This is the decisive low-cost test from
LITERATURE_DIFFERENTIABLE_STRAT_PROJECTION_20260725.md section 5: if GR
alignment cannot pick the right level basin with the true shape given,
the full differentiable warp cannot either.

Surface: same recipe as _krige_surfaces.py (global plane trend + IDW of
residuals, same-pad wells excluded per target) -- validated leak-safe.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from .warps import TypewellReader, _to_tensor


# ---------------------------------------------------------------------------
# Leak-safe kriged ANCC surface (numpy; recipe of _krige_surfaces.py)
# ---------------------------------------------------------------------------

class AnccSurfacePool:
    """Pooled ANCC samples from all train wells + per-target leak-safe query.

    predict(xy, bad_wells): plane trend + IDW(residual) using only pool
    samples from wells NOT in `bad_wells` (target + same-pad neighbours).
    """

    def __init__(self, data_dir: str, sample_stride: int = 40,
                 pad_ft: float = 1500.0, k_neighbors: int = 60) -> None:
        self.pad_ft = float(pad_ft)
        self.k_neighbors = int(k_neighbors)
        wids = [os.path.basename(p).split("__")[0]
                for p in sorted(glob.glob(
                    os.path.join(data_dir, "*__horizontal_well.csv")))]
        self.wids = wids
        self.widx = {w: i for i, w in enumerate(wids)}
        PX, PY, PA, PW = [], [], [], []
        cent = {}
        for k, w in enumerate(wids):
            try:
                hw = pd.read_csv(os.path.join(
                    data_dir, w + "__horizontal_well.csv"),
                    usecols=lambda c: c in ("X", "Y", "ANCC"))
            except Exception:
                continue
            if not {"X", "Y", "ANCC"}.issubset(hw.columns):
                continue
            x = hw.X.values.astype(float)
            y = hw.Y.values.astype(float)
            a = hw.ANCC.values.astype(float)
            m = np.isfinite(x) & np.isfinite(y) & np.isfinite(a)
            if m.sum() < 50:
                continue
            idx = np.where(m)[0][::sample_stride]
            PX.append(x[idx]); PY.append(y[idx]); PA.append(a[idx])
            PW.append(np.full(len(idx), k))
            cent[k] = (np.median(x[m]), np.median(y[m]))
        self.PX = np.concatenate(PX)
        self.PY = np.concatenate(PY)
        self.PA = np.concatenate(PA)
        self.PW = np.concatenate(PW)
        self.cents = np.array([cent.get(k, (1e12, 1e12))
                               for k in range(len(wids))])
        self.tree = cKDTree(np.c_[self.PX, self.PY])
        self.Xm, self.Ym = self.PX.mean(), self.PY.mean()
        G = np.c_[np.ones(len(self.PX)), self.PX - self.Xm, self.PY - self.Ym]
        self.trend = np.linalg.lstsq(G, self.PA, rcond=None)[0]
        self.RES = self.PA - G @ self.trend

    def bad_wells_for(self, well_id: str, cx: float, cy: float) -> np.ndarray:
        d = np.hypot(self.cents[:, 0] - cx, self.cents[:, 1] - cy)
        bad = np.where(d < self.pad_ft)[0]
        wi = self.widx.get(well_id)
        if wi is not None:
            bad = np.unique(np.r_[bad, wi])
        return bad

    def predict(self, xy: np.ndarray, bad: np.ndarray) -> np.ndarray:
        d, idx = self.tree.query(xy, k=min(500, len(self.PX)))
        tr = (self.trend[0] + self.trend[1] * (xy[:, 0] - self.Xm)
              + self.trend[2] * (xy[:, 1] - self.Ym))
        out = np.empty(len(xy))
        for i in range(len(xy)):
            ii, di = idx[i], d[i]
            keep = ~np.isin(self.PW[ii], bad)
            ii = ii[keep][: self.k_neighbors]
            dk = di[keep][: self.k_neighbors]
            if len(ii) < 6:
                out[i] = tr[i]
                continue
            wgt = 1.0 / (dk ** 2 + 1.0)
            out[i] = tr[i] + np.sum(wgt * self.RES[ii]) / np.sum(wgt)
        return out


# ---------------------------------------------------------------------------
# Level scan
# ---------------------------------------------------------------------------

@dataclass
class ScanConfig:
    c_half_range: float = 65.0   # scan C_est +/- this (ft); covers +/-2.5 repeats
    c_step: float = 0.5          # grid resolution (ft)
    ncc_win: int = 64            # NCC window (rows after stride)
    w_anchor: float = 4.0        # anchor term weight (ft^2 / 100 scale)
    md_stride: int = 4
    device: str = "cpu"
    gr_metric: str = "ncc"       # "ncc" | "ncc-hp" | "ncc-med" | "ncc-hp-med"
    hp_win: int = 15             # high-pass moving-average window (rows)


def highpass_rows(x: torch.Tensor, win: int) -> torch.Tensor:
    """Subtract a centered moving average along the last dim (any shape)."""
    if win < 3:
        return x
    win = win | 1
    pad = win // 2
    shp = x.shape
    x2 = x.reshape(-1, 1, shp[-1])
    xp = torch.nn.functional.pad(x2, (pad, pad), mode="replicate")
    ker = torch.ones(1, 1, win, device=x.device) / win
    ma = torch.nn.functional.conv1d(xp, ker)
    return (x2 - ma).reshape(shp)


def windowed_ncc_matrix(gr_obs: torch.Tensor, gr_hat: torch.Tensor,
                        inside: torch.Tensor, win: int,
                        median: bool = False) -> torch.Tensor:
    """Vectorized 1 - aggregated windowed NCC + out-of-log penalty.

    gr_obs: (N,)  gr_hat, inside: (M, N)  ->  (M,) objective per level.
    median=True aggregates window correlations by median (robust to
    contaminated stretches) instead of mean.
    """
    M, N = gr_hat.shape
    n = (N // win) * win
    if n < win:
        raise ValueError("eval zone shorter than one NCC window")
    o = gr_obs[:n].reshape(1, -1, win)
    h = gr_hat[:, :n].reshape(M, -1, win)
    valid = inside[:, :n].reshape(M, -1, win).float().mean(dim=2) > 0.5
    oc = o - o.mean(dim=2, keepdim=True)
    hc = h - h.mean(dim=2, keepdim=True)
    corr = (oc * hc).sum(dim=2) / (
        oc.norm(dim=2) * hc.norm(dim=2)).clamp_min(1e-6)
    pen = (~inside).float().mean(dim=1)
    if median:
        # median corr over valid windows (invalid -> +inf, excluded by
        # nanmedian after masking to nan)
        c = torch.where(valid, corr, torch.full_like(corr, float("nan")))
        corr_agg = torch.nanmedian(c, dim=1).values
        corr_agg = torch.where(torch.isnan(corr_agg),
                               torch.zeros_like(corr_agg), corr_agg)
    else:
        nv = valid.float().sum(dim=1)
        corr_agg = torch.where(
            nv > 0, (corr * valid.float()).sum(dim=1) / nv.clamp_min(1.0),
            torch.zeros_like(nv))
    return (1.0 - corr_agg) + pen


def scan_well_level(cfg: ScanConfig, path0_eval, gr_eval,
                    path0_anchor, tvt_input_anchor,
                    tw_tvt, tw_gr, c_center: float):
    """Dense scan of c in [c_center - R, c_center + R].

    path0_* = S_krige - Z at the well rows (the imposed shape, level-free).
    Returns dict with the objective curve and the best/baseline levels.
    """
    dev = torch.device(cfg.device)
    p_e = _to_tensor(path0_eval).to(dev)
    g_e = _to_tensor(gr_eval).to(dev)
    p_a = _to_tensor(path0_anchor).to(dev)
    t_a = _to_tensor(tvt_input_anchor).to(dev)
    tw_tvt_t = _to_tensor(tw_tvt)
    tw_gr_t = _to_tensor(tw_gr)
    ok = torch.isfinite(tw_tvt_t) & torch.isfinite(tw_gr_t)
    reader = TypewellReader(tw_tvt_t[ok], tw_gr_t[ok]).to(dev)

    c_grid = torch.arange(c_center - cfg.c_half_range,
                          c_center + cfg.c_half_range + 1e-6,
                          cfg.c_step, device=dev)
    tvt = p_e.unsqueeze(0) + c_grid.unsqueeze(1)          # (M, N)
    gr_hat, inside = reader(tvt)
    g_obs = g_e
    if cfg.gr_metric in ("ncc-hp", "ncc-hp-med"):
        g_obs = highpass_rows(g_e.unsqueeze(0), cfg.hp_win).squeeze(0)
        gr_hat = highpass_rows(gr_hat, cfg.hp_win)
    median = cfg.gr_metric in ("ncc-med", "ncc-hp-med")
    l_gr = windowed_ncc_matrix(g_obs, gr_hat, inside, cfg.ncc_win,
                               median=median)
    # anchor consistency: imposed shape + c must match TVT_input on the tail
    d_a = (p_a.unsqueeze(0) + c_grid.unsqueeze(1)) - t_a.unsqueeze(0)
    l_anchor = (d_a * d_a).mean(dim=1) / 100.0
    obj = l_gr + cfg.w_anchor * l_anchor

    i_best = int(torch.argmin(obj))
    return {
        "c_grid": c_grid.cpu(),
        "obj": obj.detach().cpu(),
        "l_gr": l_gr.detach().cpu(),
        "l_anchor": l_anchor.detach().cpu(),
        "c_best": float(c_grid[i_best]),
        "obj_best": float(obj[i_best]),
    }
