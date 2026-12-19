# -*- coding: ascii -*-
"""Invertible stratigraphic projection warps: typewell -> horizontal GR.

Two parameterizations of the warp W: MD -> TVT behind one interface:

  1. BoundedVelocityWarp  (recommended)
     TVT(MD) = c0 + integral_{md0}^{MD} smax * tanh(u(m)) dm
     with u piecewise-linear over K knots. The slope dTVT/dMD is bounded by
     smax (physical dip bound). Seen as a flow on the level c0, the map
     c0 -> TVT(MD) is an invertible shift flow for every MD (paths from
     different starting levels never cross). Handles non-monotone TVT(MD).

  2. MonotoneSplineWarp
     TVT(MD) = t0 + sign * M(MD), M strictly increasing (cumulative softplus
     increments, linear interp between knots). Exactly invertible on its
     range via bisection (M is monotone). Imposes one-directional
     stratigraphic drift: this is a modeling restriction, kept for
     comparison.

The projection of the typewell onto the horizontal log is then
    GR_hat(MD) = GR_typewell( W(MD) )
with a differentiable linear-interpolation reader, so the whole pipeline
trains by gradient.

All prints ASCII-only (Windows cp1252 console).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor


def _to_tensor(x, dtype=torch.float32) -> Tensor:
    """Safe conversion avoiding the (locally broken) numpy<->torch bridge."""
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    if hasattr(x, "tolist"):
        x = x.tolist()
    return torch.tensor(x, dtype=dtype)


# ---------------------------------------------------------------------------
# Differentiable typewell reader
# ---------------------------------------------------------------------------

class TypewellReader(nn.Module):
    """Differentiable read GR_t(tvt) by linear interpolation.

    typewell_tvt must be sorted ascending. Values outside the range are
    clamped to the edges (flat extrapolation) and a mask is returned so the
    loss can ignore/penalize out-of-log reads.
    """

    def __init__(self, typewell_tvt, typewell_gr) -> None:
        super().__init__()
        tvt = _to_tensor(typewell_tvt)
        gr = _to_tensor(typewell_gr)
        assert tvt.ndim == 1 and gr.shape == tvt.shape
        order = torch.argsort(tvt)
        self.register_buffer("tvt", tvt[order])
        self.register_buffer("gr", gr[order])

    def forward(self, q: Tensor) -> tuple[Tensor, Tensor]:
        tvt, gr = self.tvt, self.gr
        inside = (q >= tvt[0]) & (q <= tvt[-1])
        qc = q.clamp(tvt[0], tvt[-1])
        idx = torch.searchsorted(tvt, qc.detach(), right=True).clamp(1, tvt.numel() - 1)
        t0, t1 = tvt[idx - 1], tvt[idx]
        g0, g1 = gr[idx - 1], gr[idx]
        w = (qc - t0) / (t1 - t0).clamp_min(1e-9)
        return g0 + w * (g1 - g0), inside


# ---------------------------------------------------------------------------
# Warp base
# ---------------------------------------------------------------------------

class WarpBase(nn.Module):
    """Common interface: forward(md)->tvt, slope(md), inverse where defined."""

    def forward(self, md: Tensor) -> Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def slope(self, md: Tensor) -> Tensor:  # pragma: no cover - interface
        raise NotImplementedError


class BoundedVelocityWarp(WarpBase):
    """TVT(MD) = c0 + cumulative integral of smax*tanh(u(MD)).

    Params: c0 (level, 1 scalar) + u at K knots (velocity field).
    Invertibility: for fixed parameters the flow map on the starting level,
    Phi_MD : c0 -> TVT(MD), is Phi_MD(c0) = c0 + D(MD) with
    D(MD) = integral of the bounded velocity: strictly invertible
    (Phi_MD^{-1}(t) = t - D(MD)) for every MD. The graph MD -> (MD, TVT)
    is a bounded-slope embedding; TVT(MD) itself may be non-monotone,
    which is the physically correct behavior.
    """

    def __init__(self, md_grid, n_knots: int = 24, smax: float = 0.08,
                 c0_init: float = 0.0, u_init: Optional[list] = None) -> None:
        super().__init__()
        md = _to_tensor(md_grid)
        self.register_buffer("md0", md.min())
        self.register_buffer("md1", md.max())
        self.smax = float(smax)
        self.n_knots = int(n_knots)
        self.c0 = nn.Parameter(torch.tensor(float(c0_init)))
        if u_init is None:
            u = torch.zeros(self.n_knots)
        else:
            u = _to_tensor(u_init)
            assert u.numel() == self.n_knots
        self.u = nn.Parameter(u.clone())

    def _knot_positions(self) -> Tensor:
        return torch.linspace(0.0, 1.0, self.n_knots, device=self.u.device)

    def velocity(self, md: Tensor) -> Tensor:
        """Piecewise-linear u interpolated at md, squashed to [-smax, smax]."""
        s = (md - self.md0) / (self.md1 - self.md0).clamp_min(1e-9)
        s = s.clamp(0.0, 1.0) * (self.n_knots - 1)
        i0 = s.floor().long().clamp(0, self.n_knots - 2)
        w = (s - i0.float()).clamp(0.0, 1.0)
        u = self.u[i0] * (1.0 - w) + self.u[i0 + 1] * w
        return self.smax * torch.tanh(u)

    def displacement(self, md: Tensor) -> Tensor:
        """D(MD) = integral of velocity from md0 to MD (trapezoid on a dense
        internal grid, then interpolated at md). Differentiable."""
        n_dense = max(4 * self.n_knots, 128)
        if not hasattr(self, "_g_dense") or self._g_dense.device != self.u.device:
            self._g_dense = torch.linspace(0.0, 1.0, n_dense, device=self.u.device)
        md_dense = self.md0 + self._g_dense * (self.md1 - self.md0)
        v = self.velocity(md_dense)
        dm = (md_dense[1:] - md_dense[:-1])
        cum = torch.cat([torch.zeros(1, device=v.device),
                         torch.cumsum(0.5 * (v[1:] + v[:-1]) * dm, dim=0)])
        # interpolate cum at requested md
        s = (md - self.md0) / (self.md1 - self.md0).clamp_min(1e-9)
        s = s.clamp(0.0, 1.0) * (n_dense - 1)
        i0 = s.floor().long().clamp(0, n_dense - 2)
        w = (s - i0.float()).clamp(0.0, 1.0)
        return cum[i0] * (1.0 - w) + cum[i0 + 1] * w

    def forward(self, md: Tensor) -> Tensor:
        return self.c0 + self.displacement(md)

    def slope(self, md: Tensor) -> Tensor:
        return self.velocity(md)

    def flow_inverse(self, tvt: Tensor, md: Tensor) -> Tensor:
        """Invert the level flow: recover c0 such that W(md)=tvt."""
        return tvt - self.displacement(md)


class MonotoneSplineWarp(WarpBase):
    """TVT(MD) = t0 + sign * M(MD), M strictly increasing.

    M is built from softplus-positive increments at K knots (piecewise
    linear in between) so M' > 0 everywhere: exact invertibility on the
    range by bisection. sign in {+1,-1} fixes drift direction (chosen at
    init from the anchor trend). Slope magnitude is capped via a hard cap
    smax on increments per unit MD (tanh squash).
    """

    def __init__(self, md_grid, n_knots: int = 24, smax: float = 0.08,
                 t0_init: float = 0.0, sign: float = 1.0,
                 v_init: Optional[float] = None) -> None:
        super().__init__()
        md = _to_tensor(md_grid)
        self.register_buffer("md0", md.min())
        self.register_buffer("md1", md.max())
        self.n_knots = int(n_knots)
        self.smax = float(smax)
        self.sign = float(sign)
        self.t0 = nn.Parameter(torch.tensor(float(t0_init)))
        # raw increments -> sigmoid in (0,1) -> scaled by smax*seg_len
        if v_init is None:
            raw0 = -2.0
        else:
            p = min(max(abs(float(v_init)) / self.smax, 1e-3), 0.95)
            raw0 = math.log(p / (1.0 - p))
        self.raw = nn.Parameter(torch.full((self.n_knots - 1,), raw0))

    def _cum(self) -> tuple[Tensor, Tensor]:
        seg = (self.md1 - self.md0) / (self.n_knots - 1)
        inc = torch.sigmoid(self.raw) * self.smax * seg  # (0, smax*seg)
        cum = torch.cat([torch.zeros(1, device=inc.device),
                         torch.cumsum(inc, dim=0)])
        knots = self.md0 + torch.arange(self.n_knots, device=inc.device) * seg
        return knots, cum

    def forward(self, md: Tensor) -> Tensor:
        knots, cum = self._cum()
        s = (md - self.md0) / (self.md1 - self.md0).clamp_min(1e-9)
        s = s.clamp(0.0, 1.0) * (self.n_knots - 1)
        i0 = s.floor().long().clamp(0, self.n_knots - 2)
        w = (s - i0.float()).clamp(0.0, 1.0)
        m = cum[i0] * (1.0 - w) + cum[i0 + 1] * w
        return self.t0 + self.sign * m

    def slope(self, md: Tensor) -> Tensor:
        knots, cum = self._cum()
        seg = (self.md1 - self.md0) / (self.n_knots - 1)
        s = (md - self.md0) / (self.md1 - self.md0).clamp_min(1e-9)
        i0 = (s.clamp(0.0, 1.0) * (self.n_knots - 1)).floor().long().clamp(0, self.n_knots - 2)
        return self.sign * (cum[i0 + 1] - cum[i0]) / seg

    @torch.no_grad()
    def inverse(self, tvt: Tensor, tol: float = 1e-6, iters: int = 60) -> Tensor:
        """Exact inverse MD = W^{-1}(TVT) by bisection (M monotone)."""
        m_target = (tvt - self.t0) * self.sign
        lo = torch.full_like(m_target, float(self.md0))
        hi = torch.full_like(m_target, float(self.md1))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            val = (self.forward(mid) - self.t0) * self.sign
            go_right = val < m_target
            lo = torch.where(go_right, mid, lo)
            hi = torch.where(go_right, hi, mid)
            if float((hi - lo).max()) < tol:
                break
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def robust_gr_loss(gr_obs: Tensor, gr_hat: Tensor, inside: Tensor,
                   delta: float = 1.0) -> Tensor:
    """Huber on z-scored GR, masked to in-log reads; out-of-log reads are
    penalized with the max residual so the warp cannot escape the log."""
    mu, sd = gr_obs.mean(), gr_obs.std().clamp_min(1e-6)
    zo = (gr_obs - mu) / sd
    zh = (gr_hat - mu) / sd
    r = zo - zh
    hub = torch.where(r.abs() <= delta, 0.5 * r * r, delta * (r.abs() - 0.5 * delta))
    pen = torch.full_like(hub, float(hub.detach().max()) + delta)
    return torch.where(inside, hub, pen).mean()


def windowed_ncc_loss(gr_obs: Tensor, gr_hat: Tensor, inside: Tensor,
                      win: int = 64) -> Tensor:
    """1 - windowed normalized cross-correlation, plus out-of-log penalty.

    Shape-sensitive and locally amplitude-invariant: more discriminative
    than pointwise Huber when GR calibration drifts along the lateral.
    """
    n = (gr_obs.numel() // win) * win
    if n < win:
        return robust_gr_loss(gr_obs, gr_hat, inside)
    o = gr_obs[:n].reshape(-1, win)
    h = gr_hat[:n].reshape(-1, win)
    m = inside[:n].reshape(-1, win).float().mean(dim=1)
    oc = o - o.mean(dim=1, keepdim=True)
    hc = h - h.mean(dim=1, keepdim=True)
    corr = (oc * hc).sum(dim=1) / (
        oc.norm(dim=1) * hc.norm(dim=1)).clamp_min(1e-6)
    valid = m > 0.5
    base = (1.0 - corr[valid]).mean() if bool(valid.any()) else (1.0 - corr).mean()
    pen = (~inside).float().mean()
    return base + pen


def anchor_loss(tvt_pred: Tensor, tvt_input: Tensor, mask: Tensor) -> Tensor:
    if int(mask.sum()) == 0:
        return tvt_pred.sum() * 0.0
    d = tvt_pred[mask] - tvt_input[mask]
    return (d * d).mean()


def smoothness_loss(warp: WarpBase, md: Tensor) -> Tensor:
    v = warp.slope(md)
    dv = v[1:] - v[:-1]
    return (dv * dv).mean()
