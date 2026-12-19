# -*- coding: ascii -*-
"""Per-well fitting of the invertible stratigraphic projection.

Inference-safe protocol per well:
  - anchor zone (TVT_input finite): supervises the warp level and start;
  - eval zone: only GR is used (available at test time), never TVT truth;
  - multi-start on the level c0 in {anchor_extrap + k*Delta, k=-K..K};
  - the start with the best final objective (GR alignment on eval +
    anchor consistency) wins. TVT truth is used for SCORING only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

from .warps import (BoundedVelocityWarp, MonotoneSplineWarp, TypewellReader,
                    _to_tensor, anchor_loss, robust_gr_loss, smoothness_loss,
                    windowed_ncc_loss)


@dataclass
class FitConfig:
    warp_kind: str = "velocity"      # "velocity" | "spline"
    n_knots: int = 24
    smax: float = 0.08               # p99 dip ~0.063; small margin
    iters: int = 300
    lr: float = 0.03
    w_anchor: float = 4.0
    w_smooth: float = 10.0
    w_prior: float = 0.05            # stay-in-basin prior (per-start)
    k0_margin: float = 0.85          # k!=0 must beat k=0 obj by this factor
    k_starts: int = 2                # multi-start k in [-k_starts, k_starts]
    delta_repeat: Optional[float] = None  # if None: estimated from typewell
    device: str = "cpu"
    seed: int = 0
    verbose: int = 0                 # 0=silent 1=per-start 2=per-iteration
    log_every: int = 50
    md_stride: int = 4               # subsample fit rows (GR ~1-2 ft spaced)
    patience_checks: int = 3         # early stop after N flat log-points
    gr_loss: str = "ncc"             # "ncc" (windowed corr) | "huber"
    ncc_win: int = 64                # NCC window (rows after stride)
    slope_shrink: float = 0.5        # eval-zone init: shrink anchor slope
    slope_max: float = 0.06          # eval-zone init: physical clamp (p99)


def estimate_repeat_delta(tw_tvt, tw_gr, min_lag_ft: float = 12.0,
                          max_lag_ft: float = 60.0,
                          fallback: float = 25.0) -> float:
    """Dominant repeat spacing from DETRENDED typewell GR autocorrelation.

    Raw GR autocorrelation decays monotonically (low-frequency trend
    dominates) and pins the argmax to the lower bound. So: high-pass by
    subtracting a 31-ft moving average, then take the strongest LOCAL
    maximum of the autocorrelation in [min_lag_ft, max_lag_ft] with value
    > 0.08 (measured typewells peak at ~0.12 after detrending). Falls back
    to `fallback` (field-known ~25 ft) otherwise.
    """
    tvt = _to_tensor(tw_tvt)
    gr = _to_tensor(tw_gr)
    order = torch.argsort(tvt)
    tvt, gr = tvt[order], gr[order]
    t0, t1 = float(tvt[0]), float(tvt[-1])
    n = max(int(t1 - t0), 64)
    grid = torch.linspace(t0, t1, n)
    idx = torch.searchsorted(tvt, grid.clamp(tvt[0], tvt[-1])).clamp(1, tvt.numel() - 1)
    tlo, thi = tvt[idx - 1], tvt[idx]
    w = ((grid - tlo) / (thi - tlo).clamp_min(1e-9)).clamp(0, 1)
    g = gr[idx - 1] * (1 - w) + gr[idx] * w
    step = (t1 - t0) / (n - 1)
    # high-pass: subtract centered moving average (~31 ft window)
    win = max(int(31.0 / step) | 1, 3)
    pad = win // 2
    gp = torch.cat([g[:1].repeat(pad), g, g[-1:].repeat(pad)])
    csum = torch.cat([torch.zeros(1), torch.cumsum(gp, 0)])
    ma = (csum[win:] - csum[:-win]) / win
    g = g - ma[: g.numel()]
    g = g - g.mean()
    denom = float((g * g).sum()) + 1e-9
    lo = max(int(min_lag_ft / step), 2)
    hi = min(int(max_lag_ft / step), n - 3)
    ac = []
    for lag in range(lo - 1, hi + 2):
        ac.append(float((g[:-lag] * g[lag:]).sum()) / denom)
    best_lag, best_val = None, 0.08
    for j in range(1, len(ac) - 1):
        if ac[j] > ac[j - 1] and ac[j] >= ac[j + 1] and ac[j] > best_val:
            best_val, best_lag = ac[j], (lo - 1 + j) * step
    return float(best_lag) if best_lag is not None else float(fallback)


def anchor_extrapolation(md, tvt_input, anchor_mask) -> tuple[float, float]:
    """Robust linear extrapolation of the anchor trend.

    Returns (c_at_boundary, slope) where c_at_boundary is the anchor TVT
    extrapolated at the last anchor MD (start of eval zone).
    """
    md_a = md[anchor_mask]
    tv_a = tvt_input[anchor_mask]
    if md_a.numel() < 8:
        return float(tv_a.mean() if tv_a.numel() else 0.0), 0.0
    # least squares on the last 40% of the anchor (heel continuity)
    q = torch.quantile(md_a, 0.6)
    sel = md_a >= q
    x = md_a[sel] - md_a[sel].mean()
    y = tv_a[sel]
    denom = float((x * x).sum()) + 1e-9
    slope = float((x * (y - y.mean())).sum()) / denom
    c_end = float(y.mean()) + slope * float(md_a[sel].max() - md_a[sel].mean())
    return c_end, slope


def _atanh_clip(s: float) -> float:
    s = max(min(s, 0.95), -0.95)
    return 0.5 * math.log((1 + s) / (1 - s))


def make_warp(cfg: FitConfig, md_fit, boundary_md: float, c_boundary: float,
              slope0: float, k: int, delta: float):
    """Build a warp whose START is anchor-consistent and whose EVAL-zone
    velocity is initialized to accumulate k*delta of extra drift.

    Multi-start semantics: the level at the anchor boundary is pinned by
    the anchor loss for every start; what differs between starts is the
    initial drift AFTER the boundary (a continuous path toward the k-th
    repeat), matching the physics of repeat flips.
    """
    md = _to_tensor(md_fit)
    md0, md1 = float(md.min()), float(md.max())
    l_eval = max(md1 - boundary_md, 1.0)
    # eval-zone drift init: SHRUNK and CLAMPED anchor slope. Extrapolating a
    # raw heel slope (can exceed the physical dip bound, e.g. build section)
    # across the whole lateral guarantees divergence.
    slope_eval = max(min(cfg.slope_shrink * slope0, cfg.slope_max),
                     -cfg.slope_max)
    v_eval = slope_eval + (k * delta) / l_eval
    v_eval = max(min(v_eval, 0.95 * cfg.smax), -0.95 * cfg.smax)
    c0 = c_boundary - slope0 * (boundary_md - md0)
    if cfg.warp_kind == "velocity":
        u0 = []
        for j in range(cfg.n_knots):
            knot_md = md0 + (md1 - md0) * j / max(cfg.n_knots - 1, 1)
            v = slope0 if knot_md <= boundary_md else v_eval
            v = max(min(v, 0.95 * cfg.smax), -0.95 * cfg.smax)
            u0.append(_atanh_clip(v / cfg.smax))
        return BoundedVelocityWarp(md, n_knots=cfg.n_knots, smax=cfg.smax,
                                   c0_init=c0, u_init=u0)
    if cfg.warp_kind == "spline":
        span = max(md1 - md0, 1.0)
        v_mean = (slope0 * (boundary_md - md0) + v_eval * l_eval) / span
        sign = 1.0 if v_mean >= 0 else -1.0
        return MonotoneSplineWarp(md, n_knots=cfg.n_knots, smax=cfg.smax,
                                  t0_init=c0, sign=sign, v_init=abs(v_mean))
    raise ValueError("warp_kind must be velocity or spline")


def fit_one_start(cfg: FitConfig, md_eval, gr_eval, reader: TypewellReader,
                  md_anchor_tail, tvt_anchor_tail, boundary_md: float,
                  c_boundary: float, slope0: float, k: int, delta: float,
                  tag: str = ""):
    """Fit one warp from one repeat-hypothesis start. Returns (warp, obj)."""
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    warp = make_warp(cfg, md_eval, boundary_md, c_boundary, slope0, k, delta).to(dev)
    reader = reader.to(dev)
    md_e = _to_tensor(md_eval).to(dev)
    gr_e = _to_tensor(gr_eval).to(dev)
    md_a = _to_tensor(md_anchor_tail).to(dev)
    tv_a = _to_tensor(tvt_anchor_tail).to(dev)
    opt = torch.optim.Adam(warp.parameters(), lr=cfg.lr)
    mask_a = torch.ones(md_a.numel(), dtype=torch.bool, device=dev)
    # stay-in-basin prior: each start refines around its own hypothesis path,
    # so the FINAL objectives of different k are comparable basin scores.
    with torch.no_grad():
        init_path = warp(md_e).detach()
    prior_scale = max(float(delta), 1.0)
    if cfg.iters == 0:
        # ablation mode: score the INIT path without any GR fitting
        with torch.no_grad():
            tvt_e = warp(md_e)
            gr_hat, inside = reader(tvt_e)
            if cfg.gr_loss == "ncc":
                l_gr = windowed_ncc_loss(gr_e, gr_hat, inside, win=cfg.ncc_win)
            else:
                l_gr = robust_gr_loss(gr_e, gr_hat, inside)
            l_anchor = anchor_loss(warp(md_a), tv_a, mask_a) / 100.0
        return warp, float(l_gr + cfg.w_anchor * l_anchor)
    sel_obj_t = None  # kept as tensor: NO cpu-gpu sync inside the loop
    prev_check, flat_checks = None, 0
    for it in range(cfg.iters):
        opt.zero_grad()
        tvt_e = warp(md_e)
        gr_hat, inside = reader(tvt_e)
        if cfg.gr_loss == "ncc":
            l_gr = windowed_ncc_loss(gr_e, gr_hat, inside, win=cfg.ncc_win)
        else:
            l_gr = robust_gr_loss(gr_e, gr_hat, inside)
        # the warp evaluated on anchor-tail MDs must match TVT_input there
        tvt_a_pred = warp(md_a)
        l_anchor = anchor_loss(tvt_a_pred, tv_a, mask_a) / 100.0  # ft^2 scale
        l_smooth = smoothness_loss(warp, md_e)
        dpath = (tvt_e - init_path) / prior_scale
        l_prior = (dpath * dpath).mean()
        obj = (l_gr + cfg.w_anchor * l_anchor + cfg.w_smooth * l_smooth
               + cfg.w_prior * l_prior)
        obj.backward()
        opt.step()
        # selection score EXCLUDES the prior (each basin pays its own prior,
        # comparing them with prior included would always favor k=0 trivially)
        sel_obj_t = (l_gr + cfg.w_anchor * l_anchor).detach()
        # sync only at log points (float() forces a GPU sync = the slowness)
        if it % cfg.log_every == 0 or it == cfg.iters - 1:
            cur = float(sel_obj_t)
            if cfg.verbose >= 2:
                print("    %s k=%+d it=%4d | gr=%.4f anchor=%.4f "
                      "smooth=%.5f prior=%.4f | sel_obj=%.4f"
                      % (tag, k, it, float(l_gr), float(l_anchor),
                         float(l_smooth), float(l_prior), cur))
            # early stop when the objective is flat across log points
            if prev_check is not None and abs(prev_check - cur) < 1e-4:
                flat_checks += 1
                if flat_checks >= cfg.patience_checks:
                    if cfg.verbose >= 2:
                        print("    %s k=%+d early stop at it=%d" % (tag, k, it))
                    break
            else:
                flat_checks = 0
            prev_check = cur
    return warp, float(sel_obj_t)


def fit_well(cfg: FitConfig, md, gr, tvt_input, tw_tvt, tw_gr,
             well_id: str = "?"):
    """Full per-well fit with multi-start. Returns dict with predictions.

    md, gr, tvt_input: full-well arrays (anchor = tvt_input finite).
    Only GR + TVT_input are used (inference-safe).
    """
    md_t = _to_tensor(md)
    gr_t = _to_tensor(gr)
    tvin = _to_tensor(tvt_input)
    anchor_mask = torch.isfinite(tvin)
    eval_mask = ~anchor_mask
    if int(eval_mask.sum()) == 0 or int(anchor_mask.sum()) < 8:
        return None
    tw_tvt_t = _to_tensor(tw_tvt)
    tw_gr_t = _to_tensor(tw_gr)
    tw_ok = torch.isfinite(tw_tvt_t) & torch.isfinite(tw_gr_t)
    if int(tw_ok.sum()) < 16:
        return None
    reader = TypewellReader(tw_tvt_t[tw_ok], tw_gr_t[tw_ok])

    c_end, slope0 = anchor_extrapolation(md_t, tvin, anchor_mask)
    delta = cfg.delta_repeat or estimate_repeat_delta(tw_tvt, tw_gr)

    # anchor tail (last 25% of anchor MDs) anchors level continuity
    md_a = md_t[anchor_mask]
    tv_a = tvin[anchor_mask]
    gr_a = gr_t[anchor_mask]
    q = torch.quantile(md_a, 0.75)
    tail = md_a >= q
    md_at, tv_at, gr_at = md_a[tail], tv_a[tail], gr_a[tail]

    # fit domain covers anchor tail + eval so the warp is continuous across PS
    # (md_fit and gr_fit MUST stay the same length: they are sorted/masked
    # with shared indices below; the single stride at the end applies to both)
    md_fit = torch.cat([md_at, md_t[eval_mask]])
    gr_fit = torch.cat([gr_at, gr_t[eval_mask]])
    # anchor-loss tensors: stride once, same rate as the fit domain
    if cfg.md_stride > 1:
        md_at = md_at[:: cfg.md_stride]
        tv_at = tv_at[:: cfg.md_stride]
    order = torch.argsort(md_fit)
    md_fit, gr_fit = md_fit[order], gr_fit[order]
    # drop rows without usable GR (NaN GR is common on some intervals)
    finite = torch.isfinite(gr_fit)
    md_fit, gr_fit = md_fit[finite], gr_fit[finite]
    # subsample for speed (GR rows are ~1-2 ft apart; stride keeps signal)
    if cfg.md_stride > 1:
        md_fit = md_fit[:: cfg.md_stride]
        gr_fit = gr_fit[:: cfg.md_stride]
    if md_fit.numel() < 32:
        return None
    boundary_md = float(md_at.max())

    if cfg.verbose >= 1:
        print("  well %s | anchor n=%d eval n=%d | c_end=%.2f slope0=%.4f "
              "delta=%.2f | starts k=-%d..%d"
              % (well_id, int(anchor_mask.sum()), int(eval_mask.sum()),
                 c_end, slope0, delta, cfg.k_starts, cfg.k_starts))
    results = []
    for k in range(-cfg.k_starts, cfg.k_starts + 1):
        warp, obj = fit_one_start(cfg, md_fit, gr_fit, reader, md_at, tv_at,
                                  boundary_md=boundary_md, c_boundary=c_end,
                                  slope0=slope0, k=k, delta=delta,
                                  tag=well_id)
        if cfg.verbose >= 1:
            print("  well %s | start k=%+d done: sel_obj=%.4f"
                  % (well_id, k, obj))
        results.append((obj, k, warp))
    results.sort(key=lambda r: r[0])
    best_obj, best_k, best_warp = results[0]
    # k=0 guard: a nonzero repeat hypothesis must beat the k=0 basin by a
    # clear margin, otherwise keep k=0 (easy-harm protection).
    obj_k0 = None
    for o, k, w in results:
        if k == 0:
            obj_k0, warp_k0 = o, w
            break
    guard_fired = False
    if best_k != 0 and obj_k0 is not None and best_obj > cfg.k0_margin * obj_k0:
        best_obj, best_k, best_warp = obj_k0, 0, warp_k0
        guard_fired = True
    if cfg.verbose >= 1:
        ranking = " ".join("k=%+d:%.4f" % (k, o)
                           for o, k, _ in sorted(results, key=lambda r: r[1]))
        print("  well %s | %s | chosen k=%+d%s"
              % (well_id, ranking, best_k,
                 " (k0-guard)" if guard_fired else ""))

    with torch.no_grad():
        dev = torch.device(cfg.device)
        tvt_pred_eval = best_warp(md_t[eval_mask].to(dev)).cpu()

    return {
        "eval_mask": anchor_mask.logical_not(),
        "md_eval": md_t[eval_mask],
        "tvt_pred_eval": tvt_pred_eval,
        "best_k": int(best_k),
        "best_obj": float(best_obj),
        "delta": float(delta),
        "c_end": float(c_end),
        "slope0": float(slope0),
        "all_starts": [(float(o), int(k)) for o, k, _ in results],
    }
