#!/usr/bin/env python3
"""U-Net 2D — Step 1: build per-well (MD x TVT-state) tensors + visual QC.

Formulation: the well is an image.
  X axis = eval MD rows (stride), Y axis = TVT state grid (anchor +- half_width).
  Input channels:
    c0  squeeze emission (windowed corr, compressed via known Z)   [-1, 1]
    c1  pointwise GR similarity: -|ghc - phi(state)| z-scored per well
    c2  dip prior: Gaussian bump around the A-linear dip extrapolation
    c3  MD distance from anchor (broadcast, /5000, clipped 0..2)
  Target:
    heatmap = exp(-0.5*((state - TVT_true)/sigma)^2), sigma=3 ft (train wells)

Outputs per well: <well>.npz (channels float16 [4,N,K], target float16 [N,K],
states, md_eval) + <well>_qc.png overlaying the true path on c0/c1.

Stop criterion for step 1: on the QC images the true path must be visually
plausible in the channels (emission ridge / similarity valley near the path).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v29_squeeze_topk_selector import build_emission, smooth5, zscore_rows  # noqa: E402

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"

BASE_CHANNEL_NAMES = [
    "squeeze_emission",
    "pointwise_gr_similarity",
    "dip_prior_bump",
    "md_distance_from_anchor",
]

EVENT_CHANNEL_NAMES = [
    "h_vsh_z_broadcast",
    "h_dvsh_z_broadcast",
    "vsh_peak_mask",
    "vsh_trough_mask",
    "vsh_event_amp_z",
    "state_anchor_offset",
    "typewell_vsh_z",
    "vsh_compatibility",
    "state_minus_dip",
]


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return ((x - med) / scale).astype(np.float32)


def local_turning_points(md: np.ndarray, y: np.ndarray, min_sep_ft: float) -> list[tuple[int, str]]:
    md = np.asarray(md, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return []
    dy = np.diff(y)
    s = np.sign(dy)
    for i in range(1, len(s)):
        if s[i] == 0:
            s[i] = s[i - 1]
    rows: list[tuple[int, str]] = []
    for i in range(1, len(s)):
        if s[i - 1] > 0 and s[i] < 0:
            rows.append((i, "peak"))
        elif s[i - 1] < 0 and s[i] > 0:
            rows.append((i, "trough"))
    if not rows:
        return rows
    kept: list[tuple[int, str]] = []
    for idx, typ in rows:
        if not kept or float(md[idx] - md[kept[-1][0]]) >= float(min_sep_ft):
            kept.append((idx, typ))
            continue
        last_idx, last_typ = kept[-1]
        if typ == last_typ:
            better = y[idx] > y[last_idx] if typ == "peak" else y[idx] < y[last_idx]
            if better:
                kept[-1] = (idx, typ)
    return kept


def event_feature_vectors(md_eval: np.ndarray, vsh_eval: np.ndarray, min_sep_ft: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    peaks = np.zeros(len(md_eval), dtype=np.float32)
    troughs = np.zeros(len(md_eval), dtype=np.float32)
    amp = np.zeros(len(md_eval), dtype=np.float32)
    events = local_turning_points(md_eval, vsh_eval, min_sep_ft)
    for pos, (idx, typ) in enumerate(events):
        if typ == "peak":
            peaks[idx] = 1.0
        elif typ == "trough":
            troughs[idx] = 1.0
        vals = []
        if pos > 0:
            vals.append(abs(float(vsh_eval[idx] - vsh_eval[events[pos - 1][0]])))
        if pos + 1 < len(events):
            vals.append(abs(float(vsh_eval[idx] - vsh_eval[events[pos + 1][0]])))
        amp[idx] = max(vals) if vals else 0.0
    return peaks, troughs, amp


def build_well_tensors(well: str, a: argparse.Namespace) -> dict | None:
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
    tail = vis & (md >= amd - 500.0)
    if tail.sum() < 5:
        tail = vis
    rate_A = float(np.polyfit(md[tail] - amd, (ti + Zc)[tail], 1)[0])
    rate_T = float(np.polyfit(md[tail] - amd, ti[tail], 1)[0])

    lo = max(float(np.nanmin(tw_tvt)), anchor_tvt - a.state_half_width)
    hi = min(float(np.nanmax(tw_tvt)), anchor_tvt + a.state_half_width)
    states = np.arange(lo, hi + 1e-9, a.state_step, dtype=float)
    if len(states) < 40:
        return None
    N, K = len(eval_idx), len(states)
    md_eval = md[eval_idx]
    Z_eval = Zc[eval_idx]
    true_tvt = y[eval_idx]

    # c0: squeeze emission
    offsets = np.linspace(-a.win_ft / 2.0, a.win_ft / 2.0, a.win_n, dtype=float)
    c0 = build_emission(md, ghc, Zc, tw_tvt, tw_gr, states, eval_idx, offsets, rate_T)

    # c1: pointwise similarity -|ghc - phi(state)|, z-scored per well
    phi_states = np.interp(states, tw_tvt, tw_gr)                    # [K]
    diff = -np.abs(ghc[eval_idx][:, None] - phi_states[None, :])     # [N, K]
    mu, sd = float(np.mean(diff)), float(np.std(diff) + 1e-6)
    c1 = (diff - mu) / sd

    # c2: dip prior bump
    dip_tvt = anchor_tvt + rate_A * (md_eval - amd) - (Z_eval - Zc[p])
    c2 = np.exp(-0.5 * ((states[None, :] - dip_tvt[:, None]) / a.dip_sigma) ** 2)

    # c3: distance from anchor
    c3 = np.clip((md_eval - amd) / 5000.0, 0.0, 2.0)[:, None] * np.ones((1, K))

    channels_list = [c0, c1, c2, c3]
    channel_names = list(BASE_CHANNEL_NAMES)

    if a.event_features:
        near = (tw_tvt >= anchor_tvt - a.vsh_ref_half_width) & (tw_tvt <= anchor_tvt + a.vsh_ref_half_width)
        if int(near.sum()) < 20:
            near = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
        vals = tw_gr[near]
        clean = float(np.nanquantile(vals, a.vsh_clean_q))
        shale = float(np.nanquantile(vals, a.vsh_shale_q))
        if not np.isfinite(clean) or not np.isfinite(shale) or shale <= clean + 1e-6:
            clean = float(np.nanmin(vals))
            shale = float(np.nanmax(vals))
        if shale <= clean + 1e-6:
            shale = clean + 1.0

        h_vsh = (ghc - clean) / max(shale - clean, 1e-6)
        t_vsh = (tw_gr - clean) / max(shale - clean, 1e-6)
        h_vsh_eval = h_vsh[eval_idx]
        t_vsh_states = np.interp(states, tw_tvt, t_vsh)
        h_dvsh = np.gradient(smooth5(h_vsh), md)[eval_idx]
        peak_mask, trough_mask, event_amp = event_feature_vectors(md_eval, smooth5(h_vsh_eval), a.vsh_event_min_sep_ft)

        h_vsh_z = robust_z(h_vsh_eval)[:, None] * np.ones((1, K), dtype=np.float32)
        h_dvsh_z = robust_z(h_dvsh)[:, None] * np.ones((1, K), dtype=np.float32)
        peak_ch = peak_mask[:, None] * np.ones((1, K), dtype=np.float32)
        trough_ch = trough_mask[:, None] * np.ones((1, K), dtype=np.float32)
        amp_ch = robust_z(event_amp)[:, None] * np.ones((1, K), dtype=np.float32)
        state_anchor = ((states - anchor_tvt) / max(a.state_half_width, 1e-6))[None, :] * np.ones((N, 1), dtype=np.float32)
        t_vsh_z = np.ones((N, 1), dtype=np.float32) * robust_z(t_vsh_states)[None, :]
        vsh_compat = -np.abs(h_vsh_eval[:, None] - t_vsh_states[None, :])
        vsh_compat = ((vsh_compat - float(np.nanmean(vsh_compat))) / max(float(np.nanstd(vsh_compat)), 1e-6)).astype(np.float32)
        state_minus_dip = ((states[None, :] - dip_tvt[:, None]) / max(a.state_half_width, 1e-6)).astype(np.float32)

        channels_list.extend(
            [h_vsh_z, h_dvsh_z, peak_ch, trough_ch, amp_ch, state_anchor, t_vsh_z, vsh_compat, state_minus_dip]
        )
        channel_names.extend(EVENT_CHANNEL_NAMES)

    channels = np.stack(channels_list).astype(np.float16)         # [C, N, K]
    target = np.exp(-0.5 * ((states[None, :] - true_tvt[:, None]) / a.target_sigma) ** 2).astype(np.float16)
    in_grid = (true_tvt >= states[0]) & (true_tvt <= states[-1])

    return {
        "well": well,
        "channels": channels,
        "target": target,
        "states": states.astype(np.float32),
        "md_eval": md_eval.astype(np.float32),
        "true_tvt": true_tvt.astype(np.float32),
        "dip_tvt": dip_tvt.astype(np.float32),
        "anchor_tvt": anchor_tvt,
        "anchor_md": amd,
        "frac_true_in_grid": float(np.mean(in_grid)),
        "n_rows": int(N),
        "n_states": int(K),
        "n_channels": int(channels.shape[0]),
        "channel_names": np.asarray(channel_names),
    }


def qc_plot(d: dict, out_dir: Path) -> Path:
    ext = [d["md_eval"][0], d["md_eval"][-1], d["states"][0], d["states"][-1]]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, sharey=True)
    for ax, ci, title, cmap in [
        (axes[0], 0, "c0 squeeze emission", "viridis"),
        (axes[1], 1, "c1 pointwise similarity", "magma"),
    ]:
        img = d["channels"][ci].astype(float).T
        ax.imshow(img, aspect="auto", origin="lower", extent=ext, cmap=cmap)
        ax.plot(d["md_eval"], d["true_tvt"], color="red", lw=1.2, label="TVT true")
        ax.plot(d["md_eval"], d["dip_tvt"], color="cyan", lw=0.9, ls="--", label="dip extrap")
        ax.set_ylabel("TVT")
        ax.set_title(f"{d['well']}: {title}")
        ax.legend(loc="upper right", fontsize=8)
    ax = axes[2]
    ax.imshow(d["target"].astype(float).T, aspect="auto", origin="lower", extent=ext, cmap="gray")
    ax.plot(d["md_eval"], d["dip_tvt"], color="cyan", lw=0.9, ls="--")
    ax.set_title("target heatmap")
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT")
    fig.tight_layout()
    out = out_dir / f"{d['well']}_qc.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _one(well: str, a_dict: dict, out_dir_s: str, save_npz: bool):
    try:
        a = argparse.Namespace(**a_dict)
        d = build_well_tensors(well, a)
        if d is None:
            return well, None, None
        out_dir = Path(out_dir_s)
        if save_npz:
            np.savez_compressed(
                out_dir / f"{d['well']}.npz",
                channels=d["channels"], target=d["target"], states=d["states"],
                md_eval=d["md_eval"], true_tvt=d["true_tvt"], dip_tvt=d["dip_tvt"],
                anchor_tvt=d["anchor_tvt"], anchor_md=d["anchor_md"],
                channel_names=d["channel_names"],
            )
        qc = qc_plot(d, out_dir) if a_dict.get("qc", True) else None
        meta = {k: d[k] for k in ["well", "anchor_tvt", "anchor_md", "frac_true_in_grid", "n_rows", "n_states", "n_channels"]}
        return well, meta, None
    except Exception:
        return well, None, traceback.format_exc()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/unet2d_step1")
    ap.add_argument("--wells", default="283269ac,ff8bb73a,543198e8")
    ap.add_argument("--extra-random", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--state-half-width", type=float, default=90.0)
    ap.add_argument("--state-step", type=float, default=1.0)
    ap.add_argument("--win-ft", type=float, default=60.0)
    ap.add_argument("--win-n", type=int, default=31)
    ap.add_argument("--dip-sigma", type=float, default=20.0)
    ap.add_argument("--target-sigma", type=float, default=3.0)
    ap.add_argument("--event-features", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vsh-ref-half-width", type=float, default=80.0)
    ap.add_argument("--vsh-clean-q", type=float, default=0.05)
    ap.add_argument("--vsh-shale-q", type=float, default=0.95)
    ap.add_argument("--vsh-event-min-sep-ft", type=float, default=5.0)
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--no-npz", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.wells.strip().lower() == "all":
        wells = sorted(os.path.basename(f).split("__")[0]
                       for f in os.listdir(args.data_dir) if f.endswith("__horizontal_well.csv"))
        args.extra_random = 0
    else:
        wells = [w.strip() for w in args.wells.split(",") if w.strip()]
    if args.extra_random > 0:
        all_wells = sorted(os.path.basename(f).split("__")[0]
                           for f in os.listdir(args.data_dir) if f.endswith("__horizontal_well.csv"))
        rng = np.random.default_rng(args.seed)
        for w in rng.choice(all_wells, size=args.extra_random * 3, replace=False):
            if w not in wells:
                wells.append(str(w))
            if len(wells) >= len([x for x in args.wells.split(",") if x.strip()]) + args.extra_random:
                break

    a_dict = {**vars(args), "qc": not args.no_qc}
    metas, errors = [], {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_one, w, a_dict, str(out_dir), not args.no_npz): w for w in wells}
        for fut in as_completed(futs):
            w, meta, err = fut.result()
            if err:
                errors[w] = err
            elif meta is not None:
                metas.append(meta)

    df = pd.DataFrame(metas)
    df.to_csv(out_dir / "meta.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(df.to_string(index=False) if len(df) else "no wells built")
    print(f"errors: {len(errors)}  ->  {out_dir}")


if __name__ == "__main__":
    main()
