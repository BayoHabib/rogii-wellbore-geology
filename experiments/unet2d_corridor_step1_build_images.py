#!/usr/bin/env python3
"""Build U-Net 2D corridor images in local geological coordinates.

Unlike the older absolute MD x TVT grid builders, this script builds each image
around a row-dependent reference trajectory:

    state_tvt(md, delta) = reference_tvt(md) + delta

The vertical image axis is therefore local residual TVT, not absolute TVT. This
keeps the supervised path near the center when the reference is reasonable,
while still letting the U-Net learn corrections from GR and derivative context.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"

CHANNEL_NAMES = [
    "horizontal_gr_z",
    "typewell_gr_z_at_state",
    "gr_compatibility",
    "horizontal_dgr_z",
    "typewell_dgr_z_at_state",
    "dgr_compatibility",
    "delta_state_norm",
    "reference_tvt_norm",
    "state_valid_mask",
    "horizontal_vsh_z",
    "typewell_vsh_z_at_state",
    "vsh_compatibility",
    "md_distance_from_anchor_norm",
]


def robust_center_scale(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return med, scale


def robust_z(x: np.ndarray) -> np.ndarray:
    med, scale = robust_center_scale(x)
    return ((np.asarray(x, dtype=float) - med) / scale).astype(np.float32)


def smooth1d(x: np.ndarray, win: int = 5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=np.float32)
    filled = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    win = max(1, int(win) | 1)
    if win <= 1:
        return filled.astype(np.float32)
    pad = win // 2
    k = np.ones(win, dtype=float) / float(win)
    return np.convolve(np.pad(filled, (pad, pad), mode="edge"), k, mode="valid")[: len(x)].astype(np.float32)


def finite_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    ok = np.isfinite(xp) & np.isfinite(fp)
    out = np.full_like(x, fill, dtype=np.float32)
    if ok.sum() == 0:
        return out
    if ok.sum() == 1:
        out[np.isfinite(x)] = float(fp[ok][0])
        return out
    out[np.isfinite(x)] = np.interp(x[np.isfinite(x)], xp[ok], fp[ok], left=fill, right=fill)
    return out


def gaussian_rows(delta_states: np.ndarray, center_delta: np.ndarray, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-6)
    return np.exp(-0.5 * ((delta_states[None, :] - center_delta[:, None]) / sigma) ** 2)


def clean_channel(x: np.ndarray) -> np.ndarray:
    """Return finite float32 channel values; invalid cells are carried by mask."""
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def reference_tvt_curve(
    mode: str,
    md: np.ndarray,
    z: np.ndarray,
    tvt_input: np.ndarray,
    anchor_idx: int,
    eval_idx: np.ndarray,
) -> np.ndarray:
    anchor_md = float(md[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_z = float(z[anchor_idx])
    visible = np.isfinite(tvt_input)
    if mode == "anchor":
        return np.full(len(eval_idx), anchor_tvt, dtype=np.float32)
    if mode == "visible_linear":
        return np.interp(md[eval_idx], md[visible], tvt_input[visible]).astype(np.float32)
    if mode != "dip":
        raise ValueError(f"unknown reference_mode={mode}")
    tail = visible & (md >= anchor_md - 500.0)
    if tail.sum() < 5:
        tail = visible
    rate_a = float(np.polyfit(md[tail] - anchor_md, (tvt_input + z)[tail], 1)[0])
    return (anchor_tvt + rate_a * (md[eval_idx] - anchor_md) - (z[eval_idx] - anchor_z)).astype(np.float32)


def build_well_tensors(well: str, a: argparse.Namespace) -> dict | None:
    hfp = os.path.join(a.data_dir, f"{well}__horizontal_well.csv")
    tfp = os.path.join(a.data_dir, f"{well}__typewell.csv")
    if not (os.path.exists(hfp) and os.path.exists(tfp)):
        return None
    h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
    tw = pd.read_csv(tfp).dropna(subset=["TVT", "GR"]).sort_values("TVT").reset_index(drop=True)
    if not {"MD", "GR", "TVT_input", "TVT", "Z"}.issubset(h.columns) or len(tw) < 50:
        return None

    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    h_gr = smooth1d(h["GR"].to_numpy(float), a.smooth_win)
    true_tvt_all = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(true_tvt_all)
    if visible.sum() < 40 or eval_mask.sum() < 100:
        return None
    anchor_idx = int(np.where(visible)[0][-1])
    eval_idx = np.where(eval_mask & (np.arange(len(h)) > anchor_idx))[0][:: max(1, a.stride)]
    if len(eval_idx) < 50:
        return None

    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = smooth1d(tw["GR"].to_numpy(float), a.smooth_win)
    tw_dgr = np.gradient(tw_gr, tw_tvt)
    h_dgr = np.gradient(h_gr, md)
    gr_med, gr_scale = robust_center_scale(np.concatenate([h_gr[np.isfinite(h_gr)], tw_gr[np.isfinite(tw_gr)]]))
    dgr_med, dgr_scale = robust_center_scale(np.concatenate([h_dgr[np.isfinite(h_dgr)], tw_dgr[np.isfinite(tw_dgr)]]))

    ref_tvt = reference_tvt_curve(a.reference_mode, md, z, tvt_input, anchor_idx, eval_idx)
    delta_states = np.arange(-a.delta_half_width, a.delta_half_width + 1e-9, a.delta_step, dtype=np.float32)
    state_tvt = ref_tvt[:, None].astype(np.float32) + delta_states[None, :]
    valid = (state_tvt >= float(np.nanmin(tw_tvt))) & (state_tvt <= float(np.nanmax(tw_tvt)))

    h_gr_z = ((h_gr[eval_idx] - gr_med) / gr_scale).astype(np.float32)
    h_dgr_z = ((h_dgr[eval_idx] - dgr_med) / dgr_scale).astype(np.float32)
    t_gr_z = ((finite_interp(state_tvt.reshape(-1), tw_tvt, tw_gr).reshape(state_tvt.shape) - gr_med) / gr_scale).astype(np.float32)
    t_dgr_z = ((finite_interp(state_tvt.reshape(-1), tw_tvt, tw_dgr).reshape(state_tvt.shape) - dgr_med) / dgr_scale).astype(np.float32)

    near = np.isfinite(tw_gr)
    clean = float(np.nanquantile(tw_gr[near], a.vsh_clean_q))
    shale = float(np.nanquantile(tw_gr[near], a.vsh_shale_q))
    if not np.isfinite(clean) or not np.isfinite(shale) or shale <= clean + 1e-6:
        clean, shale = float(np.nanmin(tw_gr[near])), float(np.nanmax(tw_gr[near]))
    shale = max(shale, clean + 1.0)
    h_vsh = (h_gr[eval_idx] - clean) / (shale - clean)
    t_vsh = (tw_gr - clean) / (shale - clean)
    t_vsh_state = finite_interp(state_tvt.reshape(-1), tw_tvt, t_vsh).reshape(state_tvt.shape)

    n, k = state_tvt.shape
    h_gr_ch = h_gr_z[:, None] * np.ones((1, k), dtype=np.float32)
    h_dgr_ch = h_dgr_z[:, None] * np.ones((1, k), dtype=np.float32)
    h_vsh_ch = robust_z(h_vsh)[:, None] * np.ones((1, k), dtype=np.float32)
    delta_ch = (delta_states / max(float(a.delta_half_width), 1e-6))[None, :] * np.ones((n, 1), dtype=np.float32)
    ref_ch = robust_z(ref_tvt)[:, None] * np.ones((1, k), dtype=np.float32)
    md_distance_ch = ((md[eval_idx] - md[anchor_idx]) / 5000.0).astype(np.float32)[:, None] * np.ones(
        (1, k), dtype=np.float32
    )
    gr_compat = -np.abs(h_gr_ch - t_gr_z)
    dgr_compat = -np.abs(h_dgr_ch - t_dgr_z)
    vsh_compat = -np.abs(h_vsh[:, None] - t_vsh_state)

    channels = np.stack(
        [
            clean_channel(h_gr_ch),
            clean_channel(t_gr_z),
            clean_channel(robust_z(gr_compat)),
            clean_channel(h_dgr_ch),
            clean_channel(t_dgr_z),
            clean_channel(robust_z(dgr_compat)),
            clean_channel(delta_ch),
            clean_channel(ref_ch),
            clean_channel(valid.astype(np.float32)),
            clean_channel(h_vsh_ch),
            clean_channel(robust_z(t_vsh_state)),
            clean_channel(robust_z(vsh_compat)),
            clean_channel(md_distance_ch),
        ]
    ).astype(np.float16)

    true_tvt = true_tvt_all[eval_idx].astype(np.float32)
    true_delta = true_tvt - ref_tvt
    target = clean_channel(gaussian_rows(delta_states, true_delta, a.target_sigma)).astype(np.float16)
    in_corridor = (true_delta >= delta_states[0]) & (true_delta <= delta_states[-1])
    return {
        "well": well,
        "channels": channels,
        "target": target,
        "delta_states": delta_states.astype(np.float32),
        "states": delta_states.astype(np.float32),
        "state_tvt": state_tvt.astype(np.float32),
        "reference_tvt": ref_tvt.astype(np.float32),
        "md_eval": md[eval_idx].astype(np.float32),
        "true_tvt": true_tvt,
        "true_delta": true_delta.astype(np.float32),
        "dip_tvt": ref_tvt.astype(np.float32),
        "anchor_tvt": float(tvt_input[anchor_idx]),
        "anchor_md": float(md[anchor_idx]),
        "reference_mode": str(a.reference_mode),
        "frac_true_in_corridor": float(np.mean(in_corridor)),
        "frac_true_in_grid": float(np.mean(in_corridor)),
        "n_rows": int(n),
        "n_states": int(k),
        "n_channels": int(channels.shape[0]),
        "channel_names": np.asarray(CHANNEL_NAMES),
    }


def qc_plot(d: dict, out_dir: Path) -> None:
    ext = [d["md_eval"][0], d["md_eval"][-1], d["delta_states"][0], d["delta_states"][-1]]
    true_delta = d["true_delta"]
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True, sharey=True)
    specs = [
        (2, "GR compatibility in corridor", "magma"),
        (5, "dGR compatibility in corridor", "viridis"),
        (11, "Vsh compatibility in corridor", "magma"),
        (-1, "target heatmap", "gray"),
    ]
    for ax, (ci, title, cmap) in zip(axes, specs):
        img = d["target"].astype(float) if ci < 0 else d["channels"][ci].astype(float)
        ax.imshow(img.T, aspect="auto", origin="lower", extent=ext, cmap=cmap)
        ax.plot(d["md_eval"], true_delta, color="cyan", lw=1.2, label="true residual")
        ax.axhline(0.0, color="white", lw=0.8, ls="--", alpha=0.8)
        ax.set_ylabel("TVT residual")
        ax.set_title(f"{d['well']}: {title}")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("MD")
    fig.tight_layout()
    fig.savefig(out_dir / f"{d['well']}_corridor_qc.png", dpi=130)
    plt.close(fig)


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
                channels=d["channels"],
                target=d["target"],
                states=d["states"],
                delta_states=d["delta_states"],
                state_tvt=d["state_tvt"],
                reference_tvt=d["reference_tvt"],
                md_eval=d["md_eval"],
                true_tvt=d["true_tvt"],
                true_delta=d["true_delta"],
                dip_tvt=d["dip_tvt"],
                anchor_tvt=d["anchor_tvt"],
                anchor_md=d["anchor_md"],
                reference_mode=d["reference_mode"],
                channel_names=d["channel_names"],
            )
        if a_dict.get("qc", True):
            qc_plot(d, out_dir)
        meta = {
            k: d[k]
            for k in [
                "well",
                "anchor_tvt",
                "anchor_md",
                "reference_mode",
                "frac_true_in_corridor",
                "frac_true_in_grid",
                "n_rows",
                "n_states",
                "n_channels",
            ]
        }
        return well, meta, None
    except Exception:
        return well, None, traceback.format_exc()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/unet2d_corridor_step1")
    ap.add_argument("--wells", default="543198e8,0a57a29c,00bbac68")
    ap.add_argument("--extra-random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--reference-mode", choices=["dip", "anchor", "visible_linear"], default="dip")
    ap.add_argument("--delta-half-width", type=float, default=80.0)
    ap.add_argument("--delta-step", type=float, default=1.0)
    ap.add_argument("--target-sigma", type=float, default=3.0)
    ap.add_argument("--smooth-win", type=int, default=5)
    ap.add_argument("--vsh-clean-q", type=float, default=0.05)
    ap.add_argument("--vsh-shale-q", type=float, default=0.95)
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--no-npz", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.wells.strip().lower() == "all":
        wells = sorted(os.path.basename(f).split("__")[0] for f in os.listdir(args.data_dir) if f.endswith("__horizontal_well.csv"))
        args.extra_random = 0
    else:
        wells = [w.strip() for w in args.wells.split(",") if w.strip()]
    if args.extra_random > 0:
        all_wells = sorted(os.path.basename(f).split("__")[0] for f in os.listdir(args.data_dir) if f.endswith("__horizontal_well.csv"))
        rng = np.random.default_rng(args.seed)
        target_n = len(wells) + args.extra_random
        for w in rng.choice(all_wells, size=min(len(all_wells), args.extra_random * 4), replace=False):
            if w not in wells:
                wells.append(str(w))
            if len(wells) >= target_n:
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
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(df.to_string(index=False) if len(df) else "no wells built")


if __name__ == "__main__":
    main()
