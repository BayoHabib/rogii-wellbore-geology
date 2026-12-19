#!/usr/bin/env python3
"""U-Net 2D raw Step 1: build MD x TVT-state tensors without hand features.

Intent:
  - No squeeze emission.
  - No precomputed GR similarity.
  - No Vsh/event/peak/trough channels.
  - No dip-prior channel.

The CNN receives raw, comparable planes:
  c0 horizontal GR(MD), broadcast across TVT states.
  c1 typewell GR(TVT_state), broadcast across MD rows.
  c2 MD distance from anchor, broadcast across TVT states.
  c3 Z distance from anchor, broadcast across TVT states.
  c4 TVT-state distance from anchor, broadcast across MD rows.
  c5 horizontal GR observed mask, broadcast across TVT states.

The target remains the supervised TVT heatmap for train wells. Baseline arrays
such as dip_tvt are saved only for evaluation, not as input channels.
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

RAW_CHANNEL_NAMES = [
    "horizontal_gr_z_broadcast",
    "typewell_gr_z_broadcast",
    "md_from_anchor",
    "z_from_anchor",
    "state_from_anchor",
    "horizontal_gr_observed_mask",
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


def interp_nan_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros_like(y, dtype=np.float32)
    if ok.sum() == 1:
        return np.full_like(y, float(y[ok][0]), dtype=np.float32)
    return np.interp(x, x[ok], y[ok]).astype(np.float32)


def gaussian_rows(states: np.ndarray, center: np.ndarray | float, sigma: float) -> np.ndarray:
    """Unnormalized Gaussian rows over TVT states.

    The training CE normalizes each row. Keeping this unnormalized here lets us
    add weak auxiliary modes without changing the loader contract.
    """
    sigma = max(float(sigma), 1e-6)
    center_arr = np.asarray(center, dtype=float)
    if center_arr.ndim == 0:
        center_arr = np.full(1, float(center_arr), dtype=float)
    return np.exp(-0.5 * ((states[None, :] - center_arr[:, None]) / sigma) ** 2)


def build_target(
    states: np.ndarray,
    true_tvt: np.ndarray,
    anchor_tvt: float,
    dip_tvt: np.ndarray,
    md_eval: np.ndarray,
    anchor_md: float,
    a: argparse.Namespace,
) -> np.ndarray:
    """Build the supervised heatmap.

    Modes:
    - gaussian: one Gaussian centered on true TVT.
    - gaussian_mixture: true TVT Gaussian plus weak auxiliary mass around
      anchor and/or dip. This encodes controlled ambiguity without exposing
      those priors as input channels.
    """
    target = gaussian_rows(states, true_tvt, a.target_sigma)
    if a.target_mode != "gaussian_mixture":
        return target.astype(np.float16)

    dist_md = np.abs(md_eval - anchor_md)
    if a.target_anchor_weight > 0:
        if a.target_anchor_decay_ft > 0:
            anchor_w = a.target_anchor_weight * np.exp(-0.5 * (dist_md / a.target_anchor_decay_ft) ** 2)
        else:
            anchor_w = np.full_like(dist_md, a.target_anchor_weight, dtype=float)
        target += anchor_w[:, None] * gaussian_rows(states, anchor_tvt, a.target_anchor_sigma)

    if a.target_dip_weight > 0:
        if a.target_dip_decay_ft > 0:
            dip_w = a.target_dip_weight * np.exp(-0.5 * (dist_md / a.target_dip_decay_ft) ** 2)
        else:
            dip_w = np.full_like(dist_md, a.target_dip_weight, dtype=float)
        target += dip_w[:, None] * gaussian_rows(states, dip_tvt, a.target_dip_sigma)

    return target.astype(np.float16)


def build_well_tensors(well: str, a: argparse.Namespace) -> dict | None:
    hfp = os.path.join(a.data_dir, f"{well}__horizontal_well.csv")
    tfp = os.path.join(a.data_dir, f"{well}__typewell.csv")
    if not (os.path.exists(hfp) and os.path.exists(tfp)):
        return None
    h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
    tw = pd.read_csv(tfp).dropna(subset=["TVT", "GR"]).sort_values("TVT").reset_index(drop=True)
    required_h = {"MD", "GR", "TVT_input", "TVT", "Z"}
    if not required_h.issubset(h.columns) or len(tw) < 50:
        return None

    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    gr_h_raw = h["GR"].to_numpy(float)
    tvt_true_all = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt_true_all)
    if visible.sum() < 40 or eval_mask.sum() < 100:
        return None

    anchor_idx = int(np.where(visible)[0][-1])
    eval_idx = np.where(eval_mask & (np.arange(len(h)) > anchor_idx))[0][:: max(1, a.stride)]
    if len(eval_idx) < 50:
        return None

    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].to_numpy(float)
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_md = float(md[anchor_idx])
    anchor_z = float(z[anchor_idx])

    lo = max(float(np.nanmin(tw_tvt)), anchor_tvt - a.state_half_width)
    hi = min(float(np.nanmax(tw_tvt)), anchor_tvt + a.state_half_width)
    states = np.arange(lo, hi + 1e-9, a.state_step, dtype=float)
    if len(states) < 40:
        return None

    md_eval = md[eval_idx]
    z_eval = z[eval_idx]
    true_tvt = tvt_true_all[eval_idx]
    observed_gr_mask = np.isfinite(gr_h_raw[eval_idx]).astype(np.float32)
    gr_h_filled = interp_nan_1d(md, gr_h_raw)[eval_idx]
    gr_t_state = np.interp(states, tw_tvt, tw_gr).astype(np.float32)

    # One robust GR scale per well keeps both logs comparable without building
    # an explicit similarity or alignment feature.
    gr_med, gr_scale = robust_center_scale(np.concatenate([gr_h_filled[np.isfinite(gr_h_filled)], gr_t_state]))
    h_gr_z = ((gr_h_filled - gr_med) / gr_scale).astype(np.float32)
    t_gr_z = ((gr_t_state - gr_med) / gr_scale).astype(np.float32)

    N, K = len(eval_idx), len(states)
    c0 = h_gr_z[:, None] * np.ones((1, K), dtype=np.float32)
    c1 = np.ones((N, 1), dtype=np.float32) * t_gr_z[None, :]
    c2 = np.clip((md_eval - anchor_md) / a.md_scale, -5.0, 5.0)[:, None] * np.ones((1, K), dtype=np.float32)
    c3 = np.clip((z_eval - anchor_z) / a.z_scale, -5.0, 5.0)[:, None] * np.ones((1, K), dtype=np.float32)
    c4 = np.clip((states - anchor_tvt) / a.state_half_width, -2.0, 2.0)[None, :] * np.ones((N, 1), dtype=np.float32)
    c5 = observed_gr_mask[:, None] * np.ones((1, K), dtype=np.float32)
    channels = np.stack([c0, c1, c2, c3, c4, c5]).astype(np.float16)

    tail = visible & (md >= anchor_md - 500.0)
    if tail.sum() < 5:
        tail = visible
    rate_a = float(np.polyfit(md[tail] - anchor_md, (tvt_input + z)[tail], 1)[0])
    dip_tvt = anchor_tvt + rate_a * (md_eval - anchor_md) - (z_eval - anchor_z)

    target = build_target(states, true_tvt, anchor_tvt, dip_tvt, md_eval, anchor_md, a)
    in_grid = (true_tvt >= states[0]) & (true_tvt <= states[-1])

    return {
        "well": well,
        "channels": channels,
        "target": target,
        "states": states.astype(np.float32),
        "md_eval": md_eval.astype(np.float32),
        "true_tvt": true_tvt.astype(np.float32),
        "dip_tvt": dip_tvt.astype(np.float32),
        "anchor_tvt": float(anchor_tvt),
        "anchor_md": float(anchor_md),
        "target_mode": str(a.target_mode),
        "target_sigma": float(a.target_sigma),
        "target_anchor_weight": float(a.target_anchor_weight),
        "target_anchor_sigma": float(a.target_anchor_sigma),
        "target_anchor_decay_ft": float(a.target_anchor_decay_ft),
        "target_dip_weight": float(a.target_dip_weight),
        "target_dip_sigma": float(a.target_dip_sigma),
        "target_dip_decay_ft": float(a.target_dip_decay_ft),
        "frac_true_in_grid": float(np.mean(in_grid)),
        "n_rows": int(N),
        "n_states": int(K),
        "n_channels": int(channels.shape[0]),
        "channel_names": np.asarray(RAW_CHANNEL_NAMES),
    }


def qc_plot(d: dict, out_dir: Path) -> Path:
    ext = [d["md_eval"][0], d["md_eval"][-1], d["states"][0], d["states"][-1]]
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True, sharey=True)
    specs = [
        (0, "horizontal GR z, broadcast", "viridis"),
        (1, "typewell GR z, broadcast", "viridis"),
        (4, "TVT state from anchor", "coolwarm"),
    ]
    for ax, (ci, title, cmap) in zip(axes[:3], specs):
        ax.imshow(d["channels"][ci].astype(float).T, aspect="auto", origin="lower", extent=ext, cmap=cmap)
        ax.plot(d["md_eval"], d["true_tvt"], color="red", lw=1.2, label="TVT true")
        ax.plot(d["md_eval"], d["dip_tvt"], color="cyan", lw=0.9, ls="--", label="dip metric only")
        ax.set_ylabel("TVT")
        ax.set_title(f"{d['well']}: {title}")
        ax.legend(loc="upper right", fontsize=8)
    axes[3].imshow(d["target"].astype(float).T, aspect="auto", origin="lower", extent=ext, cmap="gray")
    axes[3].plot(d["md_eval"], d["true_tvt"], color="red", lw=1.0)
    axes[3].set_title("supervised target heatmap")
    axes[3].set_xlabel("MD")
    axes[3].set_ylabel("TVT")
    fig.tight_layout()
    out = out_dir / f"{d['well']}_raw_qc.png"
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
                channels=d["channels"],
                target=d["target"],
                states=d["states"],
                md_eval=d["md_eval"],
                true_tvt=d["true_tvt"],
                dip_tvt=d["dip_tvt"],
                anchor_tvt=d["anchor_tvt"],
                anchor_md=d["anchor_md"],
                target_mode=d["target_mode"],
                target_sigma=d["target_sigma"],
                target_anchor_weight=d["target_anchor_weight"],
                target_anchor_sigma=d["target_anchor_sigma"],
                target_anchor_decay_ft=d["target_anchor_decay_ft"],
                target_dip_weight=d["target_dip_weight"],
                target_dip_sigma=d["target_dip_sigma"],
                target_dip_decay_ft=d["target_dip_decay_ft"],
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
                "target_mode",
                "target_sigma",
                "target_anchor_weight",
                "target_anchor_sigma",
                "target_anchor_decay_ft",
                "target_dip_weight",
                "target_dip_sigma",
                "target_dip_decay_ft",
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
    ap.add_argument("--out-dir", default="outputs/unet2d_raw_step1")
    ap.add_argument("--wells", default="543198e8,0a57a29c,00bbac68")
    ap.add_argument("--extra-random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--state-half-width", type=float, default=90.0)
    ap.add_argument("--state-step", type=float, default=1.0)
    ap.add_argument("--target-sigma", type=float, default=3.0)
    ap.add_argument("--target-mode", default="gaussian", choices=["gaussian", "gaussian_mixture"])
    ap.add_argument("--target-anchor-weight", type=float, default=0.0)
    ap.add_argument("--target-anchor-sigma", type=float, default=3.0)
    ap.add_argument("--target-anchor-decay-ft", type=float, default=500.0)
    ap.add_argument("--target-dip-weight", type=float, default=0.0)
    ap.add_argument("--target-dip-sigma", type=float, default=3.0)
    ap.add_argument("--target-dip-decay-ft", type=float, default=0.0)
    ap.add_argument("--md-scale", type=float, default=5000.0)
    ap.add_argument("--z-scale", type=float, default=250.0)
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
        for w in rng.choice(all_wells, size=min(len(all_wells), args.extra_random * 3), replace=False):
            if w not in wells:
                wells.append(str(w))
            if len(wells) >= args.extra_random:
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
    print(f"errors: {len(errors)} -> {out_dir}")


if __name__ == "__main__":
    main()
