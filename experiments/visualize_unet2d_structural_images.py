#!/usr/bin/env python3
"""Visual QC for U-Net 2D images in structural S=TVT+Z coordinates.

This is a pre-training diagnostic.  It builds MD x delta_S images, not raw
MD x TVT grids.  For row i and structural residual state dS:

    S_state(i, dS) = S_ref(i) + dS
    TVT_candidate(i, dS) = S_state(i, dS) - Z(i)

The Typewell GR is sampled at TVT_candidate.  The supervised path is:

    dS_true(i) = TVT_true(i) + Z(i) - S_ref(i)

If the image is well posed, the true dS path should lie on interpretable GR /
derivative compatibility ridges in the corridor.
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

from run_structural_kriging_oof import DATA_DEFAULT, anchored_tail_dip_rate, finite_tail_indices, rmse


CHANNEL_NAMES = [
    "horizontal_gr_z",
    "typewell_gr_z_at_structural_state",
    "gr_compatibility",
    "horizontal_dgr_z",
    "typewell_dgr_z_at_structural_state",
    "dgr_compatibility",
    "delta_s_norm",
    "reference_s_norm",
    "state_valid_mask",
    "md_distance_from_anchor_norm",
    "z_relative_norm",
    "dip_minus_hold_s_norm",
    "horizontal_raw_minus_corrected_gr_z",
    "synthetic_reference_gr_z",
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


def smooth1d(x: np.ndarray, win: int = 7) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=np.float32)
    filled = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    win = max(1, int(win) | 1)
    if win <= 1:
        return filled.astype(np.float32)
    pad = win // 2
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(np.pad(filled, (pad, pad), mode="edge"), kernel, mode="valid")[: len(x)].astype(np.float32)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.full_like(x_new, fill, dtype=np.float32)
    if ok.sum() < 2:
        return out
    order = np.argsort(x[ok])
    xp = x[ok][order]
    fp = y[ok][order]
    m = np.isfinite(x_new)
    out[m] = np.interp(x_new[m], xp, fp, left=fill, right=fill)
    return out


def clean_channel(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def affine_correct_with_moments(source: np.ndarray, reference: np.ndarray, robust: bool = True) -> tuple[np.ndarray, dict[str, float]]:
    """Return corrected source with reference location/scale.

    The article's horizontal GR correction equalizes the horizontal GR
    distribution to a synthetic projected GR distribution.  This implementation
    uses median/MAD by default to avoid having a few shale spikes dominate the
    correction.
    """
    source = np.asarray(source, dtype=float)
    reference = np.asarray(reference, dtype=float)
    ok = np.isfinite(source) & np.isfinite(reference)
    if ok.sum() < 8:
        return source.astype(np.float32), {
            "gr_correction_offset": 0.0,
            "gr_correction_gain": 1.0,
            "gr_correction_n": float(ok.sum()),
            "gr_correction_rmse_before": float("nan"),
            "gr_correction_rmse_after": float("nan"),
        }
    if robust:
        s_loc, s_scale = robust_center_scale(source[ok])
        r_loc, r_scale = robust_center_scale(reference[ok])
    else:
        s_loc = float(np.nanmean(source[ok]))
        s_scale = float(np.nanstd(source[ok]))
        r_loc = float(np.nanmean(reference[ok]))
        r_scale = float(np.nanstd(reference[ok]))
    if not np.isfinite(s_scale) or s_scale < 1e-6:
        s_scale = 1.0
    if not np.isfinite(r_scale) or r_scale < 1e-6:
        r_scale = 1.0
    gain = r_scale / s_scale
    offset = r_loc - gain * s_loc
    corrected = offset + gain * source
    before = source[ok] - reference[ok]
    after = corrected[ok] - reference[ok]
    return corrected.astype(np.float32), {
        "gr_correction_offset": float(offset),
        "gr_correction_gain": float(gain),
        "gr_correction_n": float(ok.sum()),
        "gr_correction_rmse_before": rmse(before),
        "gr_correction_rmse_after": rmse(after),
    }


def structural_reference(
    mode: str,
    md: np.ndarray,
    z: np.ndarray,
    tvt_input: np.ndarray,
    anchor_idx: int,
    obs_idx: np.ndarray,
    eval_idx: np.ndarray,
    blend_ft: float,
    blend_power: float,
) -> tuple[np.ndarray, dict[str, float]]:
    anchor_md = float(md[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_s = anchor_tvt + anchor_z
    rate_s = anchored_tail_dip_rate(md, z, tvt_input, obs_idx, anchor_md)
    dt = md[eval_idx] - anchor_md
    hold_s = anchor_tvt + z[eval_idx]
    dip_s = anchor_s + rate_s * dt
    if mode == "hold_s":
        return hold_s.astype(np.float32), {"anchor_s": anchor_s, "rate_s": rate_s}
    if mode == "dip_s":
        return dip_s.astype(np.float32), {"anchor_s": anchor_s, "rate_s": rate_s}
    if mode != "blend_s":
        raise ValueError(f"unknown reference_mode={mode!r}")
    w = np.exp(-np.power(np.maximum(dt, 0.0) / max(float(blend_ft), 1e-6), max(float(blend_power), 1e-6)))
    ref = hold_s + w * (dip_s - hold_s)
    return ref.astype(np.float32), {"anchor_s": anchor_s, "rate_s": rate_s}


def assign_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    err = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    if len(err) < 8:
        return "short"
    if rmse(err) <= 12.0:
        return "anchor_safe"
    centered = err - np.nanmedian(err)
    sign_changes = int(np.sum(np.diff(np.signbit(centered[np.isfinite(centered)])) != 0))
    amp = float(np.nanpercentile(err, 95) - np.nanpercentile(err, 5))
    if sign_changes >= 3 and amp >= 35.0:
        return "strong_oscillation"
    n = max(5, len(err) // 5)
    delta = float(np.nanmedian(err[-n:]) - np.nanmedian(err[:n]))
    if delta >= 20.0:
        return "drift_up"
    if delta <= -20.0:
        return "drift_down"
    return "mixed"


def build_structural_image(well: str, a: argparse.Namespace) -> dict | None:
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
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    h_gr_raw = smooth1d(h["GR"].to_numpy(float), a.smooth_win)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < 40 or eval_mask.sum() < 100:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))[:: max(1, int(a.stride))]
    if len(eval_idx) < 50:
        return None
    obs_idx = finite_tail_indices(md, visible, anchor_idx, a.tail_ft, a.max_visible)
    if len(obs_idx) < 8:
        return None

    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = smooth1d(tw["GR"].to_numpy(float), a.smooth_win)
    ref_s, ref_info = structural_reference(
        a.reference_mode,
        md,
        z,
        tvt_input,
        anchor_idx,
        obs_idx,
        eval_idx,
        a.blend_ft,
        a.blend_power,
    )
    ref_s_full, _ = structural_reference(
        a.reference_mode,
        md,
        z,
        tvt_input,
        anchor_idx,
        obs_idx,
        np.arange(len(md)),
        a.blend_ft,
        a.blend_power,
    )
    reference_tvt_full = ref_s_full - z
    reference_gr_full = finite_interp(reference_tvt_full, tw_tvt, tw_gr)
    visible_gr_syn = finite_interp(tvt_input, tw_tvt, tw_gr)
    correction_meta: dict[str, float]
    if a.gr_correction == "none":
        h_gr = h_gr_raw.astype(np.float32)
        correction_meta = {
            "gr_correction_offset": 0.0,
            "gr_correction_gain": 1.0,
            "gr_correction_n": 0.0,
            "gr_correction_rmse_before": float("nan"),
            "gr_correction_rmse_after": float("nan"),
        }
    elif a.gr_correction == "visible_robust":
        h_gr, correction_meta = affine_correct_with_moments(h_gr_raw, visible_gr_syn, robust=True)
    elif a.gr_correction == "visible_std":
        h_gr, correction_meta = affine_correct_with_moments(h_gr_raw, visible_gr_syn, robust=False)
    elif a.gr_correction == "reference_robust":
        h_gr, correction_meta = affine_correct_with_moments(h_gr_raw, reference_gr_full, robust=True)
    elif a.gr_correction == "reference_std":
        h_gr, correction_meta = affine_correct_with_moments(h_gr_raw, reference_gr_full, robust=False)
    else:
        raise ValueError(f"unknown gr_correction={a.gr_correction!r}")

    h_dgr = np.gradient(h_gr, md)
    tw_dgr = np.gradient(tw_gr, tw_tvt)
    gr_med, gr_scale = robust_center_scale(np.concatenate([h_gr[np.isfinite(h_gr)], tw_gr[np.isfinite(tw_gr)]]))
    dgr_med, dgr_scale = robust_center_scale(np.concatenate([h_dgr[np.isfinite(h_dgr)], tw_dgr[np.isfinite(tw_dgr)]]))
    delta_s = np.arange(-a.delta_s_half_width, a.delta_s_half_width + 1e-9, a.delta_s_step, dtype=np.float32)
    state_s = ref_s[:, None] + delta_s[None, :]
    candidate_tvt = state_s - z[eval_idx, None]
    valid = (candidate_tvt >= np.nanmin(tw_tvt)) & (candidate_tvt <= np.nanmax(tw_tvt))

    h_gr_z = ((h_gr[eval_idx] - gr_med) / gr_scale).astype(np.float32)
    h_dgr_z = ((h_dgr[eval_idx] - dgr_med) / dgr_scale).astype(np.float32)
    t_gr = finite_interp(candidate_tvt.reshape(-1), tw_tvt, tw_gr).reshape(candidate_tvt.shape)
    t_dgr = finite_interp(candidate_tvt.reshape(-1), tw_tvt, tw_dgr).reshape(candidate_tvt.shape)
    t_gr_z = ((t_gr - gr_med) / gr_scale).astype(np.float32)
    t_dgr_z = ((t_dgr - dgr_med) / dgr_scale).astype(np.float32)

    n, k = candidate_tvt.shape
    h_gr_ch = h_gr_z[:, None] * np.ones((1, k), dtype=np.float32)
    h_dgr_ch = h_dgr_z[:, None] * np.ones((1, k), dtype=np.float32)
    delta_ch = (delta_s / max(float(a.delta_s_half_width), 1e-6))[None, :] * np.ones((n, 1), dtype=np.float32)
    ref_ch = robust_z(ref_s)[:, None] * np.ones((1, k), dtype=np.float32)
    dist_ch = ((md[eval_idx] - md[anchor_idx]) / 5000.0).astype(np.float32)[:, None] * np.ones(
        (1, k), dtype=np.float32
    )
    z_ch = ((z[eval_idx] - z[anchor_idx]) / 1000.0).astype(np.float32)[:, None] * np.ones((1, k), dtype=np.float32)
    dip_s = ref_info["anchor_s"] + ref_info["rate_s"] * (md[eval_idx] - md[anchor_idx])
    hold_s = float(tvt_input[anchor_idx]) + z[eval_idx]
    dip_hold_ch = ((dip_s - hold_s) / 100.0).astype(np.float32)[:, None] * np.ones((1, k), dtype=np.float32)
    raw_corr_delta = ((h_gr_raw[eval_idx] - h_gr[eval_idx]) / max(gr_scale, 1e-6)).astype(np.float32)
    raw_corr_delta_ch = raw_corr_delta[:, None] * np.ones((1, k), dtype=np.float32)
    reference_gr_z = ((reference_gr_full[eval_idx] - gr_med) / max(gr_scale, 1e-6)).astype(np.float32)
    reference_gr_ch = reference_gr_z[:, None] * np.ones((1, k), dtype=np.float32)
    gr_compat = -np.abs(h_gr_ch - t_gr_z)
    dgr_compat = -np.abs(h_dgr_ch - t_dgr_z)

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
            clean_channel(dist_ch),
            clean_channel(z_ch),
            clean_channel(dip_hold_ch),
            clean_channel(raw_corr_delta_ch),
            clean_channel(reference_gr_ch),
        ]
    ).astype(np.float16)
    true_s = tvt[eval_idx] + z[eval_idx]
    true_delta_s = true_s - ref_s
    in_corridor = (true_delta_s >= delta_s[0]) & (true_delta_s <= delta_s[-1])
    regime = assign_regime(tvt[eval_idx], float(tvt_input[anchor_idx]))
    return {
        "well": well,
        "regime": regime,
        "reference_mode": str(a.reference_mode),
        "channels": channels,
        "channel_names": np.asarray(CHANNEL_NAMES),
        "md_eval": md[eval_idx].astype(np.float32),
        "z_eval": z[eval_idx].astype(np.float32),
        "true_tvt": tvt[eval_idx].astype(np.float32),
        "true_s": true_s.astype(np.float32),
        "reference_s": ref_s.astype(np.float32),
        "true_delta_s": true_delta_s.astype(np.float32),
        "delta_s": delta_s.astype(np.float32),
        "candidate_tvt": candidate_tvt.astype(np.float32),
        "anchor_tvt": float(tvt_input[anchor_idx]),
        "anchor_md": float(md[anchor_idx]),
        "anchor_s": float(ref_info["anchor_s"]),
        "rate_s": float(ref_info["rate_s"]),
        "gr_correction": str(a.gr_correction),
        **correction_meta,
        "frac_true_in_corridor": float(np.mean(in_corridor)),
        "delta_s_rmse": rmse(true_delta_s),
        "n_rows": int(n),
        "n_states": int(k),
    }


def plot_structural_qc(d: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = [float(d["md_eval"][0]), float(d["md_eval"][-1]), float(d["delta_s"][0]), float(d["delta_s"][-1])]
    specs = [
        (2, "GR compatibility sampled through TVT=S-Z", "magma"),
        (5, "dGR compatibility sampled through TVT=S-Z", "viridis"),
        (1, "Typewell GR at structural state", "coolwarm"),
        (13, "synthetic projected GR reference", "coolwarm"),
    ]
    fig, axes = plt.subplots(5, 1, figsize=(15, 14), sharex=True)
    for ax, (ci, title, cmap) in zip(axes[:4], specs):
        img = d["channels"][ci].astype(float)
        ax.imshow(img.T, aspect="auto", origin="lower", extent=ext, cmap=cmap)
        ax.plot(d["md_eval"], d["true_delta_s"], color="cyan", lw=1.2, label="true delta_S")
        ax.axhline(0.0, color="white", lw=0.8, ls="--", alpha=0.85)
        ax.set_ylabel("delta_S")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
    axes[4].plot(d["md_eval"], d["true_tvt"], color="black", lw=1.2, label="true TVT")
    axes[4].plot(d["md_eval"], d["reference_s"] - d["z_eval"], color="#4c78a8", lw=1.0, label="reference TVT")
    axes[4].set_ylabel("TVT")
    axes[4].set_xlabel("MD")
    axes[4].legend(ncol=2, fontsize=8)
    fig.suptitle(
        f"{d['well']} | {d['regime']} | ref={d['reference_mode']} | "
        f"GRcorr={d['gr_correction']} gain={d['gr_correction_gain']:.2f} | "
        f"in_corridor={100*d['frac_true_in_corridor']:.1f}% | deltaS_rmse={d['delta_s_rmse']:.2f}",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{d['regime']}__{d['well']}__{d['reference_mode']}.png", dpi=145)
    plt.close(fig)


def select_wells(data_dir: Path, a: argparse.Namespace) -> list[str]:
    all_wells = sorted(p.name.replace("__horizontal_well.csv", "") for p in data_dir.glob("*__horizontal_well.csv"))
    if a.wells.strip().lower() != "auto":
        return [w.strip() for w in a.wells.split(",") if w.strip()]
    rng = np.random.default_rng(a.seed)
    pool = list(rng.choice(all_wells, size=min(len(all_wells), max(a.scan_wells, a.n_examples * 10)), replace=False))
    built = []
    counts: dict[str, int] = {}
    for well in pool:
        d = build_structural_image(well, a)
        if d is None:
            continue
        r = d["regime"]
        if counts.get(r, 0) >= a.per_regime:
            continue
        counts[r] = counts.get(r, 0) + 1
        built.append(well)
        if len(built) >= a.n_examples:
            break
    return built


def _one(well: str, a_dict: dict, out_dir_s: str, save_npz: bool):
    try:
        a = argparse.Namespace(**a_dict)
        d = build_structural_image(well, a)
        if d is None:
            return well, None, None
        out_dir = Path(out_dir_s)
        plot_structural_qc(d, out_dir / "figures")
        if save_npz:
            np.savez_compressed(
                out_dir / f"{d['well']}__{d['reference_mode']}.npz",
                channels=d["channels"],
                channel_names=d["channel_names"],
                md_eval=d["md_eval"],
                z_eval=d["z_eval"],
                true_tvt=d["true_tvt"],
                true_s=d["true_s"],
                reference_s=d["reference_s"],
                true_delta_s=d["true_delta_s"],
                delta_s=d["delta_s"],
                candidate_tvt=d["candidate_tvt"],
                anchor_tvt=d["anchor_tvt"],
                anchor_md=d["anchor_md"],
                anchor_s=d["anchor_s"],
                rate_s=d["rate_s"],
            )
        meta = {
            k: d[k]
            for k in [
                "well",
                "regime",
                "reference_mode",
                "gr_correction",
                "gr_correction_gain",
                "gr_correction_offset",
                "gr_correction_n",
                "gr_correction_rmse_before",
                "gr_correction_rmse_after",
                "frac_true_in_corridor",
                "delta_s_rmse",
                "n_rows",
                "n_states",
            ]
        }
        return well, meta, None
    except Exception:
        return well, None, traceback.format_exc()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/unet2d_structural_visual_qc")
    ap.add_argument("--wells", default="auto", help="comma-separated well ids, or auto")
    ap.add_argument("--reference-mode", choices=["hold_s", "dip_s", "blend_s"], default="blend_s")
    ap.add_argument(
        "--gr-correction",
        choices=["none", "visible_robust", "visible_std", "reference_robust", "reference_std"],
        default="visible_robust",
        help=(
            "Normalize horizontal GR to a synthetic projected Typewell GR before image construction. "
            "visible_* fits only where TVT_input is available; reference_* fits against S_ref projection."
        ),
    )
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--tail-ft", type=float, default=800.0)
    ap.add_argument("--max-visible", type=int, default=256)
    ap.add_argument("--blend-ft", type=float, default=1200.0)
    ap.add_argument("--blend-power", type=float, default=1.0)
    ap.add_argument("--delta-s-half-width", type=float, default=100.0)
    ap.add_argument("--delta-s-step", type=float, default=1.0)
    ap.add_argument("--smooth-win", type=int, default=7)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scan-wells", type=int, default=240)
    ap.add_argument("--n-examples", type=int, default=18)
    ap.add_argument("--per-regime", type=int, default=4)
    ap.add_argument("--no-npz", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = select_wells(Path(args.data_dir), args)
    (out_dir / "selected_wells.json").write_text(json.dumps(wells, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")
    metas = []
    errors = {}
    a_dict = vars(args)
    with ProcessPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(_one, w, a_dict, str(out_dir), not args.no_npz): w for w in wells}
        for fut in as_completed(futs):
            w, meta, err = fut.result()
            if err:
                errors[w] = err
            elif meta is not None:
                metas.append(meta)
    df = pd.DataFrame(metas).sort_values(["regime", "well"]) if metas else pd.DataFrame()
    df.to_csv(out_dir / "meta.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if len(df):
        lines = [
            f"# Structural U-Net 2D Visual QC",
            "",
            f"- reference_mode: `{args.reference_mode}`",
            f"- gr_correction: `{args.gr_correction}`",
            f"- examples: {len(df)}",
            f"- mean corridor coverage: {df['frac_true_in_corridor'].mean():.3f}",
            f"- median delta_S RMSE around reference: {df['delta_s_rmse'].median():.2f}",
            f"- median GR correction gain: {df['gr_correction_gain'].median():.3f}",
            "",
            "## Regimes",
            "",
            df.groupby("regime")[["frac_true_in_corridor", "delta_s_rmse"]].agg(["count", "mean", "median"]).round(3).to_string(),
        ]
        (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(df.to_string(index=False))
    else:
        print("no wells built")


if __name__ == "__main__":
    main()
