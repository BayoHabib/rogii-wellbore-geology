#!/usr/bin/env python3
"""Direct Typewell reading from corrected GR_h.

This is deliberately not a learned Typewell reader. It scores every
horizontal sample against the Typewell GR curve using raw or corrected GR, then
decodes pointwise expected/argmax TVT. Optional anchor corridors test whether
the corrected signal becomes useful once impossible remote Typewell branches
are removed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_grcorr_typewell_similarity import (  # noqa: E402
    argmax_tvt,
    dense_similarity,
    expected_tvt,
    interp_typewell,
    rmse,
    softmax_rows,
)
from experiments.train_grh_signal_reconstruction import finite_fill, robust_center_scale, robust_z_with  # noqa: E402


def smooth1d_np(x: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if win <= 1:
        return x
    k = np.ones(int(win), dtype=np.float32) / float(win)
    pad = int(win) // 2
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), k, mode="valid").astype(np.float32)


def fold_val_wells(npz_dir: Path, n_folds: int, fold: int) -> list[str]:
    wells = sorted(p.stem for p in npz_dir.glob("*.npz"))
    return [w for i, w in enumerate(wells) if i % int(n_folds) == int(fold)]


def load_case(raw_dir: Path, corr_dir: Path, well_id: str) -> dict:
    with np.load(raw_dir / f"{well_id}.npz", allow_pickle=False) as z:
        out = {k: np.asarray(z[k]) for k in z.files}
    with np.load(corr_dir / f"{well_id}.npz", allow_pickle=False) as z:
        out["h_GR_corrected_z"] = np.asarray(z["h_GR_corrected_z"], dtype=np.float32)
        if "h_GR_raw_typewell_z" in z.files:
            out["h_GR_raw_typewell_z"] = np.asarray(z["h_GR_raw_typewell_z"], dtype=np.float32)
    return out


def anchor_curve(d: dict) -> np.ndarray:
    if "h_TVT_input" in d:
        inp = np.asarray(d["h_TVT_input"], dtype=np.float32)
    elif "h_TVT_INPUT" in d:
        inp = np.asarray(d["h_TVT_INPUT"], dtype=np.float32)
    else:
        inp = np.full_like(np.asarray(d["h_TVT"], dtype=np.float32), np.nan)
    ok = np.isfinite(inp)
    if ok.any():
        last = float(inp[np.flatnonzero(ok)[-1]])
        return np.full_like(inp, last, dtype=np.float32)
    tvt = np.asarray(d["h_TVT"], dtype=np.float32)
    return np.full_like(tvt, np.nanmedian(tvt), dtype=np.float32)


def eval_mask(d: dict) -> np.ndarray:
    tvt = np.asarray(d["h_TVT"], dtype=np.float32)
    gr = np.asarray(d["h_GR"], dtype=np.float32)
    if "h_TVT_input" in d:
        inp = np.asarray(d["h_TVT_input"], dtype=np.float32)
        m = np.isfinite(tvt) & np.isfinite(gr) & ~np.isfinite(inp)
        if m.any():
            return m
    return np.isfinite(tvt) & np.isfinite(gr)


def decode_signal(
    signal: np.ndarray,
    t_gr: np.ndarray,
    t_tvt: np.ndarray,
    temp: float,
    smooth_win: int,
    anchor: np.ndarray | None = None,
    corridor_ft: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score = dense_similarity(signal, t_gr, smooth_win)
    if anchor is not None and corridor_ft is not None and np.isfinite(corridor_ft):
        allowed = np.abs(t_tvt[None, :] - anchor[:, None]) <= float(corridor_ft)
        score = np.where(allowed, score, -1.0e9).astype(np.float32)
    prob = softmax_rows(score, temp)
    exp = expected_tvt(prob, t_tvt)
    arg = argmax_tvt(score, t_tvt)
    return exp, arg, score


def downsample_case(d: dict, h_max_points: int, t_max_points: int) -> dict:
    out = dict(d)
    h_len = len(np.asarray(d["h_TVT"]))
    t_len = len(np.asarray(d["t_TVT"]))
    h_idx = np.linspace(0, h_len - 1, min(int(h_max_points), h_len)).round().astype(int)
    t_idx = np.linspace(0, t_len - 1, min(int(t_max_points), t_len)).round().astype(int)
    for key, val in list(out.items()):
        arr = np.asarray(val)
        if arr.ndim == 1 and arr.shape[0] == h_len:
            out[key] = arr[h_idx]
        elif arr.ndim == 1 and arr.shape[0] == t_len:
            out[key] = arr[t_idx]
    return out


def summarize_one(
    d: dict,
    temperature: float,
    smooth_win: int,
    corridor_values: list[float | None],
) -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    h_tvt = np.asarray(d["h_TVT"], dtype=np.float32)
    h_gr = finite_fill(np.asarray(d["h_GR"], dtype=np.float32))
    t_tvt = np.asarray(d["t_TVT"], dtype=np.float32)
    t_gr = finite_fill(np.asarray(d["t_GR"], dtype=np.float32))
    t_center, t_scale = robust_center_scale(t_gr)
    t_gr_z = robust_z_with(t_gr, t_center, t_scale)
    raw = d.get("h_GR_raw_typewell_z", robust_z_with(h_gr, t_center, t_scale)).astype(np.float32)
    corr = np.asarray(d["h_GR_corrected_z"], dtype=np.float32)
    target = interp_typewell(h_tvt, t_tvt, t_gr_z)
    anchor = anchor_curve(d)
    mask = eval_mask(d)

    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    row: dict[str, float | str | int] = {"well_id": str(d.get("well_id", "")), "n_eval": int(mask.sum())}
    row["anchor_rmse"] = rmse(anchor, h_tvt, mask)
    row["gr_raw_rmse"] = rmse(raw, target, mask)
    row["gr_corr_rmse"] = rmse(corr, target, mask)
    for corridor in corridor_values:
        tag = "full" if corridor is None else f"c{int(corridor)}"
        for name, signal in [("raw", raw), ("corr", corr)]:
            exp, arg, score = decode_signal(signal, t_gr_z, t_tvt, temperature, smooth_win, anchor, corridor)
            results[f"{name}_{tag}"] = (exp, arg, score)
            row[f"{name}_{tag}_exp_rmse"] = rmse(exp, h_tvt, mask)
            row[f"{name}_{tag}_arg_rmse"] = rmse(arg, h_tvt, mask)
    return row, results


def plot_case(out_path: Path, well_id: str, d: dict, results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], row: dict) -> None:
    md = np.asarray(d["h_MD"], dtype=np.float32) if "h_MD" in d else np.arange(len(d["h_TVT"]), dtype=np.float32)
    tvt = np.asarray(d["h_TVT"], dtype=np.float32)
    anchor = anchor_curve(d)
    mask = eval_mask(d)
    h_gr = finite_fill(np.asarray(d["h_GR"], dtype=np.float32))
    t_gr = finite_fill(np.asarray(d["t_GR"], dtype=np.float32))
    t_center, t_scale = robust_center_scale(t_gr)
    raw = d.get("h_GR_raw_typewell_z", robust_z_with(h_gr, t_center, t_scale)).astype(np.float32)
    corr = np.asarray(d["h_GR_corrected_z"], dtype=np.float32)

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, raw, color="0.55", lw=0.8, label="raw GR_h in typewell scale")
    axes[0].plot(md, corr, color="tab:red", lw=0.8, label="GR_h_corr")
    axes[0].legend(loc="upper right")
    axes[0].set_title(
        f"{well_id} | anchor={row['anchor_rmse']:.2f} "
        f"corr_c75={row.get('corr_c75_exp_rmse', np.nan):.2f} corr_full={row.get('corr_full_exp_rmse', np.nan):.2f}"
    )
    axes[0].set_ylabel("GR z")

    axes[1].plot(md, tvt, color="black", lw=1.1, label="true")
    axes[1].plot(md, anchor, color="tab:green", lw=0.9, label="anchor")
    for key, color in [("corr_full", "tab:red"), ("corr_c75", "tab:blue"), ("corr_c150", "tab:purple")]:
        if key in results:
            axes[1].plot(md, results[key][0], color=color, lw=0.85, label=f"{key} expected")
    axes[1].fill_between(md, np.nanmin(tvt), np.nanmax(tvt), where=mask, color="tab:orange", alpha=0.08)
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="upper right", ncol=2)

    for ax, key in zip(axes[2:], ["corr_full", "corr_c75"]):
        if key not in results:
            continue
        exp, arg, _ = results[key]
        ax.plot(md, exp - tvt, color="tab:red", lw=0.85, label=f"{key} expected error")
        ax.plot(md, arg - tvt, color="tab:gray", lw=0.65, alpha=0.7, label=f"{key} argmax error")
        ax.axhline(0, color="black", lw=0.7)
        ax.set_ylabel("error ft")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("MD")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=145)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/npz/rogii/train")
    ap.add_argument("--corr-dir", default="outputs/grh_corrected_npz/all_from_grcorr_fold0")
    ap.add_argument("--out-dir", default="outputs/grcorr_direct_typewell_reader")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.18)
    ap.add_argument("--smooth-win", type=int, default=7)
    ap.add_argument("--corridors", default="75,150,300")
    ap.add_argument("--h-max-points", type=int, default=620)
    ap.add_argument("--t-max-points", type=int, default=780)
    ap.add_argument("--max-figures", type=int, default=16)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    corr_dir = Path(args.corr_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    corridors: list[float | None] = [None]
    corridors.extend(float(x) for x in args.corridors.split(",") if x.strip())

    rows = []
    saved = []
    for well_id in fold_val_wells(raw_dir, args.n_folds, args.fold):
        d = load_case(raw_dir, corr_dir, well_id)
        d["well_id"] = well_id
        d = downsample_case(d, args.h_max_points, args.t_max_points)
        row, res = summarize_one(d, args.temperature, args.smooth_win, corridors)
        row["well_id"] = well_id
        rows.append(row)
        saved.append((well_id, d, res, row))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "direct_reader_metrics.csv", index=False)
    summary = {}
    for col in df.columns:
        if col.endswith("_rmse"):
            summary[col + "_mean"] = float(df[col].mean())
            summary[col + "_median"] = float(df[col].median())
            if col != "anchor_rmse":
                summary[col + "_win_vs_anchor"] = float((df[col] < df["anchor_rmse"]).mean())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot strongest gains, strongest failures, and high-anchor-error cases.
    plot_ids: list[int] = []
    score_col = "corr_c75_exp_rmse" if "corr_c75_exp_rmse" in df.columns else "corr_full_exp_rmse"
    gain = df["anchor_rmse"] - df[score_col]
    for idxs in [
        gain.sort_values(ascending=False).head(args.max_figures // 3).index,
        gain.sort_values(ascending=True).head(args.max_figures // 3).index,
        df["anchor_rmse"].sort_values(ascending=False).head(args.max_figures).index,
    ]:
        for i in idxs:
            if int(i) not in plot_ids:
                plot_ids.append(int(i))
            if len(plot_ids) >= args.max_figures:
                break
        if len(plot_ids) >= args.max_figures:
            break
    for rank, i in enumerate(plot_ids, 1):
        well_id, d, res, row = saved[i]
        plot_case(fig_dir / f"{rank:02d}_{well_id}_direct_reader.png", well_id, d, res, row)

    print(json.dumps(summary, indent=2))
    print(f"wrote={out_dir}")


if __name__ == "__main__":
    main()
