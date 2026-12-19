#!/usr/bin/env python3
"""Audit intra-well context around the first anchor rupture.

This script tests a stronger version of the anchor-context hypothesis than a
pointwise/windowwise motif lookup:

    - The known anchor interval defines a within-well GR context.
    - The eval interval is scanned sequentially.
    - The first sustained departure from anchor is treated as a rupture.
    - We measure how GR motif compatibility, persistence, and local texture
      change before and after that rupture.

The goal is not to predict TVT yet.  The goal is to quantify whether the
information needed to distinguish anchor-safe regimes from departure regimes is
available inside the same well.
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
sys.path.insert(0, str(ROOT / "runpod_stage_hiformer"))
from train_hiformer_gr_typewell_oof import list_wells, load_well  # noqa: E402


def interp_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    idx = np.arange(len(x))
    m = np.isfinite(x)
    if int(m.sum()) == 0:
        return np.zeros_like(x)
    if int(m.sum()) == 1:
        return np.full_like(x, float(x[m][0]))
    return np.interp(idx, idx[m], x[m])


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    scale = scale if np.isfinite(scale) and scale > 1e-9 else 1.0
    return (x - med) / scale


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y[m] - yhat[m]) ** 2)))


def window_vector(x: np.ndarray, center: int, radius: int) -> np.ndarray | None:
    lo = center - radius
    hi = center + radius + 1
    if lo < 0 or hi > len(x):
        return None
    v = np.asarray(x[lo:hi], dtype=np.float64)
    if not np.isfinite(v).all():
        return None
    v = v - float(v.mean())
    sd = float(v.std())
    if sd < 1e-8:
        return None
    return v / sd


def build_anchor_refs(gr_z: np.ndarray, known_mask: np.ndarray, radius: int, stride: int, max_refs: int) -> np.ndarray:
    refs: list[np.ndarray] = []
    for c in np.flatnonzero(known_mask)[:: max(1, stride)]:
        v = window_vector(gr_z, int(c), radius)
        if v is not None:
            refs.append(v)
    if not refs:
        return np.zeros((0, 2 * radius + 1), dtype=np.float32)
    arr = np.stack(refs).astype(np.float32)
    if len(arr) > max_refs:
        idx = np.linspace(0, len(arr) - 1, max_refs).astype(int)
        arr = arr[idx]
    return arr


def max_anchor_corr_series(gr_z: np.ndarray, centers: np.ndarray, refs: np.ndarray, radius: int) -> np.ndarray:
    out = np.full(len(centers), np.nan, dtype=np.float32)
    if len(refs) == 0:
        return out
    denom = float(2 * radius + 1)
    for i, c in enumerate(centers):
        v = window_vector(gr_z, int(c), radius)
        if v is None:
            continue
        out[i] = float(np.max(refs @ v.astype(np.float32) / denom))
    return out


def adjacent_window_corr(gr_z: np.ndarray, centers: np.ndarray, radius: int) -> np.ndarray:
    out = np.full(len(centers), np.nan, dtype=np.float32)
    prev: np.ndarray | None = None
    for i, c in enumerate(centers):
        cur = window_vector(gr_z, int(c), radius)
        if cur is not None and prev is not None:
            out[i] = float(np.dot(prev, cur) / len(cur))
        if cur is not None:
            prev = cur
    return out


def rolling_feature(x: np.ndarray, radius: int, mode: str) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=np.float64))
    win = 2 * radius + 1
    minp = max(3, radius // 2)
    if mode == "std":
        return s.rolling(win, center=True, min_periods=minp).std().to_numpy()
    if mode == "range":
        return (
            s.rolling(win, center=True, min_periods=minp).max()
            - s.rolling(win, center=True, min_periods=minp).min()
        ).to_numpy()
    if mode == "mean_abs":
        return s.rolling(win, center=True, min_periods=minp).mean().to_numpy()
    raise ValueError(mode)


def mean_in_band(values: np.ndarray, md: np.ndarray, center_md: float, left: float, right: float) -> float:
    m = (md >= center_md + left) & (md <= center_md + right) & np.isfinite(values)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.nanmean(values[m]))


def find_first_rupture(eval_idx: np.ndarray, delta: np.ndarray, near_ft: float, far_ft: float) -> int | None:
    if len(eval_idx) == 0:
        return None
    d = delta[eval_idx]
    near_seen = False
    for idx, val in zip(eval_idx, d):
        if not np.isfinite(val):
            continue
        if abs(float(val)) <= near_ft:
            near_seen = True
        if near_seen and abs(float(val)) >= far_ft:
            return int(idx)
    # Some wells start already far from anchor; keep them but label as no initial
    # anchor-compatible segment.
    for idx, val in zip(eval_idx, d):
        if np.isfinite(val) and abs(float(val)) >= far_ft:
            return int(idx)
    return None


def summarize_well(w: dict, args: argparse.Namespace) -> tuple[dict, pd.DataFrame]:
    md = w["md"].astype(np.float64)
    gr = interp_nan(w["horizontal_x"][0].astype(np.float64))
    gr_z = robust_z(gr)
    tvt = w["true_tvt"].astype(np.float64)
    anchor = w["anchor_tvt"].astype(np.float64)
    delta = tvt - anchor
    eval_mask = w["eval_mask"].astype(bool) & np.isfinite(tvt) & np.isfinite(anchor) & np.isfinite(gr)
    known_mask = (w["horizontal_x"][3] > 0.5) & np.isfinite(gr)
    eval_idx = np.flatnonzero(eval_mask)
    sample_idx = eval_idx[:: max(1, args.eval_stride)]

    refs = build_anchor_refs(gr_z, known_mask, args.radius, args.ref_stride, args.max_refs)
    anchor_corr = max_anchor_corr_series(gr_z, sample_idx, refs, args.radius)
    persist = adjacent_window_corr(gr_z, sample_idx, args.radius)

    dmd = np.gradient(md)
    dmd = np.where(np.abs(dmd) < 1e-6, 1.0, dmd)
    grad = np.gradient(gr_z) / dmd
    curv = np.gradient(grad) / dmd
    local_grad = rolling_feature(np.abs(grad), args.radius, "mean_abs")
    local_curv = rolling_feature(np.abs(curv), args.radius, "mean_abs")
    local_range = rolling_feature(gr_z, args.radius, "range")
    local_std = rolling_feature(gr_z, args.radius, "std")

    rows = pd.DataFrame(
        {
            "well": w["well"],
            "idx": sample_idx,
            "MD": md[sample_idx],
            "GR": gr[sample_idx],
            "delta": delta[sample_idx],
            "anchor_corr": anchor_corr,
            "motif_persistence": persist,
            "local_gr_std": local_std[sample_idx],
            "local_gr_range": local_range[sample_idx],
            "local_grad_energy": local_grad[sample_idx],
            "local_curv_energy": local_curv[sample_idx],
        }
    )

    rupture_idx = find_first_rupture(eval_idx, delta, args.near_ft, args.far_ft)
    if rupture_idx is None:
        rupture_md = float("nan")
        rupture_delta = float("nan")
        direction = "none"
    else:
        rupture_md = float(md[rupture_idx])
        rupture_delta = float(delta[rupture_idx])
        direction = "up" if rupture_delta > 0 else "down"

    near_eval = eval_mask & (np.abs(delta) <= args.near_ft)
    far_eval = eval_mask & (np.abs(delta) >= args.far_ft)
    before_corr = mean_in_band(rows["anchor_corr"].to_numpy(), rows["MD"].to_numpy(), rupture_md, -args.band_ft, -args.gap_ft)
    after_corr = mean_in_band(rows["anchor_corr"].to_numpy(), rows["MD"].to_numpy(), rupture_md, args.gap_ft, args.band_ft)
    before_persist = mean_in_band(rows["motif_persistence"].to_numpy(), rows["MD"].to_numpy(), rupture_md, -args.band_ft, -args.gap_ft)
    after_persist = mean_in_band(rows["motif_persistence"].to_numpy(), rows["MD"].to_numpy(), rupture_md, args.gap_ft, args.band_ft)
    before_grad = mean_in_band(rows["local_grad_energy"].to_numpy(), rows["MD"].to_numpy(), rupture_md, -args.band_ft, -args.gap_ft)
    after_grad = mean_in_band(rows["local_grad_energy"].to_numpy(), rows["MD"].to_numpy(), rupture_md, args.gap_ft, args.band_ft)

    summary = {
        "well": w["well"],
        "n_eval": int(eval_mask.sum()),
        "n_known_anchor": int(known_mask.sum()),
        "n_refs": int(len(refs)),
        "anchor_rmse": rmse(tvt[eval_mask], anchor[eval_mask]),
        "near_frac": float(near_eval[eval_mask].mean()) if int(eval_mask.sum()) else float("nan"),
        "far_frac": float(far_eval[eval_mask].mean()) if int(eval_mask.sum()) else float("nan"),
        "delta_abs_p95": float(np.nanquantile(np.abs(delta[eval_mask]), 0.95)) if int(eval_mask.sum()) else float("nan"),
        "delta_p05": float(np.nanquantile(delta[eval_mask], 0.05)) if int(eval_mask.sum()) else float("nan"),
        "delta_p95": float(np.nanquantile(delta[eval_mask], 0.95)) if int(eval_mask.sum()) else float("nan"),
        "first_rupture_idx": -1 if rupture_idx is None else int(rupture_idx),
        "first_rupture_md": rupture_md,
        "first_rupture_delta": rupture_delta,
        "first_rupture_direction": direction,
        "first_rupture_eval_frac": float(np.searchsorted(eval_idx, rupture_idx) / max(1, len(eval_idx)))
        if rupture_idx is not None
        else float("nan"),
        "corr_before_rupture": before_corr,
        "corr_after_rupture": after_corr,
        "corr_drop_after_minus_before": after_corr - before_corr if np.isfinite(before_corr) and np.isfinite(after_corr) else float("nan"),
        "persistence_before_rupture": before_persist,
        "persistence_after_rupture": after_persist,
        "persistence_change_after_minus_before": after_persist - before_persist
        if np.isfinite(before_persist) and np.isfinite(after_persist)
        else float("nan"),
        "grad_before_rupture": before_grad,
        "grad_after_rupture": after_grad,
        "grad_change_after_minus_before": after_grad - before_grad
        if np.isfinite(before_grad) and np.isfinite(after_grad)
        else float("nan"),
    }
    return summary, rows


def plot_well(rows: pd.DataFrame, summary: pd.Series, out_path: Path, near_ft: float, far_ft: float) -> None:
    if len(rows) == 0:
        return
    md = rows["MD"].to_numpy()
    delta = rows["delta"].to_numpy()
    rupture_md = float(summary.first_rupture_md) if np.isfinite(summary.first_rupture_md) else None
    fig, axes = plt.subplots(5, 1, figsize=(16, 12), sharex=True, constrained_layout=True)
    sc = axes[0].scatter(md, rows["GR"], c=delta, s=6, cmap="coolwarm", vmin=-30, vmax=30)
    fig.colorbar(sc, ax=axes[0], label="TVT-anchor")
    axes[0].set_ylabel("GR_h")
    axes[0].set_title(
        f"{summary.well} | RMSE={summary.anchor_rmse:.2f} | first rupture={summary.first_rupture_direction} "
        f"delta={summary.first_rupture_delta:.1f} | corr change={summary.corr_drop_after_minus_before:.3f}"
    )
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].fill_between(md, -near_ft, near_ft, color="#72b7b2", alpha=0.18, label="anchor tube")
    axes[1].axhline(far_ft, color="#e45756", lw=0.8, ls="--")
    axes[1].axhline(-far_ft, color="#e45756", lw=0.8, ls="--")
    axes[1].plot(md, delta, color="black", lw=1.0)
    axes[1].set_ylabel("TVT-anchor")
    axes[1].legend(loc="best")
    axes[2].plot(md, rows["anchor_corr"], color="#4c78a8", lw=0.9)
    axes[2].set_ylabel("max corr\nanchor motifs")
    axes[3].plot(md, rows["motif_persistence"], color="#54a24b", lw=0.9, label="adjacent motif corr")
    axes[3].plot(md, rows["local_gr_range"], color="#f58518", lw=0.8, alpha=0.75, label="local GR range")
    axes[3].set_ylabel("motif dynamics")
    axes[3].legend(loc="best")
    axes[4].plot(md, rows["local_grad_energy"], color="#e45756", lw=0.8, label="|dGR/dMD|")
    axes[4].plot(md, rows["local_curv_energy"], color="#b279a2", lw=0.8, alpha=0.75, label="|d2GR/dMD2|")
    axes[4].set_ylabel("texture energy")
    axes[4].set_xlabel("MD")
    axes[4].legend(loc="best")
    if rupture_md is not None:
        for ax in axes:
            ax.axvline(rupture_md, color="black", lw=1.2, ls=":")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_summary(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    has = df[df["first_rupture_direction"].isin(["up", "down"])].copy()
    axes[0, 0].hist(df["anchor_rmse"].dropna(), bins=50, color="0.45")
    axes[0, 0].set_title("Anchor RMSE distribution")
    axes[0, 0].set_xlabel("RMSE ft")
    if len(has):
        axes[0, 1].hist(has["first_rupture_eval_frac"].dropna(), bins=40, color="#4c78a8")
        axes[0, 1].set_title("Position of first rupture in eval interval")
        axes[0, 1].set_xlabel("eval fraction")
        data = [
            has.loc[has["first_rupture_direction"] == "up", "corr_drop_after_minus_before"].dropna().to_numpy(),
            has.loc[has["first_rupture_direction"] == "down", "corr_drop_after_minus_before"].dropna().to_numpy(),
        ]
        axes[0, 2].boxplot(data, labels=["up", "down"], showfliers=False)
        axes[0, 2].axhline(0, color="0.3", lw=0.8)
        axes[0, 2].set_title("Anchor motif correlation change at rupture")
        data = [
            has.loc[has["first_rupture_direction"] == "up", "persistence_change_after_minus_before"].dropna().to_numpy(),
            has.loc[has["first_rupture_direction"] == "down", "persistence_change_after_minus_before"].dropna().to_numpy(),
        ]
        axes[1, 0].boxplot(data, labels=["up", "down"], showfliers=False)
        axes[1, 0].axhline(0, color="0.3", lw=0.8)
        axes[1, 0].set_title("Adjacent motif persistence change at rupture")
        data = [
            has.loc[has["first_rupture_direction"] == "up", "grad_change_after_minus_before"].dropna().to_numpy(),
            has.loc[has["first_rupture_direction"] == "down", "grad_change_after_minus_before"].dropna().to_numpy(),
        ]
        axes[1, 1].boxplot(data, labels=["up", "down"], showfliers=False)
        axes[1, 1].axhline(0, color="0.3", lw=0.8)
        axes[1, 1].set_title("GR gradient energy change at rupture")
        sc = axes[1, 2].scatter(
            has["corr_drop_after_minus_before"],
            has["grad_change_after_minus_before"],
            c=has["first_rupture_delta"],
            cmap="coolwarm",
            s=18,
            vmin=-30,
            vmax=30,
        )
        fig.colorbar(sc, ax=axes[1, 2], label="first rupture delta")
        axes[1, 2].axvline(0, color="0.3", lw=0.8)
        axes[1, 2].axhline(0, color="0.3", lw=0.8)
        axes[1, 2].set_xlabel("corr change")
        axes[1, 2].set_ylabel("grad energy change")
        axes[1, 2].set_title("Rupture texture signature")
    fig.savefig(out_dir / "rupture_context_summary.png", dpi=170)
    plt.close(fig)


def write_report(df: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> None:
    has = df[df["first_rupture_direction"].isin(["up", "down"])].copy()
    safe = df[(df["anchor_rmse"] <= args.near_ft) | (df["far_frac"] < 0.01)].copy()
    summary = {
        "n_wells": int(len(df)),
        "n_first_rupture": int(len(has)),
        "n_anchor_safe_by_rmse_or_no_far": int(len(safe)),
        "median_anchor_rmse": float(df["anchor_rmse"].median()),
        "median_corr_change_at_rupture": float(has["corr_drop_after_minus_before"].median()) if len(has) else float("nan"),
        "median_persistence_change_at_rupture": float(has["persistence_change_after_minus_before"].median())
        if len(has)
        else float("nan"),
        "median_grad_change_at_rupture": float(has["grad_change_after_minus_before"].median()) if len(has) else float("nan"),
        "radius": int(args.radius),
        "near_ft": float(args.near_ft),
        "far_ft": float(args.far_ft),
    }
    lines = [
        "# Intra-well First-Rupture Context Audit",
        "",
        "## Setup",
        "",
        f"- motif radius: {args.radius} samples",
        f"- anchor tube: |TVT-anchor| <= {args.near_ft} ft",
        f"- rupture threshold: |TVT-anchor| >= {args.far_ft} ft",
        f"- before/after rupture band: {args.gap_ft} to {args.band_ft} ft in MD",
        "- anchor motif dictionary: finite TVT_input rows from the same well",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Interpretation",
        "",
        "This audit does not ask whether a single GR window matches the anchor. It asks whether the same-well anchor motif compatibility and motif persistence change around the first sustained departure from anchor.",
        "",
        "If this signal is useful, we should see systematic changes at the first rupture, and the useful signal may be direction-dependent rather than globally separable.",
        "",
        "## Strongest correlation drops after rupture",
        "",
        "```text",
        has.sort_values("corr_drop_after_minus_before").head(20)[
            [
                "well",
                "anchor_rmse",
                "first_rupture_direction",
                "first_rupture_delta",
                "first_rupture_eval_frac",
                "corr_drop_after_minus_before",
                "persistence_change_after_minus_before",
                "grad_change_after_minus_before",
            ]
        ].to_string(index=False),
        "```",
        "",
        "## Strongest correlation increases after rupture",
        "",
        "```text",
        has.sort_values("corr_drop_after_minus_before", ascending=False).head(20)[
            [
                "well",
                "anchor_rmse",
                "first_rupture_direction",
                "first_rupture_delta",
                "first_rupture_eval_frac",
                "corr_drop_after_minus_before",
                "persistence_change_after_minus_before",
                "grad_change_after_minus_before",
            ]
        ].to_string(index=False),
        "```",
        "",
        "## Files",
        "",
        "- `per_well_first_rupture_context.csv`",
        "- `sampled_point_context.csv`",
        "- `rupture_context_summary.png`",
        "- `figures/*.png`",
    ]
    (out_dir / "first_rupture_context_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", default="outputs/intrawell_first_rupture_context")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--radius", type=int, default=16)
    p.add_argument("--ref-stride", type=int, default=8)
    p.add_argument("--eval-stride", type=int, default=4)
    p.add_argument("--max-refs", type=int, default=128)
    p.add_argument("--near-ft", type=float, default=2.0)
    p.add_argument("--far-ft", type=float, default=8.0)
    p.add_argument("--gap-ft", type=float, default=10.0)
    p.add_argument("--band-ft", type=float, default=120.0)
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument("--n-examples", type=int, default=8)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    wells = list_wells(data_dir, split="train")
    if args.max_wells > 0:
        wells = wells[: args.max_wells]

    summaries: list[dict] = []
    point_rows: list[pd.DataFrame] = []
    loaded: dict[str, tuple[dict, pd.DataFrame]] = {}
    for i, well in enumerate(wells, 1):
        if i % 50 == 0:
            print(f"[rupture] {i}/{len(wells)}", flush=True)
        w = load_well(data_dir, well, split="train", cache_dir=Path(args.cache_dir) if args.cache_dir else None)
        summary, rows = summarize_well(w, args)
        summaries.append(summary)
        point_rows.append(rows)
        loaded[well] = (summary, rows)

    df = pd.DataFrame(summaries)
    points = pd.concat(point_rows, ignore_index=True) if point_rows else pd.DataFrame()
    df.to_csv(out_dir / "per_well_first_rupture_context.csv", index=False)
    points.to_csv(out_dir / "sampled_point_context.csv", index=False)
    plot_summary(df, out_dir)

    has = df[df["first_rupture_direction"].isin(["up", "down"])].copy()
    example_wells = []
    if len(has):
        example_wells.extend(has.sort_values("corr_drop_after_minus_before").head(args.n_examples // 2)["well"].tolist())
        example_wells.extend(
            has.sort_values("corr_drop_after_minus_before", ascending=False).head(args.n_examples // 2)["well"].tolist()
        )
    safe = df.sort_values("anchor_rmse").head(max(2, args.n_examples // 2))["well"].tolist()
    example_wells.extend(safe)
    seen = set()
    for well in example_wells:
        if well in seen or well not in loaded:
            continue
        seen.add(well)
        summary, rows = loaded[well]
        plot_well(rows, pd.Series(summary), fig_dir / f"{well}_first_rupture_context.png", args.near_ft, args.far_ft)

    write_report(df, out_dir, args)
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
