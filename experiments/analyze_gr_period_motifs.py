#!/usr/bin/env python3
"""Analyze GR_h as a sequence of MD-period motifs.

Here "motif" is used in the functional/periodic-signal sense, not as a small
local pattern.  Each period is a GR function on an MD interval, resampled on
u in [0, 1].  The known anchor zone supplies the reference periods. Later
periods are compared against those anchor periods and against the preceding
period.

Train TVT is used only to score whether a period is anchor-compatible
(`TVT_true ~= TVT_anchor`) and whether departures are positive or negative.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    out_dir: Path = Path("outputs/gr_period_motifs")
    smooth_rows: int = 9
    min_event_sep_md: float = 20.0
    min_period_md: float = 40.0
    max_period_md: float = 500.0
    resample_n: int = 128
    good_ft: float = 2.0
    deviation_ft: float = 8.0
    max_anchor_periods: int = 128
    max_example_wells: int = 12


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def fill_nan_axis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).copy()
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros_like(y, dtype=np.float32)
    if ok.sum() == 1:
        y[~ok] = y[ok][0]
        return y.astype(np.float32)
    y[~ok] = np.interp(x[~ok], x[ok], y[ok])
    return y.astype(np.float32)


def smooth_signal(y: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    return pd.Series(y).rolling(window, center=True, min_periods=max(2, window // 3)).mean().bfill().ffill().to_numpy(np.float32)


def detect_turning_points(md: np.ndarray, signal: np.ndarray, min_sep_md: float) -> pd.DataFrame:
    md = np.asarray(md, dtype=float)
    y = np.asarray(signal, dtype=float)
    rows = []
    if len(y) < 5:
        return pd.DataFrame()
    dy = np.diff(y)
    sign = np.sign(dy)
    # Propagate zeros to avoid artificial events on plateaus.
    for i in range(1, len(sign)):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    for i in range(len(sign) - 2, -1, -1):
        if sign[i] == 0:
            sign[i] = sign[i + 1]
    raw = []
    for i in range(1, len(sign)):
        if sign[i - 1] > 0 and sign[i] < 0:
            raw.append((i, "peak"))
        elif sign[i - 1] < 0 and sign[i] > 0:
            raw.append((i, "trough"))
    last_md = -np.inf
    for idx, typ in raw:
        if not np.isfinite(md[idx]) or md[idx] - last_md < min_sep_md:
            continue
        rows.append({"event_idx": int(idx), "event_type": typ, "MD": float(md[idx]), "GR_smooth": float(y[idx])})
        last_md = float(md[idx])
    return pd.DataFrame(rows)


def period_vector(md: np.ndarray, gr: np.ndarray, i0: int, i1: int, resample_n: int) -> tuple[np.ndarray, dict] | tuple[None, None]:
    if i1 <= i0 + 3:
        return None, None
    x = np.asarray(md[i0 : i1 + 1], dtype=float)
    y = np.asarray(gr[i0 : i1 + 1], dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.mean() < 0.80 or ok.sum() < 4:
        return None, None
    y = fill_nan_axis(x, y)
    if not np.all(np.diff(x) >= 0):
        order = np.argsort(x)
        x = x[order]
        y = y[order]
    span = float(x[-1] - x[0])
    if span <= 1e-6:
        return None, None
    grid = np.linspace(x[0], x[-1], int(resample_n))
    yy = np.interp(grid, x, y).astype(np.float32)
    mean = float(np.mean(yy))
    std = float(np.std(yy) + 1e-6)
    ymin = float(np.min(yy))
    ymax = float(np.max(yy))
    shape = (yy - mean) / std
    slope = np.gradient(shape).astype(np.float32)
    # Keep amplitude and level as separate weak channels. Shape alone is too
    # phase/range invariant for this problem.
    level = np.full_like(shape, mean / 120.0, dtype=np.float32)
    amp = np.full_like(shape, (ymax - ymin) / 80.0, dtype=np.float32)
    vec = np.concatenate([shape, slope, level, amp]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-8:
        return None, None
    meta = {
        "period_md": span,
        "gr_mean": mean,
        "gr_std": std,
        "gr_min": ymin,
        "gr_max": ymax,
        "gr_range": ymax - ymin,
        "gr_start": float(yy[0]),
        "gr_end": float(yy[-1]),
        "gr_end_minus_start": float(yy[-1] - yy[0]),
    }
    return vec / norm, meta


def cosine_bank_distance(v: np.ndarray, bank: np.ndarray) -> tuple[float, int]:
    if bank.size == 0:
        return np.inf, -1
    sims = bank @ v
    j = int(np.argmax(sims))
    return float(1.0 - sims[j]), j


def farthest_subsample(vectors: list[np.ndarray], max_n: int) -> np.ndarray:
    if not vectors:
        return np.empty((0, 1), dtype=np.float32)
    arr = np.stack(vectors).astype(np.float32)
    if len(arr) <= max_n:
        return arr
    chosen = [0]
    min_d = np.full(len(arr), np.inf, dtype=np.float32)
    for _ in range(1, int(max_n)):
        d = 1.0 - arr @ arr[chosen[-1]]
        min_d = np.minimum(min_d, d)
        chosen.append(int(np.argmax(min_d)))
    return arr[chosen]


def load_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv"))


def build_periods_for_well(well: str, cfg: CFG) -> tuple[pd.DataFrame | None, dict | None]:
    path = cfg.data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None, None
    h = pd.read_csv(path)
    required = {"MD", "GR", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None, None
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    anchor = pd.Series(tvt_input).ffill().bfill().to_numpy(float)
    delta = tvt - anchor
    known = np.isfinite(tvt_input) & np.isfinite(gr) & np.isfinite(tvt)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(gr) & np.isfinite(tvt)
    if known.sum() < 20 or eval_mask.sum() < 20:
        return None, None
    gr_s = smooth_signal(fill_nan_axis(md, gr), cfg.smooth_rows)
    events = detect_turning_points(md, gr_s, cfg.min_event_sep_md)
    if len(events) < 4:
        return None, None

    vecs: list[np.ndarray] = []
    rows: list[dict] = []
    for kind in ["peak", "trough"]:
        ev = events[events["event_type"].eq(kind)].sort_values("event_idx").reset_index(drop=True)
        for k in range(len(ev) - 1):
            i0 = int(ev.loc[k, "event_idx"])
            i1 = int(ev.loc[k + 1, "event_idx"])
            pmd = float(md[i1] - md[i0])
            if pmd < cfg.min_period_md or pmd > cfg.max_period_md:
                continue
            v, meta = period_vector(md, gr, i0, i1, cfg.resample_n)
            if v is None:
                continue
            center = (i0 + i1) // 2
            in_known = bool(np.nanmean(known[i0 : i1 + 1].astype(float)) > 0.60)
            in_eval = bool(np.nanmean(eval_mask[i0 : i1 + 1].astype(float)) > 0.60)
            dmid = float(np.nanmedian(delta[i0 : i1 + 1]))
            row = {
                "well": well,
                "period_id": len(rows),
                "period_type": f"{kind}_to_{kind}",
                "i0": i0,
                "i1": i1,
                "MD0": float(md[i0]),
                "MD1": float(md[i1]),
                "MD_mid": float(md[center]),
                "in_known_anchor_zone": in_known,
                "in_eval_zone": in_eval,
                "delta_median": dmid,
                "abs_delta_median": abs(dmid),
                "delta_sign": 0 if abs(dmid) <= cfg.good_ft else (1 if dmid > 0 else -1),
                "anchor_good_period": bool(abs(dmid) <= cfg.good_ft),
                "deviation_period": bool(abs(dmid) >= cfg.deviation_ft),
            }
            row.update(meta)
            rows.append(row)
            vecs.append(v)
    if not rows:
        return None, None
    df = pd.DataFrame(rows)
    arr = np.stack(vecs).astype(np.float32)

    anchor_idx = df.index[df["in_known_anchor_zone"].to_numpy(bool)].tolist()
    eval_idx = df.index[df["in_eval_zone"].to_numpy(bool)].tolist()
    if len(anchor_idx) < 2 or len(eval_idx) < 2:
        return None, None
    anchor_bank = farthest_subsample([arr[i] for i in anchor_idx], cfg.max_anchor_periods)
    dist_anchor = np.full(len(df), np.nan, dtype=float)
    proto_id = np.full(len(df), -1, dtype=int)
    dist_prev = np.full(len(df), np.nan, dtype=float)
    for i in range(len(df)):
        dist_anchor[i], proto_id[i] = cosine_bank_distance(arr[i], anchor_bank)
        if i > 0 and df.loc[i, "period_type"] == df.loc[i - 1, "period_type"]:
            dist_prev[i] = float(1.0 - arr[i] @ arr[i - 1])
    df["period_distance_to_anchor"] = dist_anchor
    df["nearest_anchor_period_id"] = proto_id
    df["period_distance_to_prev_same_type"] = dist_prev
    df["d_gr_mean_prev"] = df.groupby("period_type")["gr_mean"].diff()
    df["d_gr_range_prev"] = df.groupby("period_type")["gr_range"].diff()
    df["d_period_md_prev"] = df.groupby("period_type")["period_md"].diff()

    ev = df["in_eval_zone"].to_numpy(bool)
    eval_df = df[ev].copy()
    summary = {
        "well": well,
        "n_periods": int(len(df)),
        "n_anchor_periods": int(len(anchor_idx)),
        "n_eval_periods": int(len(eval_df)),
        "anchor_rmse_period": float(np.sqrt(np.nanmean(eval_df["delta_median"].to_numpy(float) ** 2))),
        "frac_anchor_good_period": float(eval_df["anchor_good_period"].mean()),
        "frac_deviation_period": float(eval_df["deviation_period"].mean()),
        "mean_dist_anchor_good": float(eval_df.loc[eval_df["anchor_good_period"], "period_distance_to_anchor"].mean()) if eval_df["anchor_good_period"].any() else np.nan,
        "mean_dist_deviation": float(eval_df.loc[eval_df["deviation_period"], "period_distance_to_anchor"].mean()) if eval_df["deviation_period"].any() else np.nan,
        "corr_dist_abs_delta": safe_corr(eval_df["period_distance_to_anchor"], eval_df["abs_delta_median"]),
        "corr_drange_delta": safe_corr(eval_df["d_gr_range_prev"], eval_df["delta_median"]),
        "corr_dmean_delta": safe_corr(eval_df["d_gr_mean_prev"], eval_df["delta_median"]),
        "corr_dperiod_delta": safe_corr(eval_df["d_period_md_prev"], eval_df["delta_median"]),
    }
    return df, summary


def safe_corr(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    if np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def choose_examples(summary: pd.DataFrame, cfg: CFG) -> list[str]:
    good = summary.sort_values("anchor_rmse_period").head(3)["well"].tolist()
    informative = summary[
        np.isfinite(summary["corr_dist_abs_delta"])
        & (summary["frac_anchor_good_period"] > 0.05)
        & (summary["frac_deviation_period"] > 0.05)
    ].sort_values("corr_dist_abs_delta", ascending=False).head(5)["well"].tolist()
    hard = summary.sort_values("anchor_rmse_period", ascending=False).head(4)["well"].tolist()
    out = []
    for w in good + informative + hard:
        if w not in out:
            out.append(w)
    return out[: cfg.max_example_wells]


def plot_well(df: pd.DataFrame, cfg: CFG, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    well = str(df["well"].iloc[0])
    ev = df["in_eval_zone"].to_numpy(bool)
    md0 = df["MD0"].to_numpy(float)
    md1 = df["MD1"].to_numpy(float)
    mid = df["MD_mid"].to_numpy(float)
    delta = df["delta_median"].to_numpy(float)

    fig, axes = plt.subplots(5, 1, figsize=(18, 15), constrained_layout=True)
    fig.suptitle(f"{well} GR periods as MD motifs", fontsize=15)

    ax = axes[0]
    for _, r in df.iterrows():
        color = "#2ca02c" if bool(r["in_known_anchor_zone"]) else ("#d62728" if bool(r["in_eval_zone"]) else "0.7")
        ax.hlines(float(r["gr_mean"]), float(r["MD0"]), float(r["MD1"]), color=color, lw=2, alpha=0.55)
    ax.scatter(mid[ev], df.loc[ev, "gr_mean"], s=12, c=df.loc[ev, "period_distance_to_anchor"], cmap="magma", label="eval period")
    ax.set_ylabel("period GR mean")
    ax.set_title("periods: green=known anchor zone, red/eval colored by distance")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.axhline(0, color="0.2", lw=0.8)
    ax.axhline(cfg.good_ft, color="#2ca02c", lw=0.8, ls="--")
    ax.axhline(-cfg.good_ft, color="#2ca02c", lw=0.8, ls="--")
    ax.axhline(cfg.deviation_ft, color="#d62728", lw=0.8, ls="--")
    ax.axhline(-cfg.deviation_ft, color="#d62728", lw=0.8, ls="--")
    ax.plot(mid[ev], delta[ev], color="#1f77b4", lw=1.0, marker=".", ms=4)
    ax.set_ylabel("median TVT-anchor")

    ax = axes[2]
    ax.plot(mid[ev], df.loc[ev, "period_distance_to_anchor"], color="#9467bd", lw=1.0, marker=".", ms=4)
    ax.set_ylabel("period distance to anchor")

    ax = axes[3]
    ax.plot(mid[ev], robust_z(df.loc[ev, "d_gr_mean_prev"].to_numpy(float)), label="z(d GR mean prev)", lw=0.9)
    ax.plot(mid[ev], robust_z(df.loc[ev, "d_gr_range_prev"].to_numpy(float)), label="z(d GR range prev)", lw=0.9)
    ax.plot(mid[ev], robust_z(df.loc[ev, "d_period_md_prev"].to_numpy(float)), label="z(d period MD prev)", lw=0.9)
    ax.axhline(0, color="0.2", lw=0.7)
    ax.set_ylabel("period-to-period changes")
    ax.legend(loc="upper right", ncol=3)

    ax = axes[4]
    sc = ax.scatter(
        df.loc[ev, "period_distance_to_anchor"],
        df.loc[ev, "delta_median"],
        c=df.loc[ev, "MD_mid"],
        cmap="viridis",
        s=18,
        alpha=0.8,
    )
    ax.axhline(0, color="0.2", lw=0.8)
    ax.set_xlabel("period distance to anchor")
    ax.set_ylabel("median TVT-anchor")
    fig.colorbar(sc, ax=ax, label="MD_mid")

    for ax in axes[:4]:
        ax.set_xlim(float(np.nanmin(md0)), float(np.nanmax(md1)))
    axes[3].set_xlabel("MD")
    fig.savefig(out_dir / f"{well}_gr_period_motifs.png", dpi=160)
    plt.close(fig)


def plot_global(rows: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = rows[rows["in_eval_zone"]].copy()
    sample = ev.sample(min(len(ev), 100000), random_state=42) if len(ev) else ev
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes[0, 0].scatter(sample["period_distance_to_anchor"], sample["abs_delta_median"], s=4, alpha=0.18)
    axes[0, 0].set_xlabel("period distance to anchor")
    axes[0, 0].set_ylabel("|TVT-anchor|")
    axes[0, 1].boxplot(
        [
            sample.loc[sample["anchor_good_period"], "period_distance_to_anchor"].dropna(),
            sample.loc[sample["deviation_period"], "period_distance_to_anchor"].dropna(),
        ],
        tick_labels=["anchor_good period", "deviation period"],
        showfliers=False,
    )
    axes[0, 1].set_ylabel("period distance to anchor")
    axes[1, 0].scatter(summary["corr_dist_abs_delta"], summary["anchor_rmse_period"], s=10, alpha=0.6)
    axes[1, 0].set_xlabel("corr(distance, |delta|)")
    axes[1, 0].set_ylabel("period anchor RMSE")
    axes[1, 1].scatter(summary["frac_deviation_period"], summary["corr_dist_abs_delta"], s=10, alpha=0.6)
    axes[1, 1].set_xlabel("fraction deviation periods")
    axes[1, 1].set_ylabel("corr(distance, |delta|)")
    fig.savefig(out_dir / "global_gr_period_motif_diagnostics.png", dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# GR Period Motif Analysis",
        "",
        "Motif definition:",
        "- GR period = peak-to-peak or trough-to-trough interval along MD.",
        "- Each period is resampled to u in [0, 1] and compared as a function.",
        "- Anchor periods are those mostly inside the known TVT_input zone.",
        "",
        "Configuration:",
        f"- smooth_rows: {cfg.smooth_rows}",
        f"- min_event_sep_md: {cfg.min_event_sep_md:g}",
        f"- min_period_md/max_period_md: {cfg.min_period_md:g}/{cfg.max_period_md:g}",
        f"- resample_n: {cfg.resample_n}",
        "",
        "Aggregate summary:",
        f"- wells analyzed: {len(summary)}",
        f"- median period anchor RMSE: {summary['anchor_rmse_period'].median():.3f} ft",
        f"- median corr(distance_to_anchor, |TVT-anchor|): {summary['corr_dist_abs_delta'].median():.3f}",
        f"- median fraction anchor-good periods: {summary['frac_anchor_good_period'].median():.3f}",
        f"- median fraction deviation periods: {summary['frac_deviation_period'].median():.3f}",
        "",
        "Top wells by positive corr(distance_to_anchor, |TVT-anchor|):",
        "",
        "```text",
        summary.sort_values("corr_dist_abs_delta", ascending=False).head(12).to_string(index=False),
        "```",
        "",
        "Files:",
        "- `period_rows.csv`: period-level diagnostics.",
        "- `period_well_summary.csv`: per-well summary.",
        "- `examples/*.png`: intra-well period figures.",
        "- `global/global_gr_period_motif_diagnostics.png`: global diagnostics.",
    ]
    (cfg.out_dir / "gr_period_motif_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--smooth-rows", type=int, default=CFG.smooth_rows)
    p.add_argument("--min-event-sep-md", type=float, default=CFG.min_event_sep_md)
    p.add_argument("--min-period-md", type=float, default=CFG.min_period_md)
    p.add_argument("--max-period-md", type=float, default=CFG.max_period_md)
    p.add_argument("--resample-n", type=int, default=CFG.resample_n)
    p.add_argument("--limit-wells", type=int, default=0)
    args = p.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        smooth_rows=args.smooth_rows,
        min_event_sep_md=args.min_event_sep_md,
        min_period_md=args.min_period_md,
        max_period_md=args.max_period_md,
        resample_n=args.resample_n,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    wells = load_wells(cfg.data_dir)
    if args.limit_wells:
        wells = wells[: args.limit_wells]
    all_rows: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for i, well in enumerate(wells, 1):
        if i % 100 == 0:
            print(f"[gr-period] {i}/{len(wells)}")
        df, summary = build_periods_for_well(well, cfg)
        if df is None or summary is None:
            continue
        all_rows.append(df)
        summaries.append(summary)
    rows = pd.concat(all_rows, ignore_index=True)
    summary = pd.DataFrame(summaries)
    rows.to_csv(cfg.out_dir / "period_rows.csv", index=False)
    summary.to_csv(cfg.out_dir / "period_well_summary.csv", index=False)
    for well in choose_examples(summary, cfg):
        plot_well(rows[rows["well"].eq(well)].copy(), cfg, cfg.out_dir / "examples")
    plot_global(rows, summary, cfg.out_dir / "global")
    write_report(summary, cfg)
    print(f"[gr-period] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
