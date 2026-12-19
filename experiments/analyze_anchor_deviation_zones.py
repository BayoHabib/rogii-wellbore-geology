#!/usr/bin/env python3
"""Analyze where TVT_true departs from the anchor baseline.

The analysis is deliberately split into two contexts:

1. Intra-well: compare anchor-good and deviation zones inside the same well.
2. Inter-well: aggregate the same signatures across all train wells.

This is a diagnostic script only. Derived quantities are used to understand
the regimes; they are not proposed as model input features.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction")
    out_dir: Path = Path("outputs/anchor_deviation_zone_analysis")
    good_ft: float = 2.0
    deviation_ft: float = 8.0
    strong_ft: float = 16.0
    rolling_rows: int = 21
    max_example_wells: int = 12


def robust_z(x: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def safe_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = y.astype(float)
    x = x.astype(float)
    out = np.full_like(y, np.nan, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 3:
        return out
    idx = np.flatnonzero(ok)
    out[idx] = np.gradient(y[idx], x[idx])
    return out


def centered_roll(s: pd.Series, window: int, fn: str) -> np.ndarray:
    return getattr(s.rolling(window, center=True, min_periods=max(3, window // 4)), fn)().to_numpy(float)


def label_zone(abs_delta: np.ndarray, cfg: CFG) -> np.ndarray:
    zone = np.full(abs_delta.shape, "mid", dtype=object)
    zone[abs_delta <= cfg.good_ft] = "anchor_good"
    zone[abs_delta >= cfg.deviation_ft] = "deviation"
    zone[abs_delta >= cfg.strong_ft] = "strong_deviation"
    zone[~np.isfinite(abs_delta)] = "invalid"
    return zone


def load_train_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in (data_dir / "train").glob("*__horizontal_well.csv"))


def first_eval_mask(tvt_input: np.ndarray, tvt_true: np.ndarray, gr: np.ndarray) -> np.ndarray:
    return np.isfinite(tvt_true) & np.isfinite(gr) & ~np.isfinite(tvt_input)


def build_well_frame(well: str, cfg: CFG) -> pd.DataFrame | None:
    path = cfg.data_dir / "train" / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    required = {"MD", "X", "Y", "Z", "GR", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None

    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    anchor = pd.Series(tvt_input).ffill().bfill().to_numpy(float)
    eval_mask = first_eval_mask(tvt_input, tvt, gr)
    if eval_mask.sum() == 0:
        eval_mask = np.isfinite(tvt) & np.isfinite(gr)
    delta = tvt - anchor
    abs_delta = np.abs(delta)
    zone = label_zone(abs_delta, cfg)

    dmd = np.gradient(md) if len(md) > 2 else np.full(len(md), np.nan)
    dx_dmd = safe_gradient(h["X"].to_numpy(float), md)
    dy_dmd = safe_gradient(h["Y"].to_numpy(float), md)
    dz_dmd = safe_gradient(h["Z"].to_numpy(float), md)
    gr_dmd = safe_gradient(gr, md)
    xy_speed = np.sqrt(dx_dmd**2 + dy_dmd**2)
    gr_s = pd.Series(gr)
    roll_mean = centered_roll(gr_s, cfg.rolling_rows, "mean")
    roll_std = centered_roll(gr_s, cfg.rolling_rows, "std")
    roll_min = centered_roll(gr_s, cfg.rolling_rows, "min")
    roll_max = centered_roll(gr_s, cfg.rolling_rows, "max")
    gr_range = roll_max - roll_min
    gr_residual = gr - roll_mean

    out = pd.DataFrame(
        {
            "well": well,
            "row_id": np.arange(len(h)),
            "MD": md,
            "X": h["X"].to_numpy(float),
            "Y": h["Y"].to_numpy(float),
            "Z": h["Z"].to_numpy(float),
            "GR": gr,
            "TVT_true": tvt,
            "TVT_anchor": anchor,
            "delta_tvt_anchor": delta,
            "abs_delta": abs_delta,
            "zone": zone,
            "eval_mask": eval_mask,
            "dMD": dmd,
            "dGR_dMD": gr_dmd,
            "abs_dGR_dMD": np.abs(gr_dmd),
            "GR_roll_mean": roll_mean,
            "GR_roll_std": roll_std,
            "GR_roll_range": gr_range,
            "GR_residual": gr_residual,
            "Z_slope": dz_dmd,
            "XY_speed": xy_speed,
        }
    )
    for s in SURFACES:
        if s in h.columns:
            out[f"dist_{s}_Z"] = h[s].to_numpy(float) - h["Z"].to_numpy(float)
    if all(f"dist_{s}_Z" in out.columns for s in SURFACES):
        dists = out[[f"dist_{s}_Z" for s in SURFACES]].abs()
        out["nearest_surface_abs_dist"] = dists.min(axis=1)
        out["nearest_surface"] = dists.idxmin(axis=1).str.replace("dist_", "", regex=False).str.replace("_Z", "", regex=False)
    else:
        out["nearest_surface_abs_dist"] = np.nan
        out["nearest_surface"] = ""
    return out


def contiguous_segments(mask: np.ndarray, min_len: int = 5) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return [(int(a), int(b) + 1) for a, b in zip(starts, ends) if b + 1 - a >= min_len]


def plot_intra_well(df: pd.DataFrame, cfg: CFG, out_dir: Path) -> None:
    ev = df["eval_mask"].to_numpy(bool)
    good = ev & df["zone"].eq("anchor_good").to_numpy()
    dev = ev & df["zone"].isin(["deviation", "strong_deviation"]).to_numpy()
    strong = ev & df["zone"].eq("strong_deviation").to_numpy()
    md = df["MD"].to_numpy(float)
    delta = df["delta_tvt_anchor"].to_numpy(float)

    fig, axes = plt.subplots(5, 1, figsize=(18, 16), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"{df['well'].iloc[0]} intra-well anchor-good vs deviation zones | "
        f"good={good.sum()} dev={dev.sum()} strong={strong.sum()}",
        fontsize=15,
    )

    ax = axes[0]
    ax.plot(md, df["GR"], color="0.25", lw=0.8, label="GR")
    ax.scatter(md[good], df.loc[good, "GR"], s=7, color="#2ca02c", alpha=0.8, label=f"|delta| <= {cfg.good_ft:g}ft")
    ax.scatter(md[dev], df.loc[dev, "GR"], s=7, color="#d62728", alpha=0.75, label=f"|delta| >= {cfg.deviation_ft:g}ft")
    ax.scatter(md[strong], df.loc[strong, "GR"], s=9, color="#7f0000", alpha=0.9, label=f"|delta| >= {cfg.strong_ft:g}ft")
    ax.set_ylabel("GR")
    ax.legend(loc="upper right", ncol=3)

    ax = axes[1]
    ax.plot(md, df["TVT_true"], color="black", lw=1.0, label="TVT true")
    ax.plot(md, df["TVT_anchor"], color="#2ca02c", lw=0.9, label="anchor")
    ax.fill_between(md, np.nanmin(df["TVT_true"]), np.nanmax(df["TVT_true"]), where=dev, color="#d62728", alpha=0.12)
    ax.fill_between(md, np.nanmin(df["TVT_true"]), np.nanmax(df["TVT_true"]), where=good, color="#2ca02c", alpha=0.10)
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.axhline(0, color="0.2", lw=0.8)
    ax.axhline(cfg.good_ft, color="#2ca02c", lw=0.8, ls="--")
    ax.axhline(-cfg.good_ft, color="#2ca02c", lw=0.8, ls="--")
    ax.axhline(cfg.deviation_ft, color="#d62728", lw=0.8, ls="--")
    ax.axhline(-cfg.deviation_ft, color="#d62728", lw=0.8, ls="--")
    ax.plot(md, delta, color="#1f77b4", lw=1.0)
    ax.set_ylabel("TVT - anchor")

    ax = axes[3]
    ax.plot(md, robust_z(df["GR_roll_std"].to_numpy(float)), color="#9467bd", lw=0.9, label="z(GR local std)")
    ax.plot(md, robust_z(df["GR_roll_range"].to_numpy(float)), color="#8c564b", lw=0.9, label="z(GR local range)")
    ax.plot(md, robust_z(df["abs_dGR_dMD"].to_numpy(float)), color="#e377c2", lw=0.7, alpha=0.8, label="z(|dGR/dMD|)")
    ax.set_ylabel("GR texture")
    ax.legend(loc="upper right", ncol=3)

    ax = axes[4]
    ax.plot(md, robust_z(df["Z_slope"].to_numpy(float)), color="#17becf", lw=0.9, label="z(dZ/dMD)")
    ax.plot(md, robust_z(df["XY_speed"].to_numpy(float)), color="#bcbd22", lw=0.9, label="z(XY speed)")
    if np.isfinite(df["nearest_surface_abs_dist"]).any():
        ax.plot(md, robust_z(df["nearest_surface_abs_dist"].to_numpy(float)), color="#ff7f0e", lw=0.9, label="z(nearest surface distance)")
    ax.set_ylabel("trajectory/surface")
    ax.set_xlabel("MD")
    ax.legend(loc="upper right", ncol=3)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{df['well'].iloc[0]}_intra_anchor_deviation.png", dpi=160)
    plt.close(fig)


def summarize_well(df: pd.DataFrame, cfg: CFG) -> dict:
    ev = df["eval_mask"].to_numpy(bool)
    d = df.loc[ev, "delta_tvt_anchor"].to_numpy(float)
    good = ev & df["zone"].eq("anchor_good").to_numpy()
    dev = ev & df["zone"].isin(["deviation", "strong_deviation"]).to_numpy()
    strong = ev & df["zone"].eq("strong_deviation").to_numpy()
    segs = contiguous_segments(dev, min_len=5)
    sign_changes = np.sum(np.diff(np.signbit(d[np.isfinite(d)]).astype(int)) != 0) if np.isfinite(d).sum() > 1 else 0
    return {
        "well": df["well"].iloc[0],
        "n_eval": int(ev.sum()),
        "anchor_rmse": float(np.sqrt(np.nanmean(d**2))) if len(d) else np.nan,
        "delta_mean": float(np.nanmean(d)) if len(d) else np.nan,
        "delta_std": float(np.nanstd(d)) if len(d) else np.nan,
        "abs_delta_p50": float(np.nanpercentile(np.abs(d), 50)) if len(d) else np.nan,
        "abs_delta_p90": float(np.nanpercentile(np.abs(d), 90)) if len(d) else np.nan,
        "abs_delta_p95": float(np.nanpercentile(np.abs(d), 95)) if len(d) else np.nan,
        "frac_anchor_good": float(good.sum() / max(ev.sum(), 1)),
        "frac_deviation": float(dev.sum() / max(ev.sum(), 1)),
        "frac_strong_deviation": float(strong.sum() / max(ev.sum(), 1)),
        "n_deviation_segments": int(len(segs)),
        "max_deviation_segment_len": int(max((b - a for a, b in segs), default=0)),
        "delta_sign_changes": int(sign_changes),
        "gr_std_good": float(np.nanmean(df.loc[good, "GR_roll_std"])) if good.any() else np.nan,
        "gr_std_dev": float(np.nanmean(df.loc[dev, "GR_roll_std"])) if dev.any() else np.nan,
        "abs_dgr_good": float(np.nanmean(df.loc[good, "abs_dGR_dMD"])) if good.any() else np.nan,
        "abs_dgr_dev": float(np.nanmean(df.loc[dev, "abs_dGR_dMD"])) if dev.any() else np.nan,
        "z_slope_good": float(np.nanmean(np.abs(df.loc[good, "Z_slope"]))) if good.any() else np.nan,
        "z_slope_dev": float(np.nanmean(np.abs(df.loc[dev, "Z_slope"]))) if dev.any() else np.nan,
    }


def effect_table(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    sub = rows[rows["zone"].isin(["anchor_good", "deviation", "strong_deviation"]) & rows["eval_mask"]].copy()
    sub["zone2"] = np.where(sub["zone"].eq("anchor_good"), "anchor_good", "deviation")
    out = []
    for f in features:
        a = sub.loc[sub["zone2"].eq("anchor_good"), f].to_numpy(float)
        b = sub.loc[sub["zone2"].eq("deviation"), f].to_numpy(float)
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        if len(a) < 10 or len(b) < 10:
            continue
        pooled = np.sqrt(0.5 * (np.nanvar(a) + np.nanvar(b)))
        out.append(
            {
                "feature": f,
                "good_mean": float(np.nanmean(a)),
                "dev_mean": float(np.nanmean(b)),
                "dev_minus_good": float(np.nanmean(b) - np.nanmean(a)),
                "cohens_d": float((np.nanmean(b) - np.nanmean(a)) / pooled) if pooled > 1e-12 else np.nan,
                "good_p50": float(np.nanpercentile(a, 50)),
                "dev_p50": float(np.nanpercentile(b, 50)),
                "n_good": int(len(a)),
                "n_dev": int(len(b)),
            }
        )
    return pd.DataFrame(out).sort_values("cohens_d", key=lambda s: s.abs(), ascending=False)


def intra_well_effect_table(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Aggregate dev-good feature shifts after computing them within each well.

    This avoids a pooled-line artifact where a feature looks useful only because
    hard wells differ globally from easy wells.
    """
    sub = rows[rows["zone"].isin(["anchor_good", "deviation", "strong_deviation"]) & rows["eval_mask"]].copy()
    sub["zone2"] = np.where(sub["zone"].eq("anchor_good"), "anchor_good", "deviation")
    per_well = []
    for well, g in sub.groupby("well", sort=False):
        good = g["zone2"].eq("anchor_good")
        dev = g["zone2"].eq("deviation")
        if good.sum() < 25 or dev.sum() < 25:
            continue
        row = {"well": well, "n_good": int(good.sum()), "n_dev": int(dev.sum())}
        for f in features:
            a = g.loc[good, f].to_numpy(float)
            b = g.loc[dev, f].to_numpy(float)
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if len(a) < 25 or len(b) < 25:
                row[f"{f}__dev_minus_good"] = np.nan
                row[f"{f}__abs_dev_minus_good"] = np.nan
                continue
            d = float(np.nanmean(b) - np.nanmean(a))
            row[f"{f}__dev_minus_good"] = d
            row[f"{f}__abs_dev_minus_good"] = abs(d)
        per_well.append(row)
    per_well_df = pd.DataFrame(per_well)
    out = []
    for f in features:
        col = f"{f}__dev_minus_good"
        if col not in per_well_df:
            continue
        d = per_well_df[col].to_numpy(float)
        d = d[np.isfinite(d)]
        if len(d) < 5:
            continue
        out.append(
            {
                "feature": f,
                "n_wells": int(len(d)),
                "median_dev_minus_good": float(np.nanmedian(d)),
                "mean_dev_minus_good": float(np.nanmean(d)),
                "p25_dev_minus_good": float(np.nanpercentile(d, 25)),
                "p75_dev_minus_good": float(np.nanpercentile(d, 75)),
                "median_abs_dev_minus_good": float(np.nanmedian(np.abs(d))),
                "frac_positive": float(np.nanmean(d > 0)),
                "frac_negative": float(np.nanmean(d < 0)),
            }
        )
    return pd.DataFrame(out).sort_values("median_abs_dev_minus_good", ascending=False)


def plot_inter_well(row_df: pd.DataFrame, well_df: pd.DataFrame, effects: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_features = effects["feature"].head(8).tolist()
    if plot_features:
        fig, axes = plt.subplots(len(plot_features), 1, figsize=(12, 3.0 * len(plot_features)), constrained_layout=True)
        if len(plot_features) == 1:
            axes = [axes]
        sub = row_df[row_df["eval_mask"] & row_df["zone"].isin(["anchor_good", "deviation", "strong_deviation"])].copy()
        sub["zone2"] = np.where(sub["zone"].eq("anchor_good"), "anchor_good", "deviation")
        for ax, feat in zip(axes, plot_features):
            data = [
                sub.loc[sub["zone2"].eq("anchor_good"), feat].replace([np.inf, -np.inf], np.nan).dropna().sample(
                    min(5000, sub["zone2"].eq("anchor_good").sum()), random_state=42
                ),
                sub.loc[sub["zone2"].eq("deviation"), feat].replace([np.inf, -np.inf], np.nan).dropna().sample(
                    min(5000, sub["zone2"].eq("deviation").sum()), random_state=42
                ),
            ]
            ax.boxplot(data, tick_labels=["anchor_good", "deviation"], showfliers=False)
            ax.set_title(feat)
        fig.savefig(out_dir / "inter_well_top_feature_boxplots.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes[0, 0].hist(well_df["anchor_rmse"].dropna(), bins=40, color="0.35")
    axes[0, 0].set_title("Per-well anchor RMSE")
    axes[0, 1].scatter(well_df["frac_deviation"], well_df["anchor_rmse"], s=10, alpha=0.6)
    axes[0, 1].set_xlabel("fraction deviation")
    axes[0, 1].set_ylabel("anchor RMSE")
    axes[1, 0].scatter(well_df["delta_sign_changes"], well_df["anchor_rmse"], s=10, alpha=0.6)
    axes[1, 0].set_xlabel("delta sign changes")
    axes[1, 0].set_ylabel("anchor RMSE")
    axes[1, 1].scatter(well_df["n_deviation_segments"], well_df["anchor_rmse"], s=10, alpha=0.6)
    axes[1, 1].set_xlabel("n deviation segments")
    axes[1, 1].set_ylabel("anchor RMSE")
    fig.savefig(out_dir / "inter_well_anchor_deviation_summary.png", dpi=160)
    plt.close(fig)


def choose_example_wells(well_df: pd.DataFrame, cfg: CFG) -> list[str]:
    good = well_df.sort_values(["anchor_rmse", "frac_deviation"]).head(4)["well"].tolist()
    mixed = well_df[
        (well_df["frac_anchor_good"] > 0.15)
        & (well_df["frac_deviation"] > 0.15)
        & (well_df["n_deviation_segments"] >= 2)
    ].sort_values(["n_deviation_segments", "anchor_rmse"], ascending=[False, False]).head(4)["well"].tolist()
    hard = well_df.sort_values(["anchor_rmse", "abs_delta_p95"], ascending=False).head(4)["well"].tolist()
    out = []
    for w in good + mixed + hard:
        if w not in out:
            out.append(w)
    return out[: cfg.max_example_wells]


def write_report(well_df: pd.DataFrame, effects: pd.DataFrame, intra_effects: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Anchor Deviation Zone Analysis",
        "",
        "Definitions:",
        f"- anchor_good: `abs(TVT_true - TVT_anchor) <= {cfg.good_ft:g} ft`",
        f"- deviation: `abs(TVT_true - TVT_anchor) >= {cfg.deviation_ft:g} ft`",
        f"- strong_deviation: `abs(TVT_true - TVT_anchor) >= {cfg.strong_ft:g} ft`",
        "",
        "Dataset summary:",
        f"- wells: {len(well_df)}",
        f"- median anchor RMSE: {well_df['anchor_rmse'].median():.3f} ft",
        f"- p90 anchor RMSE: {well_df['anchor_rmse'].quantile(0.90):.3f} ft",
        f"- median deviation fraction: {well_df['frac_deviation'].median():.3f}",
        "",
        "Top inter-well differences between anchor_good and deviation rows:",
        "",
    ]
    if len(effects):
        lines.append("```text")
        lines.append(effects.head(12).to_string(index=False))
        lines.append("```")
    lines.extend(["", "Top within-well dev-good shifts, aggregated per well:", ""])
    if len(intra_effects):
        lines.append("```text")
        lines.append(intra_effects.head(12).to_string(index=False))
        lines.append("```")
    lines.extend(
        [
            "",
            "Files:",
            "- `row_zone_stats.csv`: row-level eval diagnostics.",
            "- `per_well_zone_summary.csv`: per-well regime summary.",
            "- `inter_well_feature_effects.csv`: aggregate differences.",
            "- `intra_well_feature_effects.csv`: per-well dev-good shifts aggregated across wells.",
            "- `intra_well_examples/*.png`: within-well comparisons.",
            "- `inter_well/*.png`: global plots.",
        ]
    )
    (cfg.out_dir / "anchor_deviation_zone_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--good-ft", type=float, default=CFG.good_ft)
    p.add_argument("--deviation-ft", type=float, default=CFG.deviation_ft)
    p.add_argument("--strong-ft", type=float, default=CFG.strong_ft)
    p.add_argument("--rolling-rows", type=int, default=CFG.rolling_rows)
    p.add_argument("--max-example-wells", type=int, default=CFG.max_example_wells)
    p.add_argument("--limit-wells", type=int, default=0)
    args = p.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        good_ft=args.good_ft,
        deviation_ft=args.deviation_ft,
        strong_ft=args.strong_ft,
        rolling_rows=args.rolling_rows,
        max_example_wells=args.max_example_wells,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    wells = load_train_wells(cfg.data_dir)
    if args.limit_wells:
        wells = wells[: args.limit_wells]

    frames = []
    summaries = []
    for i, well in enumerate(wells, 1):
        if i % 100 == 0:
            print(f"[anchor-zones] {i}/{len(wells)}")
        df = build_well_frame(well, cfg)
        if df is None:
            continue
        frames.append(df)
        summaries.append(summarize_well(df, cfg))
    row_df = pd.concat(frames, ignore_index=True)
    well_df = pd.DataFrame(summaries).replace([np.inf, -np.inf], np.nan)

    row_df.to_csv(cfg.out_dir / "row_zone_stats.csv", index=False)
    well_df.to_csv(cfg.out_dir / "per_well_zone_summary.csv", index=False)

    features = [
        "GR",
        "abs_dGR_dMD",
        "GR_roll_std",
        "GR_roll_range",
        "GR_residual",
        "Z_slope",
        "XY_speed",
        "nearest_surface_abs_dist",
    ] + [f"dist_{s}_Z" for s in SURFACES if f"dist_{s}_Z" in row_df.columns]
    effects = effect_table(row_df, features)
    effects.to_csv(cfg.out_dir / "inter_well_feature_effects.csv", index=False)
    intra_effects = intra_well_effect_table(row_df, features)
    intra_effects.to_csv(cfg.out_dir / "intra_well_feature_effects.csv", index=False)

    example_dir = cfg.out_dir / "intra_well_examples"
    for well in choose_example_wells(well_df, cfg):
        plot_intra_well(row_df[row_df["well"].eq(well)].copy(), cfg, example_dir)
    plot_inter_well(row_df, well_df, effects, cfg.out_dir / "inter_well")
    write_report(well_df, effects, intra_effects, cfg)
    print(f"[anchor-zones] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
