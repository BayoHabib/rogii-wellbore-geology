#!/usr/bin/env python3
"""Validate the anchor-as-motif-dictionary formulation.

Formulation under test:

1. The known anchor zone provides an initial GR motif dictionary.
2. When a later GR motif matches this dictionary, the correct interpretation is
   usually TVT_true ~= TVT_anchor.
3. Motifs that do not match the anchor dictionary become new motifs. Their
   relationship to anchor motifs should explain whether TVT is above or below
   the anchor before consulting the typewell.

This script is diagnostic only. It uses TVT_true only to score and visualize the
motif assignments on train wells.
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
    out_dir: Path = Path("outputs/anchor_motif_dictionary")
    window_rows: int = 65
    stride_rows: int = 5
    anchor_good_ft: float = 2.0
    deviation_ft: float = 8.0
    anchor_dict_stride: int = 5
    max_anchor_prototypes: int = 256
    online_match_threshold: float = 0.18
    max_online_prototypes: int = 128
    min_finite_frac: float = 0.80
    max_example_wells: int = 12


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def fill_nan_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = x.copy()
    idx = np.arange(len(out))
    ok = np.isfinite(out)
    if ok.sum() == 0:
        return np.zeros_like(out, dtype=np.float32)
    if ok.sum() == 1:
        out[~ok] = out[ok][0]
        return out.astype(np.float32)
    out[~ok] = np.interp(idx[~ok], idx[ok], out[ok])
    return out.astype(np.float32)


def motif_vector(gr: np.ndarray, center: int, window: int) -> np.ndarray | None:
    half = window // 2
    lo = center - half
    hi = center + half + 1
    if lo < 0 or hi > len(gr):
        return None
    w = gr[lo:hi].astype(float)
    finite_frac = np.isfinite(w).mean()
    if finite_frac < 0.80:
        return None
    w = fill_nan_1d(w)
    # Preserve both shape and amplitude context: first part is local normalized
    # shape, second part is a lightly scaled raw level/range summary repeated as
    # channels in vector form.
    mean = float(np.mean(w))
    std = float(np.std(w) + 1e-6)
    shape = (w - mean) / std
    level = np.full_like(shape, mean / 120.0)
    spread = np.full_like(shape, std / 30.0)
    slope = np.gradient(w).astype(np.float32) / 20.0
    vec = np.concatenate([shape, level, spread, slope]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return vec / norm


def cosine_distance_to_bank(vec: np.ndarray, bank: np.ndarray) -> tuple[float, int]:
    if bank.size == 0:
        return np.inf, -1
    sims = bank @ vec
    j = int(np.argmax(sims))
    return float(1.0 - sims[j]), j


def farthest_subsample(vectors: list[np.ndarray], max_n: int) -> np.ndarray:
    if not vectors:
        return np.empty((0, 1), dtype=np.float32)
    arr = np.stack(vectors).astype(np.float32)
    if len(arr) <= max_n:
        return arr
    chosen = [0]
    min_dist = np.full(len(arr), np.inf, dtype=np.float32)
    for _ in range(1, max_n):
        sims = arr @ arr[chosen[-1]]
        dist = 1.0 - sims
        min_dist = np.minimum(min_dist, dist)
        j = int(np.argmax(min_dist))
        chosen.append(j)
    return arr[chosen]


def load_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv"))


def analyze_well(well: str, cfg: CFG) -> tuple[pd.DataFrame | None, dict | None]:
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
    known = np.isfinite(tvt_input) & np.isfinite(gr)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt) & np.isfinite(gr)
    if eval_mask.sum() < 50 or known.sum() < cfg.window_rows:
        return None, None

    anchor_vectors: list[np.ndarray] = []
    known_idx = np.flatnonzero(known)
    for center in known_idx[:: cfg.anchor_dict_stride]:
        v = motif_vector(gr, int(center), cfg.window_rows)
        if v is not None:
            anchor_vectors.append(v)
    anchor_bank = farthest_subsample(anchor_vectors, cfg.max_anchor_prototypes)
    if len(anchor_bank) == 0:
        return None, None

    rows = []
    online_bank = anchor_bank.copy()
    online_origin = ["anchor"] * len(anchor_bank)
    centers = np.flatnonzero(eval_mask)[:: cfg.stride_rows]
    for center in centers:
        center = int(center)
        v = motif_vector(gr, center, cfg.window_rows)
        if v is None:
            continue
        d_anchor, j_anchor = cosine_distance_to_bank(v, anchor_bank)
        d_online, j_online = cosine_distance_to_bank(v, online_bank)
        matched_anchor = d_anchor <= cfg.online_match_threshold
        matched_existing = d_online <= cfg.online_match_threshold
        if matched_existing:
            motif_id = j_online
            motif_origin = online_origin[j_online]
        else:
            motif_id = len(online_bank)
            motif_origin = "novel"
            if len(online_bank) < cfg.max_anchor_prototypes + cfg.max_online_prototypes:
                online_bank = np.vstack([online_bank, v[None]])
                online_origin.append("novel")
        d = float(delta[center])
        abs_d = abs(d)
        rows.append(
            {
                "well": well,
                "row_id": center,
                "MD": float(md[center]),
                "GR": float(gr[center]),
                "TVT_true": float(tvt[center]),
                "TVT_anchor": float(anchor[center]),
                "delta_tvt_anchor": d,
                "abs_delta": abs_d,
                "delta_sign": 0 if abs_d <= cfg.anchor_good_ft else (1 if d > 0 else -1),
                "anchor_good": bool(abs_d <= cfg.anchor_good_ft),
                "deviation": bool(abs_d >= cfg.deviation_ft),
                "anchor_motif_distance": d_anchor,
                "anchor_proto_id": j_anchor,
                "matched_anchor_motif": bool(matched_anchor),
                "matched_existing_motif": bool(matched_existing),
                "online_motif_id": int(motif_id),
                "online_motif_origin": motif_origin,
                "n_online_motifs": int(len(online_bank)),
            }
        )

    if not rows:
        return None, None
    df = pd.DataFrame(rows)
    pred_anchor = df["matched_anchor_motif"].to_numpy(bool)
    true_anchor = df["anchor_good"].to_numpy(bool)
    pred_nonanchor = ~pred_anchor
    true_dev = df["deviation"].to_numpy(bool)
    summary = {
        "well": well,
        "n_eval_samples": int(len(df)),
        "n_anchor_prototypes": int(len(anchor_bank)),
        "n_online_motifs_final": int(df["n_online_motifs"].iloc[-1]),
        "anchor_rmse_sampled": float(np.sqrt(np.nanmean(df["delta_tvt_anchor"].to_numpy(float) ** 2))),
        "frac_anchor_good": float(true_anchor.mean()),
        "frac_deviation": float(true_dev.mean()),
        "frac_matched_anchor_motif": float(pred_anchor.mean()),
        "anchor_match_precision_for_anchor_good": float((pred_anchor & true_anchor).sum() / max(pred_anchor.sum(), 1)),
        "anchor_match_recall_for_anchor_good": float((pred_anchor & true_anchor).sum() / max(true_anchor.sum(), 1)),
        "nonanchor_precision_for_deviation": float((pred_nonanchor & true_dev).sum() / max(pred_nonanchor.sum(), 1)),
        "nonanchor_recall_for_deviation": float((pred_nonanchor & true_dev).sum() / max(true_dev.sum(), 1)),
        "mean_dist_anchor_good": float(np.nanmean(df.loc[df["anchor_good"], "anchor_motif_distance"])) if true_anchor.any() else np.nan,
        "mean_dist_deviation": float(np.nanmean(df.loc[df["deviation"], "anchor_motif_distance"])) if true_dev.any() else np.nan,
    }
    return df, summary


def choose_examples(summary_df: pd.DataFrame, cfg: CFG) -> list[str]:
    good = summary_df.sort_values("anchor_rmse_sampled").head(3)["well"].tolist()
    useful = summary_df[
        (summary_df["frac_anchor_good"] > 0.10)
        & (summary_df["frac_deviation"] > 0.10)
        & (summary_df["mean_dist_deviation"] > summary_df["mean_dist_anchor_good"])
    ].sort_values("nonanchor_precision_for_deviation", ascending=False).head(5)["well"].tolist()
    hard = summary_df.sort_values("anchor_rmse_sampled", ascending=False).head(4)["well"].tolist()
    out = []
    for w in good + useful + hard:
        if w not in out:
            out.append(w)
    return out[: cfg.max_example_wells]


def plot_well(df: pd.DataFrame, cfg: CFG, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = df["MD"].to_numpy(float)
    delta = df["delta_tvt_anchor"].to_numpy(float)
    matched_anchor = df["matched_anchor_motif"].to_numpy(bool)
    dev = df["deviation"].to_numpy(bool)
    sign = df["delta_sign"].to_numpy(int)

    fig, axes = plt.subplots(5, 1, figsize=(18, 15), constrained_layout=True)
    fig.suptitle(
        f"{df['well'].iloc[0]} anchor motif dictionary | "
        f"matched_anchor={matched_anchor.mean():.2f} deviation={dev.mean():.2f}",
        fontsize=15,
    )

    ax = axes[0]
    ax.plot(md, df["GR"], color="0.70", lw=0.8, label="sampled GR centers")
    ax.scatter(md[matched_anchor], df.loc[matched_anchor, "GR"], s=12, color="#2ca02c", label="anchor-like motif")
    ax.scatter(md[~matched_anchor], df.loc[~matched_anchor, "GR"], s=12, color="#d62728", label="non-anchor motif")
    ax.set_ylabel("GR")
    ax.legend(loc="upper right", ncol=2)

    ax = axes[1]
    ax.axhline(0, color="0.2", lw=0.8)
    ax.axhline(cfg.anchor_good_ft, color="#2ca02c", lw=0.8, ls="--")
    ax.axhline(-cfg.anchor_good_ft, color="#2ca02c", lw=0.8, ls="--")
    ax.axhline(cfg.deviation_ft, color="#d62728", lw=0.8, ls="--")
    ax.axhline(-cfg.deviation_ft, color="#d62728", lw=0.8, ls="--")
    ax.plot(md, delta, color="#1f77b4", lw=1.0)
    ax.scatter(md[sign > 0], delta[sign > 0], s=10, color="#b2182b", label="TVT above anchor")
    ax.scatter(md[sign < 0], delta[sign < 0], s=10, color="#2166ac", label="TVT below anchor")
    ax.set_ylabel("TVT - anchor")
    ax.legend(loc="upper right", ncol=2)

    ax = axes[2]
    ax.plot(md, df["anchor_motif_distance"], color="#9467bd", lw=1.0)
    ax.axhline(cfg.online_match_threshold, color="0.25", lw=0.8, ls="--", label="match threshold")
    ax.set_ylabel("distance to anchor motifs")
    ax.legend(loc="upper right")

    ax = axes[3]
    ax.step(md, df["online_motif_id"], where="mid", color="#ff7f0e", lw=0.9)
    ax.set_ylabel("online motif id")

    ax = axes[4]
    sc = ax.scatter(df["anchor_motif_distance"], delta, s=10, c=md, cmap="viridis", alpha=0.75)
    ax.axhline(0, color="0.2", lw=0.8)
    ax.axvline(cfg.online_match_threshold, color="0.25", lw=0.8, ls="--")
    fig.colorbar(sc, ax=ax, label="MD")
    ax.set_xlabel("distance to anchor motifs")
    ax.set_ylabel("TVT-anchor")
    axes[4].set_title("distance-to-anchor vs signed TVT departure")

    for ax in axes[:4]:
        ax.set_xlim(float(np.nanmin(md)), float(np.nanmax(md)))
    axes[3].set_xlabel("MD")

    fig.savefig(out_dir / f"{df['well'].iloc[0]}_anchor_motif_dictionary.png", dpi=160)
    plt.close(fig)


def plot_global(rows: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = rows.sample(min(len(rows), 100000), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes[0, 0].scatter(sample["anchor_motif_distance"], sample["abs_delta"], s=3, alpha=0.15)
    axes[0, 0].set_xlabel("distance to anchor motifs")
    axes[0, 0].set_ylabel("|TVT-anchor|")
    axes[0, 1].boxplot(
        [
            sample.loc[sample["anchor_good"], "anchor_motif_distance"].dropna(),
            sample.loc[sample["deviation"], "anchor_motif_distance"].dropna(),
        ],
        tick_labels=["anchor_good", "deviation"],
        showfliers=False,
    )
    axes[0, 1].set_ylabel("distance to anchor motifs")
    axes[1, 0].scatter(summary["frac_matched_anchor_motif"], summary["anchor_rmse_sampled"], s=10, alpha=0.6)
    axes[1, 0].set_xlabel("fraction matched anchor motif")
    axes[1, 0].set_ylabel("anchor RMSE sampled")
    axes[1, 1].scatter(summary["nonanchor_precision_for_deviation"], summary["nonanchor_recall_for_deviation"], s=10, alpha=0.6)
    axes[1, 1].set_xlabel("non-anchor precision for deviation")
    axes[1, 1].set_ylabel("non-anchor recall for deviation")
    fig.savefig(out_dir / "global_anchor_motif_diagnostics.png", dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Anchor Motif Dictionary Analysis",
        "",
        "Core formulation:",
        "- known anchor-zone GR motifs form the initial dictionary;",
        "- later anchor-like motifs imply `TVT_true ~= TVT_anchor`;",
        "- non-anchor motifs are new regimes whose signed TVT departure must be interpreted before typewell search.",
        "",
        "Configuration:",
        f"- window_rows: {cfg.window_rows}",
        f"- stride_rows: {cfg.stride_rows}",
        f"- anchor_good_ft: {cfg.anchor_good_ft:g}",
        f"- deviation_ft: {cfg.deviation_ft:g}",
        f"- online_match_threshold: {cfg.online_match_threshold:g}",
        "",
        "Aggregate summary:",
        f"- wells analyzed: {len(summary)}",
        f"- median sampled anchor RMSE: {summary['anchor_rmse_sampled'].median():.3f} ft",
        f"- median fraction anchor-like motifs: {summary['frac_matched_anchor_motif'].median():.3f}",
        f"- median anchor-like precision for anchor-good: {summary['anchor_match_precision_for_anchor_good'].median():.3f}",
        f"- median anchor-like recall for anchor-good: {summary['anchor_match_recall_for_anchor_good'].median():.3f}",
        f"- median non-anchor precision for deviation: {summary['nonanchor_precision_for_deviation'].median():.3f}",
        f"- median non-anchor recall for deviation: {summary['nonanchor_recall_for_deviation'].median():.3f}",
        "",
        "Top wells where non-anchor motifs most cleanly indicate deviation:",
        "",
        "```text",
        summary.sort_values("nonanchor_precision_for_deviation", ascending=False)
        .head(12)
        .to_string(index=False),
        "```",
        "",
        "Files:",
        "- `motif_rows.csv`: sampled motif centers and assignments.",
        "- `motif_well_summary.csv`: per-well metrics.",
        "- `examples/*.png`: intra-well motif diagnostics.",
        "- `global/global_anchor_motif_diagnostics.png`: global motif diagnostics.",
    ]
    (cfg.out_dir / "anchor_motif_dictionary_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--window-rows", type=int, default=CFG.window_rows)
    p.add_argument("--stride-rows", type=int, default=CFG.stride_rows)
    p.add_argument("--anchor-good-ft", type=float, default=CFG.anchor_good_ft)
    p.add_argument("--deviation-ft", type=float, default=CFG.deviation_ft)
    p.add_argument("--online-match-threshold", type=float, default=CFG.online_match_threshold)
    p.add_argument("--limit-wells", type=int, default=0)
    args = p.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        window_rows=args.window_rows,
        stride_rows=args.stride_rows,
        anchor_good_ft=args.anchor_good_ft,
        deviation_ft=args.deviation_ft,
        online_match_threshold=args.online_match_threshold,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    wells = load_wells(cfg.data_dir)
    if args.limit_wells:
        wells = wells[: args.limit_wells]

    all_rows: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for i, well in enumerate(wells, 1):
        if i % 100 == 0:
            print(f"[anchor-motif] {i}/{len(wells)}")
        df, summary = analyze_well(well, cfg)
        if df is None or summary is None:
            continue
        all_rows.append(df)
        summaries.append(summary)

    rows = pd.concat(all_rows, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    rows.to_csv(cfg.out_dir / "motif_rows.csv", index=False)
    summary_df.to_csv(cfg.out_dir / "motif_well_summary.csv", index=False)

    example_dir = cfg.out_dir / "examples"
    for well in choose_examples(summary_df, cfg):
        plot_well(rows[rows["well"].eq(well)].copy(), cfg, example_dir)
    plot_global(rows, summary_df, cfg.out_dir / "global")
    write_report(summary_df, cfg)
    print(f"[anchor-motif] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
