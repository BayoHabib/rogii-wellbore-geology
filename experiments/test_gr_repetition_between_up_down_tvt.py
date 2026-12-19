#!/usr/bin/env python3
"""Test whether similar GR motifs repeat between TVT up/down movements.

Hypothesis:
    Between an upward and a downward movement of TVT-anchor, a quasi-identical
    GR signal can repeat.

Operational test:
    - Build consecutive period transitions from GR period motifs.
    - Label each current period by the direction of d(TVT-anchor):
        up / down / flat.
    - For each up period, find the nearest down period motif in the same well
      and same period family.  Do the symmetric down->up search.
    - Compare those nearest opposite-direction distances to nearest
      same-direction distances and random within-well distances.

The output is diagnostic: tables, global distributions, and per-well overlays
of repeated up/down motifs.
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

from analyze_gr_period_motifs import period_vector


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    out_dir: Path = Path("outputs/gr_repetition_between_up_down_tvt")
    resample_n: int = 128
    min_abs_d_delta_ft: float = 1.0
    max_examples: int = 12
    random_pairs_per_group: int = 64
    close_distance_threshold: float = 0.20


def load_horizontal(cfg: CFG, well: str) -> pd.DataFrame | None:
    path = cfg.data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    if not {"MD", "GR", "TVT", "TVT_input"}.issubset(h.columns):
        return None
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta_anchor"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    h["eval_zone"] = ~np.isfinite(h["TVT_input"].to_numpy(float))
    return h


def direction(d_delta: float, thr: float) -> str:
    if d_delta >= thr:
        return "up"
    if d_delta <= -thr:
        return "down"
    return "flat"


def build_period_vectors(cfg: CFG, h: pd.DataFrame, periods: pd.DataFrame) -> dict[int, np.ndarray]:
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    out: dict[int, np.ndarray] = {}
    for _, r in periods.iterrows():
        v, _ = period_vector(md, gr, int(r["i0"]), int(r["i1"]), cfg.resample_n)
        if v is not None:
            out[int(r["period_id"])] = v
    return out


def build_transition_period_rows(cfg: CFG, periods: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[int, np.ndarray]]]:
    p = periods.copy()
    for c in ["period_id", "i0", "i1", "MD0", "MD1", "MD_mid", "delta_median", "gr_mean", "gr_min", "gr_max", "gr_range"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p[p["in_eval_zone"].astype(bool)].copy()
    h_cache: dict[str, pd.DataFrame] = {}
    vec_cache: dict[str, dict[int, np.ndarray]] = {}
    rows = []
    for (well, ptype), g in p.groupby(["well", "period_type"]):
        h = h_cache.get(str(well))
        if h is None:
            h = load_horizontal(cfg, str(well))
            if h is None:
                continue
            h_cache[str(well)] = h
        if str(well) not in vec_cache:
            vec_cache[str(well)] = build_period_vectors(cfg, h, p[p["well"].eq(well)])
        vectors = vec_cache[str(well)]
        g = g.sort_values("MD_mid").reset_index(drop=True)
        for i in range(1, len(g)):
            prev = g.iloc[i - 1]
            cur = g.iloc[i]
            pid = int(cur["period_id"])
            if pid not in vectors:
                continue
            d_delta = float(cur["delta_median"] - prev["delta_median"])
            rows.append(
                {
                    "well": str(well),
                    "period_type": str(ptype),
                    "prev_period_id": int(prev["period_id"]),
                    "period_id": pid,
                    "MD0": float(cur["MD0"]),
                    "MD1": float(cur["MD1"]),
                    "MD_mid": float(cur["MD_mid"]),
                    "delta_prev": float(prev["delta_median"]),
                    "delta_cur": float(cur["delta_median"]),
                    "d_delta": d_delta,
                    "direction": direction(d_delta, cfg.min_abs_d_delta_ft),
                    "gr_mean": float(cur["gr_mean"]),
                    "gr_min": float(cur["gr_min"]),
                    "gr_max": float(cur["gr_max"]),
                    "gr_range": float(cur["gr_range"]),
                }
            )
    return pd.DataFrame(rows), vec_cache


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or len(a) != len(b):
        return np.nan
    return float(1.0 - np.dot(a, b))


def nearest_rows_for_group(group: pd.DataFrame, vectors: dict[int, np.ndarray], cfg: CFG) -> list[dict]:
    out = []
    rng = np.random.default_rng(42)
    for src_dir, tgt_dir in [("up", "down"), ("down", "up")]:
        src = group[group["direction"].eq(src_dir)].copy()
        tgt = group[group["direction"].eq(tgt_dir)].copy()
        same = group[group["direction"].eq(src_dir)].copy()
        if src.empty or tgt.empty:
            continue
        tgt_ids = [int(x) for x in tgt["period_id"] if int(x) in vectors]
        same_ids = [int(x) for x in same["period_id"] if int(x) in vectors]
        for _, r in src.iterrows():
            pid = int(r["period_id"])
            if pid not in vectors:
                continue
            v = vectors[pid]
            opp = [(tid, cosine_distance(v, vectors[tid])) for tid in tgt_ids if tid in vectors]
            opp = [(tid, d) for tid, d in opp if np.isfinite(d)]
            if not opp:
                continue
            best_opp_id, best_opp_dist = min(opp, key=lambda x: x[1])
            same_candidates = [sid for sid in same_ids if sid != pid]
            best_same_id, best_same_dist = (-1, np.nan)
            if same_candidates:
                sd = [(sid, cosine_distance(v, vectors[sid])) for sid in same_candidates if sid in vectors]
                sd = [(sid, d) for sid, d in sd if np.isfinite(d)]
                if sd:
                    best_same_id, best_same_dist = min(sd, key=lambda x: x[1])
            random_dist = np.nan
            all_ids = [int(x) for x in group["period_id"] if int(x) in vectors and int(x) != pid]
            if all_ids:
                sample_ids = rng.choice(all_ids, size=min(len(all_ids), cfg.random_pairs_per_group), replace=False)
                ds = [cosine_distance(v, vectors[int(sid)]) for sid in sample_ids]
                random_dist = float(np.nanmedian(ds))
            opp_row = group[group["period_id"].eq(best_opp_id)].iloc[0]
            out.append(
                {
                    "well": str(r["well"]),
                    "period_type": str(r["period_type"]),
                    "src_period_id": pid,
                    "src_direction": src_dir,
                    "src_MD_mid": float(r["MD_mid"]),
                    "src_delta_cur": float(r["delta_cur"]),
                    "src_d_delta": float(r["d_delta"]),
                    "match_period_id": int(best_opp_id),
                    "match_direction": tgt_dir,
                    "match_MD_mid": float(opp_row["MD_mid"]),
                    "match_delta_cur": float(opp_row["delta_cur"]),
                    "match_d_delta": float(opp_row["d_delta"]),
                    "opposite_distance": float(best_opp_dist),
                    "same_direction_nearest_distance": float(best_same_dist),
                    "random_within_group_median_distance": float(random_dist),
                    "MD_separation": float(abs(float(r["MD_mid"]) - float(opp_row["MD_mid"]))),
                    "delta_level_separation": float(abs(float(r["delta_cur"]) - float(opp_row["delta_cur"]))),
                    "close_opposite": bool(best_opp_dist <= cfg.close_distance_threshold),
                }
            )
    return out


def analyze_pairs(rows: pd.DataFrame, vec_cache: dict[str, dict[int, np.ndarray]], cfg: CFG) -> pd.DataFrame:
    pair_rows = []
    for (well, ptype), g in rows.groupby(["well", "period_type"]):
        vectors = vec_cache.get(str(well), {})
        pair_rows.extend(nearest_rows_for_group(g, vectors, cfg))
    return pd.DataFrame(pair_rows)


def summarize(pair_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_type = (
        pair_rows.groupby(["period_type", "src_direction"], observed=True)
        .agg(
            n=("opposite_distance", "size"),
            median_opposite_distance=("opposite_distance", "median"),
            p25_opposite_distance=("opposite_distance", lambda s: float(np.nanpercentile(s, 25))),
            p10_opposite_distance=("opposite_distance", lambda s: float(np.nanpercentile(s, 10))),
            frac_close_opposite=("close_opposite", "mean"),
            median_same_direction_distance=("same_direction_nearest_distance", "median"),
            median_random_distance=("random_within_group_median_distance", "median"),
            median_MD_separation=("MD_separation", "median"),
            median_delta_level_separation=("delta_level_separation", "median"),
        )
        .reset_index()
    )
    by_well = (
        pair_rows.groupby("well", observed=True)
        .agg(
            n=("opposite_distance", "size"),
            median_opposite_distance=("opposite_distance", "median"),
            frac_close_opposite=("close_opposite", "mean"),
            median_same_direction_distance=("same_direction_nearest_distance", "median"),
            median_random_distance=("random_within_group_median_distance", "median"),
            median_delta_level_separation=("delta_level_separation", "median"),
            max_abs_src_d_delta=("src_d_delta", lambda s: float(np.nanmax(np.abs(s)))),
        )
        .reset_index()
        .sort_values(["frac_close_opposite", "median_opposite_distance"], ascending=[False, True])
    )
    return by_type, by_well


def motif_raw(h: pd.DataFrame, period_row: pd.Series, n: int = 128) -> np.ndarray:
    i0 = int(period_row["MD0"])
    # This helper is not used for indexing; kept for clarity.
    raise NotImplementedError


def resample_segment(h: pd.DataFrame, md0: float, md1: float, n: int) -> np.ndarray:
    seg = h[(h["MD"] >= md0) & (h["MD"] <= md1)].copy()
    if len(seg) < 4:
        return np.full(n, np.nan)
    gr = seg["GR"].to_numpy(float)
    ok = np.isfinite(gr)
    if ok.sum() < 2:
        return np.full(n, np.nan)
    x = np.linspace(0, 1, len(gr))
    xi = np.linspace(0, 1, n)
    return np.interp(xi, x[ok], gr[ok])


def plot_global(pair_rows: pd.DataFrame, cfg: CFG) -> None:
    out = cfg.out_dir / "global"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    bins = np.linspace(0, 1.2, 80)
    axes[0, 0].hist(pair_rows["opposite_distance"].dropna(), bins=bins, alpha=0.65, label="nearest opposite up/down")
    axes[0, 0].hist(pair_rows["same_direction_nearest_distance"].dropna(), bins=bins, alpha=0.45, label="nearest same direction")
    axes[0, 0].hist(pair_rows["random_within_group_median_distance"].dropna(), bins=bins, alpha=0.35, label="random median")
    axes[0, 0].axvline(cfg.close_distance_threshold, color="black", ls="--", lw=1)
    axes[0, 0].set_xlabel("cosine distance between GR period motifs")
    axes[0, 0].set_ylabel("count")
    axes[0, 0].legend()

    for ptype, g in pair_rows.groupby("period_type"):
        axes[0, 1].scatter(g["opposite_distance"], g["delta_level_separation"], s=7, alpha=0.18, label=ptype)
    axes[0, 1].axvline(cfg.close_distance_threshold, color="black", ls="--", lw=1)
    axes[0, 1].set_xlabel("nearest opposite motif distance")
    axes[0, 1].set_ylabel("|delta level separation|")
    axes[0, 1].legend()

    close = pair_rows[pair_rows["close_opposite"]]
    axes[1, 0].hist(close["MD_separation"].dropna(), bins=60, color="tab:purple", alpha=0.75)
    axes[1, 0].set_xlabel("MD separation for close opposite motifs")
    axes[1, 0].set_ylabel("count")

    by_well = pair_rows.groupby("well").agg(frac_close=("close_opposite", "mean"), n=("close_opposite", "size")).reset_index()
    axes[1, 1].scatter(by_well["n"], by_well["frac_close"], s=12, alpha=0.45)
    axes[1, 1].set_xlabel("up/down comparisons per well")
    axes[1, 1].set_ylabel("fraction close opposite motifs")
    fig.savefig(out / "gr_repetition_up_down_global.png", dpi=160)
    plt.close(fig)


def plot_examples(pair_rows: pd.DataFrame, periods: pd.DataFrame, cfg: CFG) -> None:
    out = cfg.out_dir / "examples"
    out.mkdir(parents=True, exist_ok=True)
    pidx = periods.set_index(["well", "period_id"], drop=False)
    chosen = pd.concat(
        [
            pair_rows.sort_values("opposite_distance").head(cfg.max_examples // 2 + 1),
            pair_rows.sort_values(["delta_level_separation", "opposite_distance"], ascending=[False, True]).head(
                cfg.max_examples // 2 + 1
            ),
        ],
        ignore_index=True,
    ).drop_duplicates(["well", "src_period_id", "match_period_id"]).head(cfg.max_examples)
    u = np.linspace(0, 1, cfg.resample_n)
    for _, r in chosen.iterrows():
        well = str(r["well"])
        h = load_horizontal(cfg, well)
        if h is None:
            continue
        try:
            src = pidx.loc[(well, int(r["src_period_id"]))]
            match = pidx.loc[(well, int(r["match_period_id"]))]
        except KeyError:
            continue
        if isinstance(src, pd.DataFrame):
            src = src.iloc[0]
        if isinstance(match, pd.DataFrame):
            match = match.iloc[0]
        src_gr = resample_segment(h, float(src["MD0"]), float(src["MD1"]), cfg.resample_n)
        match_gr = resample_segment(h, float(match["MD0"]), float(match["MD1"]), cfg.resample_n)
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
        fig.suptitle(
            f"{well} {r['period_type']} | {r['src_direction']} motif repeats in {r['match_direction']} "
            f"(dist={r['opposite_distance']:.3f}, delta sep={r['delta_level_separation']:.1f}ft)",
            fontsize=13,
        )
        axes[0].plot(u, src_gr, color="tomato" if r["src_direction"] == "up" else "royalblue", lw=2, label=f"src {r['src_direction']}")
        axes[0].plot(u, match_gr, color="royalblue" if r["src_direction"] == "up" else "tomato", lw=2, alpha=0.8, label=f"match {r['match_direction']}")
        axes[0].set_xlabel("normalized period phase")
        axes[0].set_ylabel("GR")
        axes[0].legend()
        axes[0].grid(alpha=0.15)

        ev = h[h["eval_zone"] & np.isfinite(h["GR"]) & np.isfinite(h["TVT"])].copy()
        md = ev["MD"].to_numpy(float)
        delta = ev["delta_anchor"].to_numpy(float)
        axes[1].scatter(md, ev["GR"], c=delta, cmap="coolwarm", s=5, alpha=0.75)
        axes[1].axvspan(float(src["MD0"]), float(src["MD1"]), color="tomato" if r["src_direction"] == "up" else "royalblue", alpha=0.22)
        axes[1].axvspan(float(match["MD0"]), float(match["MD1"]), color="royalblue" if r["src_direction"] == "up" else "tomato", alpha=0.22)
        axes[1].set_xlabel("MD")
        axes[1].set_ylabel("GR_h colored by delta")
        axes[1].grid(alpha=0.15)
        fig.savefig(out / f"{well}_src{int(r['src_period_id'])}_match{int(r['match_period_id'])}_updown_repeat.png", dpi=160)
        plt.close(fig)


def write_report(by_type: pd.DataFrame, by_well: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# GR Repetition Between TVT Up/Down Movements",
        "",
        "Hypothesis: between upward and downward TVT-anchor movements, a quasi-identical GR signal can repeat.",
        "",
        "A repeated motif is measured by cosine distance between normalized GR period vectors.",
        f"`close_opposite=True` means distance <= {cfg.close_distance_threshold}.",
        "",
        "Summary by period type and source direction:",
        "",
        "```text",
        by_type.to_string(index=False) if not by_type.empty else "<empty>",
        "```",
        "",
        "Wells with strongest repeated up/down motifs:",
        "",
        "```text",
        by_well.head(30).to_string(index=False) if not by_well.empty else "<empty>",
        "```",
    ]
    (cfg.out_dir / "gr_repetition_up_down_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--close-distance-threshold", type=float, default=CFG.close_distance_threshold)
    parser.add_argument("--min-abs-d-delta-ft", type=float, default=CFG.min_abs_d_delta_ft)
    parser.add_argument("--max-examples", type=int, default=CFG.max_examples)
    args = parser.parse_args()
    cfg = CFG(
        out_dir=args.out_dir,
        close_distance_threshold=args.close_distance_threshold,
        min_abs_d_delta_ft=args.min_abs_d_delta_ft,
        max_examples=args.max_examples,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    step_rows, vec_cache = build_transition_period_rows(cfg, periods)
    pair_rows = analyze_pairs(step_rows, vec_cache, cfg)
    by_type, by_well = summarize(pair_rows)
    step_rows.to_csv(cfg.out_dir / "gr_transition_period_rows.csv", index=False)
    pair_rows.to_csv(cfg.out_dir / "gr_up_down_repetition_pairs.csv", index=False)
    by_type.to_csv(cfg.out_dir / "gr_up_down_repetition_by_type.csv", index=False)
    by_well.to_csv(cfg.out_dir / "gr_up_down_repetition_by_well.csv", index=False)
    if not pair_rows.empty:
        plot_global(pair_rows, cfg)
        plot_examples(pair_rows, periods, cfg)
    write_report(by_type, by_well, cfg)
    print(f"[gr-updown-repeat] steps={len(step_rows)} pairs={len(pair_rows)} wrote {cfg.out_dir}")
    print(by_type.to_string(index=False))


if __name__ == "__main__":
    main()
