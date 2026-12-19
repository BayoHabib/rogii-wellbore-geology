#!/usr/bin/env python3
"""Audit ambiguity of typewell GR search in GR rupture regimes.

When GR_h leaves the anchor motif, the physical interpretation is that the
well may have moved to another lithographic signature.  This script asks how
ambiguous that search is:

For each period transition, especially ``changed`` / ``most_changed``:
    1. take the horizontal GR period as a motif,
    2. scan all local typewell GR windows,
    3. compute a correlation score for each candidate TVT center,
    4. measure whether the true TVT is isolated or one of many plausible hits.

The goal is not prediction.  It is an ambiguity audit of the typewell search
surface at rupture events.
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
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    transition_rows: Path = Path("outputs/gr_period_persistence_rule/period_transition_rows.csv")
    out_dir: Path = Path("outputs/typewell_search_ambiguity_on_breaks")
    resample_n: int = 128
    typewell_half_window_ft: float = 8.0
    candidate_step_ft: float = 1.0
    near_top_margin: float = 0.03
    topk: int = 20
    max_rows: int = 6000
    max_examples: int = 18
    min_points: int = 12


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def resample_by_u(values: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(int(n), np.nan, dtype=float)
    x = np.linspace(0.0, 1.0, len(v))
    xi = np.linspace(0.0, 1.0, int(n))
    return np.interp(xi, x[ok], v[ok])


def corr_scores(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    q = robust_z(query).astype(np.float32)
    q = q - np.nanmean(q)
    qn = np.linalg.norm(q)
    if not np.isfinite(qn) or qn < 1e-8:
        return np.full(len(bank), np.nan, dtype=np.float32)
    q = q / qn
    b = bank.astype(np.float32)
    b = b - np.nanmean(b, axis=1, keepdims=True)
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    ok = np.isfinite(bn[:, 0]) & (bn[:, 0] > 1e-8) & np.all(np.isfinite(b), axis=1)
    out = np.full(len(b), np.nan, dtype=np.float32)
    if ok.any():
        out[ok] = (b[ok] / bn[ok]) @ q
    return out


def interp_typewell(tvt_query: np.ndarray, tw: pd.DataFrame) -> np.ndarray:
    tvt = tw["TVT"].to_numpy(float)
    gr = tw["GR"].to_numpy(float)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    if ok.sum() < 2:
        return np.full_like(tvt_query, np.nan, dtype=float)
    order = np.argsort(tvt[ok])
    xp = tvt[ok][order]
    fp = gr[ok][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    return np.interp(tvt_query, xp[keep], fp[keep], left=np.nan, right=np.nan)


def build_typewell_bank(tw: pd.DataFrame, cfg: CFG) -> tuple[np.ndarray, np.ndarray]:
    tvt = tw["TVT"].to_numpy(float)
    tvt = tvt[np.isfinite(tvt)]
    lo = float(np.nanmin(tvt) + cfg.typewell_half_window_ft)
    hi = float(np.nanmax(tvt) - cfg.typewell_half_window_ft)
    centers = np.arange(lo, hi + 1e-6, cfg.candidate_step_ft, dtype=float)
    if len(centers) == 0:
        return centers, np.empty((0, cfg.resample_n), dtype=np.float32)
    u = np.linspace(-cfg.typewell_half_window_ft, cfg.typewell_half_window_ft, cfg.resample_n)
    windows = []
    for c in centers:
        windows.append(interp_typewell(c + u, tw))
    return centers, np.asarray(windows, dtype=np.float32)


def nearest_rank(centers: np.ndarray, scores: np.ndarray, target_tvt: float) -> tuple[int, float, float]:
    valid = np.isfinite(scores)
    if valid.sum() == 0 or not np.isfinite(target_tvt):
        return -1, np.nan, np.nan
    j = int(np.nanargmin(np.abs(centers - target_tvt)))
    order = np.argsort(-scores[valid])
    valid_idx = np.where(valid)[0]
    ranked = valid_idx[order]
    rank = int(np.where(ranked == j)[0][0] + 1) if j in set(ranked.tolist()) else -1
    return rank, float(scores[j]), float(centers[j])


def summarize_scores(
    centers: np.ndarray,
    scores: np.ndarray,
    true_tvt: float,
    anchor_tvt: float,
    cfg: CFG,
) -> dict:
    valid = np.isfinite(scores)
    if valid.sum() == 0:
        return {}
    best_idx = int(np.nanargmax(scores))
    best_score = float(scores[best_idx])
    top_order = np.argsort(-scores[valid])
    valid_idx = np.where(valid)[0]
    ranked = valid_idx[top_order]
    topk_idx = ranked[: min(cfg.topk, len(ranked))]
    top2 = float(scores[ranked[1]]) if len(ranked) > 1 else np.nan
    near = valid & (scores >= best_score - cfg.near_top_margin)
    near_centers = centers[near]
    true_rank, true_score, true_center = nearest_rank(centers, scores, true_tvt)
    anchor_rank, anchor_score, anchor_center = nearest_rank(centers, scores, anchor_tvt)
    # Soft effective support: if this is large, search is diffuse even when top1 is good.
    temp = 0.05
    z = scores[valid] / temp
    z = z - np.nanmax(z)
    p = np.exp(z)
    p = p / np.sum(p)
    eff_n = float(1.0 / np.sum(p * p))
    return {
        "best_tvt": float(centers[best_idx]),
        "best_score": best_score,
        "top2_score": top2,
        "top1_top2_gap": best_score - top2 if np.isfinite(top2) else np.nan,
        "near_top_count": int(near.sum()),
        "near_top_tvt_min": float(np.nanmin(near_centers)) if len(near_centers) else np.nan,
        "near_top_tvt_max": float(np.nanmax(near_centers)) if len(near_centers) else np.nan,
        "near_top_tvt_span": float(np.nanmax(near_centers) - np.nanmin(near_centers)) if len(near_centers) else np.nan,
        "effective_n_temp005": eff_n,
        "true_tvt": float(true_tvt),
        "true_rank": true_rank,
        "true_score": true_score,
        "true_candidate_tvt": true_center,
        "true_abs_error_top1": float(abs(centers[best_idx] - true_tvt)) if np.isfinite(true_tvt) else np.nan,
        "true_in_near_top": bool(np.isfinite(true_tvt) and len(near_centers) and np.nanmin(np.abs(near_centers - true_tvt)) <= cfg.candidate_step_ft),
        "anchor_tvt": float(anchor_tvt),
        "anchor_rank": anchor_rank,
        "anchor_score": anchor_score,
        "anchor_candidate_tvt": anchor_center,
        "topk_tvt": ";".join(f"{centers[i]:.2f}" for i in topk_idx),
        "topk_score": ";".join(f"{scores[i]:.4f}" for i in topk_idx),
    }


def load_horizontal(data_dir: Path, well: str) -> pd.DataFrame | None:
    path = data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    if not {"MD", "GR", "TVT", "TVT_input"}.issubset(h.columns):
        return None
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    return h


def build_rows(cfg: CFG) -> tuple[pd.DataFrame, dict]:
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    transitions = pd.read_csv(cfg.transition_rows, dtype={"well": str})
    key_cols = ["well", "period_type", "period_id"]
    periods_idx = periods.set_index(key_cols, drop=False)
    t = transitions[transitions["repeat_bin"].isin(["changed", "most_changed"])].copy()
    t["priority"] = pd.to_numeric(t["repeat_break_score"], errors="coerce") * pd.to_numeric(
        t["abs_d_delta"], errors="coerce"
    )
    t = t.sort_values("priority", ascending=False).head(cfg.max_rows)

    h_cache: dict[str, pd.DataFrame] = {}
    tw_bank_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    score_examples: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    rows = []
    for _, tr in t.iterrows():
        well = str(tr["well"])
        key = (well, str(tr["period_type"]), int(tr["period_id"]))
        if key not in periods_idx.index:
            continue
        period = periods_idx.loc[key]
        if isinstance(period, pd.DataFrame):
            period = period.iloc[0]
        h = h_cache.get(well)
        if h is None:
            h = load_horizontal(cfg.data_dir, well)
            if h is None:
                continue
            h_cache[well] = h
        if well not in tw_bank_cache:
            tw_path = cfg.data_dir / f"{well}__typewell.csv"
            if not tw_path.exists():
                continue
            centers, bank = build_typewell_bank(pd.read_csv(tw_path), cfg)
            if len(centers) == 0:
                continue
            tw_bank_cache[well] = (centers, bank)
        centers, bank = tw_bank_cache[well]
        i0, i1 = int(period["i0"]), int(period["i1"])
        if i1 <= i0 or i0 < 0 or i1 >= len(h):
            continue
        seg = h.iloc[i0 : i1 + 1]
        if len(seg) < cfg.min_points:
            continue
        gr_h = resample_by_u(seg["GR"].to_numpy(float), cfg.resample_n)
        if np.isfinite(gr_h).sum() < cfg.min_points:
            continue
        scores = corr_scores(gr_h, bank)
        true_tvt = float(np.nanmedian(seg["TVT"].to_numpy(float)))
        anchor_tvt = float(np.nanmedian(seg["TVT_anchor"].to_numpy(float)))
        summary = summarize_scores(centers, scores, true_tvt, anchor_tvt, cfg)
        if not summary:
            continue
        row = {
            "well": well,
            "period_type": str(period["period_type"]),
            "period_id": int(period["period_id"]),
            "MD0": float(period["MD0"]),
            "MD1": float(period["MD1"]),
            "MD_mid": float(period["MD_mid"]),
            "period_md": float(period["period_md"]),
            "delta_median": float(period["delta_median"]),
            "abs_delta_median": float(period["abs_delta_median"]),
            "repeat_bin": str(tr["repeat_bin"]),
            "repeat_break_score": float(tr["repeat_break_score"]),
            "d_delta": float(tr["d_delta"]),
            "abs_d_delta": float(tr["abs_d_delta"]),
        }
        row.update(summary)
        rows.append(row)
        if len(score_examples) < cfg.max_examples and (
            row["true_rank"] <= 5 or row["near_top_count"] >= 8 or row["true_abs_error_top1"] <= 8
        ):
            score_examples[(well, int(period["period_id"]))] = (centers.copy(), scores.copy())
    return pd.DataFrame(rows), score_examples


def aggregate(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_bin = (
        rows.groupby("repeat_bin", observed=True)
        .agg(
            n=("best_score", "size"),
            median_best_score=("best_score", "median"),
            median_top1_top2_gap=("top1_top2_gap", "median"),
            median_near_top_count=("near_top_count", "median"),
            median_near_top_tvt_span=("near_top_tvt_span", "median"),
            median_effective_n=("effective_n_temp005", "median"),
            median_true_rank=("true_rank", "median"),
            frac_true_top5=("true_rank", lambda s: float(np.mean(pd.to_numeric(s, errors="coerce") <= 5))),
            frac_true_near_top=("true_in_near_top", "mean"),
            median_top1_true_abs_error=("true_abs_error_top1", "median"),
            median_anchor_rank=("anchor_rank", "median"),
            median_abs_delta=("abs_delta_median", "median"),
        )
        .reset_index()
    )
    by_well = (
        rows.groupby("well", observed=True)
        .agg(
            n=("best_score", "size"),
            median_true_rank=("true_rank", "median"),
            frac_true_top5=("true_rank", lambda s: float(np.mean(pd.to_numeric(s, errors="coerce") <= 5))),
            median_near_top_count=("near_top_count", "median"),
            median_near_top_tvt_span=("near_top_tvt_span", "median"),
            median_top1_true_abs_error=("true_abs_error_top1", "median"),
            median_abs_delta=("abs_delta_median", "median"),
        )
        .reset_index()
        .sort_values(["median_top1_true_abs_error", "median_near_top_count"], ascending=[False, False])
    )
    return by_bin, by_well


def plot_global(rows: pd.DataFrame, by_bin: pd.DataFrame, cfg: CFG) -> None:
    out = cfg.out_dir / "global"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    order = ["changed", "most_changed"]
    b = by_bin.set_index("repeat_bin").reindex(order).dropna(how="all").reset_index()
    axes[0, 0].bar(b["repeat_bin"], b["median_near_top_count"])
    axes[0, 0].set_ylabel("median near-top count")
    axes[0, 0].set_title(f"Candidates within {cfg.near_top_margin:.2f} corr of top1")

    axes[0, 1].bar(b["repeat_bin"], b["median_near_top_tvt_span"])
    axes[0, 1].set_ylabel("median near-top TVT span (ft)")
    axes[0, 1].set_title("Ambiguous TVT span")

    sample = rows.sample(min(len(rows), 50000), random_state=42)
    axes[1, 0].scatter(sample["best_score"], sample["near_top_count"], s=6, alpha=0.2)
    axes[1, 0].set_xlabel("best corr")
    axes[1, 0].set_ylabel("near-top count")

    axes[1, 1].scatter(sample["repeat_break_score"], sample["true_abs_error_top1"], s=6, alpha=0.2)
    axes[1, 1].set_xlabel("repeat break score")
    axes[1, 1].set_ylabel("|top1 TVT - true TVT|")
    fig.savefig(out / "typewell_search_ambiguity_global.png", dpi=160)
    plt.close(fig)


def score_curve_for_row(row: pd.Series, cfg: CFG) -> tuple[np.ndarray, np.ndarray] | None:
    well = str(row["well"])
    h = load_horizontal(cfg.data_dir, well)
    tw_path = cfg.data_dir / f"{well}__typewell.csv"
    if h is None or not tw_path.exists():
        return None
    seg = h[(h["MD"] >= float(row["MD0"])) & (h["MD"] <= float(row["MD1"]))]
    if len(seg) < cfg.min_points:
        return None
    centers, bank = build_typewell_bank(pd.read_csv(tw_path), cfg)
    if len(centers) == 0:
        return None
    gr_h = resample_by_u(seg["GR"].to_numpy(float), cfg.resample_n)
    if np.isfinite(gr_h).sum() < cfg.min_points:
        return None
    return centers, corr_scores(gr_h, bank)


def plot_examples(rows: pd.DataFrame, score_examples: dict, cfg: CFG) -> None:
    out = cfg.out_dir / "examples"
    out.mkdir(parents=True, exist_ok=True)
    if rows.empty:
        return
    # Mix good, ambiguous, and bad examples.
    candidates = pd.concat(
        [
            rows.sort_values("true_abs_error_top1", ascending=True).head(6),
            rows.sort_values("near_top_count", ascending=False).head(6),
            rows.sort_values("true_abs_error_top1", ascending=False).head(6),
        ],
        ignore_index=True,
    ).drop_duplicates(["well", "period_id"])
    for _, r in candidates.head(cfg.max_examples).iterrows():
        key = (str(r["well"]), int(r["period_id"]))
        if key in score_examples:
            centers, scores = score_examples[key]
        else:
            curve = score_curve_for_row(r, cfg)
            if curve is None:
                continue
            centers, scores = curve
        if len(centers) == 0:
            continue
        fig, ax = plt.subplots(figsize=(14, 4.5), constrained_layout=True)
        ax.plot(centers, scores, color="0.25", lw=1.0)
        ax.axvline(r["true_tvt"], color="red", lw=1.2, label=f"true {r['true_tvt']:.1f}")
        ax.axvline(r["anchor_tvt"], color="green", lw=1.2, label=f"anchor {r['anchor_tvt']:.1f}")
        ax.axvline(r["best_tvt"], color="black", lw=1.2, ls="--", label=f"top1 {r['best_tvt']:.1f}")
        ax.axhline(r["best_score"] - cfg.near_top_margin, color="0.5", lw=0.8, ls=":")
        ax.set_title(
            f"{r['well']} pid={int(r['period_id'])} {r['repeat_bin']} | "
            f"true_rank={int(r['true_rank'])} near={int(r['near_top_count'])} "
            f"span={r['near_top_tvt_span']:.1f}ft"
        )
        ax.set_xlabel("candidate TVT center in typewell")
        ax.set_ylabel("corr(GR_h motif, GR_typewell window)")
        ax.legend(loc="best")
        ax.grid(alpha=0.15)
        fig.savefig(out / f"{r['well']}_pid{int(r['period_id'])}_typewell_search_curve.png", dpi=160)
        plt.close(fig)


def write_report(rows: pd.DataFrame, by_bin: pd.DataFrame, by_well: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Typewell Search Ambiguity on Breaks",
        "",
        "For each changed/most_changed GR period, the horizontal GR motif is searched against all local typewell GR windows.",
        "",
        "Ambiguity is measured by:",
        f"- number of candidates within `{cfg.near_top_margin}` correlation of the best candidate",
        "- TVT span covered by those near-top candidates",
        "- rank of the true TVT candidate",
        "- absolute distance between top1 TVT and true TVT",
        "",
        "By break bin:",
        "",
        "```text",
        by_bin.to_string(index=False) if not by_bin.empty else "<empty>",
        "```",
        "",
        "Most ambiguous wells:",
        "",
        "```text",
        by_well.head(20).to_string(index=False) if not by_well.empty else "<empty>",
        "```",
        "",
        "Files:",
        "- `typewell_search_ambiguity_rows.csv`",
        "- `typewell_search_ambiguity_by_bin.csv`",
        "- `typewell_search_ambiguity_by_well.csv`",
        "- `global/typewell_search_ambiguity_global.png`",
        "- `examples/*_typewell_search_curve.png`",
    ]
    (cfg.out_dir / "typewell_search_ambiguity_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    parser.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    parser.add_argument("--transition-rows", type=Path, default=CFG.transition_rows)
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--max-rows", type=int, default=CFG.max_rows)
    parser.add_argument("--half-window-ft", type=float, default=CFG.typewell_half_window_ft)
    parser.add_argument("--candidate-step-ft", type=float, default=CFG.candidate_step_ft)
    parser.add_argument("--near-top-margin", type=float, default=CFG.near_top_margin)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        period_rows=args.period_rows,
        transition_rows=args.transition_rows,
        out_dir=args.out_dir,
        max_rows=args.max_rows,
        typewell_half_window_ft=args.half_window_ft,
        candidate_step_ft=args.candidate_step_ft,
        near_top_margin=args.near_top_margin,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    rows, score_examples = build_rows(cfg)
    by_bin, by_well = aggregate(rows) if not rows.empty else (pd.DataFrame(), pd.DataFrame())
    rows.to_csv(cfg.out_dir / "typewell_search_ambiguity_rows.csv", index=False)
    by_bin.to_csv(cfg.out_dir / "typewell_search_ambiguity_by_bin.csv", index=False)
    by_well.to_csv(cfg.out_dir / "typewell_search_ambiguity_by_well.csv", index=False)
    if not rows.empty:
        plot_global(rows, by_bin, cfg)
        plot_examples(rows, score_examples, cfg)
    write_report(rows, by_bin, by_well, cfg)
    print(f"[typewell-search-ambiguity] rows={len(rows)} wrote {cfg.out_dir}")
    if not by_bin.empty:
        print(by_bin.to_string(index=False))


if __name__ == "__main__":
    main()
