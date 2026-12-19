"""Plot GR p05/p95 envelopes for hard anchor-deviation cases.

This produces figures similar to ``gr_near_anchor_patterns`` but highlights the
rows where the anchor is badly wrong:

    abs(TVT_true - TVT_anchor) >= HARD_FT

The main object of interest is the local GR p05/p95 envelope.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_gr_near_anchor_patterns import fill_nan_by_axis, find_anchor, load_index


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_hard_anchor_patterns"
    hard_ft: float = 50.0
    envelope_half_width_md: float = 25.0
    top_wells: int = 20
    min_hard_points: int = 20


def local_quantile_envelope(md: np.ndarray, gr: np.ndarray, half_width_md: float) -> tuple[np.ndarray, np.ndarray]:
    md = np.asarray(md, dtype=float)
    gr = np.asarray(gr, dtype=float)
    step = float(np.nanmedian(np.diff(md[np.isfinite(md)]))) if len(md) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * half_width_md) / step)) + 1)
    if window % 2 == 0:
        window += 1
    s = pd.Series(gr)
    p05 = s.rolling(window, center=True, min_periods=max(3, window // 10)).quantile(0.05).to_numpy(dtype=float)
    p95 = s.rolling(window, center=True, min_periods=max(3, window // 10)).quantile(0.95).to_numpy(dtype=float)
    return p05, p95


def load_case(path: Path) -> dict[str, Any] | None:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        gr = z["h_GR"].astype(float)
        tvt = z["h_TVT"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)
    anchor = find_anchor(tvt_input, eval_mask)
    if not anchor["ok"]:
        return None
    anchor_tvt = float(anchor["anchor_tvt"])
    gr_filled = fill_nan_by_axis(md, gr)
    delta = tvt - anchor_tvt
    return {
        "well": well,
        "md": md,
        "gr": gr,
        "gr_filled": gr_filled,
        "tvt": tvt,
        "tvt_input": tvt_input,
        "t_tvt": t_tvt,
        "t_gr": t_gr,
        "eval_mask": eval_mask,
        "anchor": anchor,
        "delta": delta,
        "abs_delta": np.abs(delta),
    }


def lookup_typewell_tvt_from_gr(gr_query: np.ndarray, t_gr: np.ndarray, t_tvt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read TVT from typewell by nearest GR value.

    This is intentionally a raw inverse lookup. It is not one-to-one because
    typewell GR is not monotonic in TVT; the diagnostic should expose that
    instability rather than hide it.
    """
    gr_query = np.asarray(gr_query, dtype=float)
    t_gr = np.asarray(t_gr, dtype=float)
    t_tvt = np.asarray(t_tvt, dtype=float)
    out_tvt = np.full(len(gr_query), np.nan, dtype=np.float32)
    out_abs_gr_err = np.full(len(gr_query), np.nan, dtype=np.float32)
    m = np.isfinite(t_gr) & np.isfinite(t_tvt)
    if int(m.sum()) == 0:
        return out_tvt, out_abs_gr_err
    order = np.argsort(t_gr[m])
    gr_sorted = t_gr[m][order]
    tvt_sorted = t_tvt[m][order]
    q = np.asarray(gr_query, dtype=float)
    q_valid = np.isfinite(q)
    if not np.any(q_valid):
        return out_tvt, out_abs_gr_err
    pos = np.searchsorted(gr_sorted, q[q_valid], side="left")
    left = np.clip(pos - 1, 0, len(gr_sorted) - 1)
    right = np.clip(pos, 0, len(gr_sorted) - 1)
    left_err = np.abs(gr_sorted[left] - q[q_valid])
    right_err = np.abs(gr_sorted[right] - q[q_valid])
    use_right = right_err < left_err
    chosen = np.where(use_right, right, left)
    valid_idx = np.flatnonzero(q_valid)
    out_tvt[valid_idx] = tvt_sorted[chosen].astype(np.float32)
    out_abs_gr_err[valid_idx] = np.abs(gr_sorted[chosen] - q[q_valid]).astype(np.float32)
    return out_tvt, out_abs_gr_err


def lookup_typewell_tvt_interval_from_gr_envelope(
    gr_low: np.ndarray,
    gr_high: np.ndarray,
    t_gr: np.ndarray,
    t_tvt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a TVT interval from typewell rows whose GR falls in [gr_low, gr_high].

    For each MD point, the horizontal GR envelope defines an admissible GR band.
    We collect all typewell samples whose GR is inside that band and return the
    p05/p95 TVT interval of those samples. This respects the non-injective
    nature of GR -> TVT better than a nearest-neighbor inverse lookup.
    """
    gr_low = np.asarray(gr_low, dtype=float)
    gr_high = np.asarray(gr_high, dtype=float)
    t_gr = np.asarray(t_gr, dtype=float)
    t_tvt = np.asarray(t_tvt, dtype=float)
    out_p05 = np.full(len(gr_low), np.nan, dtype=np.float32)
    out_p95 = np.full(len(gr_low), np.nan, dtype=np.float32)
    out_count = np.zeros(len(gr_low), dtype=np.int32)
    m = np.isfinite(t_gr) & np.isfinite(t_tvt)
    if int(m.sum()) == 0:
        return out_p05, out_p95, out_count
    order = np.argsort(t_gr[m])
    gr_sorted = t_gr[m][order]
    tvt_sorted = t_tvt[m][order]
    for i, (lo, hi) in enumerate(zip(gr_low, gr_high)):
        if not np.isfinite(lo) or not np.isfinite(hi):
            continue
        a = min(float(lo), float(hi))
        b = max(float(lo), float(hi))
        left = int(np.searchsorted(gr_sorted, a, side="left"))
        right = int(np.searchsorted(gr_sorted, b, side="right"))
        if right <= left:
            continue
        tvt_candidates = tvt_sorted[left:right]
        out_count[i] = int(len(tvt_candidates))
        out_p05[i] = float(np.nanpercentile(tvt_candidates, 5))
        out_p95[i] = float(np.nanpercentile(tvt_candidates, 95))
    return out_p05, out_p95, out_count


def summarize_case(case: dict[str, Any], cfg: CFG) -> dict[str, Any]:
    md = case["md"]
    gr = case["gr_filled"]
    delta = case["delta"]
    eval_mask = case["eval_mask"]
    finite = np.isfinite(gr) & np.isfinite(delta) & eval_mask
    hard = finite & (np.abs(delta) >= float(cfg.hard_ft))
    hard_pos = hard & (delta > 0)
    hard_neg = hard & (delta < 0)
    out = {
        "well": case["well"],
        "n_eval": int(finite.sum()),
        "n_hard": int(hard.sum()),
        "n_hard_pos": int(hard_pos.sum()),
        "n_hard_neg": int(hard_neg.sum()),
        "frac_hard": float(hard.sum() / max(int(finite.sum()), 1)),
        "p95_abs_delta": float(np.nanpercentile(np.abs(delta[finite]), 95)) if finite.any() else np.nan,
        "max_abs_delta": float(np.nanmax(np.abs(delta[finite]))) if finite.any() else np.nan,
        "hard_MD_min": float(np.nanmin(md[hard])) if hard.any() else np.nan,
        "hard_MD_max": float(np.nanmax(md[hard])) if hard.any() else np.nan,
        "hard_GR_p05": float(np.nanpercentile(gr[hard], 5)) if hard.any() else np.nan,
        "hard_GR_p50": float(np.nanmedian(gr[hard])) if hard.any() else np.nan,
        "hard_GR_p95": float(np.nanpercentile(gr[hard], 95)) if hard.any() else np.nan,
        "hard_GR_min": float(np.nanmin(gr[hard])) if hard.any() else np.nan,
        "hard_GR_max": float(np.nanmax(gr[hard])) if hard.any() else np.nan,
    }
    return out


def plot_case(case: dict[str, Any], summary: dict[str, Any], cfg: CFG) -> Path:
    well = str(case["well"])
    md = case["md"]
    gr = case["gr_filled"]
    tvt = case["tvt"]
    tvt_input = case["tvt_input"]
    delta = case["delta"]
    eval_mask = case["eval_mask"]
    anchor = case["anchor"]
    anchor_tvt = float(anchor["anchor_tvt"])
    anchor_pos = int(anchor["anchor_pos"])
    first_eval_pos = int(anchor["first_eval_pos"])

    finite = np.isfinite(gr) & np.isfinite(delta) & eval_mask
    hard = finite & (np.abs(delta) >= float(cfg.hard_ft))
    hard_pos = hard & (delta > 0)
    hard_neg = hard & (delta < 0)
    p05, p95 = local_quantile_envelope(md, gr, float(cfg.envelope_half_width_md))
    tvt_band_p05, tvt_band_p95, tvt_band_count = lookup_typewell_tvt_interval_from_gr_envelope(
        p05,
        p95,
        case["t_gr"],
        case["t_tvt"],
    )

    out_dir = Path(cfg.out_dir) / "figures" / well
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax_gr = plt.subplots(figsize=(16, 7))
    ax_tvt = ax_gr.twinx()

    ax_gr.plot(md, gr, color="0.70", lw=0.8, label="GR_h")
    ax_gr.plot(md, p95, color="tab:red", ls="--", lw=1.1, label="GR local p95")
    ax_gr.plot(md, p05, color="tab:blue", ls="--", lw=1.1, label="GR local p05")
    ax_gr.fill_between(md, p05, p95, color="0.80", alpha=0.15, label="GR p05-p95 envelope")
    ax_gr.scatter(
        md[hard_pos],
        gr[hard_pos],
        c=delta[hard_pos],
        cmap="Reds",
        s=17,
        edgecolor="black",
        linewidth=0.25,
        label=f"hard positive >= +{cfg.hard_ft:g}ft",
        zorder=5,
    )
    ax_gr.scatter(
        md[hard_neg],
        gr[hard_neg],
        c=-delta[hard_neg],
        cmap="Blues",
        s=17,
        edgecolor="black",
        linewidth=0.25,
        label=f"hard negative <= -{cfg.hard_ft:g}ft",
        zorder=5,
    )
    ax_gr.axvspan(md[first_eval_pos], md[-1], color="0.90", alpha=0.28, label="eval zone")
    ax_gr.axvline(md[anchor_pos], color="tab:green", lw=1.0, alpha=0.7)

    ax_tvt.plot(md, tvt, color="black", lw=1.1, label="TVT true")
    ax_tvt.axhline(anchor_tvt, color="tab:green", lw=1.0, label="TVT anchor")
    ax_tvt.plot(md, tvt_band_p05, color="tab:blue", lw=1.0, alpha=0.78, label="TVT p05 from typewell GR band")
    ax_tvt.plot(md, tvt_band_p95, color="tab:red", lw=1.0, alpha=0.78, label="TVT p95 from typewell GR band")
    band_ok = np.isfinite(tvt_band_p05) & np.isfinite(tvt_band_p95)
    ax_tvt.fill_between(
        md,
        tvt_band_p05,
        tvt_band_p95,
        where=band_ok,
        color="tab:purple",
        alpha=0.08,
        label="typewell TVT band from GR p05-p95",
    )
    finite_input = np.isfinite(tvt_input)
    ax_tvt.scatter(md[finite_input], tvt_input[finite_input], s=5, color="tab:green", alpha=0.35, label="TVT_input")

    ax_gr.set_title(
        f"{well}: hard anchor cases with GR p05/p95 envelope | "
        f"hard={summary['n_hard']:,} p95_abs_delta={summary['p95_abs_delta']:.1f}ft"
    )
    ax_gr.set_xlabel("MD")
    ax_gr.set_ylabel("GR")
    ax_tvt.set_ylabel("TVT")
    ax_gr.grid(alpha=0.22)
    h1, l1 = ax_gr.get_legend_handles_labels()
    h2, l2 = ax_tvt.get_legend_handles_labels()
    ax_gr.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=3)
    fig.tight_layout()

    out_path = out_dir / f"{well}_hard_anchor_gr_p05_p95.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for path in load_index(Path(cfg.npz_root), cfg.split):
        case = load_case(path)
        if case is None:
            continue
        summary = summarize_case(case, cfg)
        cases.append(case)
        summaries.append(summary)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "hard_anchor_case_summary.csv", index=False)
    selected = (
        summary_df.loc[summary_df["n_hard"].ge(int(cfg.min_hard_points))]
        .sort_values(["p95_abs_delta", "max_abs_delta", "n_hard"], ascending=False)
        .head(int(cfg.top_wells))
    )
    selected_wells = set(selected["well"].tolist())
    plotted = []
    summary_by_well = {str(row["well"]): row for row in selected.to_dict("records")}
    for case in cases:
        if str(case["well"]) not in selected_wells:
            continue
        plotted.append(plot_case(case, summary_by_well[str(case["well"])], cfg))
    (out_dir / "plotted_figures.txt").write_text("\n".join(str(p) for p in plotted) + "\n", encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(f"[hard-anchor-patterns] wrote {out_dir}")
    print(selected[["well", "n_hard", "n_hard_pos", "n_hard_neg", "p95_abs_delta", "max_abs_delta", "hard_GR_p05", "hard_GR_p50", "hard_GR_p95"]].to_string(index=False))
    for p in plotted[:12]:
        print(p)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
