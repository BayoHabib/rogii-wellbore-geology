"""Plot GR(MD) and TVT(MD) together with signed anchor deviation on GR.

For train wells, where true TVT is available, this figure overlays:

* horizontal GR on the left y-axis,
* true TVT and anchor TVT on the right y-axis,
* GR points colored by sign of ``TVT_true - TVT_anchor``,
* a rolling upper/lower envelope of horizontal GR variations on the GR axis.

The goal is a single readable diagnostic for how GR behaves where the TVT path
departs above or below the anchor, without turning the GR envelope into a TVT
envelope.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_tvt_anchor_combined_gr_envelope"
    max_wells: int = 0
    top_wells: int = 8
    threshold_ft: float = 4.0
    thresholds_ft: str = "2,4,8"
    envelope_half_width_md: float = 250.0
    envelope_quantile: float = 0.95
    scatter_size: float = 14.0
    alpha_neutral_gr: float = 0.22
    color_by: str = "anchor_delta"


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw = Path(str(row["path"]).replace("\\", "/"))
        candidates = [raw, npz_root / raw, npz_root / split / raw.name]
        for p in candidates:
            if p.exists():
                paths.append(p)
                break
    return sorted(paths, key=lambda p: p.stem)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def fill_nan_by_axis(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = finite_interp(axis, axis, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(axis), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> dict[str, Any]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return {"ok": False, "reason": "no_eval_and_no_tvt_input"}
        anchor_pos = int(known[-1])
        return {
            "ok": True,
            "first_eval_pos": min(anchor_pos + 1, len(tvt_input) - 1),
            "anchor_pos": anchor_pos,
            "anchor_tvt": float(tvt_input[anchor_pos]),
            "reason": "no_eval_mask_using_last_input",
        }
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return {"ok": False, "reason": "no_known_tvt_input_before_eval", "first_eval_pos": first_eval}
    anchor_pos = int(known_before[-1])
    return {
        "ok": True,
        "first_eval_pos": first_eval,
        "anchor_pos": anchor_pos,
        "anchor_tvt": float(tvt_input[anchor_pos]),
        "reason": "",
    }


def load_case(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        md = z["h_MD"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)
        return {
            "well": str(z["well_id"].item()) if "well_id" in z.files else path.stem,
            "row": z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(md)),
            "md": md,
            "gr": z["h_GR"].astype(float),
            "tvt": z["h_TVT"].astype(float),
            "tvt_input": tvt_input,
            "eval_mask": eval_mask,
            "anchor": find_anchor(tvt_input, eval_mask),
        }


def summarize_case(case: dict[str, Any], threshold: float) -> dict[str, Any]:
    well = str(case["well"])
    md = np.asarray(case["md"], dtype=float)
    tvt = np.asarray(case["tvt"], dtype=float)
    eval_mask = np.asarray(case["eval_mask"], dtype=bool)
    anchor = case["anchor"]
    if not anchor["ok"]:
        return {"well": well, "valid": False, "reason": anchor.get("reason", "bad_anchor")}
    delta = tvt - float(anchor["anchor_tvt"])
    m = eval_mask & np.isfinite(delta)
    if not np.any(m):
        return {"well": well, "valid": False, "reason": "no_eval_tvt"}
    abs_delta = np.abs(delta[m])
    signed_delta = delta[m]
    eval_idx = np.flatnonzero(m)
    max_idx = int(eval_idx[int(np.nanargmax(abs_delta))])
    return {
        "well": well,
        "valid": True,
        "anchor_pos": int(anchor["anchor_pos"]),
        "anchor_md": float(md[int(anchor["anchor_pos"])]),
        "anchor_tvt": float(anchor["anchor_tvt"]),
        "first_eval_pos": int(anchor["first_eval_pos"]),
        "first_eval_md": float(md[int(anchor["first_eval_pos"])]),
        "n_eval": int(m.sum()),
        "threshold_ft": float(threshold),
        "frac_eval_abs_delta_ge_threshold": float(np.mean(np.abs(delta[m]) >= float(threshold))),
        "frac_eval_delta_ge_threshold": float(np.mean(signed_delta >= float(threshold))),
        "frac_eval_delta_le_neg_threshold": float(np.mean(signed_delta <= -float(threshold))),
        "n_pos_threshold": int(np.sum(signed_delta >= float(threshold))),
        "n_neg_threshold": int(np.sum(signed_delta <= -float(threshold))),
        "p05_delta": float(np.nanpercentile(signed_delta, 5)),
        "p50_delta": float(np.nanmedian(signed_delta)),
        "p95_delta": float(np.nanpercentile(signed_delta, 95)),
        "max_abs_delta": float(np.nanmax(abs_delta)),
        "p95_abs_delta": float(np.nanpercentile(abs_delta, 95)),
        "median_abs_delta": float(np.nanmedian(abs_delta)),
        "md_at_max_abs_delta": float(md[max_idx]),
        "delta_at_max_abs_delta": float(delta[max_idx]),
    }


def rolling_envelope_by_md(md: np.ndarray, values: np.ndarray, cfg: CFG) -> tuple[np.ndarray, np.ndarray]:
    step = float(np.nanmedian(np.diff(md[np.isfinite(md)]))) if len(md) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = int(round((2.0 * float(cfg.envelope_half_width_md)) / step)) + 1
    window = max(3, window)
    if window % 2 == 0:
        window += 1
    s = pd.Series(values)
    q_hi = float(cfg.envelope_quantile)
    q_lo = 1.0 - q_hi
    upper = s.rolling(window, center=True, min_periods=max(3, window // 10)).quantile(q_hi).to_numpy(dtype=float)
    lower = s.rolling(window, center=True, min_periods=max(3, window // 10)).quantile(q_lo).to_numpy(dtype=float)
    return lower, upper


def derivative_by_md(md: np.ndarray, values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(md), np.nan, dtype=np.float32)
    m = np.isfinite(md) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    order = np.argsort(md[idx])
    idx_sorted = idx[order]
    md_sorted = md[idx_sorted]
    values_sorted = values[idx_sorted]
    keep = np.concatenate([[True], np.diff(md_sorted) > 1e-9])
    idx_sorted = idx_sorted[keep]
    md_sorted = md_sorted[keep]
    values_sorted = values_sorted[keep]
    if len(md_sorted) < 3:
        return out
    out[idx_sorted] = np.gradient(values_sorted, md_sorted).astype(np.float32)
    return out


def plot_case(case: dict[str, Any], summary: dict[str, Any], cfg: CFG) -> Path:
    well = str(case["well"])
    md = np.asarray(case["md"], dtype=float)
    gr = np.asarray(case["gr"], dtype=float)
    gr_filled = fill_nan_by_axis(md, gr)
    tvt = np.asarray(case["tvt"], dtype=float)
    tvt_input = np.asarray(case["tvt_input"], dtype=float)
    eval_mask = np.asarray(case["eval_mask"], dtype=bool)
    anchor = case["anchor"]
    anchor_pos = int(anchor["anchor_pos"])
    first_eval_pos = int(anchor["first_eval_pos"])
    anchor_tvt = float(anchor["anchor_tvt"])
    delta = tvt - anchor_tvt
    abs_delta = np.abs(delta)
    signed_limit = max(float(np.nanpercentile(abs_delta[eval_mask & np.isfinite(abs_delta)], 98)), float(cfg.threshold_ft), 1.0)
    high_pos = eval_mask & np.isfinite(delta) & (delta >= float(cfg.threshold_ft))
    high_neg = eval_mask & np.isfinite(delta) & (delta <= -float(cfg.threshold_ft))
    dtvt_dmd = derivative_by_md(md, fill_nan_by_axis(md, tvt))
    lower_gr, upper_gr = rolling_envelope_by_md(md, gr_filled, cfg)

    out_dir = Path(cfg.out_dir) / "figures" / f"threshold_{cfg.threshold_ft:g}ft" / well
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax_gr = plt.subplots(figsize=(16, 7.5))
    ax_tvt = ax_gr.twinx()
    cbar_mappable = None
    cbar_label = ""

    finite_gr = np.isfinite(gr)
    ax_gr.plot(md, gr_filled, color="0.72", lw=0.8, zorder=1, label="GR_h filled")
    ax_gr.scatter(md[finite_gr], gr[finite_gr], s=5, color="0.20", alpha=float(cfg.alpha_neutral_gr), zorder=2, label="GR_h raw")
    ax_gr.plot(md, upper_gr, color="tab:red", lw=1.0, ls="--", alpha=0.85, label="GR upper envelope")
    ax_gr.plot(md, lower_gr, color="tab:blue", lw=1.0, ls="--", alpha=0.85, label="GR lower envelope")
    ax_gr.fill_between(md, lower_gr, upper_gr, color="0.80", alpha=0.16, label="GR variation envelope")

    if cfg.color_by == "dtvt_dmd":
        color_mask = finite_gr & np.isfinite(dtvt_dmd)
        slope_abs = np.abs(dtvt_dmd[color_mask])
        slope_limit = max(float(np.nanpercentile(slope_abs, 98)) if len(slope_abs) else 0.0, 0.01)
        sc = ax_gr.scatter(
            md[color_mask],
            gr_filled[color_mask],
            c=dtvt_dmd[color_mask],
            cmap="coolwarm",
            vmin=-slope_limit,
            vmax=slope_limit,
            s=float(cfg.scatter_size),
            edgecolor="black",
            linewidth=0.20,
            zorder=5,
            label="GR_h colored by dTVT/dMD",
        )
        cbar_mappable = sc
        cbar_label = "dTVT/dMD ft/ft"
    else:
        sc_pos = ax_gr.scatter(
            md[high_pos],
            gr_filled[high_pos],
            c=delta[high_pos],
            cmap="coolwarm",
            vmin=-signed_limit,
            vmax=signed_limit,
            s=float(cfg.scatter_size),
            edgecolor="black",
            linewidth=0.25,
            zorder=5,
            label=f"GR where TVT-anchor >= {cfg.threshold_ft:g}ft",
        )
        ax_gr.scatter(
            md[high_neg],
            gr_filled[high_neg],
            c=delta[high_neg],
            cmap="coolwarm",
            vmin=-signed_limit,
            vmax=signed_limit,
            s=float(cfg.scatter_size),
            edgecolor="black",
            linewidth=0.25,
            zorder=5,
            label=f"GR where TVT-anchor <= -{cfg.threshold_ft:g}ft",
        )
        cbar_mappable = sc_pos
        cbar_label = "TVT_true - TVT_anchor ft"

    ax_tvt.plot(md, tvt, color="black", lw=1.1, alpha=0.90, label="TVT true")
    ax_tvt.axhline(anchor_tvt, color="tab:green", lw=1.0, alpha=0.9, label="TVT anchor")
    finite_input = np.isfinite(tvt_input)
    ax_tvt.scatter(md[finite_input], tvt_input[finite_input], s=6, color="tab:green", alpha=0.35, label="TVT_input")
    ax_gr.axvline(md[anchor_pos], color="tab:green", lw=1.0, alpha=0.65)
    ax_gr.axvspan(md[first_eval_pos], md[-1], color="0.90", alpha=0.28, label="eval zone")

    ax_gr.set_xlabel("MD")
    ax_gr.set_ylabel("GR")
    ax_tvt.set_ylabel("TVT")
    ax_gr.grid(alpha=0.22)
    if cfg.color_by == "dtvt_dmd":
        title = (
            f"{well}: GR(MD) colored by dTVT/dMD with GR envelope and TVT(MD) | "
            f"p95_abs_anchor_delta={summary['p95_abs_delta']:.1f}ft"
        )
    else:
        title = (
            f"{well}: GR(MD) signed by TVT-anchor with GR envelope and TVT(MD) | "
            f"thr={cfg.threshold_ft:g}ft p95={summary['p95_abs_delta']:.1f}ft "
            f"max={summary['max_abs_delta']:.1f}ft"
        )
    ax_gr.set_title(title)
    h1, l1 = ax_gr.get_legend_handles_labels()
    h2, l2 = ax_tvt.get_legend_handles_labels()
    ax_gr.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=3)
    fig.subplots_adjust(left=0.055, right=0.855, top=0.92, bottom=0.09)
    if cbar_mappable is not None:
        cax = fig.add_axes([0.915, 0.16, 0.018, 0.70])
        cbar = fig.colorbar(cbar_mappable, cax=cax)
        cbar.set_label(cbar_label)
    color_tag = "dtvt_dmd" if cfg.color_by == "dtvt_dmd" else "signed_delta"
    out_path = out_dir / f"{well}_gr_tvt_{color_tag}_gr_envelope_thr_{cfg.threshold_ft:g}ft.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def run_once(cfg: CFG) -> tuple[pd.DataFrame, list[str]]:
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if int(cfg.max_wells) > 0:
        paths = paths[: int(cfg.max_wells)]
    summaries: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for path in paths:
        case = load_case(path)
        summary = summarize_case(case, float(cfg.threshold_ft))
        summaries.append(summary)
        if summary.get("valid"):
            cases.append(case)
    summary_df = pd.DataFrame(summaries)
    valid = summary_df[summary_df["valid"].astype(bool)].copy()
    chosen = set(
        valid.sort_values(["p95_abs_delta", "max_abs_delta"], ascending=False)
        .head(int(cfg.top_wells))["well"]
        .tolist()
    )
    plotted: list[str] = []
    for case in cases:
        well = str(case["well"])
        if well not in chosen:
            continue
        row = valid[valid["well"].eq(well)].iloc[0].to_dict()
        plotted.append(str(plot_case(case, row, cfg)))
    return summary_df, plotted


def run(cfg: CFG) -> None:
    base_out = Path(cfg.out_dir)
    base_out.mkdir(parents=True, exist_ok=True)
    thresholds = parse_float_list(cfg.thresholds_ft) if str(cfg.thresholds_ft).strip() else [float(cfg.threshold_ft)]
    all_plotted: list[str] = []
    summary_parts: list[pd.DataFrame] = []
    for threshold in thresholds:
        sub_cfg = replace(cfg, threshold_ft=float(threshold), thresholds_ft="")
        summary, plotted = run_once(sub_cfg)
        summary_parts.append(summary)
        all_plotted.extend(plotted)
    if summary_parts:
        pd.concat(summary_parts, ignore_index=True).to_csv(base_out / "combined_anchor_delta_summary.csv", index=False)
    (base_out / "plotted_figures.txt").write_text("\n".join(all_plotted) + "\n", encoding="utf-8")
    (base_out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(f"[combined-anchor] wrote {base_out}")
    for p in all_plotted[:12]:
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
