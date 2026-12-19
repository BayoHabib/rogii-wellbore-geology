"""Plot horizontal GR where true TVT deviates from the last known anchor.

Anchor definition:
    last finite TVT_input before the evaluation zone starts.

This diagnostic is only possible on train wells, where true TVT is available.
It highlights the MD rows where |TVT - anchor_tvt| is large and draws zooms
around the strongest deviations.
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
    out_dir: str = "outputs/gr_tvt_anchor_deviation"
    max_wells: int = 0
    top_wells: int = 8
    threshold_ft: float = 50.0
    quantile: float = 0.95
    zoom_half_width_md: float = 250.0
    highlight_abs_delta_min: float = 25.0
    max_zoom_events_per_well: int = 3
    color_signed_anchor_minus_true: bool = False
    color_signed_true_minus_anchor: bool = False
    make_zooms: bool = True
    thresholds_ft: str = ""


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def load_index(npz_root: Path, split: str) -> list[Path]:
    index_path = npz_root / f"{split}_index.json"
    rows = json.loads(index_path.read_text(encoding="utf-8"))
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
            "first_eval_pos": anchor_pos + 1,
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
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(md))
        gr = z["h_GR"].astype(float)
        tvt = z["h_TVT"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)
    anchor = find_anchor(tvt_input, eval_mask)
    return {
        "well": well,
        "row": row,
        "md": md,
        "gr": gr,
        "gr_filled": fill_nan_by_axis(md, gr),
        "tvt": tvt,
        "tvt_input": tvt_input,
        "eval_mask": eval_mask,
        "anchor": anchor,
    }


def summarize_case(case: dict[str, Any], cfg: CFG) -> dict[str, Any]:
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
    eval_idx = np.flatnonzero(m)
    max_local = int(np.nanargmax(abs_delta))
    max_idx = int(eval_idx[max_local])
    high = m & (np.abs(delta) >= float(cfg.threshold_ft))
    return {
        "well": well,
        "valid": True,
        "anchor_pos": int(anchor["anchor_pos"]),
        "anchor_md": float(md[int(anchor["anchor_pos"])]),
        "anchor_tvt": float(anchor["anchor_tvt"]),
        "first_eval_pos": int(anchor["first_eval_pos"]),
        "first_eval_md": float(md[int(anchor["first_eval_pos"])]),
        "n_eval": int(m.sum()),
        "frac_eval_abs_delta_ge_threshold": float(np.mean(np.abs(delta[m]) >= float(cfg.threshold_ft))),
        "max_abs_delta": float(np.nanmax(abs_delta)),
        "p95_abs_delta": float(np.nanpercentile(abs_delta, 95)),
        "median_abs_delta": float(np.nanmedian(abs_delta)),
        "md_at_max_abs_delta": float(md[max_idx]),
        "row_at_max_abs_delta": int(np.asarray(case["row"], dtype=int)[max_idx]),
        "tvt_at_max_abs_delta": float(tvt[max_idx]),
        "delta_at_max_abs_delta": float(delta[max_idx]),
        "n_highlight_rows": int(high.sum()),
    }


def choose_zoom_events(case: dict[str, Any], cfg: CFG) -> np.ndarray:
    md = np.asarray(case["md"], dtype=float)
    tvt = np.asarray(case["tvt"], dtype=float)
    eval_mask = np.asarray(case["eval_mask"], dtype=bool)
    anchor = case["anchor"]
    if not anchor["ok"]:
        return np.asarray([], dtype=int)
    delta = tvt - float(anchor["anchor_tvt"])
    candidates = np.flatnonzero(eval_mask & np.isfinite(delta) & (np.abs(delta) >= float(cfg.highlight_abs_delta_min)))
    if len(candidates) == 0:
        candidates = np.flatnonzero(eval_mask & np.isfinite(delta))
    if len(candidates) == 0:
        return np.asarray([], dtype=int)
    order = candidates[np.argsort(-np.abs(delta[candidates]))]
    chosen: list[int] = []
    for idx in order:
        if all(abs(md[idx] - md[j]) > float(cfg.zoom_half_width_md) for j in chosen):
            chosen.append(int(idx))
        if len(chosen) >= int(cfg.max_zoom_events_per_well):
            break
    return np.asarray(chosen, dtype=int)


def plot_well(case: dict[str, Any], summary: dict[str, Any], out_dir: Path, cfg: CFG) -> list[Path]:
    well = str(case["well"])
    md = np.asarray(case["md"], dtype=float)
    gr = np.asarray(case["gr"], dtype=float)
    gr_filled = np.asarray(case["gr_filled"], dtype=float)
    tvt = np.asarray(case["tvt"], dtype=float)
    tvt_input = np.asarray(case["tvt_input"], dtype=float)
    eval_mask = np.asarray(case["eval_mask"], dtype=bool)
    anchor = case["anchor"]
    anchor_tvt = float(anchor["anchor_tvt"])
    anchor_pos = int(anchor["anchor_pos"])
    delta = tvt - anchor_tvt
    signed_anchor_minus_true = anchor_tvt - tvt
    abs_delta = np.abs(delta)
    high = eval_mask & np.isfinite(abs_delta) & (abs_delta >= float(cfg.threshold_ft))
    signed_limit = float(np.nanpercentile(abs_delta[eval_mask & np.isfinite(abs_delta)], 98)) if np.any(eval_mask & np.isfinite(abs_delta)) else float(cfg.threshold_ft)
    signed_limit = max(signed_limit, float(cfg.threshold_ft), 1.0)

    well_dir = out_dir / "figures" / well
    well_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    axes[0].plot(md, gr_filled, color="0.75", lw=0.8, label="GR filled")
    finite_gr = np.isfinite(gr)
    axes[0].scatter(md[finite_gr], gr[finite_gr], s=4, color="0.25", alpha=0.25, label="GR raw")
    if cfg.color_signed_true_minus_anchor:
        color_values = delta[high]
        sc = axes[0].scatter(
            md[high],
            gr_filled[high],
            c=color_values,
            s=12,
            cmap="coolwarm",
            vmin=-signed_limit,
            vmax=signed_limit,
            label=f"|TVT-anchor| >= {cfg.threshold_ft:g}ft",
        )
        color_label = "TVT_true - anchor ft"
    elif cfg.color_signed_anchor_minus_true:
        color_values = signed_anchor_minus_true[high]
        sc = axes[0].scatter(
            md[high],
            gr_filled[high],
            c=color_values,
            s=12,
            cmap="coolwarm",
            vmin=-signed_limit,
            vmax=signed_limit,
            label=f"|TVT-anchor| >= {cfg.threshold_ft:g}ft",
        )
        color_label = "anchor - TVT_true ft"
    else:
        sc = axes[0].scatter(
            md[high],
            gr_filled[high],
            c=abs_delta[high],
            s=12,
            cmap="magma",
            label=f"|TVT-anchor| >= {cfg.threshold_ft:g}ft",
        )
        color_label = "|TVT-anchor| ft"
    axes[0].axvline(md[anchor_pos], color="tab:green", lw=1.1, label="anchor MD")
    axes[0].set_ylabel("GR")
    axes[0].legend(loc="best", fontsize=8, ncol=3)
    cb = fig.colorbar(sc, ax=axes[0], fraction=0.025, pad=0.01)
    cb.set_label(color_label)

    axes[1].plot(md, tvt, color="black", lw=0.9, label="TVT true")
    axes[1].plot(md, np.full_like(md, anchor_tvt, dtype=float), color="tab:green", lw=0.9, label="anchor TVT")
    finite_input = np.isfinite(tvt_input)
    axes[1].scatter(md[finite_input], tvt_input[finite_input], s=5, color="tab:green", alpha=0.45, label="TVT_input")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(md, signed_anchor_minus_true, color="tab:blue", lw=0.8)
    axes[2].axhline(0, color="black", lw=0.7)
    axes[2].axhline(float(cfg.threshold_ft), color="tab:red", lw=0.7, ls="--")
    axes[2].axhline(-float(cfg.threshold_ft), color="tab:red", lw=0.7, ls="--")
    axes[2].set_ylabel("anchor-TVT")

    axes[3].plot(md, abs_delta, color="tab:red", lw=0.8)
    axes[3].axhline(float(cfg.threshold_ft), color="black", lw=0.7, ls="--")
    axes[3].set_ylabel("|delta|")
    axes[3].set_xlabel("MD")

    for ax in axes:
        ax.axvspan(md[int(anchor["first_eval_pos"])], md[-1], color="0.90", alpha=0.45)
        ax.grid(alpha=0.22)
    axes[0].set_title(
        f"{well}: GR highlighted where TVT deviates from anchor | "
        f"p95={summary['p95_abs_delta']:.1f}ft max={summary['max_abs_delta']:.1f}ft"
    )
    fig.tight_layout()
    if cfg.color_signed_true_minus_anchor:
        suffix = f"signed_true_minus_anchor_thr_{cfg.threshold_ft:g}ft"
    elif cfg.color_signed_anchor_minus_true:
        suffix = f"signed_anchor_minus_true_thr_{cfg.threshold_ft:g}ft"
    else:
        suffix = f"abs_thr_{cfg.threshold_ft:g}ft"
    full_path = well_dir / f"{well}_gr_anchor_deviation_{suffix}_full.png"
    fig.savefig(full_path, dpi=160)
    plt.close(fig)
    paths.append(full_path)

    if not bool(cfg.make_zooms):
        return paths

    for event_idx in choose_zoom_events(case, cfg):
        lo = float(md[event_idx] - float(cfg.zoom_half_width_md))
        hi = float(md[event_idx] + float(cfg.zoom_half_width_md))
        m = (md >= lo) & (md <= hi)
        if not np.any(m):
            continue
        local_high = high & m
        fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True)
        axes[0].plot(md[m], gr_filled[m], color="0.75", lw=0.9)
        axes[0].scatter(md[m & finite_gr], gr[m & finite_gr], s=8, color="0.25", alpha=0.45)
        axes[0].scatter(md[local_high], gr_filled[local_high], c=abs_delta[local_high], s=34, cmap="magma", edgecolor="black", linewidth=0.3)
        axes[0].axvline(md[event_idx], color="tab:red", lw=1.0)
        axes[0].set_ylabel("GR")
        axes[0].set_title(
            f"{well} zoom row={int(np.asarray(case['row'])[event_idx])} "
            f"MD={md[event_idx]:.1f} delta={delta[event_idx]:.1f}ft"
        )

        axes[1].plot(md[m], tvt[m], color="black", lw=0.9, label="TVT true")
        axes[1].plot(md[m], np.full(int(m.sum()), anchor_tvt), color="tab:green", lw=0.9, label="anchor")
        axes[1].legend(loc="best", fontsize=8)
        axes[1].set_ylabel("TVT")

        axes[2].plot(md[m], delta[m], color="tab:blue", lw=0.9)
        axes[2].axhline(0, color="black", lw=0.7)
        axes[2].axhline(float(cfg.threshold_ft), color="tab:red", lw=0.7, ls="--")
        axes[2].axhline(-float(cfg.threshold_ft), color="tab:red", lw=0.7, ls="--")
        axes[2].set_ylabel("TVT-anchor")
        axes[2].set_xlabel("MD")
        for ax in axes:
            ax.grid(alpha=0.22)
        fig.tight_layout()
        zoom_path = well_dir / f"{well}_gr_anchor_deviation_zoom_row_{int(np.asarray(case['row'])[event_idx])}.png"
        fig.savefig(zoom_path, dpi=160)
        plt.close(fig)
        paths.append(zoom_path)
    return paths


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds = parse_float_list(cfg.thresholds_ft) if str(cfg.thresholds_ft).strip() else [float(cfg.threshold_ft)]
    if len(thresholds) > 1:
        all_plotted: list[str] = []
        for threshold in thresholds:
            sub_cfg = replace(cfg, threshold_ft=float(threshold), thresholds_ft="")
            sub_out = out_dir / f"threshold_{threshold:g}ft"
            sub_cfg = replace(sub_cfg, out_dir=str(sub_out))
            run(sub_cfg)
            plotted_path = sub_out / "plotted_figures.txt"
            if plotted_path.exists():
                all_plotted.extend([line for line in plotted_path.read_text(encoding="utf-8").splitlines() if line.strip()])
        (out_dir / "plotted_figures.txt").write_text("\n".join(all_plotted) + "\n", encoding="utf-8")
        (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        print(f"[anchor-gr] wrote threshold sweep {out_dir}")
        return

    paths = load_index(Path(cfg.npz_root), cfg.split)
    if int(cfg.max_wells) > 0:
        paths = paths[: int(cfg.max_wells)]
    summaries: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for path in paths:
        case = load_case(path)
        summary = summarize_case(case, cfg)
        summaries.append(summary)
        if summary.get("valid"):
            cases.append(case)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "anchor_deviation_summary.csv", index=False)
    valid = summary_df[summary_df["valid"].astype(bool)].copy()
    if valid.empty:
        raise RuntimeError("no valid wells")
    chosen_wells = (
        valid.sort_values(["p95_abs_delta", "max_abs_delta"], ascending=False)
        .head(int(cfg.top_wells))["well"]
        .tolist()
    )
    chosen_set = set(chosen_wells)
    plotted: list[str] = []
    for case in cases:
        if str(case["well"]) not in chosen_set:
            continue
        summary = valid[valid["well"].eq(str(case["well"]))].iloc[0].to_dict()
        for fig_path in plot_well(case, summary, out_dir, cfg):
            plotted.append(str(fig_path))

    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "plotted_figures.txt").write_text("\n".join(plotted) + "\n", encoding="utf-8")
    print(valid.sort_values(["p95_abs_delta", "max_abs_delta"], ascending=False).head(int(cfg.top_wells)).to_string(index=False))
    print(f"[anchor-gr] wrote {out_dir}")


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        if isinstance(value, bool):
            ap.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction, default=value)
        else:
            ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
