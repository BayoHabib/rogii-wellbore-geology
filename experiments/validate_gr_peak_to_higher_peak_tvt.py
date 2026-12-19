"""Validate the GR peak-to-higher-peak TVT hypothesis.

Hypothesis under test
---------------------
For each horizontal well:

    1. Smooth GR_h lightly.
    2. Detect local GR peaks.
    3. From a peak p_i, find the next later peak p_j with GR(p_j) > GR(p_i).
    4. Test whether TVT increases over that segment:

           TVT(p_j) - TVT(p_i) > 0

This is a diagnostic script.  It intentionally keeps the rule explicit and
exports segment-level records and plots so the failure modes are inspectable.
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


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_peak_to_higher_peak_tvt"
    smooth_half_width_md: float = 2.0
    min_peak_distance_md: float = 20.0
    min_higher_gr: float = 0.0
    min_segment_md: float = 1.0
    max_segment_md: float = 2000.0
    top_wells: int = 12
    seed: int = 42


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw = Path(str(row["path"]).replace("\\", "/"))
        for p in (raw, npz_root / raw, npz_root / split / raw.name):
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


def fill_nan_by_axis(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = finite_interp(axis, axis, values)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(axis), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def infer_step(md: np.ndarray) -> float:
    md = np.asarray(md, dtype=float)
    d = np.diff(md[np.isfinite(md)])
    d = d[d > 1e-9]
    if len(d) == 0:
        return 1.0
    step = float(np.nanmedian(d))
    return step if np.isfinite(step) and step > 0 else 1.0


def rolling_smooth_by_md(md: np.ndarray, values: np.ndarray, half_width_md: float) -> np.ndarray:
    step = infer_step(md)
    window = max(3, int(round((2.0 * half_width_md) / step)) + 1)
    if window % 2 == 0:
        window += 1
    values = fill_nan_by_axis(md, values)
    # Median first keeps isolated GR spikes from creating artificial peaks.
    med = pd.Series(values).rolling(window, center=True, min_periods=1).median()
    mean = med.rolling(window, center=True, min_periods=1).mean()
    return mean.to_numpy(dtype=np.float32)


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
        }
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return {"ok": False, "reason": "no_known_before_eval", "first_eval_pos": first_eval}
    anchor_pos = int(known_before[-1])
    return {
        "ok": True,
        "first_eval_pos": first_eval,
        "anchor_pos": anchor_pos,
        "anchor_tvt": float(tvt_input[anchor_pos]),
    }


def local_maxima_candidates(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return np.array([], dtype=np.int64)
    m = np.isfinite(y)
    cand = np.flatnonzero(
        m[1:-1]
        & (y[1:-1] >= y[:-2])
        & (y[1:-1] > y[2:])
    ) + 1
    return cand.astype(np.int64)


def suppress_close_peaks(md: np.ndarray, y: np.ndarray, candidates: np.ndarray, min_distance_md: float) -> np.ndarray:
    if len(candidates) == 0:
        return candidates.astype(np.int64)
    order = candidates[np.argsort(y[candidates])[::-1]]
    kept: list[int] = []
    for idx in order:
        if all(abs(float(md[idx]) - float(md[j])) >= min_distance_md for j in kept):
            kept.append(int(idx))
    return np.array(sorted(kept, key=lambda i: md[i]), dtype=np.int64)


def classify_region(start: int, end: int, first_eval_pos: int) -> str:
    if end < first_eval_pos:
        return "known"
    if start >= first_eval_pos:
        return "eval"
    return "mixed"


def segment_record(
    *,
    well: str,
    kind: str,
    segment_id: int,
    start_idx: int,
    end_idx: int,
    md: np.ndarray,
    gr: np.ndarray,
    gr_smooth: np.ndarray,
    tvt: np.ndarray,
    first_eval_pos: int,
    anchor_idx: int,
    anchor_tvt: float,
) -> dict[str, Any] | None:
    if end_idx <= start_idx:
        return None
    dmd = float(md[end_idx] - md[start_idx])
    if not np.isfinite(dmd) or dmd <= 0:
        return None
    dtvt = float(tvt[end_idx] - tvt[start_idx])
    if not np.isfinite(dtvt):
        return None
    sl = slice(start_idx, end_idx + 1)
    tvt_seg = tvt[sl]
    md_seg = md[sl]
    row_dtvt = np.diff(tvt_seg)
    row_dmd = np.diff(md_seg)
    good_step = np.isfinite(row_dtvt) & np.isfinite(row_dmd) & (row_dmd > 0)
    frac_row_positive = float(np.mean(row_dtvt[good_step] > 0)) if int(good_step.sum()) else np.nan
    min_rel_tvt = float(np.nanmin(tvt_seg - tvt[start_idx])) if len(tvt_seg) else np.nan
    max_rel_tvt = float(np.nanmax(tvt_seg - tvt[start_idx])) if len(tvt_seg) else np.nan
    return {
        "well": well,
        "kind": kind,
        "segment_id": segment_id,
        "start_idx": int(start_idx),
        "end_idx": int(end_idx),
        "n_rows": int(end_idx - start_idx + 1),
        "region": classify_region(start_idx, end_idx, first_eval_pos),
        "md_start": float(md[start_idx]),
        "md_end": float(md[end_idx]),
        "dmd": dmd,
        "gr_start": float(gr[start_idx]),
        "gr_end": float(gr[end_idx]),
        "gr_smooth_start": float(gr_smooth[start_idx]),
        "gr_smooth_end": float(gr_smooth[end_idx]),
        "dgr_peak_smooth": float(gr_smooth[end_idx] - gr_smooth[start_idx]),
        "tvt_start": float(tvt[start_idx]),
        "tvt_end": float(tvt[end_idx]),
        "dtvt": dtvt,
        "dtvt_per_md": dtvt / dmd,
        "tvt_increases": bool(dtvt > 0),
        "frac_row_dtvt_positive": frac_row_positive,
        "min_rel_tvt_inside_segment": min_rel_tvt,
        "max_rel_tvt_inside_segment": max_rel_tvt,
        "anchor_idx": int(anchor_idx),
        "anchor_tvt": float(anchor_tvt),
        "start_tvt_minus_anchor": float(tvt[start_idx] - anchor_tvt),
        "end_tvt_minus_anchor": float(tvt[end_idx] - anchor_tvt),
    }


def analyze_well(path: Path, cfg: CFG) -> tuple[pd.DataFrame, dict[str, Any] | None, dict[str, np.ndarray] | None]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        gr = z["h_GR"].astype(float)
        tvt = z["h_TVT"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)

    order = np.argsort(md)
    md = md[order]
    gr = gr[order]
    tvt = tvt[order]
    tvt_input = tvt_input[order]
    eval_mask = eval_mask[order]
    if int(np.isfinite(tvt).sum()) < 5:
        return pd.DataFrame(), None, None

    anchor = find_anchor(tvt_input, eval_mask)
    if not anchor["ok"]:
        return pd.DataFrame(), None, None

    gr_filled = fill_nan_by_axis(md, gr)
    gr_smooth = rolling_smooth_by_md(md, gr_filled, float(cfg.smooth_half_width_md))
    candidates = local_maxima_candidates(gr_smooth)
    peaks = suppress_close_peaks(md, gr_smooth, candidates, float(cfg.min_peak_distance_md))
    first_eval_pos = int(anchor["first_eval_pos"])
    anchor_idx = int(anchor["anchor_pos"])
    anchor_tvt = float(anchor["anchor_tvt"])

    records: list[dict[str, Any]] = []
    sid = 0

    # Control: consecutive retained peaks, regardless of whether the next peak is higher.
    for a, b in zip(peaks[:-1], peaks[1:]):
        rec = segment_record(
            well=well,
            kind="next_any_peak",
            segment_id=sid,
            start_idx=int(a),
            end_idx=int(b),
            md=md,
            gr=gr_filled,
            gr_smooth=gr_smooth,
            tvt=tvt,
            first_eval_pos=first_eval_pos,
            anchor_idx=anchor_idx,
            anchor_tvt=anchor_tvt,
        )
        if rec is not None:
            if cfg.min_segment_md <= rec["dmd"] <= cfg.max_segment_md:
                records.append(rec)
                sid += 1

    # Main hypothesis: first later retained peak that is higher than current peak.
    for pos, a in enumerate(peaks[:-1]):
        higher = peaks[(pos + 1) :][gr_smooth[peaks[(pos + 1) :]] > gr_smooth[a] + float(cfg.min_higher_gr)]
        if len(higher) == 0:
            continue
        b = int(higher[0])
        rec = segment_record(
            well=well,
            kind="next_higher_peak",
            segment_id=sid,
            start_idx=int(a),
            end_idx=b,
            md=md,
            gr=gr_filled,
            gr_smooth=gr_smooth,
            tvt=tvt,
            first_eval_pos=first_eval_pos,
            anchor_idx=anchor_idx,
            anchor_tvt=anchor_tvt,
        )
        if rec is not None:
            if cfg.min_segment_md <= rec["dmd"] <= cfg.max_segment_md:
                rec["skipped_peak_count"] = int(np.flatnonzero(peaks == b)[0] - pos - 1)
                records.append(rec)
                sid += 1

    # Stronger local variant: immediate next peak is higher.
    for a, b in zip(peaks[:-1], peaks[1:]):
        if gr_smooth[b] <= gr_smooth[a] + float(cfg.min_higher_gr):
            continue
        rec = segment_record(
            well=well,
            kind="immediate_higher_peak",
            segment_id=sid,
            start_idx=int(a),
            end_idx=int(b),
            md=md,
            gr=gr_filled,
            gr_smooth=gr_smooth,
            tvt=tvt,
            first_eval_pos=first_eval_pos,
            anchor_idx=anchor_idx,
            anchor_tvt=anchor_tvt,
        )
        if rec is not None:
            if cfg.min_segment_md <= rec["dmd"] <= cfg.max_segment_md:
                rec["skipped_peak_count"] = 0
                records.append(rec)
                sid += 1

    row_dtvt = np.diff(tvt)
    row_dmd = np.diff(md)
    row_ok = np.isfinite(row_dtvt) & np.isfinite(row_dmd) & (row_dmd > 0)
    meta = {
        "well": well,
        "n_rows": int(len(md)),
        "n_peaks": int(len(peaks)),
        "first_eval_pos": first_eval_pos,
        "anchor_idx": anchor_idx,
        "anchor_md": float(md[anchor_idx]),
        "anchor_tvt": anchor_tvt,
        "row_frac_dtvt_positive": float(np.mean(row_dtvt[row_ok] > 0)) if int(row_ok.sum()) else np.nan,
        "row_median_dtvt": float(np.nanmedian(row_dtvt[row_ok])) if int(row_ok.sum()) else np.nan,
    }
    arrays = {
        "md": md,
        "gr": gr_filled,
        "gr_smooth": gr_smooth,
        "tvt": tvt,
        "tvt_input": tvt_input,
        "eval_mask": eval_mask,
        "peaks": peaks,
    }
    return pd.DataFrame(records), meta, arrays


def summarize_segments(segments: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if segments.empty:
        return pd.DataFrame()
    for keys, sub in segments.groupby(["kind", "region"], dropna=False):
        kind, region = keys
        rows.append(
            {
                "kind": kind,
                "region": region,
                "n_segments": int(len(sub)),
                "n_wells": int(sub["well"].nunique()),
                "frac_tvt_increases": float(sub["tvt_increases"].mean()),
                "median_dtvt": float(sub["dtvt"].median()),
                "mean_dtvt": float(sub["dtvt"].mean()),
                "p05_dtvt": float(sub["dtvt"].quantile(0.05)),
                "p95_dtvt": float(sub["dtvt"].quantile(0.95)),
                "median_dmd": float(sub["dmd"].median()),
                "median_dgr_peak_smooth": float(sub["dgr_peak_smooth"].median()),
                "median_frac_row_dtvt_positive": float(sub["frac_row_dtvt_positive"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values(["kind", "region"]).reset_index(drop=True)


def plot_global(segments: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    if segments.empty:
        return paths

    fig, ax = plt.subplots(figsize=(12, 5))
    for kind, color in [
        ("next_any_peak", "0.55"),
        ("next_higher_peak", "tab:blue"),
        ("immediate_higher_peak", "tab:orange"),
    ]:
        sub = segments[segments["kind"] == kind]
        if sub.empty:
            continue
        vals = sub["dtvt"].clip(-100, 100)
        ax.hist(vals, bins=80, alpha=0.45, density=True, label=f"{kind} n={len(sub)}", color=color)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("TVT_end - TVT_start by GR peak segment type")
    ax.set_xlabel("dTVT over segment (ft, clipped [-100, 100])")
    ax.set_ylabel("density")
    ax.legend()
    p = out_dir / "dtvt_hist_by_peak_segment_kind.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 6))
    sub = segments[segments["kind"] == "next_higher_peak"].copy()
    if len(sub):
        sc = ax.scatter(
            sub["dgr_peak_smooth"],
            sub["dtvt"],
            c=sub["dmd"],
            s=8,
            alpha=0.35,
            cmap="viridis",
        )
        fig.colorbar(sc, ax=ax, label="segment dMD")
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Next higher GR peak: GR gain vs TVT gain")
    ax.set_xlabel("GR_smooth(end peak) - GR_smooth(start peak)")
    ax.set_ylabel("TVT_end - TVT_start")
    p = out_dir / "next_higher_peak_gr_gain_vs_dtvt.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    inc = (
        segments.groupby(["kind", "region"])["tvt_increases"]
        .mean()
        .reset_index()
        .pivot(index="region", columns="kind", values="tvt_increases")
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    inc.plot(kind="bar", ax=ax)
    ax.axhline(0.5, color="black", lw=1, linestyle="--")
    ax.set_title("Fraction of peak segments where TVT increases")
    ax.set_xlabel("region")
    ax.set_ylabel("P(TVT_end > TVT_start)")
    ax.legend(title="segment")
    p = out_dir / "frac_tvt_increase_by_region.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    return paths


def plot_well_examples(
    well_arrays: dict[str, dict[str, np.ndarray]],
    segments: pd.DataFrame,
    out_dir: Path,
    top_wells: int,
) -> list[Path]:
    paths: list[Path] = []
    if segments.empty:
        return paths
    # Prefer wells with both successes and failures under the main rule.
    main = segments[segments["kind"] == "next_higher_peak"].copy()
    if main.empty:
        return paths
    well_rank = (
        main.assign(fail=(~main["tvt_increases"]).astype(int))
        .groupby("well")
        .agg(n=("dtvt", "size"), fail=("fail", "sum"), med_abs_dtvt=("dtvt", lambda x: float(np.median(np.abs(x)))))
        .reset_index()
    )
    well_rank["score"] = well_rank["fail"] * 10 + well_rank["n"] + well_rank["med_abs_dtvt"].clip(0, 50) / 10.0
    selected = well_rank.sort_values("score", ascending=False)["well"].head(top_wells).tolist()
    ex_dir = out_dir / "well_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)

    for well in selected:
        arr = well_arrays.get(well)
        if arr is None:
            continue
        md = arr["md"]
        gr = arr["gr"]
        gr_smooth = arr["gr_smooth"]
        tvt = arr["tvt"]
        tvt_input = arr["tvt_input"]
        peaks = arr["peaks"]
        sub = main[main["well"] == well].copy()
        fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]})
        ax = axes[0]
        ax.plot(md, gr, color="0.75", lw=0.8, label="GR_h")
        ax.plot(md, gr_smooth, color="black", lw=1.1, label="GR_h smooth")
        ax.scatter(md[peaks], gr_smooth[peaks], s=18, color="tab:purple", label="retained peaks", zorder=3)
        for _, r in sub.iterrows():
            color = "tab:blue" if bool(r["tvt_increases"]) else "tab:red"
            ax.axvspan(float(r["md_start"]), float(r["md_end"]), color=color, alpha=0.10)
            ax.plot(
                [float(r["md_start"]), float(r["md_end"])],
                [float(r["gr_smooth_start"]), float(r["gr_smooth_end"])],
                color=color,
                lw=1.8,
                alpha=0.75,
            )
        ax.set_title(f"{well}: GR peaks to next higher peak (blue TVT up, red TVT down)")
        ax.set_ylabel("GR")
        ax.legend(loc="upper right")

        ax = axes[1]
        ax.plot(md, tvt, color="black", lw=1.2, label="TVT true")
        ax.plot(md, tvt_input, color="tab:green", lw=1.0, alpha=0.8, label="TVT_input")
        for _, r in sub.iterrows():
            color = "tab:blue" if bool(r["tvt_increases"]) else "tab:red"
            ax.axvspan(float(r["md_start"]), float(r["md_end"]), color=color, alpha=0.10)
            ax.plot(
                [float(r["md_start"]), float(r["md_end"])],
                [float(r["tvt_start"]), float(r["tvt_end"])],
                color=color,
                lw=1.8,
                alpha=0.75,
            )
        ax.set_xlabel("MD")
        ax.set_ylabel("TVT")
        ax.legend(loc="upper right")
        p = ex_dir / f"{well}_peak_to_higher_peak_tvt.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)
    return paths


def write_report(cfg: CFG, summary: pd.DataFrame, meta: pd.DataFrame, hgb: pd.DataFrame | None, fig_paths: list[Path], out_dir: Path) -> None:
    def csv_block(df: pd.DataFrame) -> str:
        return "```csv\n" + df.to_csv(index=False) + "```"

    lines: list[str] = []
    lines.append("# GR peak -> next higher peak TVT validation\n")
    lines.append("## Formulation\n")
    lines.append("For every retained local GR peak, find the first later retained peak whose smoothed GR is higher.")
    lines.append("The tested hypothesis is: `TVT_end > TVT_start` over that peak-to-peak segment.\n")
    lines.append("## Configuration\n")
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Dataset\n")
    lines.append(f"- wells analyzed: {int(meta['well'].nunique()) if len(meta) else 0}")
    lines.append(f"- median retained peaks per well: {float(meta['n_peaks'].median()) if len(meta) else np.nan:.1f}")
    lines.append(f"- median row-level P(dTVT>0): {float(meta['row_frac_dtvt_positive'].median()) if len(meta) else np.nan:.3f}")
    lines.append("")
    lines.append("## Segment summary\n")
    if summary.empty:
        lines.append("No segment found.")
    else:
        lines.append(csv_block(summary))
    lines.append("")
    if hgb is not None and not hgb.empty:
        lines.append("## Optional model summary\n")
        lines.append(csv_block(hgb))
        lines.append("")
    lines.append("## Figures\n")
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")
    lines.append("## Reading guide\n")
    lines.append("- `next_higher_peak` is the exact rule under test.")
    lines.append("- `immediate_higher_peak` is the stricter local version where the next retained peak is already higher.")
    lines.append("- `next_any_peak` is the control: the next retained peak, regardless of GR height.")
    lines.append("- The hypothesis is useful only if `next_higher_peak` is materially stronger than `next_any_peak` and row-level TVT drift.")
    (out_dir / "peak_to_higher_peak_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-peak-distance-md", type=float, default=CFG.min_peak_distance_md)
    parser.add_argument("--min-higher-gr", type=float, default=CFG.min_higher_gr)
    parser.add_argument("--min-segment-md", type=float, default=CFG.min_segment_md)
    parser.add_argument("--max-segment-md", type=float, default=CFG.max_segment_md)
    parser.add_argument("--top-wells", type=int, default=CFG.top_wells)
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_peak_distance_md=args.min_peak_distance_md,
        min_higher_gr=args.min_higher_gr,
        min_segment_md=args.min_segment_md,
        max_segment_md=args.max_segment_md,
        top_wells=args.top_wells,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    all_segments: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    well_arrays: dict[str, dict[str, np.ndarray]] = {}
    for path in paths:
        seg, meta, arrays = analyze_well(path, cfg)
        if meta is not None:
            metas.append(meta)
        if arrays is not None and meta is not None:
            well_arrays[str(meta["well"])] = arrays
        if not seg.empty:
            all_segments.append(seg)

    segments = pd.concat(all_segments, ignore_index=True) if all_segments else pd.DataFrame()
    meta_df = pd.DataFrame(metas)
    summary = summarize_segments(segments)

    segments.to_csv(out_dir / "peak_to_higher_peak_segments.csv", index=False)
    meta_df.to_csv(out_dir / "peak_to_higher_peak_well_meta.csv", index=False)
    summary.to_csv(out_dir / "peak_to_higher_peak_summary.csv", index=False)

    fig_paths = plot_global(segments, out_dir)
    fig_paths.extend(plot_well_examples(well_arrays, segments, out_dir, cfg.top_wells))
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in fig_paths), encoding="utf-8")
    write_report(cfg, summary, meta_df, None, fig_paths, out_dir)

    print(f"[peak-higher] wrote {out_dir}")
    if not summary.empty:
        print(summary.to_string(index=False))
    print(f"[peak-higher] report {out_dir / 'peak_to_higher_peak_report.md'}")


if __name__ == "__main__":
    main()
