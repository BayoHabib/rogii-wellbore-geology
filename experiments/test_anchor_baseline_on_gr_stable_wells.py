"""Test the anchor-extension baseline on GR-stable wells.

Hypothesis
----------
If the horizontal GR state remains close to its anchor state, continuity says
that extending the last known TVT anchor should be a strong baseline.

This script is diagnostic: it uses train targets only to measure the error.
The selection criterion is based on GR-envelope deformation, not on TVT target.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from validate_gr_cycle_state_dynamics import CFG as CycleCFG, build_cycle_state, load_index  # noqa: E402


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/anchor_baseline_gr_stable_wells"
    smooth_half_width_md: float = 2.0
    min_extrema_distance_md: float = 20.0
    event_smooth: int = 9
    min_eval_rows: int = 500
    gr_thresholds: str = "2,4,6,8,10,12,15,20,25,30,40"
    true_easy_thresholds: str = "2,4,8,12,20"
    top_examples: int = 8


def rmse(y: np.ndarray, pred: np.ndarray | float) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    err = y - p
    m = np.isfinite(err)
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean(err[m] ** 2)))


def sse(y: np.ndarray, pred: np.ndarray | float) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    err = y - p
    m = np.isfinite(err)
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sum(err[m] ** 2))


def q(values: np.ndarray, prob: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(np.quantile(values, prob))


def summarize_well(path: Path, cfg: CFG) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None]:
    cycle_cfg = CycleCFG(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        smooth_half_width_md=cfg.smooth_half_width_md,
        min_extrema_distance_md=cfg.min_extrema_distance_md,
        event_smooth=cfg.event_smooth,
        interval_steps_md="50",
        interval_start_stride_md=50.0,
        top_wells=0,
    )
    _, meta, arr = build_cycle_state(path, cycle_cfg)
    if meta is None or arr is None:
        return None, None

    md = arr["md"].astype(float)
    gr = arr["gr"].astype(float)
    gr_smooth = arr["gr_smooth"].astype(float)
    tvt = arr["tvt"].astype(float)
    tvt_input = arr["tvt_input"].astype(float)
    eval_mask = arr["eval_mask"].astype(bool)
    P = arr["P"].astype(float)
    V = arr["V"].astype(float)
    C = arr["C"].astype(float)
    A = arr["A"].astype(float)
    anchor_idx = int(meta["anchor_idx"])
    anchor_tvt = float(meta["anchor_tvt"])
    anchor_md = float(meta["anchor_md"])

    mask = eval_mask & np.isfinite(tvt) & np.isfinite(P) & np.isfinite(V) & np.isfinite(C) & np.isfinite(A)
    if int(mask.sum()) < cfg.min_eval_rows:
        return None, None

    P0 = float(P[anchor_idx])
    V0 = float(V[anchor_idx])
    C0 = float(C[anchor_idx])
    A0 = float(A[anchor_idx])
    gr0 = float(gr_smooth[anchor_idx])
    if not all(np.isfinite(x) for x in [anchor_tvt, P0, V0, C0, A0, gr0]):
        return None, None

    dP = P[mask] - P0
    dV = V[mask] - V0
    dC = C[mask] - C0
    dA = A[mask] - A0
    dGR = gr_smooth[mask] - gr0
    tvt_eval = tvt[mask]
    delta_tvt = tvt_eval - anchor_tvt

    # Main selector: envelope deformation relative to the anchor.
    # It is intentionally based on smoothed peak/valley state, not on the target.
    gr_state_abs = np.nanmax(
        np.vstack(
            [
                np.abs(dP),
                np.abs(dV),
                np.abs(dC),
                0.5 * np.abs(dA),
            ]
        ),
        axis=0,
    )

    rec: dict[str, Any] = {
        "well": str(meta["well"]),
        "n_eval": int(mask.sum()),
        "anchor_idx": anchor_idx,
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "eval_md_start": float(np.nanmin(md[mask])),
        "eval_md_end": float(np.nanmax(md[mask])),
        "eval_md_span": float(np.nanmax(md[mask]) - np.nanmin(md[mask])),
        "anchor_sse": sse(tvt_eval, anchor_tvt),
        "anchor_rmse": rmse(tvt_eval, anchor_tvt),
        "anchor_mae": float(np.nanmean(np.abs(delta_tvt))),
        "delta_tvt_mean": float(np.nanmean(delta_tvt)),
        "delta_tvt_p05": q(delta_tvt, 0.05),
        "delta_tvt_p50": q(delta_tvt, 0.50),
        "delta_tvt_p95": q(delta_tvt, 0.95),
        "delta_tvt_abs_p95": q(np.abs(delta_tvt), 0.95),
        "gr_state_abs_p50": q(gr_state_abs, 0.50),
        "gr_state_abs_p90": q(gr_state_abs, 0.90),
        "gr_state_abs_p95": q(gr_state_abs, 0.95),
        "dP_abs_p95": q(np.abs(dP), 0.95),
        "dV_abs_p95": q(np.abs(dV), 0.95),
        "dC_abs_p95": q(np.abs(dC), 0.95),
        "dA_abs_p95": q(np.abs(dA), 0.95),
        "raw_dGR_abs_p95": q(np.abs(dGR), 0.95),
        "corr_delta_dP": float(pd.Series(delta_tvt).corr(pd.Series(dP), method="pearson")),
        "corr_delta_dV": float(pd.Series(delta_tvt).corr(pd.Series(dV), method="pearson")),
        "corr_delta_dC": float(pd.Series(delta_tvt).corr(pd.Series(dC), method="pearson")),
        "corr_delta_dA": float(pd.Series(delta_tvt).corr(pd.Series(dA), method="pearson")),
    }
    return rec, arr


def aggregate_thresholds(per_well: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    thresholds = [float(x) for x in str(cfg.gr_thresholds).split(",") if x.strip()]
    rows = []
    for thr in thresholds:
        sel = per_well[per_well["gr_state_abs_p95"] <= thr].copy()
        if len(sel) == 0:
            rows.append({"gr_state_abs_p95_max": thr, "n_wells": 0})
            continue
        rows.append(
            {
                "gr_state_abs_p95_max": thr,
                "n_wells": int(len(sel)),
                "line_rmse_anchor": float(np.sqrt(sel["anchor_sse"].sum() / sel["n_eval"].sum())),
                "mean_anchor_rmse": float(sel["anchor_rmse"].mean()),
                "median_anchor_rmse": float(sel["anchor_rmse"].median()),
                "p90_anchor_rmse": float(sel["anchor_rmse"].quantile(0.90)),
                "mean_delta_abs_p95": float(sel["delta_tvt_abs_p95"].mean()),
                "median_gr_state_abs_p95": float(sel["gr_state_abs_p95"].median()),
                "frac_anchor_rmse_le_2ft": float((sel["anchor_rmse"] <= 2.0).mean()),
                "frac_anchor_rmse_le_4ft": float((sel["anchor_rmse"] <= 4.0).mean()),
                "frac_anchor_rmse_le_8ft": float((sel["anchor_rmse"] <= 8.0).mean()),
                "frac_anchor_rmse_le_12ft": float((sel["anchor_rmse"] <= 12.0).mean()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_oracle_easy(per_well: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    thresholds = [float(x) for x in str(cfg.true_easy_thresholds).split(",") if x.strip()]
    rows = []
    for thr in thresholds:
        sel = per_well[per_well["anchor_rmse"] <= thr].copy()
        rows.append(
            {
                "anchor_rmse_max": thr,
                "n_wells": int(len(sel)),
                "frac_wells": float(len(sel) / max(1, len(per_well))),
                "line_rmse_anchor": float(np.sqrt(sel["anchor_sse"].sum() / sel["n_eval"].sum())) if len(sel) else np.nan,
                "mean_anchor_rmse": float(sel["anchor_rmse"].mean()) if len(sel) else np.nan,
                "median_anchor_rmse": float(sel["anchor_rmse"].median()) if len(sel) else np.nan,
                "mean_gr_state_abs_p95": float(sel["gr_state_abs_p95"].mean()) if len(sel) else np.nan,
                "median_gr_state_abs_p95": float(sel["gr_state_abs_p95"].median()) if len(sel) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_scatter(per_well: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    x = per_well["gr_state_abs_p95"].to_numpy(float)
    y = per_well["anchor_rmse"].to_numpy(float)
    c = per_well["delta_tvt_abs_p95"].to_numpy(float)
    sc = ax.scatter(x, y, c=c, s=18, alpha=0.75, cmap="viridis")
    ax.set_xlabel("GR envelope deformation p95 vs anchor")
    ax.set_ylabel("RMSE of constant TVT_anchor")
    ax.set_title("Does weak ΔGR identify wells where anchor extension works?")
    ax.grid(True, alpha=0.25)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("p95(|TVT-anchor|)")
    p = out_dir / "gr_stability_vs_anchor_rmse.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def plot_thresholds(thresholds: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(10, 6))
    x = thresholds["gr_state_abs_p95_max"].to_numpy(float)
    y = thresholds["median_anchor_rmse"].to_numpy(float)
    n = thresholds["n_wells"].to_numpy(float)
    ax1.plot(x, y, marker="o", color="tab:blue", label="median RMSE anchor")
    ax1.plot(x, thresholds["p90_anchor_rmse"].to_numpy(float), marker="o", color="tab:red", label="p90 RMSE anchor")
    ax1.set_xlabel("Selection: max p95 GR-envelope deformation")
    ax1.set_ylabel("RMSE ft")
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.bar(x, n, width=np.maximum(0.8, np.diff(np.r_[x[0], x]).mean() * 0.4), color="0.75", alpha=0.35, label="n wells")
    ax2.set_ylabel("selected wells")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")
    ax1.set_title("Anchor baseline quality as GR-stability threshold relaxes")
    p = out_dir / "anchor_rmse_by_gr_stability_threshold.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def plot_example(arr: dict[str, np.ndarray], rec: pd.Series, out_dir: Path, rank: int) -> Path:
    md = arr["md"].astype(float)
    tvt = arr["tvt"].astype(float)
    tvt_input = arr["tvt_input"].astype(float)
    gr_smooth = arr["gr_smooth"].astype(float)
    eval_mask = arr["eval_mask"].astype(bool)
    P = arr["P"].astype(float)
    V = arr["V"].astype(float)
    C = arr["C"].astype(float)
    anchor_idx = int(rec["anchor_idx"])
    anchor_tvt = float(rec["anchor_tvt"])

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for ax in axes:
        ax.axvline(float(md[anchor_idx]), color="tab:green", linestyle="--", lw=1.0)
        if eval_mask.any():
            ax.axvspan(float(np.nanmin(md[eval_mask])), float(np.nanmax(md[eval_mask])), color="0.90", alpha=0.5)

    axes[0].plot(md, gr_smooth, color="0.25", lw=1.0, label="GR smooth")
    axes[0].plot(md, P, color="tab:red", lw=1.1, label="P")
    axes[0].plot(md, V, color="tab:blue", lw=1.1, label="V")
    axes[0].plot(md, C, color="tab:purple", lw=1.0, label="C")
    axes[0].set_ylabel("GR")
    axes[0].legend(loc="upper right")

    axes[1].plot(md, tvt, color="black", lw=1.2, label="TVT true")
    axes[1].plot(md, tvt_input, color="tab:green", lw=1.0, alpha=0.75, label="TVT input")
    axes[1].axhline(anchor_tvt, color="tab:orange", lw=1.4, label="constant anchor prediction")
    axes[1].set_ylabel("TVT")
    axes[1].set_xlabel("MD")
    axes[1].legend(loc="upper right")
    axes[1].set_title(
        f"{rec['well']} | anchor RMSE={rec['anchor_rmse']:.2f} ft | "
        f"GR-state p95={rec['gr_state_abs_p95']:.2f}"
    )
    p = out_dir / f"example_gr_stable_{rank:02d}_{rec['well']}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def write_report(cfg: CFG, per_well: pd.DataFrame, by_gr: pd.DataFrame, oracle: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    corr = per_well[["gr_state_abs_p95", "anchor_rmse", "delta_tvt_abs_p95"]].corr(method="spearman")
    lines = [
        "# Anchor Baseline On GR-Stable Wells",
        "",
        "## Question",
        "",
        "If GR envelope deformation from the anchor is very small, is the constant anchor extension a strong TVT baseline?",
        "",
        "## Configuration",
    ]
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(
        [
            "",
            "## Global Spearman Correlations",
            "",
            "```text",
            corr.to_string(),
            "```",
            "",
            "## Selection By GR Stability",
            "",
            "```csv",
            by_gr.to_csv(index=False),
            "```",
            "",
            "## Oracle Easy Wells By Anchor RMSE",
            "",
            "```csv",
            oracle.to_csv(index=False),
            "```",
            "",
            "## Figures",
        ]
    )
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "The baseline is `TVT_pred = TVT_anchor` for every eval row. The main selector is target-free: p95 of the max anchor-relative deformation across `P`, `V`, `C`, and half-amplitude `A`.",
        ]
    )
    (out_dir / "anchor_baseline_gr_stable_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-extrema-distance-md", type=float, default=CFG.min_extrema_distance_md)
    parser.add_argument("--event-smooth", type=int, default=CFG.event_smooth)
    parser.add_argument("--min-eval-rows", type=int, default=CFG.min_eval_rows)
    parser.add_argument("--top-examples", type=int, default=CFG.top_examples)
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_extrema_distance_md=args.min_extrema_distance_md,
        event_smooth=args.event_smooth,
        min_eval_rows=args.min_eval_rows,
        top_examples=args.top_examples,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    records = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for path in load_index(Path(cfg.npz_root), cfg.split):
        rec, arr = summarize_well(path, cfg)
        if rec is None or arr is None:
            continue
        records.append(rec)
        arrays[str(rec["well"])] = arr

    per_well = pd.DataFrame(records).sort_values("gr_state_abs_p95").reset_index(drop=True)
    per_well.to_csv(out_dir / "per_well_anchor_gr_stability.csv", index=False)
    by_gr = aggregate_thresholds(per_well, cfg)
    by_gr.to_csv(out_dir / "anchor_baseline_by_gr_stability_threshold.csv", index=False)
    oracle = aggregate_oracle_easy(per_well, cfg)
    oracle.to_csv(out_dir / "oracle_easy_by_anchor_rmse_threshold.csv", index=False)

    fig_paths = [plot_scatter(per_well, out_dir), plot_thresholds(by_gr, out_dir)]
    examples = per_well.head(int(cfg.top_examples)).copy()
    examples.to_csv(out_dir / "most_gr_stable_examples.csv", index=False)
    for rank, (_, row) in enumerate(examples.iterrows(), start=1):
        fig_paths.append(plot_example(arrays[str(row["well"])], row, out_dir, rank))

    write_report(cfg, per_well, by_gr, oracle, fig_paths, out_dir)
    print(f"[anchor-gr-stable] wrote {out_dir}")
    print("[anchor-gr-stable] by GR stability:")
    print(by_gr.to_string(index=False))
    print("[anchor-gr-stable] oracle easy:")
    print(oracle.to_string(index=False))
    print(f"[anchor-gr-stable] report {out_dir / 'anchor_baseline_gr_stable_report.md'}")


if __name__ == "__main__":
    main()
