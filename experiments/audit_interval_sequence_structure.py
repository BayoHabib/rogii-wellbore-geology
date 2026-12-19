"""Audit the true anchored typewell-interval sequence.

This script studies the minimal target for the interval-alignment paradigm:

    MD -> native typewell interval_id

It deliberately does not compare GR and does not fit a predictive model.  The
goal is to measure the structure a model must learn after the last known
TVT_input anchor:

* how far the true path moves from the anchor interval,
* how large the interval-to-interval transitions are,
* how often the path changes direction,
* how often native intervals are revisited in separated MD components,
* whether fixed candidate windows around the anchor would cover the target.

The true TVT is used only to build labels and diagnostics.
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
    out_dir: str = "outputs/audit_interval_sequence_structure"
    max_wells: int = 0
    diagnostic_wells: int = 16
    candidate_radii: str = "16,32,64,128,256,512,1024"
    transition_radii: str = "0,1,2,4,8,16,32,64"


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if token:
            out.append(int(token))
    return out


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def unique_sorted_tvt(t_tvt: np.ndarray) -> np.ndarray:
    tvt = np.asarray(t_tvt, dtype=float)
    tvt = tvt[np.isfinite(tvt)]
    tvt = np.sort(tvt)
    if len(tvt) == 0:
        return tvt
    keep = np.concatenate([[True], np.diff(tvt) > 1e-9])
    return tvt[keep]


def locate_interval_idx(values: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    n_intervals = max(len(axis) - 1, 0)
    idx = np.full(len(x), -1, dtype=np.int64)
    alpha = np.full(len(x), np.nan, dtype=float)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool), alpha

    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    left = right - 1
    idx[inside] = left.astype(np.int64)
    width = np.maximum(axis[idx[inside] + 1] - axis[idx[inside]], 1e-9)
    alpha[inside] = np.clip((x[inside] - axis[idx[inside]]) / width, 0.0, 1.0)
    return idx, inside, alpha


def finite_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "p99": float(np.percentile(y, 99)),
        "max": float(np.max(y)),
    }


def add_stats(prefix: str, values: np.ndarray, target: dict[str, Any]) -> None:
    for key, val in finite_stats(values).items():
        target[f"{prefix}_{key}"] = val


def sign_change_count(d_interval: np.ndarray) -> int:
    signs = np.sign(np.asarray(d_interval, dtype=float))
    signs = signs[signs != 0]
    if len(signs) < 2:
        return 0
    return int(np.sum(signs[1:] != signs[:-1]))


def run_lengths(row_id: np.ndarray, md: np.ndarray, interval_idx: np.ndarray) -> pd.DataFrame:
    if len(interval_idx) == 0:
        return pd.DataFrame()
    row_gap = np.concatenate([[False], np.diff(row_id) > 1])
    interval_change = np.concatenate([[True], np.diff(interval_idx) != 0])
    breaks = interval_change | row_gap
    run_id = np.cumsum(breaks) - 1
    rows: list[dict[str, Any]] = []
    for rid in np.unique(run_id):
        m = run_id == rid
        pos = np.flatnonzero(m)
        rows.append(
            {
                "run_id": int(rid),
                "native_interval_idx": int(interval_idx[pos[0]]),
                "row_start": int(row_id[pos[0]]),
                "row_end": int(row_id[pos[-1]]),
                "n_rows": int(len(pos)),
                "md_start": float(md[pos[0]]),
                "md_end": float(md[pos[-1]]),
                "md_span": float(md[pos[-1]] - md[pos[0]]) if len(pos) > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def find_anchor(
    h_tvt_input: np.ndarray,
    h_eval_mask: np.ndarray,
    axis: np.ndarray,
) -> dict[str, Any]:
    eval_pos = np.flatnonzero(h_eval_mask.astype(bool))
    if len(eval_pos) == 0:
        return {"has_anchor": False, "reason": "no_eval_rows"}
    first_eval_pos = int(eval_pos[0])
    visible_before = np.flatnonzero((np.arange(len(h_tvt_input)) < first_eval_pos) & np.isfinite(h_tvt_input))
    if len(visible_before) == 0:
        return {"has_anchor": False, "reason": "no_known_tvt_before_eval", "first_eval_pos": first_eval_pos}
    anchor_pos = int(visible_before[-1])
    anchor_tvt = float(h_tvt_input[anchor_pos])
    idx, inside, alpha = locate_interval_idx(np.asarray([anchor_tvt]), axis)
    return {
        "has_anchor": bool(inside[0]),
        "reason": "" if bool(inside[0]) else "anchor_outside_typewell",
        "first_eval_pos": first_eval_pos,
        "anchor_pos": anchor_pos,
        "anchor_tvt": anchor_tvt,
        "anchor_interval": int(idx[0]) if bool(inside[0]) else -1,
        "anchor_alpha": float(alpha[0]) if bool(inside[0]) else float("nan"),
    }


def analyze_well(
    path: Path,
    candidate_radii: list[int],
    transition_radii: list[int],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)

    axis = unique_sorted_tvt(t_tvt)
    base: dict[str, Any] = {
        "well": well,
        "n_rows": int(len(h_tvt)),
        "n_typewell_tvt": int(len(axis)),
        "n_typewell_intervals": int(max(len(axis) - 1, 0)),
    }
    if len(axis) < 2:
        base.update({"valid": False, "reason": "insufficient_typewell_axis"})
        return base, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    native_idx, inside, alpha = locate_interval_idx(h_tvt, axis)
    anchor = find_anchor(h_tvt_input, h_eval_mask, axis)
    base.update(anchor)
    if not anchor["has_anchor"]:
        base.update({"valid": False, "reason": anchor.get("reason", "missing_anchor")})
        return base, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    eval_valid = h_eval_mask & np.isfinite(h_tvt) & np.isfinite(h_md)
    eval_inside = eval_valid & inside
    base["n_eval"] = int(np.sum(eval_valid))
    base["n_eval_inside"] = int(np.sum(eval_inside))
    base["eval_inside_frac"] = float(np.mean(inside[eval_valid])) if np.any(eval_valid) else float("nan")
    if not np.any(eval_inside):
        base.update({"valid": False, "reason": "no_eval_inside_typewell"})
        return base, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    pos = np.flatnonzero(eval_inside)
    order = np.argsort(h_row[pos])
    pos = pos[order]
    row_id = h_row[pos]
    md = h_md[pos]
    seq = native_idx[pos].astype(np.int64)
    width = axis[seq + 1] - axis[seq]
    midpoint = 0.5 * (axis[seq] + axis[seq + 1])
    rel = seq - int(anchor["anchor_interval"])

    base.update(
        {
            "valid": True,
            "reason": "",
            "n_eval_sequence_rows": int(len(seq)),
            "eval_md_start": float(md[0]),
            "eval_md_end": float(md[-1]),
            "eval_md_span": float(md[-1] - md[0]) if len(md) > 1 else 0.0,
            "anchor_to_eval_start_md": float(md[0] - h_md[int(anchor["anchor_pos"])]),
            "first_eval_interval": int(seq[0]),
            "last_eval_interval": int(seq[-1]),
            "min_eval_interval": int(np.min(seq)),
            "max_eval_interval": int(np.max(seq)),
            "unique_eval_intervals": int(len(np.unique(seq))),
            "first_rel_interval": int(rel[0]),
            "last_rel_interval": int(rel[-1]),
            "min_rel_interval": int(np.min(rel)),
            "max_rel_interval": int(np.max(rel)),
            "max_abs_rel_interval": int(np.max(np.abs(rel))),
            "rel_interval_range": int(np.max(rel) - np.min(rel)),
            "interval_midpoint_oracle_rmse": float(np.sqrt(np.mean((midpoint - h_tvt[pos]) ** 2))),
        }
    )
    add_stats("interval_width", width, base)
    add_stats("interval_alpha_true", alpha[pos], base)

    for radius in candidate_radii:
        base[f"anchor_window_cov_radius_{radius}"] = float(np.mean(np.abs(rel) <= radius))

    point_rows = pd.DataFrame(
        {
            "well": well,
            "row_id": row_id,
            "MD": md,
            "TVT_true": h_tvt[pos],
            "native_interval_idx": seq,
            "relative_interval_from_anchor": rel,
            "interval_alpha_true": alpha[pos],
            "interval_width": width,
        }
    )

    if len(seq) > 1:
        d_row = np.diff(row_id)
        d_md = np.diff(md)
        d_interval = np.diff(seq)
        abs_d_interval = np.abs(d_interval)
        step_rows = pd.DataFrame(
            {
                "well": well,
                "row_left": row_id[:-1],
                "row_right": row_id[1:],
                "MD_left": md[:-1],
                "MD_right": md[1:],
                "d_row": d_row,
                "dMD": d_md,
                "d_interval": d_interval,
                "abs_d_interval": abs_d_interval,
            }
        )
        base["n_steps"] = int(len(d_interval))
        base["frac_zero_interval_step"] = float(np.mean(abs_d_interval == 0))
        base["frac_positive_interval_step"] = float(np.mean(d_interval > 0))
        base["frac_negative_interval_step"] = float(np.mean(d_interval < 0))
        base["direction_change_count"] = sign_change_count(d_interval)
        base["direction_changes_per_1000ft"] = (
            1000.0 * base["direction_change_count"] / max(base["eval_md_span"], 1e-9)
        )
        add_stats("abs_d_interval", abs_d_interval, base)
        add_stats("d_interval", d_interval, base)
        for radius in transition_radii:
            base[f"transition_cov_abs_step_le_{radius}"] = float(np.mean(abs_d_interval <= radius))
    else:
        step_rows = pd.DataFrame()
        base["n_steps"] = 0
        base["frac_zero_interval_step"] = float("nan")
        base["frac_positive_interval_step"] = float("nan")
        base["frac_negative_interval_step"] = float("nan")
        base["direction_change_count"] = 0
        base["direction_changes_per_1000ft"] = 0.0

    runs = run_lengths(row_id, md, seq)
    if not runs.empty:
        comp = runs.groupby("native_interval_idx").agg(
            n_components=("run_id", "count"),
            n_rows=("n_rows", "sum"),
            md_span_sum=("md_span", "sum"),
            max_component_md_span=("md_span", "max"),
            first_component_md=("md_start", "min"),
            last_component_md=("md_end", "max"),
        )
        comp = comp.reset_index()
        comp.insert(0, "well", well)
        base["n_runs"] = int(len(runs))
        base["runs_per_1000ft"] = 1000.0 * len(runs) / max(base["eval_md_span"], 1e-9)
        base["n_revisited_intervals"] = int(np.sum(comp["n_components"].to_numpy() > 1))
        base["frac_unique_intervals_revisited"] = float(np.mean(comp["n_components"].to_numpy() > 1))
        base["max_components_per_interval"] = int(comp["n_components"].max())
        add_stats("run_rows", runs["n_rows"].to_numpy(dtype=float), base)
        add_stats("run_md_span", runs["md_span"].to_numpy(dtype=float), base)
        add_stats("components_per_interval", comp["n_components"].to_numpy(dtype=float), base)
    else:
        comp = pd.DataFrame()
        base["n_runs"] = 0
        base["runs_per_1000ft"] = 0.0
        base["n_revisited_intervals"] = 0
        base["frac_unique_intervals_revisited"] = float("nan")
        base["max_components_per_interval"] = 0

    return base, point_rows, step_rows, comp


def weighted_mean(df: pd.DataFrame, col: str, weight_col: str) -> float:
    if col not in df or weight_col not in df:
        return float("nan")
    x = df[col].to_numpy(dtype=float)
    w = df[weight_col].to_numpy(dtype=float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(x[m], weights=w[m]))


def build_summary(
    per_well: pd.DataFrame,
    candidate_radii: list[int],
    transition_radii: list[int],
) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    summary: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
        "n_invalid_wells": int(len(per_well) - len(valid)),
        "total_eval_rows": int(valid["n_eval"].sum()) if not valid.empty else 0,
        "total_eval_inside_rows": int(valid["n_eval_inside"].sum()) if not valid.empty else 0,
        "total_steps": int(valid["n_steps"].sum()) if not valid.empty else 0,
    }
    if valid.empty:
        return summary
    summary["eval_inside_frac_weighted"] = weighted_mean(valid, "eval_inside_frac", "n_eval")
    summary["midpoint_oracle_rmse_weighted"] = weighted_mean(valid, "interval_midpoint_oracle_rmse", "n_eval_inside")
    for col in [
        "max_abs_rel_interval",
        "rel_interval_range",
        "unique_eval_intervals",
        "abs_d_interval_p95",
        "abs_d_interval_max",
        "direction_changes_per_1000ft",
        "runs_per_1000ft",
        "max_components_per_interval",
        "frac_unique_intervals_revisited",
    ]:
        if col in valid:
            stats = finite_stats(valid[col].to_numpy(dtype=float))
            for key, value in stats.items():
                summary[f"per_well_{col}_{key}"] = value
    for radius in candidate_radii:
        col = f"anchor_window_cov_radius_{radius}"
        summary[f"{col}_row_weighted"] = weighted_mean(valid, col, "n_eval_inside")
        summary[f"{col}_median_well"] = float(np.nanmedian(valid[col].to_numpy(dtype=float)))
    for radius in transition_radii:
        col = f"transition_cov_abs_step_le_{radius}"
        if col in valid:
            summary[f"{col}_step_weighted"] = weighted_mean(valid, col, "n_steps")
            summary[f"{col}_median_well"] = float(np.nanmedian(valid[col].to_numpy(dtype=float)))
    return summary


def save_figures(
    out_dir: Path,
    per_well: pd.DataFrame,
    components: pd.DataFrame,
    candidate_radii: list[int],
    transition_radii: list[int],
    diagnostic_points: list[pd.DataFrame],
    diagnostic_wells: int,
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    valid = per_well[per_well["valid"].astype(bool)].copy()
    if valid.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.ravel()
    axes[0].hist(valid["max_abs_rel_interval"].to_numpy(dtype=float), bins=60, color="tab:blue", alpha=0.8)
    axes[0].set_title("Max |interval - anchor_interval| per well")
    axes[0].set_xlabel("intervals")
    axes[0].set_ylabel("wells")

    cov = [weighted_mean(valid, f"anchor_window_cov_radius_{r}", "n_eval_inside") for r in candidate_radii]
    axes[1].plot(candidate_radii, cov, marker="o")
    axes[1].set_xscale("log", base=2)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Row coverage by fixed anchor-centered window")
    axes[1].set_xlabel("radius in native intervals")
    axes[1].set_ylabel("weighted row coverage")

    step_cov = [weighted_mean(valid, f"transition_cov_abs_step_le_{r}", "n_steps") for r in transition_radii]
    axes[2].plot(transition_radii, step_cov, marker="o", color="tab:green")
    axes[2].set_xscale("symlog", linthresh=1)
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title("True transition coverage")
    axes[2].set_xlabel("|delta interval| threshold")
    axes[2].set_ylabel("weighted step coverage")

    if not components.empty:
        axes[3].hist(
            components["n_components"].to_numpy(dtype=float),
            bins=np.arange(1, min(components["n_components"].max(), 30) + 2) - 0.5,
            color="tab:orange",
            alpha=0.8,
        )
        axes[3].set_title("Components per occupied native interval")
        axes[3].set_xlabel("components")
        axes[3].set_ylabel("intervals")
    else:
        axes[3].axis("off")

    fig.tight_layout()
    fig.savefig(fig_dir / "interval_sequence_global_structure.png", dpi=160)
    plt.close(fig)

    diag = [df for df in diagnostic_points if not df.empty]
    if not diag:
        return
    # Show the most mobile interval paths.
    merged = pd.concat(diag, ignore_index=True)
    candidate_wells = (
        valid.sort_values("max_abs_rel_interval", ascending=False)["well"].head(diagnostic_wells).tolist()
    )
    for well in candidate_wells:
        df = merged[merged["well"] == well].copy()
        if df.empty:
            continue
        row = valid[valid["well"] == well].iloc[0]
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        axes[0].plot(df["MD"], df["native_interval_idx"], lw=0.8, color="black")
        axes[0].axhline(float(row["anchor_interval"]), color="tab:red", lw=0.8, alpha=0.7, label="anchor interval")
        axes[0].set_ylabel("interval_id")
        axes[0].set_title(f"{well} true interval sequence after anchor")
        axes[0].legend(loc="best")
        axes[1].plot(df["MD"], df["relative_interval_from_anchor"], lw=0.8, color="tab:blue")
        axes[1].axhline(0.0, color="tab:red", lw=0.8, alpha=0.7)
        axes[1].set_xlabel("MD")
        axes[1].set_ylabel("interval - anchor")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{well}_interval_sequence.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--diagnostic-wells", type=int, default=CFG.diagnostic_wells)
    parser.add_argument("--candidate-radii", default=CFG.candidate_radii)
    parser.add_argument("--transition-radii", default=CFG.transition_radii)
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        max_wells=args.max_wells,
        diagnostic_wells=args.diagnostic_wells,
        candidate_radii=args.candidate_radii,
        transition_radii=args.transition_radii,
    )

    npz_root = Path(cfg.npz_root)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    candidate_radii = parse_int_list(cfg.candidate_radii)
    transition_radii = parse_int_list(cfg.transition_radii)
    paths = load_index(npz_root, cfg.split)
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]

    per_well_rows: list[dict[str, Any]] = []
    component_frames: list[pd.DataFrame] = []
    step_frames: list[pd.DataFrame] = []
    point_diagnostics: list[pd.DataFrame] = []

    for k, path in enumerate(paths, start=1):
        well_metrics, point_rows, step_rows, comp_rows = analyze_well(path, candidate_radii, transition_radii)
        per_well_rows.append(well_metrics)
        if not comp_rows.empty:
            component_frames.append(comp_rows)
        if not step_rows.empty and (cfg.max_wells > 0 or k <= 32):
            # Full step export is large; keep all steps for smoke runs and a
            # deterministic prefix for full runs.
            step_frames.append(step_rows)
        if not point_rows.empty:
            point_diagnostics.append(point_rows)
        if k % 100 == 0 or k == len(paths):
            print(f"[sequence-audit] {k}/{len(paths)} wells")

    per_well = pd.DataFrame(per_well_rows)
    components = pd.concat(component_frames, ignore_index=True) if component_frames else pd.DataFrame()
    steps = pd.concat(step_frames, ignore_index=True) if step_frames else pd.DataFrame()

    per_well.to_csv(out_dir / "per_well_sequence_metrics.csv", index=False)
    components.to_csv(out_dir / "native_interval_components.csv", index=False)
    if not steps.empty:
        steps.to_csv(out_dir / "step_sample_metrics.csv", index=False)

    summary = build_summary(per_well, candidate_radii, transition_radii)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figures(
        out_dir=out_dir,
        per_well=per_well,
        components=components,
        candidate_radii=candidate_radii,
        transition_radii=transition_radii,
        diagnostic_points=point_diagnostics,
        diagnostic_wells=cfg.diagnostic_wells,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
