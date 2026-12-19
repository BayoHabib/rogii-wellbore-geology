#!/usr/bin/env python3
"""Audit oscillations of the true Typewell reading trajectory.

The previous availability audit answers whether the Typewell axis contains the
target TVT.  This script answers the next question:

    If TVT_true(MD) is projected onto the Typewell axis, how does the required
    Typewell reading position move?

We map every horizontal target TVT to the nearest Typewell TVT sample, then
measure local jumps, slopes, sign changes, run lengths, and peak-trough swings
of that reading trajectory.  This is still model-free and GR-free.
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
    out_dir: str = "outputs/audit_typewell_reading_oscillations"
    wells: str = ""
    max_wells: int = 0
    mask: str = "eval"  # eval, all, visible
    stable_step_ft: float = 0.5
    min_swing_ft: float = 2.0
    diagnostic_wells: int = 24
    export_step_level: bool = False
    export_segment_level: bool = True


def load_paths(npz_root: Path, split: str, wells: list[str] | None = None) -> list[Path]:
    if wells:
        return [npz_root / split / f"{w}.npz" for w in wells]
    index_path = npz_root / f"{split}_index.json"
    if index_path.exists():
        rows = json.loads(index_path.read_text(encoding="utf-8"))
        paths: list[Path] = []
        for row in rows:
            p = Path(row["path"])
            paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
        return paths
    return sorted((npz_root / split).glob("*.npz"))


def ffill_bfill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    finite = np.isfinite(out)
    if not np.any(finite):
        return np.full_like(out, np.nan)
    idx = np.where(finite, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = out[idx]
    finite = np.isfinite(out)
    idx = np.where(finite, np.arange(len(out)), len(out) - 1)
    idx = np.minimum.accumulate(idx[::-1])[::-1]
    return out[idx]


def nearest_indices(values: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    idx = np.searchsorted(grid, values)
    idx = np.clip(idx, 1, len(grid) - 1)
    left = grid[idx - 1]
    right = grid[idx]
    nearest = np.where(np.abs(values - left) <= np.abs(values - right), idx - 1, idx).astype(np.int64)
    err = np.abs(grid[nearest] - values)
    bad = ~np.isfinite(values)
    nearest[bad] = -1
    err[bad] = np.nan
    return nearest, err


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "max": float(np.max(y)),
    }


def select_mask(z: Any, cfg: CFG, h_tvt: np.ndarray, h_tvt_input: np.ndarray) -> np.ndarray:
    finite_target = np.isfinite(h_tvt)
    if cfg.mask == "all":
        return finite_target
    if cfg.mask == "visible":
        visible = z["h_visible_mask"].astype(bool) if "h_visible_mask" in z.files else np.isfinite(h_tvt_input)
        return finite_target & visible
    if cfg.mask == "eval":
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        return finite_target & eval_mask
    raise ValueError(f"Unknown mask: {cfg.mask}")


def signed_state(dtvt: np.ndarray, stable_ft: float) -> np.ndarray:
    state = np.zeros(len(dtvt), dtype=np.int8)
    state[dtvt > stable_ft] = 1
    state[dtvt < -stable_ft] = -1
    return state


def count_nonzero_sign_changes(state: np.ndarray) -> int:
    nz = state[state != 0]
    if len(nz) < 2:
        return 0
    return int(np.sum(nz[1:] != nz[:-1]))


def build_runs(md_left: np.ndarray, md_right: np.ndarray, dtvt: np.ndarray, dindex: np.ndarray, state: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if len(state) == 0:
        return pd.DataFrame()
    start = 0
    for i in range(1, len(state) + 1):
        if i == len(state) or state[i] != state[start]:
            sl = slice(start, i)
            label = "up" if state[start] > 0 else "down" if state[start] < 0 else "stay"
            rows.append(
                {
                    "run_id": len(rows),
                    "state": label,
                    "state_code": int(state[start]),
                    "n_steps": int(i - start),
                    "md_start": float(md_left[start]),
                    "md_end": float(md_right[i - 1]),
                    "md_span": float(md_right[i - 1] - md_left[start]),
                    "sum_dTVT": float(np.nansum(dtvt[sl])),
                    "abs_sum_dTVT": float(abs(np.nansum(dtvt[sl]))),
                    "sum_dindex": float(np.nansum(dindex[sl])),
                    "median_abs_step_dTVT": float(np.nanmedian(np.abs(dtvt[sl]))),
                    "p95_abs_step_dTVT": float(np.nanpercentile(np.abs(dtvt[sl]), 95)),
                }
            )
            start = i
    return pd.DataFrame(rows)


def extrema_swings(md: np.ndarray, tvt_read: np.ndarray, cfg: CFG) -> pd.DataFrame:
    dt = np.diff(tvt_read)
    st = signed_state(dt, cfg.stable_step_ft)
    idx: list[int] = [0]
    prev = 0
    for i, s in enumerate(st, start=1):
        if s == 0:
            continue
        if prev != 0 and s != prev:
            idx.append(i - 1)
        prev = int(s)
    idx.append(len(tvt_read) - 1)
    idx = sorted(set(int(i) for i in idx))
    rows: list[dict[str, Any]] = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b <= a:
            continue
        amp = float(tvt_read[b] - tvt_read[a])
        if abs(amp) < cfg.min_swing_ft:
            continue
        rows.append(
            {
                "swing_id": len(rows),
                "md_start": float(md[a]),
                "md_end": float(md[b]),
                "md_span": float(md[b] - md[a]),
                "tvt_start": float(tvt_read[a]),
                "tvt_end": float(tvt_read[b]),
                "dTVT": amp,
                "abs_dTVT": abs(amp),
                "direction": "up" if amp > 0 else "down",
            }
        )
    return pd.DataFrame(rows)


def analyze_well(path: Path, cfg: CFG) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(np.float64)
        h_tvt = z["h_TVT"].astype(np.float64)
        h_tvt_input = z["h_TVT_input"].astype(np.float64)
        t_tvt = z["t_TVT"].astype(np.float64)
        mask = select_mask(z, cfg, h_tvt, h_tvt_input)

    t_valid = np.isfinite(t_tvt)
    t_axis = t_tvt[t_valid]
    t_index = np.flatnonzero(t_valid)
    if len(t_axis) < 2 or int(mask.sum()) < 2:
        return (
            {"well": well, "valid": False, "reason": "empty_typewell_or_mask", "n_rows": int(mask.sum())},
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            {},
        )

    order = np.argsort(t_axis)
    t_sorted = t_axis[order]
    idx_sorted_to_native = t_index[order]
    anchor = ffill_bfill(h_tvt_input)

    row_ids = np.flatnonzero(mask)
    md_eval = md[row_ids]
    tvt_eval = h_tvt[row_ids]
    anchor_eval = anchor[row_ids]
    read_idx, read_err = nearest_indices(tvt_eval, t_sorted)
    anchor_idx, _ = nearest_indices(anchor_eval, t_sorted)
    read_tvt = t_sorted[np.clip(read_idx, 0, len(t_sorted) - 1)]

    dmd = np.diff(md_eval)
    dtvt = np.diff(read_tvt)
    dindex = np.diff(read_idx.astype(float))
    valid_step = np.isfinite(dmd) & (dmd > 0) & np.isfinite(dtvt)
    dmd = dmd[valid_step]
    dtvt = dtvt[valid_step]
    dindex = dindex[valid_step]
    md_left = md_eval[:-1][valid_step]
    md_right = md_eval[1:][valid_step]
    state = signed_state(dtvt, cfg.stable_step_ft)
    slope = dtvt / np.maximum(dmd, 1e-9)

    point = pd.DataFrame(
        {
            "well": well,
            "row_id": row_ids,
            "MD": md_eval,
            "TVT_true": tvt_eval,
            "TVT_anchor": anchor_eval,
            "typewell_read_idx_sorted": read_idx,
            "typewell_read_idx_native": idx_sorted_to_native[np.clip(read_idx, 0, len(t_sorted) - 1)],
            "typewell_read_tvt": read_tvt,
            "nearest_error_ft": read_err,
            "anchor_idx_sorted": anchor_idx,
            "read_minus_anchor_idx": read_idx.astype(float) - anchor_idx.astype(float),
            "read_minus_anchor_tvt": read_tvt - anchor_eval,
        }
    )
    step = pd.DataFrame(
        {
            "well": well,
            "MD_left": md_left,
            "MD_right": md_right,
            "dMD": dmd,
            "dTVT_read": dtvt,
            "abs_dTVT_read": np.abs(dtvt),
            "dindex_read": dindex,
            "abs_dindex_read": np.abs(dindex),
            "dTVT_dMD_read": slope,
            "state_code": state,
            "state": np.where(state > 0, "up", np.where(state < 0, "down", "stay")),
        }
    )
    runs = build_runs(md_left, md_right, dtvt, dindex, state)
    if not runs.empty:
        runs.insert(0, "well", well)
    swings = extrema_swings(md_eval, read_tvt, cfg)
    if not swings.empty:
        swings.insert(0, "well", well)

    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_rows": int(len(row_ids)),
        "n_steps": int(len(step)),
        "anchor_rmse_on_mask": float(np.sqrt(np.nanmean((anchor_eval - tvt_eval) ** 2))),
        "read_nearest_error_median_ft": float(np.nanmedian(read_err)),
        "read_tvt_range_ft": float(np.nanmax(read_tvt) - np.nanmin(read_tvt)),
        "anchor_tvt_range_ft": float(np.nanmax(anchor_eval) - np.nanmin(anchor_eval)),
        "true_minus_anchor_abs_median_ft": float(np.nanmedian(np.abs(tvt_eval - anchor_eval))),
        "sign_changes_nonzero": count_nonzero_sign_changes(state),
        "sign_changes_per_1000ft": float(count_nonzero_sign_changes(state) / max((md_eval[-1] - md_eval[0]) / 1000.0, 1e-9)),
        "frac_up_steps": float(np.mean(state > 0)) if len(state) else float("nan"),
        "frac_down_steps": float(np.mean(state < 0)) if len(state) else float("nan"),
        "frac_stay_steps": float(np.mean(state == 0)) if len(state) else float("nan"),
        "n_runs": int(len(runs)),
        "n_swings": int(len(swings)),
    }
    for name, arr in [
        ("abs_step_dTVT_ft", np.abs(dtvt)),
        ("signed_step_dTVT_ft", dtvt),
        ("abs_step_dindex_bins", np.abs(dindex)),
        ("abs_slope_dTVT_per_MD", np.abs(slope)),
    ]:
        for stat, val in safe_stats(arr).items():
            summary[f"{name}_{stat}"] = val
    if not runs.empty:
        for state_name in ["stay", "up", "down"]:
            sub = runs[runs["state"].eq(state_name)]
            summary[f"run_{state_name}_count"] = int(len(sub))
            summary[f"run_{state_name}_md_span_median"] = float(sub["md_span"].median()) if len(sub) else float("nan")
            summary[f"run_{state_name}_abs_sum_dTVT_median"] = float(sub["abs_sum_dTVT"].median()) if len(sub) else float("nan")
    if not swings.empty:
        summary["swing_abs_dTVT_median"] = float(swings["abs_dTVT"].median())
        summary["swing_md_span_median"] = float(swings["md_span"].median())
        summary["swing_up_frac"] = float((swings["direction"] == "up").mean())
    else:
        summary["swing_abs_dTVT_median"] = float("nan")
        summary["swing_md_span_median"] = float("nan")
        summary["swing_up_frac"] = float("nan")

    aux = {
        "md": md_eval,
        "tvt": tvt_eval,
        "anchor": anchor_eval,
        "read_tvt": read_tvt,
        "read_idx": read_idx.astype(float),
        "anchor_idx": anchor_idx.astype(float),
        "step": step,
        "runs": runs,
        "swings": swings,
    }
    return summary, point, step, pd.concat([runs, swings], keys=["runs", "swings"], names=["kind", "local_id"]).reset_index(), aux


def plot_well(out_dir: Path, well: str, aux: dict[str, Any], cfg: CFG) -> None:
    md = aux["md"]
    step = aux["step"]
    swings = aux["swings"]
    fig, axes = plt.subplots(5, 1, figsize=(14, 13), constrained_layout=True)
    fig.suptitle(f"{well} | Typewell reading oscillations", fontsize=14)

    axes[0].plot(md, aux["tvt"], color="black", lw=1.1, label="TVT_true")
    axes[0].plot(md, aux["read_tvt"], color="#1f77b4", lw=0.9, label="nearest Typewell TVT")
    axes[0].plot(md, aux["anchor"], color="#2ca02c", lw=0.9, label="anchor")
    if not swings.empty:
        for _, r in swings.iterrows():
            color = "#d62728" if r["direction"] == "up" else "#1f77b4"
            axes[0].axvspan(float(r["md_start"]), float(r["md_end"]), color=color, alpha=0.08)
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].plot(md, aux["read_idx"], color="black", lw=1.0, label="read index")
    axes[1].plot(md, aux["anchor_idx"], color="#2ca02c", lw=0.8, label="anchor index")
    axes[1].set_ylabel("Typewell index")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.2)

    colors = step["state"].map({"up": "#d62728", "down": "#1f77b4", "stay": "0.45"}).to_numpy()
    axes[2].bar(step["MD_left"], step["dTVT_read"], width=np.maximum(step["dMD"], 1.0), color=colors, alpha=0.65)
    axes[2].axhline(cfg.stable_step_ft, color="0.2", lw=0.8, ls="--")
    axes[2].axhline(-cfg.stable_step_ft, color="0.2", lw=0.8, ls="--")
    axes[2].set_ylabel("step dTVT")
    axes[2].grid(alpha=0.2)

    axes[3].hist(np.clip(step["dTVT_read"].to_numpy(float), -10, 10), bins=80, color="0.35", alpha=0.75)
    axes[3].axvline(cfg.stable_step_ft, color="red", lw=0.9, ls="--")
    axes[3].axvline(-cfg.stable_step_ft, color="blue", lw=0.9, ls="--")
    axes[3].set_xlabel("clipped step dTVT_read (ft)")
    axes[3].set_ylabel("steps")
    axes[3].grid(alpha=0.2)

    if not swings.empty:
        axes[4].scatter(swings["md_span"], swings["abs_dTVT"], c=np.where(swings["direction"].eq("up"), 1, -1), cmap="coolwarm", s=24, alpha=0.8)
    axes[4].set_xlabel("swing MD span")
    axes[4].set_ylabel("swing |dTVT|")
    axes[4].grid(alpha=0.2)

    fig.savefig(out_dir / f"{well}_typewell_reading_oscillations.png", dpi=160)
    plt.close(fig)


def plot_global(out_dir: Path, per_well: pd.DataFrame, steps: pd.DataFrame, runs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Global Typewell reading oscillation distributions", fontsize=14)

    axes[0, 0].hist(np.clip(steps["dTVT_read"].to_numpy(float), -10, 10), bins=120, color="0.35", alpha=0.75)
    axes[0, 0].set_title("Step dTVT_read distribution")
    axes[0, 0].set_xlabel("dTVT per consecutive MD sample, clipped [-10,10] ft")
    axes[0, 0].set_ylabel("steps")

    axes[0, 1].hist(np.clip(steps["abs_dTVT_read"].to_numpy(float), 0, 10), bins=80, color="#1f77b4", alpha=0.75)
    axes[0, 1].set_title("|step dTVT_read| distribution")
    axes[0, 1].set_xlabel("|dTVT| clipped [0,10] ft")
    axes[0, 1].set_ylabel("steps")

    axes[1, 0].hist(per_well["sign_changes_per_1000ft"].dropna(), bins=60, color="#d62728", alpha=0.75)
    axes[1, 0].set_title("Non-zero sign changes per 1000 ft")
    axes[1, 0].set_xlabel("sign changes / 1000 ft")
    axes[1, 0].set_ylabel("wells")

    if not runs.empty:
        for label, color in [("stay", "0.45"), ("up", "#d62728"), ("down", "#1f77b4")]:
            sub = runs[runs["state"].eq(label)]
            axes[1, 1].hist(np.clip(sub["md_span"].to_numpy(float), 0, 1000), bins=60, alpha=0.45, label=label, color=color)
    axes[1, 1].set_title("Run length distribution")
    axes[1, 1].set_xlabel("run MD span, clipped [0,1000] ft")
    axes[1, 1].set_ylabel("runs")
    axes[1, 1].legend(fontsize=8)

    fig.savefig(out_dir / "global_typewell_reading_oscillations.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = CFG()
    for k, v in asdict(defaults).items():
        arg = f"--{k.replace('_', '-')}"
        if isinstance(v, bool):
            ap.add_argument(arg, action="store_true", default=v)
        elif isinstance(v, int):
            ap.add_argument(arg, type=int, default=v)
        elif isinstance(v, float):
            ap.add_argument(arg, type=float, default=v)
        else:
            ap.add_argument(arg, default=v)
    args = ap.parse_args()
    cfg = CFG(**vars(args))

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    wells = [w.strip() for w in cfg.wells.split(",") if w.strip()] if cfg.wells else None
    paths = load_paths(Path(cfg.npz_root), cfg.split, wells=wells)
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]

    summaries: list[dict[str, Any]] = []
    points: list[pd.DataFrame] = []
    steps: list[pd.DataFrame] = []
    runs_all: list[pd.DataFrame] = []
    swings_all: list[pd.DataFrame] = []
    diagnostic: list[tuple[str, dict[str, Any]]] = []

    for path in paths:
        summary, point, step, _mixed, aux = analyze_well(path, cfg)
        summaries.append(summary)
        if not point.empty:
            points.append(point)
        if not step.empty:
            steps.append(step)
        if aux:
            if not aux["runs"].empty:
                runs_all.append(aux["runs"])
            if not aux["swings"].empty:
                swings_all.append(aux["swings"])
            if len(diagnostic) < cfg.diagnostic_wells:
                diagnostic.append((str(summary["well"]), aux))

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_typewell_reading_oscillations.csv", index=False)

    step_all = pd.concat(steps, ignore_index=True) if steps else pd.DataFrame()
    run_all = pd.concat(runs_all, ignore_index=True) if runs_all else pd.DataFrame()
    swing_all = pd.concat(swings_all, ignore_index=True) if swings_all else pd.DataFrame()
    point_all = pd.concat(points, ignore_index=True) if points else pd.DataFrame()

    if cfg.export_step_level and not step_all.empty:
        step_all.to_csv(out_dir / "step_level_typewell_reading_oscillations.csv", index=False)
    elif not step_all.empty:
        step_all.sample(min(len(step_all), 200_000), random_state=7).to_csv(out_dir / "step_level_sample.csv", index=False)
    if cfg.export_segment_level:
        if not run_all.empty:
            run_all.to_csv(out_dir / "run_level_typewell_reading_oscillations.csv", index=False)
        if not swing_all.empty:
            swing_all.to_csv(out_dir / "swing_level_typewell_reading_oscillations.csv", index=False)
    if not point_all.empty:
        point_all.sample(min(len(point_all), 200_000), random_state=7).to_csv(out_dir / "point_level_reading_sample.csv", index=False)

    for well, aux in diagnostic:
        plot_well(out_dir, well, aux, cfg)
    if not step_all.empty:
        plot_global(out_dir, per_well[per_well["valid"].astype(bool)], step_all, run_all)

    valid = per_well[per_well["valid"].astype(bool)]
    lines = [
        "# Typewell Reading Oscillation Audit",
        "",
        "This is model-free and GR-free. It projects `TVT_true(MD)` onto the nearest `t_TVT` sample and studies the resulting Typewell reading path.",
        "",
        f"- wells: {len(per_well)}",
        f"- valid wells: {len(valid)}",
        f"- audited mask: `{cfg.mask}`",
        f"- stable step threshold: {cfg.stable_step_ft:g} ft",
        f"- min swing threshold: {cfg.min_swing_ft:g} ft",
    ]
    if len(valid):
        lines += [
            "",
            "## Global Metrics",
            "",
            f"- median anchor RMSE: {valid['anchor_rmse_on_mask'].median():.2f} ft",
            f"- median |step dTVT_read| median per well: {valid['abs_step_dTVT_ft_median'].median():.3f} ft",
            f"- median |step dTVT_read| p95 per well: {valid['abs_step_dTVT_ft_p95'].median():.3f} ft",
            f"- median sign changes / 1000 ft: {valid['sign_changes_per_1000ft'].median():.2f}",
            f"- median stay step fraction: {valid['frac_stay_steps'].median():.3f}",
            f"- median up/down step fractions: {valid['frac_up_steps'].median():.3f} / {valid['frac_down_steps'].median():.3f}",
            f"- median number of swings per well: {valid['n_swings'].median():.1f}",
            f"- median swing |dTVT|: {valid['swing_abs_dTVT_median'].median():.2f} ft",
            f"- median swing MD span: {valid['swing_md_span_median'].median():.1f} ft",
        ]
    lines += [
        "",
        "## Files",
        "",
        "- `per_well_typewell_reading_oscillations.csv`",
        "- `step_level_sample.csv` or `step_level_typewell_reading_oscillations.csv`",
        "- `run_level_typewell_reading_oscillations.csv`",
        "- `swing_level_typewell_reading_oscillations.csv`",
        "- `global_typewell_reading_oscillations.png`",
        "- `*_typewell_reading_oscillations.png` for diagnostic wells",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
