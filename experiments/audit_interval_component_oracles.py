"""Evaluate oracle ceilings for the interval/component TVT formulation.

This audit separates three questions:

1. If the correct native typewell interval is known, how accurate is the
   midpoint decoder?

2. If the correct interval and lateral component are known, how much can a
   component-level decoder improve over the interval midpoint?

3. Are the remaining errors concentrated in multi-component intervals?

The first oracle is the cleanest ceiling for an interval classifier:

    TVT_pred = midpoint(TVT_t[j], TVT_t[j + 1])

The component mean/linear oracles are intentionally stronger and use the target
TVT inside eval to fit component decoders.  They should be read as diagnostic
ceilings, not deployable models.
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
    out_dir: str = "outputs/audit_interval_component_oracles"
    max_wells: int = 0
    diagnostic_wells: int = 16
    export_point_predictions: bool = False


PRED_COLS = [
    "last_anchor",
    "interval_mid",
    "component_mean",
    "component_median",
    "component_linear_md",
]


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


def assign_interval_components(row_id: np.ndarray, native_idx: np.ndarray, valid: np.ndarray) -> np.ndarray:
    comp = np.full(len(row_id), -1, dtype=np.int64)
    running_component = 0
    for idx in np.unique(native_idx[valid]):
        if idx < 0:
            continue
        rows = np.flatnonzero(valid & (native_idx == idx))
        if len(rows) == 0:
            continue
        order = rows[np.argsort(row_id[rows])]
        breaks = np.concatenate([[True], np.diff(row_id[order]) > 1])
        local_comp = np.cumsum(breaks) - 1
        # Use global component ids so groupby is simple and unambiguous.
        comp[order] = running_component + local_comp
        running_component += int(local_comp.max()) + 1
    return comp


def safe_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(m):
        return {
            "n": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "bias": float("nan"),
            "median_abs": float("nan"),
            "p90_abs": float("nan"),
            "p95_abs": float("nan"),
            "p99_abs": float("nan"),
            "max_abs": float("nan"),
        }
    e = y_pred[m] - y_true[m]
    ae = np.abs(e)
    return {
        "n": int(np.sum(m)),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(ae)),
        "bias": float(np.mean(e)),
        "median_abs": float(np.median(ae)),
        "p90_abs": float(np.percentile(ae, 90)),
        "p95_abs": float(np.percentile(ae, 95)),
        "p99_abs": float(np.percentile(ae, 99)),
        "max_abs": float(np.max(ae)),
    }


def fit_component_linear_md(md: np.ndarray, tvt: np.ndarray) -> np.ndarray:
    pred = np.full(len(md), np.nan, dtype=float)
    m = np.isfinite(md) & np.isfinite(tvt)
    if not np.any(m):
        return pred
    if np.sum(m) < 2 or np.nanmax(md[m]) - np.nanmin(md[m]) < 1e-9:
        pred[m] = np.nanmean(tvt[m])
        return pred
    x = md[m] - np.nanmean(md[m])
    y = tvt[m]
    try:
        coef = np.polyfit(x, y, deg=1)
        pred[m] = np.polyval(coef, x)
    except np.linalg.LinAlgError:
        pred[m] = np.nanmean(y)
    return pred


def analyze_well(path: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_z = z["h_Z"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)

    axis = unique_sorted_tvt(t_tvt)
    if len(axis) < 2:
        return {"well": well, "valid": False, "reason": "insufficient_axis"}, pd.DataFrame(), pd.DataFrame()
    native_idx, inside, alpha = locate_interval_idx(h_tvt, axis)
    eval_valid = h_eval_mask & inside & np.isfinite(h_tvt) & np.isfinite(h_md)
    if not np.any(eval_valid):
        return {"well": well, "valid": False, "reason": "no_eval_inside"}, pd.DataFrame(), pd.DataFrame()

    comp_id = assign_interval_components(h_row, native_idx, eval_valid)
    interval_mid = np.full(len(h_tvt), np.nan, dtype=float)
    interval_width = np.full(len(h_tvt), np.nan, dtype=float)
    interval_mid[inside] = 0.5 * (axis[native_idx[inside]] + axis[native_idx[inside] + 1])
    interval_width[inside] = axis[native_idx[inside] + 1] - axis[native_idx[inside]]

    last_anchor_value = np.nan
    visible = np.isfinite(h_tvt_input)
    if np.any(visible):
        last_anchor_value = float(h_tvt_input[np.flatnonzero(visible)[-1]])
    last_anchor = np.full(len(h_tvt), last_anchor_value, dtype=float)

    frame = pd.DataFrame(
        {
            "well": well,
            "row_id": h_row,
            "MD": h_md,
            "Z": h_z,
            "TVT_true": h_tvt,
            "TVT_input": h_tvt_input,
            "eval": h_eval_mask.astype(bool),
            "inside_typewell": inside.astype(bool),
            "native_interval_idx": native_idx,
            "component_id": comp_id,
            "interval_alpha_true": alpha,
            "interval_width": interval_width,
            "last_anchor": last_anchor,
            "interval_mid": interval_mid,
        }
    )
    frame = frame[eval_valid].copy().reset_index(drop=True)

    # Number of components per native interval, used to split easy vs ambiguous
    # regimes.
    interval_comp_counts = (
        frame.groupby("native_interval_idx")["component_id"].nunique().rename("n_components_for_interval").reset_index()
    )
    frame = frame.merge(interval_comp_counts, on="native_interval_idx", how="left")
    frame["multi_component_interval"] = frame["n_components_for_interval"] > 1
    frame["ge3_component_interval"] = frame["n_components_for_interval"] >= 3

    frame["component_mean"] = frame.groupby("component_id")["TVT_true"].transform("mean")
    frame["component_median"] = frame.groupby("component_id")["TVT_true"].transform("median")
    frame["component_linear_md"] = np.nan
    component_rows: list[dict[str, Any]] = []
    for comp, g in frame.groupby("component_id", sort=False):
        idx = g.index.to_numpy()
        pred = fit_component_linear_md(g["MD"].to_numpy(dtype=float), g["TVT_true"].to_numpy(dtype=float))
        frame.loc[idx, "component_linear_md"] = pred
        component_rows.append(
            {
                "well": well,
                "component_id": int(comp),
                "native_interval_idx": int(g["native_interval_idx"].iloc[0]),
                "n_points": int(len(g)),
                "md_min": float(g["MD"].min()),
                "md_max": float(g["MD"].max()),
                "md_span": float(g["MD"].max() - g["MD"].min()),
                "tvt_min": float(g["TVT_true"].min()),
                "tvt_max": float(g["TVT_true"].max()),
                "tvt_range": float(g["TVT_true"].max() - g["TVT_true"].min()),
                "interval_width": float(g["interval_width"].median()),
                "n_components_for_interval": int(g["n_components_for_interval"].iloc[0]),
            }
        )

    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_eval_points": int(len(frame)),
        "eval_multi_component_point_frac": float(frame["multi_component_interval"].mean()),
        "eval_ge3_component_point_frac": float(frame["ge3_component_interval"].mean()),
    }
    for subset_name, subset in [
        ("all", frame),
        ("single_component_interval", frame[~frame["multi_component_interval"]]),
        ("multi_component_interval", frame[frame["multi_component_interval"]]),
        ("ge3_component_interval", frame[frame["ge3_component_interval"]]),
    ]:
        if subset.empty:
            continue
        for pred_col in PRED_COLS:
            m = safe_metrics(subset["TVT_true"].to_numpy(dtype=float), subset[pred_col].to_numpy(dtype=float))
            for metric_name, value in m.items():
                summary[f"{subset_name}_{pred_col}_{metric_name}"] = value

    return summary, frame, pd.DataFrame(component_rows)


def weighted_average(df: pd.DataFrame, value_col: str, weight_col: str) -> float:
    if value_col not in df or weight_col not in df:
        return float("nan")
    v = df[value_col].to_numpy(dtype=float)
    w = df[weight_col].to_numpy(dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(v[m], weights=w[m]))


def aggregate_summary(per_well: pd.DataFrame) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    out: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
        "total_eval_points": int(valid["n_eval_points"].sum()) if "n_eval_points" in valid else 0,
        "eval_multi_component_point_frac_weighted": weighted_average(
            valid, "eval_multi_component_point_frac", "n_eval_points"
        ),
        "eval_multi_component_point_frac_median_well": float(
            np.nanmedian(valid["eval_multi_component_point_frac"].to_numpy(dtype=float))
        ),
        "eval_ge3_component_point_frac_weighted": weighted_average(valid, "eval_ge3_component_point_frac", "n_eval_points"),
        "eval_ge3_component_point_frac_median_well": float(
            np.nanmedian(valid["eval_ge3_component_point_frac"].to_numpy(dtype=float))
        ),
    }

    for subset_name in ["all", "single_component_interval", "multi_component_interval", "ge3_component_interval"]:
        for pred_col in PRED_COLS:
            for metric in ["rmse", "mae", "bias", "median_abs", "p90_abs", "p95_abs", "p99_abs", "max_abs"]:
                col = f"{subset_name}_{pred_col}_{metric}"
                n_col = f"{subset_name}_{pred_col}_n"
                if col not in valid:
                    continue
                out[f"{col}_weighted_mean"] = weighted_average(valid, col, n_col)
                vals = valid[col].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                out[f"{col}_median_well"] = float(np.median(vals)) if len(vals) else float("nan")
    return out


def line_metrics(point_predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if point_predictions.empty:
        return pd.DataFrame()
    for subset_name, subset in [
        ("all", point_predictions),
        ("single_component_interval", point_predictions[~point_predictions["multi_component_interval"]]),
        ("multi_component_interval", point_predictions[point_predictions["multi_component_interval"]]),
        ("ge3_component_interval", point_predictions[point_predictions["ge3_component_interval"]]),
    ]:
        if subset.empty:
            continue
        for pred_col in PRED_COLS:
            row = {"subset": subset_name, "prediction": pred_col}
            row.update(safe_metrics(subset["TVT_true"].to_numpy(dtype=float), subset[pred_col].to_numpy(dtype=float)))
            rows.append(row)
    return pd.DataFrame(rows)


def plot_global(metrics: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if metrics.empty:
        return
    all_m = metrics[metrics["subset"] == "all"].set_index("prediction").reindex(PRED_COLS).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(all_m["prediction"], all_m["rmse"], color="tab:blue", alpha=0.85)
    axes[0].set_ylabel("line RMSE, ft")
    axes[0].set_title("Oracle decoder RMSE on eval points")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(all_m["prediction"], all_m["p95_abs"], color="tab:orange", alpha=0.85)
    axes[1].set_ylabel("p95 absolute error, ft")
    axes[1].set_title("Tail error")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(fig_dir / "global_oracle_decoder_metrics.png", dpi=150)
    plt.close(fig)

    sub = metrics[metrics["prediction"] == "interval_mid"].copy()
    if not sub.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(sub["subset"], sub["rmse"], color="tab:green", alpha=0.85)
        ax.set_ylabel("line RMSE, ft")
        ax.set_title("Interval midpoint oracle by ambiguity regime")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(fig_dir / "interval_midpoint_by_regime.png", dpi=150)
        plt.close(fig)


def plot_diagnostics(point_predictions: pd.DataFrame, out_dir: Path, diagnostic_wells: int) -> None:
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    if point_predictions.empty:
        return
    # Pick wells with largest interval-midpoint RMSE in multi-component points.
    multi = point_predictions[point_predictions["multi_component_interval"]].copy()
    if multi.empty:
        return
    scores = (
        multi.groupby("well")
        .apply(lambda g: safe_metrics(g["TVT_true"].to_numpy(), g["interval_mid"].to_numpy())["rmse"])
        .rename("rmse")
        .sort_values(ascending=False)
    )
    for well in scores.head(diagnostic_wells).index:
        g = point_predictions[point_predictions["well"] == well].copy()
        if g.empty:
            continue
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        axes[0].plot(g["MD"], g["TVT_true"], color="black", lw=0.8, label="true")
        axes[0].plot(g["MD"], g["interval_mid"], color="tab:blue", lw=0.8, label="interval midpoint")
        axes[0].plot(g["MD"], g["component_mean"], color="tab:green", lw=0.8, label="component mean oracle")
        axes[0].set_ylabel("TVT")
        axes[0].legend(loc="best")
        err = g["interval_mid"] - g["TVT_true"]
        axes[1].plot(g["MD"], err, color="tab:red", lw=0.8)
        axes[1].scatter(
            g.loc[g["multi_component_interval"], "MD"],
            err[g["multi_component_interval"]],
            s=4,
            alpha=0.4,
            color="tab:purple",
            label="multi-component interval",
        )
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_ylabel("interval-mid error")
        axes[1].set_xlabel("MD")
        axes[1].legend(loc="best")
        fig.suptitle(f"{well}: interval/component oracle decoding")
        fig.tight_layout()
        fig.savefig(diag_dir / f"{well}_oracle_decoding.png", dpi=150)
        plt.close(fig)


def parse_args() -> CFG:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--diagnostic-wells", type=int, default=CFG.diagnostic_wells)
    parser.add_argument("--export-point-predictions", action="store_true", default=CFG.export_point_predictions)
    return CFG(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]

    summary_rows: list[dict[str, Any]] = []
    point_parts: list[pd.DataFrame] = []
    component_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, 1):
        summary, points, components = analyze_well(path)
        summary_rows.append(summary)
        if not points.empty:
            point_parts.append(points)
        if not components.empty:
            component_parts.append(components)
        if i % 50 == 0 or i == len(paths):
            print(f"[oracle-audit] processed {i}/{len(paths)} wells")

    per_well = pd.DataFrame(summary_rows)
    point_predictions = pd.concat(point_parts, ignore_index=True) if point_parts else pd.DataFrame()
    component_catalog = pd.concat(component_parts, ignore_index=True) if component_parts else pd.DataFrame()
    metrics = line_metrics(point_predictions)
    summary = aggregate_summary(per_well)

    per_well.to_csv(out_dir / "per_well_oracle_metrics.csv", index=False)
    component_catalog.to_csv(out_dir / "component_oracle_catalog.csv", index=False)
    metrics.to_csv(out_dir / "oracle_line_metrics.csv", index=False)
    if cfg.export_point_predictions:
        point_predictions.to_csv(out_dir / "oracle_point_predictions.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_global(metrics, out_dir)
    plot_diagnostics(point_predictions, out_dir, cfg.diagnostic_wells)
    print(metrics.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
