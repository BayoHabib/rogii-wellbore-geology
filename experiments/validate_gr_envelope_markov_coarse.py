"""Coarse-step validation for the GR-envelope Markov hypothesis.

The strict row-level test is noisy. This script samples each well at coarser MD
steps and tests whether the previous anchor-referenced envelope state predicts
the next TVT transition.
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

from validate_gr_envelope_markov_hypothesis import (
    FEATURES,
    correlation_table,
    fill_nan_by_axis,
    find_anchor,
    fit_ridge,
    finite_interp,
    load_index,
    local_gr_envelope,
    pearson,
    predict_ridge,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_envelope_markov_coarse"
    envelope_half_width_md: float = 25.0
    steps_md: str = "25,50,100"
    n_folds: int = 5
    ridge_alpha: float = 10.0
    seed: int = 42


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def build_coarse_rows(path: Path, cfg: CFG, step_md: float) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        gr = z["h_GR"].astype(float)
        tvt = z["h_TVT"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)
    anchor = find_anchor(tvt_input, eval_mask)
    if not anchor["ok"]:
        return pd.DataFrame(), None
    anchor_pos = int(anchor["anchor_pos"])
    anchor_tvt = float(anchor["anchor_tvt"])
    anchor_md = float(md[anchor_pos])

    gr_filled = fill_nan_by_axis(md, gr)
    g05, g95 = local_gr_envelope(md, gr_filled, float(cfg.envelope_half_width_md))
    g05_ref = float(g05[anchor_pos])
    g95_ref = float(g95[anchor_pos])
    center = 0.5 * (g05 + g95)
    width = g95 - g05
    center_ref = 0.5 * (g05_ref + g95_ref)
    width_ref = g95_ref - g05_ref
    dG05 = g05 - g05_ref
    dG95 = g95 - g95_ref
    dCenter = center - center_ref
    dWidth = width - width_ref

    end_md = float(md[-1])
    grid = np.arange(anchor_md, end_md + 0.5 * step_md, step_md)
    idx = np.searchsorted(md, grid, side="left")
    idx = np.clip(idx, 0, len(md) - 1)
    idx = np.unique(idx)
    idx = idx[idx >= anchor_pos]
    if len(idx) < 3:
        return pd.DataFrame(), None
    # Keep transitions whose current point is in the eval zone.
    rows = []
    for k in range(1, len(idx)):
        prev = int(idx[k - 1])
        cur = int(idx[k])
        if not bool(eval_mask[cur]):
            continue
        dmd = float(md[cur] - md[prev])
        if not np.isfinite(dmd) or dmd <= 0:
            continue
        dtvt = float(tvt[cur] - tvt[prev])
        if not np.isfinite(dtvt):
            continue
        if k >= 2:
            prevprev = int(idx[k - 2])
            prev_dmd = float(md[prev] - md[prevprev])
            if prev_dmd > 0:
                slope_dG05 = float((dG05[prev] - dG05[prevprev]) / prev_dmd)
                slope_dG95 = float((dG95[prev] - dG95[prevprev]) / prev_dmd)
                slope_dCenter = float((dCenter[prev] - dCenter[prevprev]) / prev_dmd)
                slope_dWidth = float((dWidth[prev] - dWidth[prevprev]) / prev_dmd)
            else:
                slope_dG05 = slope_dG95 = slope_dCenter = slope_dWidth = 0.0
        else:
            slope_dG05 = slope_dG95 = slope_dCenter = slope_dWidth = 0.0
        rows.append(
            {
                "well": well,
                "step_md": float(step_md),
                "row": cur,
                "prev_row": prev,
                "MD": float(md[cur]),
                "prev_MD": float(md[prev]),
                "rel_MD_prev": float(md[prev] - anchor_md),
                "dMD": dmd,
                "target_dTVT": dtvt,
                "target_rate": dtvt / dmd,
                "target_delta_TVT": float(tvt[cur] - anchor_tvt),
                "prev_dG05": float(dG05[prev]),
                "prev_dG95": float(dG95[prev]),
                "prev_dCenter": float(dCenter[prev]),
                "prev_dWidth": float(dWidth[prev]),
                "prev_slope_dG05": slope_dG05,
                "prev_slope_dG95": slope_dG95,
                "prev_slope_dCenter": slope_dCenter,
                "prev_slope_dWidth": slope_dWidth,
            }
        )
    meta = {
        "well": well,
        "step_md": float(step_md),
        "anchor_MD": anchor_md,
        "anchor_TVT": anchor_tvt,
        "G05_anchor": g05_ref,
        "G95_anchor": g95_ref,
        "n_rows": len(rows),
    }
    return pd.DataFrame(rows), meta


def assign_folds(wells: np.ndarray, n_folds: int) -> dict[str, int]:
    unique = sorted(str(w) for w in np.unique(wells))
    return {well: i % int(n_folds) for i, well in enumerate(unique)}


def regression_metrics(df: pd.DataFrame, cfg: CFG, target: str) -> pd.DataFrame:
    work = df.dropna(subset=FEATURES + [target]).copy()
    fold_map = assign_folds(work["well"].to_numpy(), int(cfg.n_folds))
    work["fold"] = work["well"].map(fold_map).astype(int)
    metrics = []
    for fold in range(int(cfg.n_folds)):
        tr = work["fold"].to_numpy() != fold
        va = ~tr
        X_tr = work.loc[tr, FEATURES].to_numpy(dtype=np.float64)
        y_tr = work.loc[tr, target].to_numpy(dtype=np.float64)
        X_va = work.loc[va, FEATURES].to_numpy(dtype=np.float64)
        y_va = work.loc[va, target].to_numpy(dtype=np.float64)
        beta, mu, sigma = fit_ridge(X_tr, y_tr, float(cfg.ridge_alpha))
        pred = predict_ridge(X_va, beta, mu, sigma)
        rmse = float(np.sqrt(np.mean((pred - y_va) ** 2)))
        rmse0 = float(np.sqrt(np.mean(y_va**2)))
        metrics.append(
            {
                "target": target,
                "fold": fold,
                "n_val": int(va.sum()),
                "rmse_model": rmse,
                "rmse_zero": rmse0,
                "gain_vs_zero_pct": 100.0 * (rmse0 - rmse) / rmse0 if rmse0 > 0 else np.nan,
                "pearson_pred_true": pearson(pred, y_va),
                "sign_accuracy": float(np.mean(np.sign(pred) == np.sign(y_va))),
            }
        )
    return pd.DataFrame(metrics)


def plot_coarse_feature(df: pd.DataFrame, out_dir: Path, step_md: float, feature: str, target: str) -> Path:
    work = df[df["step_md"].eq(step_md)][[feature, target]].dropna().copy()
    work["bin"] = pd.qcut(work[feature], q=12, duplicates="drop")
    b = (
        work.groupby("bin", observed=True)
        .agg(
            n=(target, "size"),
            feature_mean=(feature, "mean"),
            target_mean=(target, "mean"),
            target_p10=(target, lambda s: float(np.nanpercentile(s, 10))),
            target_p90=(target, lambda s: float(np.nanpercentile(s, 90))),
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(work[feature], work[target], s=8, alpha=0.08, linewidth=0)
    ax.plot(b["feature_mean"], b["target_mean"], color="black", lw=2, marker="o")
    ax.fill_between(b["feature_mean"], b["target_p10"], b["target_p90"], color="black", alpha=0.12)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.grid(alpha=0.25)
    ax.set_xlabel(feature)
    ax.set_ylabel(target)
    ax.set_title(f"coarse step {step_md:g} MD-ft: {target} vs previous {feature}")
    out = out_dir / f"coarse_step_{step_md:g}_{target}_vs_{feature}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = parse_float_list(cfg.steps_md)
    all_rows = []
    all_meta = []
    paths = load_index(Path(cfg.npz_root), cfg.split)
    for step in steps:
        for path in paths:
            df, meta = build_coarse_rows(path, cfg, step)
            if not df.empty:
                all_rows.append(df)
            if meta is not None:
                all_meta.append(meta)
    if not all_rows:
        raise RuntimeError("No coarse rows")
    rows_df = pd.concat(all_rows, ignore_index=True)
    meta_df = pd.DataFrame(all_meta)
    rows_df.to_csv(out_dir / "coarse_markov_rows.csv.gz", index=False, compression="gzip")
    meta_df.to_csv(out_dir / "coarse_well_meta.csv", index=False)

    corr_parts = []
    metric_parts = []
    for step in steps:
        sub = rows_df[rows_df["step_md"].eq(step)].copy()
        corr = correlation_table(sub, FEATURES, ["target_rate", "target_dTVT", "target_delta_TVT"])
        corr["step_md"] = step
        corr_parts.append(corr)
        for target in ["target_rate", "target_dTVT", "target_delta_TVT"]:
            m = regression_metrics(sub, cfg, target)
            m["step_md"] = step
            metric_parts.append(m)
    corr_df = pd.concat(corr_parts, ignore_index=True)
    metrics_df = pd.concat(metric_parts, ignore_index=True)
    corr_df.to_csv(out_dir / "coarse_feature_target_correlations.csv", index=False)
    metrics_df.to_csv(out_dir / "coarse_ridge_fold_metrics.csv", index=False)

    figures = []
    for step in steps:
        for feature, target in [
            ("prev_slope_dG95", "target_rate"),
            ("prev_slope_dG05", "target_rate"),
            ("prev_dG95", "target_delta_TVT"),
            ("prev_dG05", "target_delta_TVT"),
        ]:
            figures.append(plot_coarse_feature(rows_df, out_dir, step, feature, target))
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in figures) + "\n", encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    top = (
        corr_df[corr_df["target"].eq("target_rate")]
        .sort_values("pearson", key=lambda s: s.abs(), ascending=False)
        .groupby("step_md")
        .head(5)
    )
    summary = (
        metrics_df.groupby(["step_md", "target"], as_index=False)
        .agg(
            n_val=("n_val", "sum"),
            rmse_model=("rmse_model", "mean"),
            rmse_zero=("rmse_zero", "mean"),
            gain_vs_zero_pct=("gain_vs_zero_pct", "mean"),
            pearson_pred_true=("pearson_pred_true", "mean"),
            sign_accuracy=("sign_accuracy", "mean"),
        )
    )
    summary.to_csv(out_dir / "coarse_ridge_summary.csv", index=False)
    print(f"[coarse-markov] wrote {out_dir}")
    print("Top target_rate correlations by step")
    print(top[["step_md", "feature", "target", "pearson", "spearman"]].to_string(index=False))
    print("Ridge summary")
    print(summary.to_string(index=False))
    for p in figures[:12]:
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
