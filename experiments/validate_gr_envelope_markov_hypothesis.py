"""Validate the GR-envelope Markov hypothesis.

Hypothesis under test
---------------------
Build local horizontal GR-envelope sequences:

    G05_t = local p05 of GR_h around MD_t
    G95_t = local p95 of GR_h around MD_t

Use the anchor row as reference:

    dG05_t = G05_t - G05_anchor
    dG95_t = G95_t - G95_anchor

Then test whether the previous envelope state explains the TVT transition:

    rate_t = (TVT_t - TVT_{t-1}) / (MD_t - MD_{t-1})
    rate_t ~= f(envelope_state_{t-1})

This is intentionally a diagnostic script, not a competition model.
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
    out_dir: str = "outputs/gr_envelope_markov_hypothesis"
    envelope_half_width_md: float = 25.0
    n_folds: int = 5
    ridge_alpha: float = 10.0
    max_model_rows: int = 1_000_000
    max_plot_rows: int = 250_000
    top_wells: int = 8
    seed: int = 42


FEATURES = [
    "prev_dG05",
    "prev_dG95",
    "prev_dCenter",
    "prev_dWidth",
    "prev_slope_dG05",
    "prev_slope_dG95",
    "prev_slope_dCenter",
    "prev_slope_dWidth",
]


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


def local_gr_envelope(md: np.ndarray, gr: np.ndarray, half_width_md: float) -> tuple[np.ndarray, np.ndarray]:
    md = np.asarray(md, dtype=float)
    gr = np.asarray(gr, dtype=float)
    step = float(np.nanmedian(np.diff(md[np.isfinite(md)]))) if len(md) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * half_width_md) / step)) + 1)
    if window % 2 == 0:
        window += 1
    min_periods = max(3, window // 10)
    s = pd.Series(gr)
    g05 = s.rolling(window, center=True, min_periods=min_periods).quantile(0.05).to_numpy(dtype=float)
    g95 = s.rolling(window, center=True, min_periods=min_periods).quantile(0.95).to_numpy(dtype=float)
    return fill_nan_by_axis(md, g05), fill_nan_by_axis(md, g95)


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


def build_well_rows(path: Path, cfg: CFG) -> tuple[pd.DataFrame, dict[str, Any] | None]:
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

    gr_filled = fill_nan_by_axis(md, gr)
    g05, g95 = local_gr_envelope(md, gr_filled, float(cfg.envelope_half_width_md))
    anchor_pos = int(anchor["anchor_pos"])
    anchor_tvt = float(anchor["anchor_tvt"])
    anchor_md = float(md[anchor_pos])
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

    slope_dG05 = derivative_by_md(md, dG05)
    slope_dG95 = derivative_by_md(md, dG95)
    slope_dCenter = derivative_by_md(md, dCenter)
    slope_dWidth = derivative_by_md(md, dWidth)

    t_idx = np.flatnonzero(eval_mask)
    t_idx = t_idx[t_idx > 0]
    if len(t_idx) == 0:
        return pd.DataFrame(), None
    prev = t_idx - 1
    dmd = md[t_idx] - md[prev]
    dtvt = tvt[t_idx] - tvt[prev]
    finite = (
        np.isfinite(dmd)
        & (dmd > 0)
        & np.isfinite(dtvt)
        & np.isfinite(tvt[t_idx])
        & np.isfinite(tvt[prev])
        & np.isfinite(dG05[prev])
        & np.isfinite(dG95[prev])
        & np.isfinite(slope_dG05[prev])
        & np.isfinite(slope_dG95[prev])
    )
    t_idx = t_idx[finite]
    prev = prev[finite]
    dmd = dmd[finite]
    dtvt = dtvt[finite]
    if len(t_idx) == 0:
        return pd.DataFrame(), None

    rows = pd.DataFrame(
        {
            "well": well,
            "row": t_idx.astype(np.int32),
            "prev_row": prev.astype(np.int32),
            "MD": md[t_idx].astype(np.float32),
            "prev_MD": md[prev].astype(np.float32),
            "rel_MD_prev": (md[prev] - anchor_md).astype(np.float32),
            "dMD": dmd.astype(np.float32),
            "TVT": tvt[t_idx].astype(np.float32),
            "prev_TVT": tvt[prev].astype(np.float32),
            "anchor_TVT": np.float32(anchor_tvt),
            "target_delta_TVT": (tvt[t_idx] - anchor_tvt).astype(np.float32),
            "target_dTVT": dtvt.astype(np.float32),
            "target_rate": (dtvt / dmd).astype(np.float32),
            "prev_G05": g05[prev].astype(np.float32),
            "prev_G95": g95[prev].astype(np.float32),
            "prev_dG05": dG05[prev].astype(np.float32),
            "prev_dG95": dG95[prev].astype(np.float32),
            "prev_dCenter": dCenter[prev].astype(np.float32),
            "prev_dWidth": dWidth[prev].astype(np.float32),
            "prev_slope_dG05": slope_dG05[prev].astype(np.float32),
            "prev_slope_dG95": slope_dG95[prev].astype(np.float32),
            "prev_slope_dCenter": slope_dCenter[prev].astype(np.float32),
            "prev_slope_dWidth": slope_dWidth[prev].astype(np.float32),
        }
    )
    meta = {
        "well": well,
        "anchor_pos": anchor_pos,
        "anchor_MD": anchor_md,
        "anchor_TVT": anchor_tvt,
        "G05_anchor": g05_ref,
        "G95_anchor": g95_ref,
        "n_rows": len(rows),
        "target_delta_TVT_p95_abs": float(np.nanpercentile(np.abs(rows["target_delta_TVT"]), 95)),
    }
    return rows, meta


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return np.nan
    x = x[m]
    y = y[m]
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if den <= 0:
        return np.nan
    return float(np.sum(x * y) / den)


def correlation_table(df: pd.DataFrame, features: list[str], targets: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        for target in targets:
            x = df[feature].to_numpy()
            y = df[target].to_numpy()
            rows.append(
                {
                    "feature": feature,
                    "target": target,
                    "pearson": pearson(x, y),
                    "spearman": pearson(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def assign_well_folds(wells: np.ndarray, n_folds: int) -> dict[str, int]:
    unique = sorted(str(w) for w in np.unique(wells))
    return {well: i % int(n_folds) for i, well in enumerate(unique)}


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    Xs = (X - mu) / sigma
    X1 = np.c_[np.ones(len(Xs)), Xs]
    reg = np.eye(X1.shape[1]) * float(alpha)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(X1.T @ X1 + reg, X1.T @ y)
    return beta, mu, sigma


def predict_ridge(X: np.ndarray, beta: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sigma
    return np.c_[np.ones(len(Xs)), Xs] @ beta


def regression_by_well_folds(df: pd.DataFrame, cfg: CFG, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(cfg.seed))
    work = df.dropna(subset=FEATURES + [target]).copy()
    if len(work) > int(cfg.max_model_rows):
        idx = rng.choice(len(work), size=int(cfg.max_model_rows), replace=False)
        work = work.iloc[np.sort(idx)].copy()
    folds = assign_well_folds(work["well"].to_numpy(), int(cfg.n_folds))
    work["fold"] = work["well"].map(folds).astype(int)
    preds = np.full(len(work), np.nan, dtype=np.float32)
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
        preds[va] = pred.astype(np.float32)
        baseline0 = np.zeros_like(y_va)
        baseline_mean = np.full_like(y_va, y_tr.mean())
        rmse = float(np.sqrt(np.mean((pred - y_va) ** 2)))
        rmse0 = float(np.sqrt(np.mean((baseline0 - y_va) ** 2)))
        rmse_mean = float(np.sqrt(np.mean((baseline_mean - y_va) ** 2)))
        mae = float(np.mean(np.abs(pred - y_va)))
        sign_acc = float(np.mean(np.sign(pred) == np.sign(y_va)))
        corr = pearson(pred, y_va)
        metrics.append(
            {
                "target": target,
                "fold": fold,
                "n_val": int(va.sum()),
                "rmse_model": rmse,
                "rmse_zero": rmse0,
                "rmse_train_mean": rmse_mean,
                "mae_model": mae,
                "sign_accuracy": sign_acc,
                "pearson_pred_true": corr,
                "gain_vs_zero_pct": 100.0 * (rmse0 - rmse) / rmse0 if rmse0 > 0 else np.nan,
            }
        )
    work[f"pred_{target}"] = preds
    return pd.DataFrame(metrics), work


def bin_table(df: pd.DataFrame, feature: str, target: str, n_bins: int = 12) -> pd.DataFrame:
    work = df[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(work) == 0:
        return pd.DataFrame()
    work["bin"] = pd.qcut(work[feature], q=n_bins, duplicates="drop")
    out = (
        work.groupby("bin", observed=True)
        .agg(
            n=(target, "size"),
            feature_mean=(feature, "mean"),
            feature_p10=(feature, lambda s: float(np.nanpercentile(s, 10))),
            feature_p90=(feature, lambda s: float(np.nanpercentile(s, 90))),
            target_mean=(target, "mean"),
            target_p10=(target, lambda s: float(np.nanpercentile(s, 10))),
            target_p50=(target, "median"),
            target_p90=(target, lambda s: float(np.nanpercentile(s, 90))),
        )
        .reset_index()
    )
    out["bin"] = out["bin"].astype(str)
    return out


def sample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= int(n):
        return df.copy()
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(len(df), size=int(n), replace=False)
    return df.iloc[np.sort(idx)].copy()


def plot_feature_target(df: pd.DataFrame, out_dir: Path, feature: str, target: str, cfg: CFG) -> Path:
    work = sample_df(df[[feature, target, "well"]].dropna(), int(cfg.max_plot_rows), int(cfg.seed))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(work[feature], work[target], s=4, alpha=0.08, linewidth=0, color="tab:blue")
    b = bin_table(work, feature, target, n_bins=14)
    if not b.empty:
        ax.plot(b["feature_mean"], b["target_mean"], color="black", lw=2.0, marker="o", label="binned mean")
        ax.fill_between(b["feature_mean"], b["target_p10"], b["target_p90"], color="black", alpha=0.12, label="target p10-p90")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_xlabel(feature)
    ax.set_ylabel(target)
    ax.set_title(f"{target} vs previous {feature}")
    ax.grid(alpha=0.25)
    ax.legend()
    out = out_dir / f"scatter_{target}_vs_{feature}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_well_diagnostics(df: pd.DataFrame, metas: pd.DataFrame, out_dir: Path, cfg: CFG) -> list[Path]:
    chosen = metas.sort_values("target_delta_TVT_p95_abs", ascending=False).head(int(cfg.top_wells))["well"].tolist()
    out_paths = []
    for well in chosen:
        w = df[df["well"].eq(well)].copy()
        if w.empty:
            continue
        meta = metas[metas["well"].eq(well)].iloc[0].to_dict()
        fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
        axes[0].plot(w["MD"], w["target_delta_TVT"], color="black", lw=1.1, label="TVT - anchor")
        axes[0].axhline(0, color="tab:green", lw=1.0)
        axes[0].set_ylabel("dTVT")
        axes[0].legend(loc="upper left")
        axes[0].grid(alpha=0.22)

        axes[1].plot(w["MD"], w["prev_dG05"], color="tab:blue", lw=1.0, label="dG05 prev")
        axes[1].plot(w["MD"], w["prev_dG95"], color="tab:red", lw=1.0, label="dG95 prev")
        axes[1].axhline(0, color="0.3", lw=0.8)
        axes[1].set_ylabel("GR envelope delta")
        axes[1].legend(loc="upper left")
        axes[1].grid(alpha=0.22)

        axes[2].plot(w["MD"], w["target_rate"], color="black", lw=0.9, alpha=0.75, label="dTVT/dMD")
        axes[2].plot(w["MD"], -w["prev_slope_dG95"], color="tab:red", lw=1.0, alpha=0.85, label="-slope dG95 prev")
        axes[2].plot(w["MD"], -w["prev_slope_dG05"], color="tab:blue", lw=1.0, alpha=0.85, label="-slope dG05 prev")
        axes[2].axhline(0, color="0.3", lw=0.8)
        axes[2].set_ylabel("rate / envelope slope")
        axes[2].set_xlabel("MD")
        axes[2].legend(loc="upper left")
        axes[2].grid(alpha=0.22)

        fig.suptitle(
            f"{well}: envelope deltas relative to anchor | "
            f"G05_anchor={meta['G05_anchor']:.1f} G95_anchor={meta['G95_anchor']:.1f}"
        )
        out_dir_w = out_dir / "well_diagnostics" / str(well)
        out_dir_w.mkdir(parents=True, exist_ok=True)
        out = out_dir_w / f"{well}_markov_envelope_diagnostic.png"
        fig.tight_layout()
        fig.savefig(out, dpi=160)
        plt.close(fig)
        out_paths.append(out)
    return out_paths


def write_report(
    out_dir: Path,
    cfg: CFG,
    corr: pd.DataFrame,
    metrics_rate: pd.DataFrame,
    metrics_delta: pd.DataFrame,
    figures: list[Path],
) -> Path:
    top_rate = corr[corr["target"].eq("target_rate")].sort_values("pearson", key=lambda s: s.abs(), ascending=False).head(8)
    top_delta = corr[corr["target"].eq("target_delta_TVT")].sort_values("pearson", key=lambda s: s.abs(), ascending=False).head(8)
    lines = [
        "# GR Envelope Markov Hypothesis Validation",
        "",
        "Hypothesis: previous anchor-referenced GR-envelope state helps explain TVT transition.",
        "",
        f"Envelope: rolling local GR p05/p95 over +/- `{cfg.envelope_half_width_md:g}` MD-ft.",
        "",
        "## Top Correlations With TVT Rate",
        "",
        "```text",
        top_rate.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "```",
        "",
        "## Top Correlations With Cumulative TVT Delta",
        "",
        "```text",
        top_delta.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "```",
        "",
        "## Ridge Validation By Well",
        "",
        "Rate target:",
        "",
        "```text",
        metrics_rate.describe().to_string(float_format=lambda x: f"{x:.4f}"),
        "```",
        "",
        "Cumulative delta target:",
        "",
        "```text",
        metrics_delta.describe().to_string(float_format=lambda x: f"{x:.4f}"),
        "```",
        "",
        "## Figures",
        "",
    ]
    for fig in figures:
        lines.append(f"- [{fig.name}]({fig.as_posix()})")
    report = out_dir / "markov_hypothesis_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    metas = []
    for path in load_index(Path(cfg.npz_root), cfg.split):
        df, meta = build_well_rows(path, cfg)
        if not df.empty:
            rows.append(df)
        if meta is not None:
            metas.append(meta)
    if not rows:
        raise RuntimeError("No rows built")
    all_df = pd.concat(rows, ignore_index=True)
    meta_df = pd.DataFrame(metas)
    meta_df.to_csv(out_dir / "well_anchor_envelope_meta.csv", index=False)

    corr_sample = sample_df(all_df, min(len(all_df), int(cfg.max_model_rows)), int(cfg.seed))
    corr = correlation_table(corr_sample, FEATURES, ["target_rate", "target_dTVT", "target_delta_TVT"])
    corr.to_csv(out_dir / "feature_target_correlations.csv", index=False)

    metrics_rate, pred_rate_df = regression_by_well_folds(all_df, cfg, "target_rate")
    metrics_delta, pred_delta_df = regression_by_well_folds(all_df, cfg, "target_delta_TVT")
    metrics_rate.to_csv(out_dir / "ridge_fold_metrics_target_rate.csv", index=False)
    metrics_delta.to_csv(out_dir / "ridge_fold_metrics_target_delta_TVT.csv", index=False)

    figures = []
    for feature, target in [
        ("prev_dG95", "target_delta_TVT"),
        ("prev_dG05", "target_delta_TVT"),
        ("prev_slope_dG95", "target_rate"),
        ("prev_slope_dG05", "target_rate"),
        ("prev_dCenter", "target_delta_TVT"),
        ("prev_dWidth", "target_delta_TVT"),
    ]:
        b = bin_table(corr_sample, feature, target)
        b.to_csv(out_dir / f"bins_{target}_vs_{feature}.csv", index=False)
        figures.append(plot_feature_target(corr_sample, out_dir, feature, target, cfg))
    figures.extend(plot_well_diagnostics(all_df, meta_df, out_dir, cfg))

    sample_df(all_df, min(len(all_df), int(cfg.max_plot_rows)), int(cfg.seed)).to_csv(
        out_dir / "markov_rows_sample.csv.gz", index=False, compression="gzip"
    )
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in figures) + "\n", encoding="utf-8")
    report = write_report(out_dir, cfg, corr, metrics_rate, metrics_delta, figures)

    print(f"[markov-hypothesis] wrote {out_dir}")
    print(report)
    print("Top correlations target_rate")
    print(corr[corr["target"].eq("target_rate")].sort_values("pearson", key=lambda s: s.abs(), ascending=False).head(8).to_string(index=False))
    print("Ridge target_rate")
    print(metrics_rate.to_string(index=False))
    print("Ridge target_delta_TVT")
    print(metrics_delta.to_string(index=False))
    for fig in figures[:12]:
        print(fig)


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
