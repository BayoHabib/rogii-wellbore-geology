"""Validate a continuous GR cycle-state mechanism.

This diagnostic moves one level above raw peaks:

    peak envelope   P(MD)
    valley envelope V(MD)
    cycle center    C(MD) = (P + V) / 2
    cycle amplitude A(MD) = P - V

All states are referenced to the anchor.  The tested idea is that TVT dynamics
are carried by the continuous state of the GR cycle, not by one isolated peak.

The script exports:

- interval-level rows;
- correlations between cycle features and TVT increments;
- GroupKFold models by well, to test whether the multivariate state contains
  predictive information beyond a constant baseline;
- figures for global relations and well-level diagnostics.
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

from validate_gr_peak_to_higher_peak_tvt import (  # noqa: E402
    CFG as PeakCFG,
    analyze_well,
    load_index,
    local_maxima_candidates,
    suppress_close_peaks,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_cycle_state_dynamics"
    smooth_half_width_md: float = 2.0
    min_extrema_distance_md: float = 20.0
    event_smooth: int = 9
    interval_steps_md: str = "25,50,100,200"
    interval_start_stride_md: float = 25.0
    n_folds: int = 5
    model_max_rows: int = 250_000
    top_wells: int = 12
    seed: int = 42


FEATURES = [
    "start_dP",
    "start_dV",
    "start_dC",
    "start_dA",
    "start_slope_P",
    "start_slope_V",
    "start_slope_C",
    "start_slope_A",
    "delta_P",
    "delta_V",
    "delta_C",
    "delta_A",
    "delta_P_per_md",
    "delta_V_per_md",
    "delta_C_per_md",
    "delta_A_per_md",
    "start_gr_rel_C",
    "start_gr_rel_V",
    "start_cycle_pos",
    "md_since_anchor",
]


def finite_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return np.nan, np.nan, int(m.sum())
    xs = pd.Series(x[m])
    ys = pd.Series(y[m])
    return float(xs.corr(ys, method="pearson")), float(xs.corr(ys, method="spearman")), int(m.sum())


def smooth_event_values(values: np.ndarray, event_window: int) -> np.ndarray:
    event_window = max(1, int(event_window))
    if event_window % 2 == 0:
        event_window += 1
    s = pd.Series(np.asarray(values, dtype=float))
    med = s.rolling(event_window, center=True, min_periods=1).median()
    mean = med.rolling(event_window, center=True, min_periods=1).mean()
    return mean.to_numpy(dtype=np.float32)


def interpolate_event_curve(md: np.ndarray, idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    idx = np.asarray(idx, dtype=int)
    values = np.asarray(values, dtype=float)
    if len(idx) < 2:
        return np.full(len(md), np.nan, dtype=np.float32)
    xp = md[idx]
    fp = values
    m = np.isfinite(xp) & np.isfinite(fp)
    if int(m.sum()) < 2:
        return np.full(len(md), np.nan, dtype=np.float32)
    xp = xp[m]
    fp = fp[m]
    order = np.argsort(xp)
    xp = xp[order]
    fp = fp[order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(md), np.nan, dtype=np.float32)
    return np.interp(md, xp, fp, left=fp[0], right=fp[-1]).astype(np.float32)


def gradient_by_md(md: np.ndarray, values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(md), np.nan, dtype=np.float32)
    m = np.isfinite(md) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    out[idx] = np.gradient(values[idx], md[idx]).astype(np.float32)
    return out


def build_cycle_state(path: Path, cfg: CFG) -> tuple[pd.DataFrame, dict[str, Any] | None, dict[str, np.ndarray] | None]:
    peak_cfg = PeakCFG(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        smooth_half_width_md=cfg.smooth_half_width_md,
        min_peak_distance_md=cfg.min_extrema_distance_md,
        top_wells=cfg.top_wells,
    )
    _, meta, arr = analyze_well(path, peak_cfg)
    if meta is None or arr is None:
        return pd.DataFrame(), meta, arr

    well = str(meta["well"])
    md = arr["md"]
    gr = arr["gr"]
    gr_smooth = arr["gr_smooth"]
    tvt = arr["tvt"]
    tvt_input = arr["tvt_input"]
    eval_mask = arr["eval_mask"].astype(bool)
    peaks = arr["peaks"]
    valleys_raw = local_maxima_candidates(-gr_smooth)
    valleys = suppress_close_peaks(md, -gr_smooth, valleys_raw, cfg.min_extrema_distance_md)
    if len(peaks) < 3 or len(valleys) < 3:
        return pd.DataFrame(), meta, arr

    P_events = smooth_event_values(gr_smooth[peaks], cfg.event_smooth)
    V_events = smooth_event_values(gr_smooth[valleys], cfg.event_smooth)
    P = interpolate_event_curve(md, peaks, P_events)
    V = interpolate_event_curve(md, valleys, V_events)
    C = 0.5 * (P + V)
    A = P - V
    slope_P = gradient_by_md(md, P)
    slope_V = gradient_by_md(md, V)
    slope_C = gradient_by_md(md, C)
    slope_A = gradient_by_md(md, A)

    anchor_idx = int(meta["anchor_idx"])
    anchor_tvt = float(meta["anchor_tvt"])
    anchor_md = float(meta["anchor_md"])
    if not all(np.isfinite(x[anchor_idx]) for x in [P, V, C, A]):
        return pd.DataFrame(), meta, arr
    P0, V0, C0, A0 = float(P[anchor_idx]), float(V[anchor_idx]), float(C[anchor_idx]), float(A[anchor_idx])

    dP = P - P0
    dV = V - V0
    dC = C - C0
    dA = A - A0

    steps = [float(x) for x in str(cfg.interval_steps_md).split(",") if str(x).strip()]
    eval_idx = np.flatnonzero(eval_mask)
    rows: list[dict[str, Any]] = []
    for step_md in steps:
        last_start_md = -np.inf
        for start in eval_idx:
            start = int(start)
            if float(md[start]) < last_start_md + float(cfg.interval_start_stride_md):
                continue
            last_start_md = float(md[start])
            end = int(np.searchsorted(md, float(md[start] + step_md), side="left"))
            if end >= len(md) or end <= start or not bool(eval_mask[end]):
                continue
            dmd = float(md[end] - md[start])
            if not np.isfinite(dmd) or dmd <= 0:
                continue
            dtvt = float(tvt[end] - tvt[start])
            if not np.isfinite(dtvt):
                continue
            start_A = float(A[start])
            start_cycle_pos = float((gr_smooth[start] - V[start]) / (A[start] + 1e-6))
            row = {
                "well": well,
                "step_md": step_md,
                "start_idx": start,
                "end_idx": end,
                "md_start": float(md[start]),
                "md_end": float(md[end]),
                "dmd": dmd,
                "dtvt": dtvt,
                "dtvt_per_md": dtvt / dmd,
                "target_delta_TVT_end": float(tvt[end] - anchor_tvt),
                "target_delta_TVT_start": float(tvt[start] - anchor_tvt),
                "anchor_tvt": anchor_tvt,
                "anchor_md": anchor_md,
                "md_since_anchor": float(md[start] - anchor_md),
                "start_dP": float(dP[start]),
                "start_dV": float(dV[start]),
                "start_dC": float(dC[start]),
                "start_dA": float(dA[start]),
                "start_slope_P": float(slope_P[start]),
                "start_slope_V": float(slope_V[start]),
                "start_slope_C": float(slope_C[start]),
                "start_slope_A": float(slope_A[start]),
                "delta_P": float(P[end] - P[start]),
                "delta_V": float(V[end] - V[start]),
                "delta_C": float(C[end] - C[start]),
                "delta_A": float(A[end] - A[start]),
                "delta_P_per_md": float((P[end] - P[start]) / dmd),
                "delta_V_per_md": float((V[end] - V[start]) / dmd),
                "delta_C_per_md": float((C[end] - C[start]) / dmd),
                "delta_A_per_md": float((A[end] - A[start]) / dmd),
                "start_gr_rel_C": float(gr_smooth[start] - C[start]),
                "start_gr_rel_V": float(gr_smooth[start] - V[start]),
                "start_cycle_pos": start_cycle_pos,
                "start_A": start_A,
                "start_P": float(P[start]),
                "start_V": float(V[start]),
                "start_C": float(C[start]),
                "tvt_input_start": float(tvt_input[start]) if np.isfinite(tvt_input[start]) else np.nan,
                "tvt_input_end": float(tvt_input[end]) if np.isfinite(tvt_input[end]) else np.nan,
            }
            if all(np.isfinite(row.get(f, np.nan)) for f in FEATURES):
                rows.append(row)

    arr_out = {
        **arr,
        "valleys": valleys,
        "P": P,
        "V": V,
        "C": C,
        "A": A,
        "dP": dP,
        "dV": dV,
        "dC": dC,
        "dA": dA,
        "slope_P": slope_P,
        "slope_V": slope_V,
        "slope_C": slope_C,
        "slope_A": slope_A,
    }
    meta_out = {
        **meta,
        "n_peaks": int(len(peaks)),
        "n_valleys": int(len(valleys)),
        "P_anchor": P0,
        "V_anchor": V0,
        "C_anchor": C0,
        "A_anchor": A0,
    }
    return pd.DataFrame(rows), meta_out, arr_out


def summarize_correlations(rows: pd.DataFrame) -> pd.DataFrame:
    out: list[dict[str, Any]] = []
    if rows.empty:
        return pd.DataFrame()
    for step, sub in rows.groupby("step_md"):
        for target in ["dtvt", "dtvt_per_md", "target_delta_TVT_end"]:
            for f in FEATURES:
                p, s, n = finite_corr(sub[f].to_numpy(), sub[target].to_numpy())
                out.append(
                    {
                        "step_md": float(step),
                        "feature": f,
                        "target": target,
                        "n": n,
                        "pearson": p,
                        "spearman": s,
                    }
                )
    return pd.DataFrame(out).sort_values("pearson", key=lambda x: np.abs(x), ascending=False).reset_index(drop=True)


def model_eval(rows: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_squared_error
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # pragma: no cover
        return pd.DataFrame([{"error": repr(exc)}])

    rng = np.random.default_rng(cfg.seed)
    out: list[dict[str, Any]] = []

    def rmse(y: np.ndarray, pred: np.ndarray) -> float:
        return float(np.sqrt(mean_squared_error(y, pred)))

    for step, sub in rows.groupby("step_md"):
        sub = sub.dropna(subset=FEATURES + ["dtvt", "dtvt_per_md", "target_delta_TVT_end", "well"]).copy()
        if len(sub) > cfg.model_max_rows:
            keep = rng.choice(sub.index.to_numpy(), size=cfg.model_max_rows, replace=False)
            sub = sub.loc[keep].copy()
        X = sub[FEATURES].to_numpy(np.float32)
        groups = sub["well"].to_numpy()
        n_splits = min(cfg.n_folds, sub["well"].nunique())
        if n_splits < 2:
            continue
        gkf = GroupKFold(n_splits=n_splits)
        for target in ["dtvt", "dtvt_per_md", "target_delta_TVT_end"]:
            y = sub[target].to_numpy(np.float32)
            for model_name in ["ridge", "hgb"]:
                rmses: list[float] = []
                bases: list[float] = []
                cors: list[float] = []
                for tr, va in gkf.split(X, y, groups):
                    if model_name == "ridge":
                        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                    else:
                        model = HistGradientBoostingRegressor(
                            max_iter=160,
                            learning_rate=0.05,
                            max_leaf_nodes=15,
                            l2_regularization=0.01,
                            random_state=cfg.seed,
                        )
                    model.fit(X[tr], y[tr])
                    pred = model.predict(X[va])
                    base = np.full_like(y[va], y[tr].mean(), dtype=np.float32)
                    rmses.append(rmse(y[va], pred))
                    bases.append(rmse(y[va], base))
                    cors.append(float(np.corrcoef(pred, y[va])[0, 1]) if np.std(pred) > 0 and np.std(y[va]) > 0 else np.nan)
                rm = float(np.mean(rmses))
                rb = float(np.mean(bases))
                out.append(
                    {
                        "step_md": float(step),
                        "target": target,
                        "model": model_name,
                        "n_rows": int(len(sub)),
                        "rmse_model": rm,
                        "rmse_baseline": rb,
                        "gain_pct": float(100.0 * (rb - rm) / (rb + 1e-12)),
                        "pearson_pred_true": float(np.nanmean(cors)),
                    }
                )
    return pd.DataFrame(out)


def plot_global(rows: pd.DataFrame, corrs: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    if rows.empty:
        return paths
    ranked = corrs[corrs["target"] == "dtvt"].copy()
    ranked["abs_pearson"] = ranked["pearson"].abs()
    ranked = ranked.sort_values("abs_pearson", ascending=False)
    best: list[str] = []
    for f in ranked["feature"].tolist():
        if f not in best:
            best.append(f)
        if len(best) >= 6:
            break
    for f in best:
        sub = rows[rows["step_md"] == rows["step_md"].min()]
        sample = sub.sample(min(len(sub), 200_000), random_state=42)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(sample[f], sample["dtvt"], s=5, alpha=0.20)
        ax.axhline(0, color="black", lw=1)
        ax.axvline(0, color="black", lw=1)
        ax.set_title(f"Cycle feature vs dTVT: {f}, step {rows['step_md'].min():g} ft")
        ax.set_xlabel(f)
        ax.set_ylabel("dTVT")
        p = out_dir / f"global_dtvt_vs_{f}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_well_examples(rows: pd.DataFrame, arrays: dict[str, dict[str, np.ndarray]], out_dir: Path, top_wells: int) -> list[Path]:
    paths: list[Path] = []
    if rows.empty:
        return paths
    ex_dir = out_dir / "well_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    rank = (
        rows.groupby("well")
        .agg(n=("dtvt", "size"), med_abs_dtvt=("dtvt", lambda x: float(np.nanmedian(np.abs(x)))))
        .reset_index()
        .sort_values(["med_abs_dtvt", "n"], ascending=False)
    )
    for well in rank["well"].head(top_wells):
        arr = arrays.get(str(well))
        if arr is None:
            continue
        md = arr["md"]
        gr = arr["gr"]
        gr_smooth = arr["gr_smooth"]
        tvt = arr["tvt"]
        tvt_input = arr["tvt_input"]
        peaks = arr["peaks"]
        valleys = arr["valleys"]
        P, V, C, A = arr["P"], arr["V"], arr["C"], arr["A"]
        fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, gridspec_kw={"height_ratios": [1.1, 0.9, 0.9]})

        ax = axes[0]
        ax.plot(md, gr, color="0.80", lw=0.8, label="GR_h")
        ax.plot(md, gr_smooth, color="0.15", lw=1.0, label="GR_smooth")
        ax.plot(md, P, color="tab:red", lw=1.4, label="P peak envelope")
        ax.plot(md, V, color="tab:blue", lw=1.4, label="V valley envelope")
        ax.plot(md, C, color="tab:purple", lw=1.0, alpha=0.8, label="C cycle center")
        ax.scatter(md[peaks], gr_smooth[peaks], s=10, color="tab:red", alpha=0.65)
        ax.scatter(md[valleys], gr_smooth[valleys], s=10, color="tab:blue", alpha=0.65)
        ax.set_title(f"{well}: GR cycle state")
        ax.set_ylabel("GR")
        ax.legend(loc="upper right")

        ax = axes[1]
        ax.plot(md, tvt, color="black", lw=1.2, label="TVT true")
        ax.plot(md, tvt_input, color="tab:green", lw=1.0, alpha=0.8, label="TVT_input")
        ax.set_ylabel("TVT")
        ax.legend(loc="upper right")

        ax = axes[2]
        ax.plot(md, C - C[int(np.nanargmin(np.abs(md - np.nanmedian(md))))], color="tab:purple", lw=1.0, label="C relative mid-md")
        ax.plot(md, A - np.nanmedian(A), color="tab:orange", lw=1.0, label="A relative median")
        ax.set_xlabel("MD")
        ax.set_ylabel("cycle state")
        ax.legend(loc="upper right")
        p = ex_dir / f"{well}_gr_cycle_state.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)
    return paths


def write_report(cfg: CFG, corrs: pd.DataFrame, metrics: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    lines: list[str] = []
    lines.append("# GR cycle-state dynamics validation\n")
    lines.append("## Formulation\n")
    lines.append("A continuous cycle state is built from peak and valley envelopes:")
    lines.append("- `P(MD)`: peak envelope")
    lines.append("- `V(MD)`: valley envelope")
    lines.append("- `C=(P+V)/2`: cycle center")
    lines.append("- `A=P-V`: cycle amplitude\n")
    lines.append("Features include anchor-relative state, state slopes, interval deltas, and GR position inside the cycle.")
    lines.append("")
    lines.append("## Configuration\n")
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Top correlations\n")
    lines.append("```csv\n" + corrs.head(40).to_csv(index=False) + "```" if not corrs.empty else "No correlations.")
    lines.append("")
    lines.append("## Model validation by well\n")
    lines.append("```csv\n" + metrics.to_csv(index=False) + "```" if not metrics.empty else "No model metrics.")
    lines.append("")
    lines.append("## Figures\n")
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "gr_cycle_state_dynamics_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-extrema-distance-md", type=float, default=CFG.min_extrema_distance_md)
    parser.add_argument("--event-smooth", type=int, default=CFG.event_smooth)
    parser.add_argument("--interval-steps-md", default=CFG.interval_steps_md)
    parser.add_argument("--interval-start-stride-md", type=float, default=CFG.interval_start_stride_md)
    parser.add_argument("--n-folds", type=int, default=CFG.n_folds)
    parser.add_argument("--model-max-rows", type=int, default=CFG.model_max_rows)
    parser.add_argument("--top-wells", type=int, default=CFG.top_wells)
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_extrema_distance_md=args.min_extrema_distance_md,
        event_smooth=args.event_smooth,
        interval_steps_md=args.interval_steps_md,
        interval_start_stride_md=args.interval_start_stride_md,
        n_folds=args.n_folds,
        model_max_rows=args.model_max_rows,
        top_wells=args.top_wells,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    frames: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for path in paths:
        rows, meta, arr = build_cycle_state(path, cfg)
        if meta is not None:
            metas.append(meta)
        if arr is not None and meta is not None:
            arrays[str(meta["well"])] = arr
        if not rows.empty:
            frames.append(rows)
    rows_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    meta_df = pd.DataFrame(metas)
    corrs = summarize_correlations(rows_all)
    metrics = pd.DataFrame() if args.skip_model else model_eval(rows_all, cfg)

    rows_all.to_csv(out_dir / "gr_cycle_state_interval_rows.csv.gz", index=False)
    meta_df.to_csv(out_dir / "gr_cycle_state_well_meta.csv", index=False)
    corrs.to_csv(out_dir / "gr_cycle_state_correlations.csv", index=False)
    metrics.to_csv(out_dir / "gr_cycle_state_model_metrics.csv", index=False)

    fig_paths = plot_global(rows_all, corrs, out_dir)
    fig_paths.extend(plot_well_examples(rows_all, arrays, out_dir, cfg.top_wells))
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in fig_paths), encoding="utf-8")
    write_report(cfg, corrs, metrics, fig_paths, out_dir)

    print(f"[cycle-state] wrote {out_dir}")
    print("Top correlations")
    print(corrs.head(20).to_string(index=False) if not corrs.empty else "empty")
    print("Model metrics")
    print(metrics.to_string(index=False) if not metrics.empty else "empty")
    print(f"[cycle-state] report {out_dir / 'gr_cycle_state_dynamics_report.md'}")


if __name__ == "__main__":
    main()
