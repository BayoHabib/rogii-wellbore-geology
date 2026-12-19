"""Descriptive audit of horizontal GR behavior.

This script deliberately does not train a predictor. It tries to understand
what information is actually present in GR_h:

1. data quality and sampling;
2. local GR state/envelope dynamics around the last known TVT anchor;
3. resemblance between horizontal GR and typewell GR projected at true TVT;
4. per-well regimes where GR_h is stable, oscillatory, or misleading.

The train split is used because true TVT is needed for diagnosis. No train-only
target is used as a feature for future rows; target TVT is used only for audit
labels and metrics.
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
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/horizontal_gr_signal_audit"
    wells: str = "all"
    max_wells: int = 0
    local_half_width_md: float = 25.0
    long_half_width_md: float = 250.0
    smooth_window_rows: int = 11
    plot_wells: str = "543198e8,e03b45fd,3932faa6,0a57a29c"
    plot_top: int = 8
    seed: int = 42


def list_wells(data_dir: Path, wells: str, max_wells: int) -> list[str]:
    if str(wells).strip().lower() in {"all", "*"}:
        out = sorted({p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv")})
    else:
        out = [x.strip() for x in str(wells).split(",") if x.strip()]
    if max_wells > 0:
        out = out[:max_wells]
    return out


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, *, edge: str = "nan") -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if edge == "hold":
        left = float(fp[0])
        right = float(fp[-1])
    else:
        left = np.nan
        right = np.nan
    return np.interp(x_new, xp, fp, left=left, right=right).astype(np.float32)


def fill_nan_by_axis(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = finite_interp(axis, axis, y, edge="nan")
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(axis), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def rolling_window_from_md(md: np.ndarray, half_width_md: float) -> int:
    md = np.asarray(md, dtype=float)
    finite = md[np.isfinite(md)]
    if len(finite) > 2:
        step = float(np.nanmedian(np.diff(np.sort(finite))))
    else:
        step = 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * float(half_width_md)) / step)) + 1)
    if window % 2 == 0:
        window += 1
    return window


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    return pd.Series(values).rolling(window, center=True, min_periods=1).mean().to_numpy(np.float32)


def rolling_quantile_md(md: np.ndarray, values: np.ndarray, half_width_md: float, q: float) -> np.ndarray:
    window = rolling_window_from_md(md, half_width_md)
    min_periods = max(3, window // 10)
    out = pd.Series(values).rolling(window, center=True, min_periods=min_periods).quantile(q).to_numpy(float)
    return fill_nan_by_axis(md, out)


def derivative_by_md(md: np.ndarray, values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(md), np.nan, dtype=np.float32)
    m = np.isfinite(md) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    order = np.argsort(md[idx])
    idx = idx[order]
    x = md[idx]
    y = values[idx]
    keep = np.concatenate([[True], np.diff(x) > 1e-9])
    idx = idx[keep]
    x = x[keep]
    y = y[keep]
    if len(idx) >= 3:
        out[idx] = np.gradient(y, x).astype(np.float32)
    return fill_nan_by_axis(md, out)


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> dict[str, Any]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return {"ok": False, "reason": "no_eval_no_input"}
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
        return {"ok": False, "reason": "no_known_before_eval"}
    anchor_pos = int(known_before[-1])
    return {
        "ok": True,
        "first_eval_pos": first_eval,
        "anchor_pos": anchor_pos,
        "anchor_tvt": float(tvt_input[anchor_pos]),
    }


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 5:
        return np.nan
    xs = x[m]
    ys = y[m]
    if float(np.nanstd(xs)) < 1e-9 or float(np.nanstd(ys)) < 1e-9:
        return np.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    err = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    m = np.isfinite(err)
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean(err[m] ** 2)))


def affine_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 8 or float(np.nanstd(x[m])) < 1e-9:
        return None
    a, b = np.polyfit(x[m], y[m], 1)
    return float(a), float(b)


def analyze_well(well: str, cfg: CFG) -> tuple[dict[str, Any] | None, pd.DataFrame | None]:
    data_dir = Path(cfg.data_dir)
    h_path = data_dir / f"{well}__horizontal_well.csv"
    t_path = data_dir / f"{well}__typewell.csv"
    if not h_path.exists() or not t_path.exists():
        return None, None
    h = pd.read_csv(h_path)
    t = pd.read_csv(t_path)
    required = {"MD", "Z", "GR", "TVT", "TVT_input"}
    if not required.issubset(h.columns) or not {"TVT", "GR"}.issubset(t.columns):
        return None, None

    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    gr_raw = h["GR"].to_numpy(float)
    gr = fill_nan_by_axis(md, gr_raw)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    anchor = find_anchor(tvt_input, eval_mask)
    if not anchor["ok"]:
        return None, None
    anchor_pos = int(anchor["anchor_pos"])
    anchor_tvt = float(anchor["anchor_tvt"])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(h)) > anchor_pos) & np.isfinite(tvt))
    if len(eval_idx) < 20:
        return None, None

    smooth = rolling_mean(gr, cfg.smooth_window_rows)
    q05_short = rolling_quantile_md(md, gr, cfg.local_half_width_md, 0.05)
    q95_short = rolling_quantile_md(md, gr, cfg.local_half_width_md, 0.95)
    center_short = 0.5 * (q05_short + q95_short)
    width_short = q95_short - q05_short
    q05_long = rolling_quantile_md(md, gr, cfg.long_half_width_md, 0.05)
    q95_long = rolling_quantile_md(md, gr, cfg.long_half_width_md, 0.95)
    center_long = 0.5 * (q05_long + q95_long)
    width_long = q95_long - q05_long
    dgr = derivative_by_md(md, smooth)
    delta = tvt - anchor_tvt
    ddelta = derivative_by_md(md, fill_nan_by_axis(md, delta))

    gr_anchor = float(smooth[anchor_pos])
    center_anchor = float(center_short[anchor_pos])
    width_anchor = float(width_short[anchor_pos])
    gr_state = smooth - gr_anchor
    center_state = center_short - center_anchor
    width_state = width_short - width_anchor

    t_tvt = t["TVT"].to_numpy(float)
    t_gr = t["GR"].to_numpy(float)
    valid_t = np.isfinite(t_tvt) & np.isfinite(t_gr)
    order = np.argsort(t_tvt[valid_t])
    t_tvt_sorted = t_tvt[valid_t][order]
    t_gr_sorted = t_gr[valid_t][order]
    projected_t_gr_true = finite_interp(tvt, t_tvt_sorted, t_gr_sorted, edge="nan")
    known_mask = np.isfinite(tvt_input) & np.isfinite(gr_raw) & np.isfinite(projected_t_gr_true)
    fit = affine_fit(projected_t_gr_true[known_mask], gr_raw[known_mask])
    if fit is None:
        projected_t_gr_affine = projected_t_gr_true.copy()
    else:
        a, b = fit
        projected_t_gr_affine = a * projected_t_gr_true + b

    m_eval = eval_idx
    eval_delta = delta[m_eval]
    eval_abs_delta = np.abs(eval_delta)
    pred_anchor = np.full(len(m_eval), anchor_tvt, dtype=float)
    md_step = np.diff(md[np.isfinite(md)])

    features = {
        "GR": gr,
        "GR_smooth": smooth,
        "GR_state": gr_state,
        "GR_center_state_25md": center_state,
        "GR_width_state_25md": width_state,
        "dGRsmooth_dMD": dgr,
        "GR_center_long": center_long,
        "GR_width_long": width_long,
    }
    corr_cols = {}
    for name, arr in features.items():
        corr_cols[f"corr_{name}_delta"] = corr(arr[m_eval], eval_delta)
        corr_cols[f"corr_{name}_ddelta"] = corr(arr[m_eval], ddelta[m_eval])

    points = pd.DataFrame(
        {
            "well": well,
            "row": m_eval,
            "MD": md[m_eval],
            "Z": z[m_eval],
            "GR": gr[m_eval],
            "GR_raw_missing": ~np.isfinite(gr_raw[m_eval]),
            "GR_smooth": smooth[m_eval],
            "GR_p05_25md": q05_short[m_eval],
            "GR_p95_25md": q95_short[m_eval],
            "GR_center_state_25md": center_state[m_eval],
            "GR_width_state_25md": width_state[m_eval],
            "dGRsmooth_dMD": dgr[m_eval],
            "TVT_true": tvt[m_eval],
            "TVT_anchor": anchor_tvt,
            "delta_tvt_anchor": eval_delta,
            "abs_delta_tvt_anchor": eval_abs_delta,
            "d_delta_tvt_anchor_dMD": ddelta[m_eval],
            "GR_typewell_at_true_TVT": projected_t_gr_true[m_eval],
            "GR_typewell_affine_known": projected_t_gr_affine[m_eval],
        }
    )

    rec: dict[str, Any] = {
        "well": well,
        "n_rows": int(len(h)),
        "n_eval": int(len(m_eval)),
        "anchor_pos": anchor_pos,
        "anchor_md": float(md[anchor_pos]),
        "anchor_tvt": anchor_tvt,
        "gr_missing_frac_all": float(np.mean(~np.isfinite(gr_raw))),
        "gr_missing_frac_eval": float(np.mean(~np.isfinite(gr_raw[m_eval]))),
        "md_step_median": float(np.nanmedian(md_step)) if len(md_step) else np.nan,
        "md_step_p90": float(np.nanpercentile(md_step, 90)) if len(md_step) else np.nan,
        "anchor_rmse_eval": rmse(tvt[m_eval], pred_anchor),
        "delta_mean": float(np.nanmean(eval_delta)),
        "delta_p05": float(np.nanpercentile(eval_delta, 5)),
        "delta_p50": float(np.nanmedian(eval_delta)),
        "delta_p95": float(np.nanpercentile(eval_delta, 95)),
        "abs_delta_p50": float(np.nanmedian(eval_abs_delta)),
        "abs_delta_p95": float(np.nanpercentile(eval_abs_delta, 95)),
        "delta_sign_changes_gt2ft": int(np.sum(np.diff(np.sign(np.where(np.abs(eval_delta) >= 2.0, eval_delta, 0.0))) != 0)),
        "gr_eval_p05": float(np.nanpercentile(gr[m_eval], 5)),
        "gr_eval_p50": float(np.nanmedian(gr[m_eval])),
        "gr_eval_p95": float(np.nanpercentile(gr[m_eval], 95)),
        "gr_eval_iqr": float(np.nanpercentile(gr[m_eval], 75) - np.nanpercentile(gr[m_eval], 25)),
        "gr_state_abs_p95": float(np.nanpercentile(np.abs(gr_state[m_eval]), 95)),
        "gr_center_state_abs_p95": float(np.nanpercentile(np.abs(center_state[m_eval]), 95)),
        "gr_width_state_abs_p95": float(np.nanpercentile(np.abs(width_state[m_eval]), 95)),
        "gr_slope_abs_p95": float(np.nanpercentile(np.abs(dgr[m_eval]), 95)),
        "corr_projected_typewell_raw_eval": corr(gr_raw[m_eval], projected_t_gr_true[m_eval]),
        "corr_projected_typewell_affine_eval": corr(gr_raw[m_eval], projected_t_gr_affine[m_eval]),
        "rmse_projected_typewell_affine_eval": rmse(gr_raw[m_eval], projected_t_gr_affine[m_eval]),
        "median_abs_projected_typewell_affine_resid_eval": float(
            np.nanmedian(np.abs(gr_raw[m_eval] - projected_t_gr_affine[m_eval]))
        ),
    }
    rec.update(corr_cols)
    return rec, points


def plot_well(points: pd.DataFrame, rec: dict[str, Any], out_dir: Path) -> Path:
    well = str(rec["well"])
    md = points["MD"].to_numpy(float)
    delta = points["delta_tvt_anchor"].to_numpy(float)
    gr = points["GR"].to_numpy(float)
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)

    pos = delta >= 2.0
    neg = delta <= -2.0
    neutral = ~(pos | neg)
    axes[0].plot(md, gr, color="0.72", lw=0.8, label="GR_h filled")
    axes[0].plot(md, points["GR_smooth"], color="black", lw=1.0, label="GR smooth")
    axes[0].plot(md, points["GR_p05_25md"], color="tab:blue", lw=0.9, ls="--", label="GR p05 +/-25 MD-ft")
    axes[0].plot(md, points["GR_p95_25md"], color="tab:red", lw=0.9, ls="--", label="GR p95 +/-25 MD-ft")
    axes[0].scatter(md[neutral], gr[neutral], s=7, color="0.65", alpha=0.25, label="|TVT-anchor| < 2")
    axes[0].scatter(md[pos], gr[pos], s=10, color="tab:red", alpha=0.55, label="TVT-anchor >= +2")
    axes[0].scatter(md[neg], gr[neg], s=10, color="tab:blue", alpha=0.55, label="TVT-anchor <= -2")
    axes[0].set_ylabel("GR")
    axes[0].set_title(
        f"{well}: GR_h signal | anchor RMSE={rec['anchor_rmse_eval']:.2f} | "
        f"GR-state p95={rec['gr_state_abs_p95']:.1f}"
    )
    axes[0].legend(loc="best", ncol=2, fontsize=8)

    axes[1].plot(md, points["TVT_true"], color="black", lw=1.1, label="TVT true")
    axes[1].plot(md, points["TVT_anchor"], color="tab:green", lw=1.0, label="constant anchor")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best")

    axes[2].plot(md, delta, color="black", lw=1.0, label="TVT-anchor")
    axes[2].axhline(0, color="0.3", lw=0.8)
    axes[2].axhline(2, color="tab:red", lw=0.8, ls="--")
    axes[2].axhline(-2, color="tab:blue", lw=0.8, ls="--")
    axes[2].set_ylabel("TVT-anchor")
    axes[2].legend(loc="best")

    axes[3].plot(md, points["GR_center_state_25md"], color="tab:purple", lw=1.0, label="GR envelope center - anchor")
    axes[3].plot(md, points["GR_width_state_25md"], color="tab:orange", lw=1.0, label="GR envelope width - anchor")
    axes[3].plot(md, points["dGRsmooth_dMD"] * 25.0, color="0.25", lw=0.8, alpha=0.8, label="25*dGRsmooth/dMD")
    axes[3].axhline(0, color="0.3", lw=0.8)
    axes[3].set_ylabel("GR state")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.tight_layout()
    path = out_dir / f"{well}_grh_signal_audit.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_global(per: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    valid = per.replace([np.inf, -np.inf], np.nan).copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    ax.scatter(valid["gr_state_abs_p95"], valid["anchor_rmse_eval"], s=14, alpha=0.45)
    ax.set_xlabel("p95 |GR_smooth - GR_anchor|")
    ax.set_ylabel("anchor RMSE")
    ax.set_title("Does GR-state deformation flag anchor failure?")
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.scatter(valid["gr_center_state_abs_p95"], valid["abs_delta_p95"], s=14, alpha=0.45, color="tab:purple")
    ax.set_xlabel("p95 |GR envelope center - anchor center|")
    ax.set_ylabel("p95 |TVT-anchor|")
    ax.set_title("Envelope center deformation vs TVT deviation")
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    ax.scatter(valid["corr_projected_typewell_affine_eval"], valid["anchor_rmse_eval"], s=14, alpha=0.45, color="tab:green")
    ax.set_xlabel("corr(GR_h, affine GR_typewell(TVT_true)) in eval")
    ax.set_ylabel("anchor RMSE")
    ax.set_title("Does typewell-projected GR resemble GR_h?")
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    ax.scatter(valid["delta_sign_changes_gt2ft"], valid["anchor_rmse_eval"], s=14, alpha=0.45, color="tab:red")
    ax.set_xlabel("sign changes of TVT-anchor outside +/-2 ft")
    ax.set_ylabel("anchor RMSE")
    ax.set_title("Oscillation around anchor")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = out_dir / "global_grh_regime_scatter.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    corr_cols = [c for c in valid.columns if c.startswith("corr_") and c.endswith("_delta")]
    rows = []
    for c in corr_cols:
        vals = valid[c].dropna().to_numpy(float)
        if len(vals):
            rows.append((c.replace("corr_", "").replace("_delta", ""), float(np.nanmedian(np.abs(vals)))))
    rows = sorted(rows, key=lambda x: x[1], reverse=True)
    if rows:
        fig, ax = plt.subplots(figsize=(11, 6))
        names = [r[0] for r in rows[:16]]
        vals = [r[1] for r in rows[:16]]
        ax.barh(names[::-1], vals[::-1], color="0.35")
        ax.set_xlabel("median per-well |corr(feature, TVT-anchor)|")
        ax.set_title("Which GR_h descriptors track signed TVT-anchor?")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        path = out_dir / "feature_delta_correlation_ranking.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def write_report(cfg: CFG, per: pd.DataFrame, global_points: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    stable = per.sort_values("gr_state_abs_p95").head(10)
    hard = per.sort_values("anchor_rmse_eval", ascending=False).head(10)
    oscillating = per.sort_values("delta_sign_changes_gt2ft", ascending=False).head(10)
    summary = {
        "n_wells": int(per["well"].nunique()),
        "n_eval_rows": int(len(global_points)),
        "median_anchor_rmse": float(per["anchor_rmse_eval"].median()),
        "p90_anchor_rmse": float(per["anchor_rmse_eval"].quantile(0.90)),
        "median_gr_state_abs_p95": float(per["gr_state_abs_p95"].median()),
        "median_corr_projected_typewell_affine_eval": float(per["corr_projected_typewell_affine_eval"].median(skipna=True)),
        "median_abs_corr_gr_state_delta": float(per["corr_GR_state_delta"].abs().median(skipna=True)),
        "median_abs_corr_gr_center_state_delta": float(per["corr_GR_center_state_25md_delta"].abs().median(skipna=True)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Horizontal GR Signal Audit",
        "",
        "This is a descriptive audit of `GR_h`, not a predictive model.",
        "",
        "## Global Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Immediate Read",
        "",
        "- `GR_h` is useful as a regime/context signal, but pointwise or local motif matching is not reliable by itself.",
        "- The most important diagnostic is whether the GR state deforms relative to the anchor state.",
        "- If the typewell-projected GR has low correlation with `GR_h`, direct horizontal/typewell matching should be treated as low confidence.",
        "- Oscillation around the anchor must be separated from a stable offset regime; they are different problems.",
        "",
        "## Stable GR-State Wells",
        "",
        "```csv",
        stable[["well", "anchor_rmse_eval", "gr_state_abs_p95", "abs_delta_p95", "delta_sign_changes_gt2ft"]].to_csv(index=False),
        "```",
        "",
        "## Hard Anchor Wells",
        "",
        "```csv",
        hard[["well", "anchor_rmse_eval", "abs_delta_p95", "delta_p05", "delta_p95", "gr_state_abs_p95", "delta_sign_changes_gt2ft"]].to_csv(index=False),
        "```",
        "",
        "## Oscillating Wells",
        "",
        "```csv",
        oscillating[["well", "anchor_rmse_eval", "abs_delta_p95", "delta_p05", "delta_p95", "delta_sign_changes_gt2ft", "gr_state_abs_p95"]].to_csv(index=False),
        "```",
        "",
        "## Figures",
        "",
    ]
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "horizontal_gr_signal_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--long-half-width-md", type=float, default=CFG.long_half_width_md)
    parser.add_argument("--smooth-window-rows", type=int, default=CFG.smooth_window_rows)
    parser.add_argument("--plot-wells", default=CFG.plot_wells)
    parser.add_argument("--plot-top", type=int, default=CFG.plot_top)
    parser.add_argument("--seed", type=int, default=CFG.seed)
    args = parser.parse_args()
    cfg = CFG(**vars(args))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    wells = list_wells(Path(cfg.data_dir), cfg.wells, int(cfg.max_wells))
    records: list[dict[str, Any]] = []
    point_frames: list[pd.DataFrame] = []
    by_well_points: dict[str, pd.DataFrame] = {}
    for i, well in enumerate(wells, start=1):
        rec, points = analyze_well(well, cfg)
        if rec is None or points is None:
            continue
        records.append(rec)
        point_frames.append(points)
        by_well_points[well] = points
        if i % 100 == 0:
            print(f"[grh-audit] processed {i}/{len(wells)} wells", flush=True)
    if not records:
        raise RuntimeError("No valid wells analyzed")

    per = pd.DataFrame(records).sort_values("well").reset_index(drop=True)
    global_points = pd.concat(point_frames, ignore_index=True)
    per.to_csv(out_dir / "per_well_grh_metrics.csv", index=False)
    global_points.to_csv(out_dir / "grh_eval_points.csv", index=False)

    fig_paths = plot_global(per, out_dir)
    requested = [x.strip() for x in str(cfg.plot_wells).split(",") if x.strip()]
    hard = per.sort_values("anchor_rmse_eval", ascending=False)["well"].head(int(cfg.plot_top)).tolist()
    oscillating = per.sort_values("delta_sign_changes_gt2ft", ascending=False)["well"].head(int(cfg.plot_top)).tolist()
    to_plot = []
    for well in requested + hard + oscillating:
        if well in by_well_points and well not in to_plot:
            to_plot.append(well)
    for well in to_plot[: max(int(cfg.plot_top), len(requested)) + int(cfg.plot_top)]:
        rec = per.loc[per["well"].eq(well)].iloc[0].to_dict()
        fig_paths.append(plot_well(by_well_points[well], rec, out_dir))

    write_report(cfg, per, global_points, fig_paths, out_dir)
    print("[grh-audit] summary")
    print(pd.Series(json.loads((out_dir / "summary.json").read_text())).to_string())
    print(f"[grh-audit] wrote {out_dir}")


if __name__ == "__main__":
    main()
