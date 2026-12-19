"""Verify the explicit anchor-memory Vsh formula on one well.

This is not a neural model.  It tests the proposed mechanism directly:

    delta_t = TVT_t - TVT_anchor

    if Vsh_t is compatible with the anchor Vsh band:
        delta_t = 0
    else:
        delta_t = delta_{t-1} + gamma * (Vsh_{t-1} - Vsh_t)

There is deliberately no dMD term.  The fitted scalar gamma is an oracle-like
least-squares coefficient used only to test whether the formula has explanatory
power on a given well.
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

from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/anchor_memory_vsh_formula_check"
    well: str = "543198e8"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    anchor_band_margin: float = 0.0
    vsh_col: str = "Vsh_p50"


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(a[m] - b[m]))))


def sign_accuracy(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-9) & (np.abs(b) > 1e-9)
    if int(m.sum()) == 0:
        return float("nan")
    return float((np.sign(a[m]) == np.sign(b[m])).mean())


def build_sequence(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    anchor_row = points.loc[points["row"].eq(int(summary["anchor_idx"]))].copy()
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    seq = pd.concat([anchor_row, eval_points], ignore_index=True)
    seq = seq.sort_values("MD").drop_duplicates("MD", keep="last").reset_index(drop=True)
    seq["delta_true"] = seq["TVT"].astype(float) - float(summary["anchor_tvt"])
    seq["anchor_tvt"] = float(summary["anchor_tvt"])
    seq["Vsh_used"] = seq[cfg.vsh_col].astype(float)
    lo = float(summary["anchor_ref_vsh_p05"]) - float(cfg.anchor_band_margin)
    hi = float(summary["anchor_ref_vsh_p95"]) + float(cfg.anchor_band_margin)
    seq["near_anchor_vsh"] = seq["Vsh_used"].between(lo, hi)
    return seq


def fit_gamma(seq: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    v = seq["Vsh_used"].to_numpy(float)
    delta = seq["delta_true"].to_numpy(float)
    near = seq["near_anchor_vsh"].to_numpy(bool)
    x = v[:-1] - v[1:]
    y = delta[1:] - delta[:-1]
    next_near = near[1:]
    fit_mask = np.isfinite(x) & np.isfinite(y) & (~next_near) & (np.abs(x) > 1e-9)
    if int(fit_mask.sum()) == 0:
        gamma = 0.0
    else:
        gamma = float(np.sum(x[fit_mask] * y[fit_mask]) / max(np.sum(x[fit_mask] ** 2), 1e-12))
    trans = pd.DataFrame(
        {
            "MD_prev": seq["MD"].to_numpy(float)[:-1],
            "MD": seq["MD"].to_numpy(float)[1:],
            "Vsh_prev": v[:-1],
            "Vsh": v[1:],
            "dVsh_step": x,
            "delta_prev": delta[:-1],
            "delta_true": delta[1:],
            "d_delta_true": y,
            "next_near_anchor_vsh": next_near,
            "fit_used": fit_mask,
        }
    )
    trans["d_delta_formula_step"] = gamma * trans["dVsh_step"]
    return gamma, trans


def integrate_formula(seq: pd.DataFrame, gamma: float) -> pd.DataFrame:
    out = seq.copy()
    v = out["Vsh_used"].to_numpy(float)
    near = out["near_anchor_vsh"].to_numpy(bool)
    pred_delta = np.zeros(len(out), dtype=float)
    pred_delta[0] = 0.0
    for i in range(1, len(out)):
        if near[i]:
            pred_delta[i] = 0.0
        else:
            pred_delta[i] = pred_delta[i - 1] + gamma * (v[i - 1] - v[i])
    out["delta_pred_formula"] = pred_delta
    out["TVT_pred_formula"] = out["anchor_tvt"].to_numpy(float) + pred_delta
    out["TVT_anchor_pred"] = out["anchor_tvt"].to_numpy(float)
    return out


def direct_linear_baseline(seq: pd.DataFrame) -> pd.Series:
    x = seq["Vsh_used"].to_numpy(float) - float(np.nanmedian(seq.loc[seq["near_anchor_vsh"], "Vsh_used"]))
    y = seq["delta_true"].to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y) & (~seq["near_anchor_vsh"].to_numpy(bool))
    beta = float(np.sum(x[m] * y[m]) / max(np.sum(x[m] ** 2), 1e-12)) if int(m.sum()) else 0.0
    pred = beta * x
    pred[seq["near_anchor_vsh"].to_numpy(bool)] = 0.0
    return pd.Series(pred, index=seq.index, name="delta_pred_direct_linear")


def plot(seq: pd.DataFrame, trans: pd.DataFrame, summary: dict[str, Any], gamma: float, out_dir: Path) -> Path:
    well = str(summary["well"])
    lo = float(summary["anchor_ref_vsh_p05"])
    mid = float(summary["anchor_ref_vsh_p50"])
    hi = float(summary["anchor_ref_vsh_p95"])
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=False)

    axes[0].plot(seq["MD"], seq["TVT"], color="black", lw=1.1, label="TVT true")
    axes[0].plot(seq["MD"], seq["TVT_anchor_pred"], color="tab:green", lw=1.0, label="anchor")
    axes[0].plot(seq["MD"], seq["TVT_pred_formula"], color="tab:red", lw=1.0, label="anchor-memory formula")
    axes[0].set_ylabel("TVT")
    axes[0].set_title(f"{well}: explicit anchor-memory Vsh formula | gamma={gamma:.3f}")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.18)

    axes[1].plot(seq["MD"], seq["delta_true"], color="black", lw=1.0, label="true-anchor")
    axes[1].plot(seq["MD"], seq["delta_pred_formula"], color="tab:red", lw=1.0, label="formula-anchor")
    axes[1].plot(seq["MD"], seq["delta_pred_direct_linear"], color="tab:blue", lw=0.9, label="direct Vsh-anchor baseline")
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].set_ylabel("delta TVT")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.18)

    axes[2].plot(seq["MD"], seq["Vsh_used"], color="0.25", lw=0.8, label="Vsh")
    axes[2].fill_between(seq["MD"], lo, hi, color="tab:green", alpha=0.12, label="anchor Vsh p05-p95")
    axes[2].axhline(mid, color="tab:green", lw=0.9, ls="--", label="anchor Vsh p50")
    near = seq["near_anchor_vsh"].to_numpy(bool)
    axes[2].scatter(seq.loc[near, "MD"], seq.loc[near, "Vsh_used"], s=10, color="tab:green", label="reset candidates")
    axes[2].set_ylabel("Vsh")
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.18)

    m = trans["fit_used"].to_numpy(bool)
    axes[3].scatter(
        trans.loc[~m, "dVsh_step"],
        trans.loc[~m, "d_delta_true"],
        s=12,
        color="0.7",
        alpha=0.55,
        label="not fitted",
    )
    axes[3].scatter(
        trans.loc[m, "dVsh_step"],
        trans.loc[m, "d_delta_true"],
        s=16,
        color="tab:red",
        alpha=0.75,
        label="fitted transitions",
    )
    xs = np.linspace(float(np.nanmin(trans["dVsh_step"])), float(np.nanmax(trans["dVsh_step"])), 100)
    axes[3].plot(xs, gamma * xs, color="black", lw=1.0, label="gamma * dVsh")
    axes[3].axhline(0, color="0.25", lw=0.8)
    axes[3].axvline(0, color="0.25", lw=0.8)
    axes[3].set_xlabel("Vsh_t - Vsh_t+1")
    axes[3].set_ylabel("delta_t+1 - delta_t")
    axes[3].legend(loc="best")
    axes[3].grid(alpha=0.18)

    fig.tight_layout()
    path = out_dir / f"{well}_anchor_memory_vsh_formula.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run(cfg: CFG) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.well,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
    )
    points, summary = analyze_well(cfg.well, vsh_cfg)
    seq = build_sequence(points, summary, cfg)
    gamma, trans = fit_gamma(seq)
    seq = integrate_formula(seq, gamma)
    seq["delta_pred_direct_linear"] = direct_linear_baseline(seq)
    seq["TVT_pred_direct_linear"] = seq["anchor_tvt"] + seq["delta_pred_direct_linear"]

    eval_seq = seq.loc[seq["eval_mask"] & np.isfinite(seq["TVT"])].copy()
    near_eval = eval_seq.loc[eval_seq["near_anchor_vsh"]].copy()
    far_eval = eval_seq.loc[~eval_seq["near_anchor_vsh"]].copy()
    metrics: dict[str, Any] = {
        "well": cfg.well,
        "n_eval": int(len(eval_seq)),
        "n_transitions": int(len(trans)),
        "anchor_ref_vsh_p05": float(summary["anchor_ref_vsh_p05"]),
        "anchor_ref_vsh_p50": float(summary["anchor_ref_vsh_p50"]),
        "anchor_ref_vsh_p95": float(summary["anchor_ref_vsh_p95"]),
        "near_anchor_vsh_frac_eval": float(eval_seq["near_anchor_vsh"].mean()) if len(eval_seq) else float("nan"),
        "gamma_ft_per_vsh": gamma,
        "rmse_anchor": rmse(eval_seq["TVT_anchor_pred"], eval_seq["TVT"]),
        "rmse_formula": rmse(eval_seq["TVT_pred_formula"], eval_seq["TVT"]),
        "rmse_direct_linear": rmse(eval_seq["TVT_pred_direct_linear"], eval_seq["TVT"]),
        "near_anchor_delta_rmse": rmse(near_eval["anchor_tvt"], near_eval["TVT"]) if len(near_eval) else float("nan"),
        "far_anchor_delta_rmse": rmse(far_eval["anchor_tvt"], far_eval["TVT"]) if len(far_eval) else float("nan"),
        "step_sign_accuracy_all": sign_accuracy(trans["dVsh_step"], trans["d_delta_true"]),
        "step_sign_accuracy_fitted": sign_accuracy(
            trans.loc[trans["fit_used"], "dVsh_step"],
            trans.loc[trans["fit_used"], "d_delta_true"],
        ),
        "step_corr_fitted": float(
            np.corrcoef(trans.loc[trans["fit_used"], "dVsh_step"], trans.loc[trans["fit_used"], "d_delta_true"])[0, 1]
        )
        if int(trans["fit_used"].sum()) > 2
        else float("nan"),
    }
    seq.to_csv(out_dir / f"{cfg.well}_anchor_memory_sequence.csv", index=False)
    trans.to_csv(out_dir / f"{cfg.well}_anchor_memory_transitions.csv", index=False)
    fig_path = plot(seq, trans, summary, gamma, out_dir)
    metrics["figure"] = fig_path.as_posix()
    (out_dir / f"{cfg.well}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = [
        "# Anchor-Memory Vsh Formula Check",
        "",
        "Formula:",
        "",
        "```text",
        "if Vsh_t is inside anchor Vsh band: delta_t = 0",
        "else: delta_t = delta_{t-1} + gamma * (Vsh_{t-1} - Vsh_t)",
        "TVT_t = TVT_anchor + delta_t",
        "```",
        "",
        "Metrics:",
        "",
        "```json",
        json.dumps(metrics, indent=2),
        "```",
        "",
        f"Figure: `{fig_path.as_posix()}`",
    ]
    (out_dir / f"{cfg.well}_report.md").write_text("\n".join(report), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--well", default=CFG.well)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    parser.add_argument("--anchor-band-margin", type=float, default=CFG.anchor_band_margin)
    parser.add_argument("--vsh-col", default=CFG.vsh_col)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        well=args.well,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
        anchor_band_margin=args.anchor_band_margin,
        vsh_col=args.vsh_col,
    )
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    metrics = run(cfg)
    print(pd.Series(metrics).to_string())


if __name__ == "__main__":
    main()
