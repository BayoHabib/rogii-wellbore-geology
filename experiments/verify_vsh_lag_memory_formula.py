"""Verify a lag-memory Vsh formula without a neural network.

The tested model is:

    delta_t = TVT_t - TVT_anchor
    delta_t = F(delta_{t-1}, Vsh_{t-1}, Vsh_t, local Vsh changes)

This script fits a small ridge-linear formula in two modes:

1. Teacher-forced explanation:
   uses true delta_{t-1}. This tests whether the proposed local relation
   contains signal.

2. Free-run trajectory:
   starts from delta_0 = 0 at the anchor and recursively reuses its own
   predicted delta_{t-1}. This tests deployability and error accumulation.

There is no dMD term and no hard reset to the anchor.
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
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_lag_memory_formula_check"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    vsh_col: str = "Vsh_linear"
    train_frac: float = 0.60
    ridge_l2: float = 1e-3


FEATURES = [
    "delta_prev",
    "drop_vsh",
    "abs_drop_vsh",
    "vsh_prev_center",
    "vsh_center",
    "prev_drop_vsh",
    "curvature_vsh",
    "delta_prev_drop",
    "delta_prev_abs_drop",
    "delta_prev_vsh_center",
]


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(a[m] - b[m]))))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return float("nan")
    if float(np.nanstd(a[m])) < 1e-12 or float(np.nanstd(b[m])) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def choose_wells(cfg: CFG) -> list[str]:
    if cfg.wells.lower() == "auto":
        return choose_auto_wells(
            VshCFG(
                data_dir=cfg.data_dir,
                audit_metrics=cfg.audit_metrics,
                out_dir=cfg.out_dir,
                wells="auto",
                local_half_width_md=cfg.local_half_width_md,
                anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
                typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
            )
        )
    if cfg.wells.lower() == "all":
        return sorted(p.name.split("__")[0] for p in Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    return [w.strip() for w in cfg.wells.split(",") if w.strip()]


def build_sequence(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    anchor = points.loc[points["row"].eq(int(summary["anchor_idx"]))].copy()
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    seq = pd.concat([anchor, eval_points], ignore_index=True)
    seq = seq.sort_values("MD").drop_duplicates("MD", keep="last").reset_index(drop=True)
    seq["anchor_tvt"] = float(summary["anchor_tvt"])
    seq["delta_true"] = seq["TVT"].astype(float) - float(summary["anchor_tvt"])
    seq["vsh"] = seq[cfg.vsh_col].astype(float)
    seq["vsh_anchor_ref"] = float(summary["anchor_ref_vsh_p50"])
    seq["vsh_center"] = seq["vsh"] - seq["vsh_anchor_ref"]
    return seq


def transition_features(seq: pd.DataFrame, delta_prev: np.ndarray) -> pd.DataFrame:
    v = seq["vsh"].to_numpy(float)
    va = seq["vsh_anchor_ref"].to_numpy(float)
    md = seq["MD"].to_numpy(float)
    delta_true = seq["delta_true"].to_numpy(float)

    drop = v[:-1] - v[1:]
    prev_drop = np.concatenate([[0.0], drop[:-1]])
    curv = drop - prev_drop
    dprev = np.asarray(delta_prev, dtype=float)[:-1]
    out = pd.DataFrame(
        {
            "row_prev": seq["row"].to_numpy(int)[:-1],
            "row": seq["row"].to_numpy(int)[1:],
            "MD_prev": md[:-1],
            "MD": md[1:],
            "TVT": seq["TVT"].to_numpy(float)[1:],
            "anchor_tvt": seq["anchor_tvt"].to_numpy(float)[1:],
            "delta_true": delta_true[1:],
            "delta_prev_true": delta_true[:-1],
            "d_delta_true": delta_true[1:] - delta_true[:-1],
            "vsh_prev": v[:-1],
            "vsh": v[1:],
            "delta_prev": dprev,
            "drop_vsh": drop,
            "abs_drop_vsh": np.abs(drop),
            "vsh_prev_center": v[:-1] - va[:-1],
            "vsh_center": v[1:] - va[1:],
            "prev_drop_vsh": prev_drop,
            "curvature_vsh": curv,
        }
    )
    out["delta_prev_drop"] = out["delta_prev"] * out["drop_vsh"]
    out["delta_prev_abs_drop"] = out["delta_prev"] * out["abs_drop_vsh"]
    out["delta_prev_vsh_center"] = out["delta_prev"] * out["vsh_center"]
    out["transition_idx"] = np.arange(len(out), dtype=int)
    return out


def split_mask(n: int, train_frac: float) -> np.ndarray:
    n_train = int(np.clip(round(float(train_frac) * n), 1, max(1, n - 1)))
    mask = np.zeros(n, dtype=bool)
    mask[:n_train] = True
    return mask


def fit_ridge(features: pd.DataFrame, y: np.ndarray, train_mask: np.ndarray, l2: float) -> dict[str, Any]:
    x = features[FEATURES].to_numpy(float)
    y = np.asarray(y, dtype=float)
    fit = train_mask & np.isfinite(y) & np.isfinite(x).all(axis=1)
    if int(fit.sum()) < len(FEATURES) + 2:
        fit = np.isfinite(y) & np.isfinite(x).all(axis=1)
    mean = np.nanmean(x[fit], axis=0)
    std = np.nanstd(x[fit], axis=0)
    std = np.where((~np.isfinite(std)) | (std < 1e-9), 1.0, std)
    xs = (x - mean) / std
    xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)
    design = np.column_stack([np.ones(len(xs)), xs])
    xt = design[fit]
    yt = y[fit]
    penalty = np.eye(design.shape[1]) * float(l2)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xt.T @ xt + penalty, xt.T @ yt)
    pred = design @ beta
    return {"beta": beta, "mean": mean, "std": std, "pred": pred, "fit_mask": fit}


def predict_with_fit(features: pd.DataFrame, fit: dict[str, Any]) -> np.ndarray:
    x = features[FEATURES].to_numpy(float)
    xs = (x - fit["mean"]) / fit["std"]
    xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)
    design = np.column_stack([np.ones(len(xs)), xs])
    return design @ fit["beta"]


def one_feature_vector(
    v_prev: float,
    v: float,
    v_anchor: float,
    prev_drop: float,
    delta_prev: float,
) -> np.ndarray:
    drop = float(v_prev - v)
    abs_drop = abs(drop)
    vsh_prev_center = float(v_prev - v_anchor)
    vsh_center = float(v - v_anchor)
    curvature = drop - float(prev_drop)
    return np.asarray(
        [
            delta_prev,
            drop,
            abs_drop,
            vsh_prev_center,
            vsh_center,
            prev_drop,
            curvature,
            delta_prev * drop,
            delta_prev * abs_drop,
            delta_prev * vsh_center,
        ],
        dtype=float,
    )


def predict_one_feature(x: np.ndarray, fit: dict[str, Any]) -> float:
    xs = (np.asarray(x, dtype=float) - fit["mean"]) / fit["std"]
    xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)
    design = np.concatenate([[1.0], xs])
    return float(design @ fit["beta"])


def free_run(seq: pd.DataFrame, fit: dict[str, Any]) -> pd.DataFrame:
    pred_delta = np.zeros(len(seq), dtype=float)
    pred_delta[0] = 0.0
    v = seq["vsh"].to_numpy(float)
    v_anchor = seq["vsh_anchor_ref"].to_numpy(float)
    prev_drop = 0.0
    for i in range(1, len(seq)):
        x = one_feature_vector(v[i - 1], v[i], v_anchor[i], prev_drop, pred_delta[i - 1])
        pred_delta[i] = predict_one_feature(x, fit)
        prev_drop = float(v[i - 1] - v[i])
    out = seq.copy()
    out["delta_pred_free"] = pred_delta
    out["TVT_pred_free"] = out["anchor_tvt"] + out["delta_pred_free"]
    return out


def free_run_step(seq: pd.DataFrame, fit: dict[str, Any]) -> pd.DataFrame:
    pred_delta = np.zeros(len(seq), dtype=float)
    pred_delta[0] = 0.0
    v = seq["vsh"].to_numpy(float)
    v_anchor = seq["vsh_anchor_ref"].to_numpy(float)
    prev_drop = 0.0
    for i in range(1, len(seq)):
        x = one_feature_vector(v[i - 1], v[i], v_anchor[i], prev_drop, pred_delta[i - 1])
        pred_step = predict_one_feature(x, fit)
        pred_delta[i] = pred_delta[i - 1] + pred_step
        prev_drop = float(v[i - 1] - v[i])
    out = seq.copy()
    out["delta_pred_step_free"] = pred_delta
    out["TVT_pred_step_free"] = out["anchor_tvt"] + out["delta_pred_step_free"]
    return out


def plot_well(seq: pd.DataFrame, trans: pd.DataFrame, metrics: dict[str, Any], out_dir: Path) -> Path:
    well = str(metrics["well"])
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    axes[0].plot(seq["MD"], seq["TVT"], color="black", lw=1.1, label="true")
    axes[0].plot(seq["MD"], seq["anchor_tvt"], color="tab:green", lw=1.0, label="anchor")
    axes[0].plot(seq["MD"], seq["TVT_pred_step_teacher"], color="tab:blue", lw=0.9, label="step teacher")
    axes[0].plot(seq["MD"], seq["TVT_pred_step_free"], color="tab:red", lw=0.9, label="step free-run")
    axes[0].set_ylabel("TVT")
    axes[0].set_title(
        f"{well}: lag-memory Vsh formula | anchor={metrics['rmse_anchor']:.2f} "
        f"step_teacher={metrics['rmse_step_teacher_all']:.2f} step_free={metrics['rmse_step_free_all']:.2f}"
    )
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.18)

    axes[1].plot(seq["MD"], seq["delta_true"], color="black", lw=1.0, label="true-anchor")
    axes[1].plot(seq["MD"], seq["delta_pred_step_teacher"], color="tab:blue", lw=0.9, label="step teacher")
    axes[1].plot(seq["MD"], seq["delta_pred_step_free"], color="tab:red", lw=0.9, label="step free-run")
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].set_ylabel("delta TVT")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.18)

    axes[2].plot(seq["MD"], seq["vsh"], color="0.25", lw=0.8, label="Vsh")
    axes[2].axhline(float(seq["vsh_anchor_ref"].iloc[0]), color="tab:green", lw=1.0, ls="--", label="anchor Vsh p50")
    axes[2].set_ylabel("Vsh")
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.18)

    train = trans["train_mask"].to_numpy(bool)
    axes[3].scatter(trans.loc[train, "drop_vsh"], trans.loc[train, "d_delta_true"], s=8, alpha=0.45, label="train")
    axes[3].scatter(trans.loc[~train, "drop_vsh"], trans.loc[~train, "d_delta_true"], s=8, alpha=0.45, label="test")
    axes[3].axhline(0, color="0.25", lw=0.8)
    axes[3].axvline(0, color="0.25", lw=0.8)
    axes[3].set_xlabel("Vsh_{t-1} - Vsh_t")
    axes[3].set_ylabel("delta_t - delta_{t-1}")
    axes[3].legend(loc="best")
    axes[3].grid(alpha=0.18)

    fig.tight_layout()
    path = out_dir / f"{well}_lag_memory_formula.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run_well(well: str, cfg: CFG, out_dir: Path) -> dict[str, Any]:
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=well,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
    )
    points, summary = analyze_well(well, vsh_cfg)
    seq = build_sequence(points, summary, cfg)
    true_delta = seq["delta_true"].to_numpy(float)
    trans = transition_features(seq, true_delta)
    train_mask = split_mask(len(trans), cfg.train_frac)
    trans["train_mask"] = train_mask

    fit = fit_ridge(trans, trans["delta_true"].to_numpy(float), train_mask, cfg.ridge_l2)
    step_fit = fit_ridge(trans, trans["d_delta_true"].to_numpy(float), train_mask, cfg.ridge_l2)
    trans["delta_pred_teacher"] = fit["pred"]
    trans["d_delta_pred_teacher"] = trans["delta_pred_teacher"] - trans["delta_prev_true"]
    trans["d_delta_pred_step_teacher"] = step_fit["pred"]
    trans["delta_pred_step_teacher"] = trans["delta_prev_true"] + trans["d_delta_pred_step_teacher"]
    seq["delta_pred_teacher"] = np.concatenate([[0.0], trans["delta_pred_teacher"].to_numpy(float)])
    seq["TVT_pred_teacher"] = seq["anchor_tvt"] + seq["delta_pred_teacher"]
    seq["delta_pred_step_teacher"] = np.concatenate([[0.0], trans["delta_pred_step_teacher"].to_numpy(float)])
    seq["TVT_pred_step_teacher"] = seq["anchor_tvt"] + seq["delta_pred_step_teacher"]
    seq = free_run(seq, fit)
    step_free = free_run_step(seq, step_fit)
    seq["delta_pred_step_free"] = step_free["delta_pred_step_free"]
    seq["TVT_pred_step_free"] = step_free["TVT_pred_step_free"]

    eval_seq = seq.loc[seq["eval_mask"] & np.isfinite(seq["TVT"])].copy()
    eval_train_mask = np.concatenate([[False], train_mask])
    eval_train_mask = eval_train_mask[seq["eval_mask"].to_numpy(bool)]
    train_eval = eval_seq.loc[eval_train_mask].copy()
    test_eval = eval_seq.loc[~eval_train_mask].copy()

    beta = fit["beta"]
    coef = {"intercept": float(beta[0])}
    coef.update({f"coef_{name}": float(beta[i + 1]) for i, name in enumerate(FEATURES)})
    metrics: dict[str, Any] = {
        "well": well,
        "n_eval": int(len(eval_seq)),
        "n_transitions": int(len(trans)),
        "train_frac": float(cfg.train_frac),
        "vsh_col": cfg.vsh_col,
        "rmse_anchor": rmse(eval_seq["anchor_tvt"], eval_seq["TVT"]),
        "rmse_persistence_teacher": rmse(
            np.concatenate([[0.0], trans["delta_prev_true"].to_numpy(float)]) + float(summary["anchor_tvt"]),
            seq["TVT"],
        ),
        "rmse_teacher_all": rmse(eval_seq["TVT_pred_teacher"], eval_seq["TVT"]),
        "rmse_teacher_train": rmse(train_eval["TVT_pred_teacher"], train_eval["TVT"]),
        "rmse_teacher_test": rmse(test_eval["TVT_pred_teacher"], test_eval["TVT"]),
        "rmse_free_all": rmse(eval_seq["TVT_pred_free"], eval_seq["TVT"]),
        "rmse_free_train": rmse(train_eval["TVT_pred_free"], train_eval["TVT"]),
        "rmse_free_test": rmse(test_eval["TVT_pred_free"], test_eval["TVT"]),
        "rmse_step_teacher_all": rmse(eval_seq["TVT_pred_step_teacher"], eval_seq["TVT"]),
        "rmse_step_teacher_train": rmse(train_eval["TVT_pred_step_teacher"], train_eval["TVT"]),
        "rmse_step_teacher_test": rmse(test_eval["TVT_pred_step_teacher"], test_eval["TVT"]),
        "rmse_step_free_all": rmse(eval_seq["TVT_pred_step_free"], eval_seq["TVT"]),
        "rmse_step_free_train": rmse(train_eval["TVT_pred_step_free"], train_eval["TVT"]),
        "rmse_step_free_test": rmse(test_eval["TVT_pred_step_free"], test_eval["TVT"]),
        "corr_teacher_all": corr(eval_seq["delta_pred_teacher"], eval_seq["delta_true"]),
        "corr_free_all": corr(eval_seq["delta_pred_free"], eval_seq["delta_true"]),
        "corr_step_teacher_all": corr(eval_seq["delta_pred_step_teacher"], eval_seq["delta_true"]),
        "corr_step_free_all": corr(eval_seq["delta_pred_step_free"], eval_seq["delta_true"]),
        "corr_drop_vsh_d_delta": corr(trans["drop_vsh"], trans["d_delta_true"]),
        "corr_teacher_step": corr(trans["d_delta_pred_teacher"], trans["d_delta_true"]),
        "corr_step_teacher_step": corr(trans["d_delta_pred_step_teacher"], trans["d_delta_true"]),
        "anchor_tvt": float(summary["anchor_tvt"]),
        "anchor_ref_vsh_p50": float(summary["anchor_ref_vsh_p50"]),
        **coef,
    }
    step_beta = step_fit["beta"]
    metrics["step_intercept"] = float(step_beta[0])
    for i, name in enumerate(FEATURES):
        metrics[f"step_coef_{name}"] = float(step_beta[i + 1])
    fig = plot_well(seq, trans, metrics, out_dir)
    metrics["figure"] = fig.as_posix()
    seq.to_csv(out_dir / f"{well}_lag_memory_sequence.csv", index=False)
    trans.to_csv(out_dir / f"{well}_lag_memory_transitions.csv", index=False)
    (out_dir / f"{well}_lag_memory_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--vsh-col", default=CFG.vsh_col)
    parser.add_argument("--train-frac", type=float, default=CFG.train_frac)
    parser.add_argument("--ridge-l2", type=float, default=CFG.ridge_l2)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        vsh_col=args.vsh_col,
        train_frac=args.train_frac,
        ridge_l2=args.ridge_l2,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_wells(cfg)
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")
    rows = []
    for well in wells:
        print(f"[lag-memory] {well}")
        metrics = run_well(well, cfg, out_dir)
        rows.append(metrics)
        print(pd.Series(metrics).drop(labels=["figure"], errors="ignore").to_string())
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "lag_memory_summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    report = [
        "# Vsh Lag-Memory Formula Check",
        "",
        "Formula family:",
        "",
        "```text",
        "delta_t = F(delta_{t-1}, Vsh_{t-1}, Vsh_t, local Vsh changes)",
        "TVT_t = TVT_anchor + delta_t",
        "```",
        "",
        "Summary:",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
    ]
    (out_dir / "lag_memory_report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
