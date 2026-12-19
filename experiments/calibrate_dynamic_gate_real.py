#!/usr/bin/env python3
"""Calibrate a conservative R2 gate between H0 and a dynamic TVT candidate.

The gate is trained/evaluated only at well level.  Candidate features must be
available without hidden TVT at prediction time; hidden TVT is used here only to
measure whether the dynamic path should have been trusted.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Config:
    metrics_csv: str = "outputs/scale_conditioned_tvt_viterbi_real_full/well_metrics.csv"
    out_dir: str = "outputs/dynamic_gate_real"
    folds: int = 5
    seed: int = 0
    optimize: str = "mean_rmse"


FEATURES = [
    "objective_per_hidden",
    "correction_rms",
    "correction_mean_abs",
    "correction_endpoint_abs",
    "correction_range",
    "pred_velocity_rms",
    "pred_velocity_mean_abs",
    "active_velocity_frac",
]


def candidate_thresholds(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.asarray([0.0])
    qs = np.linspace(0.05, 0.95, 37)
    vals = np.unique(np.nanquantile(x, qs))
    return vals.astype(float)


def score_rule(df: pd.DataFrame, feature: str, threshold: float, direction: str, alpha: float) -> dict[str, float]:
    x = df[feature].to_numpy(float)
    if direction == "ge":
        use_dyn = x >= threshold
    elif direction == "le":
        use_dyn = x <= threshold
    else:
        raise ValueError(direction)
    h0 = df["rmse_h0"].to_numpy(float)
    dyn = df["rmse_scale_viterbi"].to_numpy(float)
    # alpha=1 is hard dynamic when gate is true. alpha<1 approximates retracting
    # the trajectory to H0; RMSE is not exactly linear in alpha, so this is only a
    # conservative well-level proxy.
    pred = np.where(use_dyn, (1.0 - alpha) * h0 + alpha * dyn, h0)
    return {
        "mean_rmse": float(np.mean(pred)),
        "median_rmse": float(np.median(pred)),
        "p95_rmse": float(np.quantile(pred, 0.95)),
        "max_rmse": float(np.max(pred)),
        "win_rate_vs_h0": float(np.mean(pred < h0)),
        "use_dyn_rate": float(np.mean(use_dyn)),
    }


def fit_rule(train: pd.DataFrame, cfg: Config) -> dict:
    best = None
    alphas = [0.25, 0.5, 0.75, 1.0]
    for feature in FEATURES:
        if feature not in train.columns:
            continue
        for threshold in candidate_thresholds(train[feature].to_numpy(float)):
            for direction in ["ge", "le"]:
                for alpha in alphas:
                    metrics = score_rule(train, feature, threshold, direction, alpha)
                    key = metrics[cfg.optimize]
                    tie = metrics["p95_rmse"]
                    row = {
                        "feature": feature,
                        "threshold": float(threshold),
                        "direction": direction,
                        "alpha": float(alpha),
                        **metrics,
                    }
                    if best is None or key < best[cfg.optimize] or (key == best[cfg.optimize] and tie < best["p95_rmse"]):
                        best = row
    if best is None:
        raise RuntimeError("no valid gate rule found")
    return best


def apply_rule(df: pd.DataFrame, rule: dict) -> pd.Series:
    x = df[rule["feature"]].to_numpy(float)
    if rule["direction"] == "ge":
        use_dyn = x >= float(rule["threshold"])
    else:
        use_dyn = x <= float(rule["threshold"])
    h0 = df["rmse_h0"].to_numpy(float)
    dyn = df["rmse_scale_viterbi"].to_numpy(float)
    alpha = float(rule["alpha"])
    return pd.Series(np.where(use_dyn, (1.0 - alpha) * h0 + alpha * dyn, h0), index=df.index), pd.Series(use_dyn, index=df.index)


def summarize_rmse(name: str, values: np.ndarray, h0: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "model": name,
        "median_rmse": float(np.median(values)),
        "mean_rmse": float(np.mean(values)),
        "p90_rmse": float(np.quantile(values, 0.90)),
        "p95_rmse": float(np.quantile(values, 0.95)),
        "p99_rmse": float(np.quantile(values, 0.99)),
        "max_rmse": float(np.max(values)),
        "win_rate_vs_h0": float(np.mean(values < h0)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        arg = "--" + k.replace("_", "-")
        if isinstance(v, int):
            p.add_argument(arg, type=int, default=v)
        else:
            p.add_argument(arg, default=v)
    cfg = Config(**vars(p.parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg.metrics_csv)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["rmse_h0", "rmse_scale_viterbi"])
    for feature in FEATURES:
        if feature in df.columns:
            df[feature] = df[feature].fillna(df[feature].median())

    rng = np.random.default_rng(cfg.seed)
    wells = df["well"].to_numpy()
    perm = rng.permutation(len(df))
    fold_id = np.zeros(len(df), dtype=int)
    fold_id[perm] = np.arange(len(df)) % max(2, int(cfg.folds))

    pred = np.full(len(df), np.nan, dtype=float)
    use_dyn = np.zeros(len(df), dtype=bool)
    rules = []
    for fold in range(max(2, int(cfg.folds))):
        train = df.iloc[fold_id != fold].copy()
        test = df.iloc[fold_id == fold].copy()
        rule = fit_rule(train, cfg)
        fold_pred, fold_use = apply_rule(test, rule)
        pred[fold_id == fold] = fold_pred.to_numpy(float)
        use_dyn[fold_id == fold] = fold_use.to_numpy(bool)
        rules.append({"fold": int(fold), **rule})

    h0 = df["rmse_h0"].to_numpy(float)
    dyn = df["rmse_scale_viterbi"].to_numpy(float)
    oracle = np.minimum(h0, dyn)
    summary = pd.DataFrame(
        [
            summarize_rmse("H0", h0, h0),
            summarize_rmse("scale_dynamic", dyn, h0),
            summarize_rmse("oracle_gate", oracle, h0),
            summarize_rmse("cv_gate", pred, h0),
        ]
    )
    out_rows = df.copy()
    out_rows["cv_gate_rmse_proxy"] = pred
    out_rows["cv_gate_use_dynamic"] = use_dyn
    out_rows.to_csv(out_dir / "gated_well_metrics.csv", index=False)
    pd.DataFrame(rules).to_csv(out_dir / "fold_rules.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    lines = [f"# Dynamic Gate Calibration - {len(df)} wells", "", "```"]
    lines.append(f"{'model':18}{'median':>10}{'mean':>10}{'p95':>10}{'p99':>10}{'max':>10}{'win':>8}")
    for _, r in summary.iterrows():
        lines.append(
            f"{r['model']:18}{r['median_rmse']:>10.2f}{r['mean_rmse']:>10.2f}"
            f"{r['p95_rmse']:>10.2f}{r['p99_rmse']:>10.2f}{r['max_rmse']:>10.2f}{r['win_rate_vs_h0']:>8.3f}"
        )
    lines += ["```", "", f"CV dynamic-use rate: {float(np.mean(use_dyn)):.3f}"]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
