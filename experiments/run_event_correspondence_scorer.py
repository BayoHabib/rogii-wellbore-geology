#!/usr/bin/env python3
"""Supervised scorer for GR event correspondence pairs.

Inputs are pair tables produced by run_event_correspondence_filter_cascade.py.
The train split uses TVT only to define labels; TVT is never used as a feature.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.table_store import read_table, write_table  # noqa: E402


BASE_NUMERIC_FEATURES = [
    "in_coarse_band",
    "type_compatible",
    "polarity_compatible",
    "h_confidence",
    "t_confidence",
    "quality_score",
    "raw_corr",
    "deriv_corr",
    "low_corr",
    "shape_score",
    "progress_score",
    "h_nan_frac",
    "t_nan_frac",
    "h_gap_edge",
    "t_gap_edge",
    "h_plateau",
    "t_plateau",
    "score",
]

CATEGORICAL_FEATURES = ["h_event_type", "t_event_type"]


def as_bool_float(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    return s.astype(str).str.lower().map({"true": 1.0, "false": 0.0}).fillna(pd.to_numeric(s, errors="coerce")).astype(float)


def load_pairs(path: Path) -> pd.DataFrame:
    df = read_table(path)
    if "is_positive" not in df.columns:
        raise ValueError(f"{path} has no is_positive label column")
    df["is_positive"] = as_bool_float(df["is_positive"]).astype(int)
    for c in ["in_coarse_band", "type_compatible", "polarity_compatible", "stage_final"]:
        if c in df.columns:
            df[c] = as_bool_float(df[c])
    if "well_id" not in df.columns:
        df["well_id"] = df["case_id"].astype(str)
    df["event_key"] = df["well_id"].astype(str) + "::" + df["h_event_id"].astype(str)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    width = (pd.to_numeric(out["coarse_max"], errors="coerce") - pd.to_numeric(out["coarse_min"], errors="coerce")).replace(0, np.nan)
    out["tvt_rel_band"] = (pd.to_numeric(out["t_tvt"], errors="coerce") - pd.to_numeric(out["coarse_min"], errors="coerce")) / width
    out["tvt_rel_band"] = out["tvt_rel_band"].replace([np.inf, -np.inf], np.nan).clip(-1.0, 2.0)
    out["band_edge_distance"] = np.minimum(out["tvt_rel_band"], 1.0 - out["tvt_rel_band"])
    out["band_edge_distance"] = out["band_edge_distance"].clip(-1.0, 0.5)
    out["conf_product"] = pd.to_numeric(out["h_confidence"], errors="coerce") * pd.to_numeric(out["t_confidence"], errors="coerce")
    out["conf_min"] = np.minimum(pd.to_numeric(out["h_confidence"], errors="coerce"), pd.to_numeric(out["t_confidence"], errors="coerce"))
    out["risk_max_nan"] = np.maximum(pd.to_numeric(out["h_nan_frac"], errors="coerce"), pd.to_numeric(out["t_nan_frac"], errors="coerce"))
    out["risk_max_gap"] = np.maximum(pd.to_numeric(out["h_gap_edge"], errors="coerce"), pd.to_numeric(out["t_gap_edge"], errors="coerce"))
    out["risk_max_plateau"] = np.maximum(pd.to_numeric(out["h_plateau"], errors="coerce"), pd.to_numeric(out["t_plateau"], errors="coerce"))
    out["corr_mean"] = (
        pd.to_numeric(out["raw_corr"], errors="coerce")
        + pd.to_numeric(out["deriv_corr"], errors="coerce")
        + pd.to_numeric(out["low_corr"], errors="coerce")
    ) / 3.0
    out["corr_min"] = np.minimum.reduce(
        [
            pd.to_numeric(out["raw_corr"], errors="coerce").to_numpy(float),
            pd.to_numeric(out["deriv_corr"], errors="coerce").to_numpy(float),
            pd.to_numeric(out["low_corr"], errors="coerce").to_numpy(float),
        ]
    )
    return out


def build_matrix(df: pd.DataFrame, feature_columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    work = add_derived_features(df)
    numeric = BASE_NUMERIC_FEATURES + [
        "tvt_rel_band",
        "band_edge_distance",
        "conf_product",
        "conf_min",
        "risk_max_nan",
        "risk_max_gap",
        "risk_max_plateau",
        "corr_mean",
        "corr_min",
    ]
    numeric = [c for c in numeric if c in work.columns]
    x_num = pd.DataFrame(index=work.index)
    for c in numeric:
        x_num[c] = pd.to_numeric(work[c], errors="coerce")
    cats = []
    for c in CATEGORICAL_FEATURES:
        if c in work.columns:
            cats.append(pd.get_dummies(work[c].fillna("NA").astype(str), prefix=c, dtype=float))
    x = pd.concat([x_num] + cats, axis=1) if cats else x_num
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if feature_columns is None:
        feature_columns = sorted(x.columns.tolist())
    x = x.reindex(columns=feature_columns, fill_value=0.0)
    return x, feature_columns


def make_model(args: argparse.Namespace) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        l2_regularization=args.l2,
        min_samples_leaf=args.min_samples_leaf,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=args.patience,
        random_state=args.seed,
    )


def balanced_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int(len(y) - y.sum()), 1)
    w = np.where(y == 1, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))
    return w.astype(float)


def safe_pair_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {
        "pair_ap": np.nan,
        "pair_auc": np.nan,
        "pair_brier": np.nan,
    }
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) > 1:
        out["pair_ap"] = float(average_precision_score(y, p))
        out["pair_auc"] = float(roc_auc_score(y, p))
    if len(y):
        out["pair_brier"] = float(brier_score_loss(y, np.clip(p, 0, 1)))
    return out


def rank_metrics(df: pd.DataFrame, score_col: str) -> dict:
    rows = []
    for event_key, g in df.groupby("event_key", sort=False):
        if int(g["is_positive"].sum()) == 0:
            continue
        gg = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pos_idx = np.flatnonzero(gg["is_positive"].to_numpy(int) == 1)
        if len(pos_idx) == 0:
            continue
        rank = int(pos_idx[0]) + 1
        top1 = bool(gg.loc[0, "is_positive"])
        top3 = bool(gg.iloc[: min(3, len(gg))]["is_positive"].any())
        top5 = bool(gg.iloc[: min(5, len(gg))]["is_positive"].any())
        rec = {
            "event_key": event_key,
            "rank": rank,
            "top1": float(top1),
            "top3": float(top3),
            "top5": float(top5),
            "n_candidates": int(len(gg)),
        }
        if "abs_tvt_error" in gg.columns:
            rec["top1_abs_tvt_error"] = float(pd.to_numeric(gg.loc[0, "abs_tvt_error"], errors="coerce"))
            rec["best_abs_tvt_error"] = float(pd.to_numeric(gg["abs_tvt_error"], errors="coerce").min())
        rows.append(rec)
    d = pd.DataFrame(rows)
    if len(d) == 0:
        return {
            f"{score_col}_events": 0,
            f"{score_col}_top1": np.nan,
            f"{score_col}_top3": np.nan,
            f"{score_col}_top5": np.nan,
            f"{score_col}_mean_rank": np.nan,
            f"{score_col}_median_rank": np.nan,
            f"{score_col}_top1_abs_tvt_error": np.nan,
        }
    return {
        f"{score_col}_events": int(len(d)),
        f"{score_col}_top1": float(d["top1"].mean()),
        f"{score_col}_top3": float(d["top3"].mean()),
        f"{score_col}_top5": float(d["top5"].mean()),
        f"{score_col}_mean_rank": float(d["rank"].mean()),
        f"{score_col}_median_rank": float(d["rank"].median()),
        f"{score_col}_top1_abs_tvt_error": float(d["top1_abs_tvt_error"].mean()) if "top1_abs_tvt_error" in d.columns else np.nan,
        f"{score_col}_oracle_abs_tvt_error": float(d["best_abs_tvt_error"].mean()) if "best_abs_tvt_error" in d.columns else np.nan,
    }


def run_oof(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    groups = df["well_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    n_splits = min(int(args.folds), len(unique_groups))
    if n_splits < 2:
        raise ValueError("Need at least 2 groups for OOF")

    x_all, feature_cols = build_matrix(df)
    y_all = df["is_positive"].to_numpy(int)
    oof = np.full(len(df), np.nan, dtype=float)
    rows = []
    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(x_all, y_all, groups=groups)):
        model = make_model(args)
        model.fit(x_all.iloc[tr_idx], y_all[tr_idx], sample_weight=balanced_weights(y_all[tr_idx]))
        pred = model.predict_proba(x_all.iloc[va_idx])[:, 1]
        oof[va_idx] = pred
        fold_df = df.iloc[va_idx].copy()
        fold_df["model_prob"] = pred
        row = {"fold": fold, "n_pairs": int(len(va_idx)), "positive_rate": float(y_all[va_idx].mean())}
        row.update(safe_pair_metrics(y_all[va_idx], pred))
        row.update(rank_metrics(fold_df, "model_prob"))
        row.update(rank_metrics(fold_df, "score"))
        rows.append(row)
    pred_df = df.copy()
    pred_df["model_prob"] = oof
    metrics = pd.DataFrame(rows)
    return pred_df, metrics, feature_cols


def aggregate_oof(pred_df: pd.DataFrame, metrics: pd.DataFrame) -> dict:
    y = pred_df["is_positive"].to_numpy(int)
    p = pred_df["model_prob"].to_numpy(float)
    out = {
        "n_pairs": int(len(pred_df)),
        "n_events_with_positive": int(pred_df.loc[pred_df["is_positive"] == 1, "event_key"].nunique()),
        "positive_rate": float(np.mean(y)) if len(y) else np.nan,
    }
    out.update({f"oof_{k}": v for k, v in safe_pair_metrics(y, p).items()})
    out.update(rank_metrics(pred_df, "model_prob"))
    out.update(rank_metrics(pred_df, "score"))
    for col in ["model_prob_top1", "model_prob_top3", "score_top1", "score_top3"]:
        if col in out:
            continue
    out["folds"] = metrics.to_dict(orient="records")
    return out


def train_full_and_score_test(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace) -> pd.DataFrame:
    x_train, _ = build_matrix(train_df, feature_cols)
    y = train_df["is_positive"].to_numpy(int)
    model = make_model(args)
    model.fit(x_train, y, sample_weight=balanced_weights(y))
    x_test, _ = build_matrix(test_df, feature_cols)
    out = test_df.copy()
    out["model_prob"] = model.predict_proba(x_test)[:, 1]
    return out


def feature_importance(pred_df: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace) -> pd.DataFrame:
    if len(pred_df) > args.importance_max_rows:
        sample = pred_df.sample(args.importance_max_rows, random_state=args.seed)
    else:
        sample = pred_df
    x, _ = build_matrix(sample, feature_cols)
    y = sample["is_positive"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return pd.DataFrame()
    model = make_model(args)
    model.fit(x, y, sample_weight=balanced_weights(y))
    imp = permutation_importance(
        model,
        x,
        y,
        scoring="average_precision",
        n_repeats=args.importance_repeats,
        random_state=args.seed,
    )
    return pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_mean": imp.importances_mean,
            "importance_std": imp.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pairs", type=Path, required=True)
    ap.add_argument("--test-pairs", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--learning-rate", type=float, default=0.045)
    ap.add_argument("--max-leaf-nodes", type=int, default=31)
    ap.add_argument("--min-samples-leaf", type=int, default=30)
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--importance-max-rows", type=int, default=60000)
    ap.add_argument("--importance-repeats", type=int, default=3)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="csv")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df = load_pairs(args.train_pairs)
    pred_df, fold_metrics, feature_cols = run_oof(train_df, args)
    summary = aggregate_oof(pred_df, fold_metrics)
    summary["train_pairs"] = str(args.train_pairs)
    summary["n_features"] = int(len(feature_cols))

    write_table(pred_df, args.out_dir / f"oof_pair_predictions.{args.prediction_format}")
    fold_metrics.to_csv(args.out_dir / "oof_fold_metrics.csv", index=False)
    pd.DataFrame({"feature": feature_cols}).to_csv(args.out_dir / "feature_columns.csv", index=False)
    imp = feature_importance(pred_df, feature_cols, args)
    if len(imp):
        imp.to_csv(args.out_dir / "feature_importance_permutation.csv", index=False)

    if args.test_pairs is not None and args.test_pairs.exists():
        test_df = read_table(args.test_pairs)
        if "is_positive" not in test_df.columns:
            test_df["is_positive"] = 0
        else:
            test_df["is_positive"] = as_bool_float(test_df["is_positive"]).astype(int)
        for c in ["in_coarse_band", "type_compatible", "polarity_compatible", "stage_final"]:
            if c in test_df.columns:
                test_df[c] = as_bool_float(test_df[c])
        if "well_id" not in test_df.columns:
            test_df["well_id"] = test_df["case_id"].astype(str)
        test_df["event_key"] = test_df["well_id"].astype(str) + "::" + test_df["h_event_id"].astype(str)
        scored = train_full_and_score_test(train_df, test_df, feature_cols, args)
        write_table(scored, args.out_dir / f"test_scored_pair_candidates.{args.prediction_format}")
        summary["test_pairs"] = str(args.test_pairs)
        summary["n_test_pairs"] = int(len(scored))

    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
