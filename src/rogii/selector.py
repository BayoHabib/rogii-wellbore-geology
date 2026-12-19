"""Non-neural candidate selector utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


GROUP_COLS = ["well_id", "cut_frac", "row_index"]


def add_selector_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """Build inference-safe pairwise features for candidate selection.

    Input rows are `(well_id, cut_frac, row_index, candidate)` candidate
    predictions. The function does not use `TVT_true` except to keep targets
    already present in the input table.
    """

    df = long_df.copy()
    df = df.sort_values(["well_id", "cut_frac", "candidate", "MD", "row_index"]).reset_index(drop=True)

    anchor = (
        df[df["candidate"] == "anchor_const"][GROUP_COLS + ["TVT_pred"]]
        .rename(columns={"TVT_pred": "anchor_const_pred"})
        .drop_duplicates(GROUP_COLS)
    )
    df = df.merge(anchor, on=GROUP_COLS, how="left")
    if df["anchor_const_pred"].isna().any():
        df["anchor_const_pred"] = df.groupby(["well_id", "cut_frac"])["TVT_pred"].transform("median")

    md0 = df.groupby(["well_id", "cut_frac"])["MD"].transform("min")
    md1 = df.groupby(["well_id", "cut_frac"])["MD"].transform("max")
    span = (md1 - md0).replace(0, np.nan)
    df["distance_from_start"] = df["MD"] - md0
    df["md_norm"] = df["distance_from_start"] / span

    df["candidate_minus_anchor"] = df["TVT_pred"] - df["anchor_const_pred"]
    df["abs_candidate_minus_anchor"] = df["candidate_minus_anchor"].abs()

    grp = df.groupby(["well_id", "cut_frac", "candidate"], sort=False)
    for lag in (1, 5, 25):
        prev = grp["TVT_pred"].shift(lag)
        prev_md = grp["MD"].shift(lag)
        slope = (df["TVT_pred"] - prev) / (df["MD"] - prev_md).replace(0, np.nan)
        df[f"candidate_slope_{lag}"] = slope.fillna(0.0)
        df[f"abs_candidate_slope_{lag}"] = df[f"candidate_slope_{lag}"].abs()

    # Metadata numeric fields; anchors have NaNs, which we encode as sentinel.
    for col in ["radius", "sigma_geo", "max_step", "transition_penalty", "gr_weight"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1.0)

    df["is_anchor"] = (df["source"] == "anchor").astype(float)
    df["is_viterbi"] = (df["source"] == "viterbi").astype(float)
    df["is_pointwise"] = (df["source"] == "pointwise").astype(float)

    # Stable categorical codes are intentionally derived from candidate names,
    # not well ids. One-hot encoding happens in the runner to keep train/valid
    # columns aligned.
    for col in ["candidate", "source", "anchor_name"]:
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown").astype(str)

    return df


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature columns."""

    numeric = [
        "TVT_pred",
        "anchor_const_pred",
        "candidate_minus_anchor",
        "abs_candidate_minus_anchor",
        "MD",
        "distance_from_start",
        "md_norm",
        "candidate_slope_1",
        "abs_candidate_slope_1",
        "candidate_slope_5",
        "abs_candidate_slope_5",
        "candidate_slope_25",
        "abs_candidate_slope_25",
        "radius",
        "sigma_geo",
        "max_step",
        "transition_penalty",
        "gr_weight",
        "is_anchor",
        "is_viterbi",
        "is_pointwise",
    ]
    categorical = ["candidate", "source", "anchor_name"]
    numeric = [c for c in numeric if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]
    return numeric, categorical


def make_design_matrix(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """One-hot encode categorical fields with train/valid alignment."""

    numeric, categorical = feature_columns(train_df)
    train_x = train_df[numeric].copy()
    valid_x = valid_df[numeric].copy()
    for c in numeric:
        train_x[c] = pd.to_numeric(train_x[c], errors="coerce").fillna(0.0)
        valid_x[c] = pd.to_numeric(valid_x[c], errors="coerce").fillna(0.0)

    if categorical:
        all_cat = pd.concat([train_df[categorical], valid_df[categorical]], axis=0, ignore_index=True)
        encoded = pd.get_dummies(all_cat, columns=categorical, dummy_na=False, dtype=float)
        train_cat = encoded.iloc[: len(train_df)].reset_index(drop=True)
        valid_cat = encoded.iloc[len(train_df) :].reset_index(drop=True)
        train_x = pd.concat([train_x.reset_index(drop=True), train_cat], axis=1)
        valid_x = pd.concat([valid_x.reset_index(drop=True), valid_cat], axis=1)

    cols = train_x.columns.tolist()
    return train_x, valid_x, cols


def select_lowest_predicted_error(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Select one candidate per row by minimum predicted error."""

    idx = df.groupby(GROUP_COLS, sort=False)[pred_col].idxmin()
    return df.loc[idx].copy()

