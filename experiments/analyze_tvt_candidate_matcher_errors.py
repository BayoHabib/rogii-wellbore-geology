#!/usr/bin/env python3
"""Audit errors made by the local TVT candidate matcher.

The matcher is expected to solve a narrower problem than full trajectory
decoding: rank a true Typewell candidate above near, anchor, and hard GR
negative candidates.  This audit identifies where it still fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_tvt_candidate_matcher import (  # noqa: E402
    CFG,
    TYPE_ANCHOR,
    TYPE_FAR_NEG,
    TYPE_HARD_GR_NEG,
    TYPE_ANCHOR_NEAR,
    TYPE_NAMES,
    TYPE_NEAR_NEG,
    TYPE_POSITIVE,
    TVTCandidateMatcher,
    candidate_scalar_features,
    load_dataset,
    metric_key,
    parse_float_list,
    robust_row_standardize,
)


TYPE_COLORS = {
    TYPE_POSITIVE: "#2ca02c",
    TYPE_NEAR_NEG: "#ff7f0e",
    TYPE_HARD_GR_NEG: "#d62728",
    TYPE_FAR_NEG: "#9467bd",
    TYPE_ANCHOR: "#1f77b4",
    TYPE_ANCHOR_NEAR: "#17becf",
}


def standardize_with(mean: np.ndarray, std: np.ndarray, x: np.ndarray) -> np.ndarray:
    std = std.copy()
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    y = (x - mean) / std
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_model(run_dir: Path, device: torch.device) -> tuple[TVTCandidateMatcher, dict]:
    ckpt = torch.load(run_dir / "best_candidate_matcher.pt", map_location=device, weights_only=False)
    cfg = CFG(**ckpt["cfg"])
    model = TVTCandidateMatcher(
        trajectory_dim=int(np.asarray(ckpt["trajectory_mean"]).shape[-1]),
        scalar_dim=int(np.asarray(ckpt["scalar_mean"]).shape[-1]),
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        dropout=cfg.dropout,
        score_raw_residual=cfg.score_raw_residual,
        raw_temperature=cfg.raw_temperature,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def prepare_arrays(dataset_dir: Path, ckpt: dict) -> dict[str, np.ndarray]:
    data = load_dataset(dataset_dir)
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    scalar = candidate_scalar_features(data)
    data["trajectory"] = standardize_with(
        np.asarray(ckpt["trajectory_mean"], dtype=np.float32),
        np.asarray(ckpt["trajectory_std"], dtype=np.float32),
        data["trajectory"].astype(np.float32),
    )
    data["candidate_scalar"] = standardize_with(
        np.asarray(ckpt["scalar_mean"], dtype=np.float32),
        np.asarray(ckpt["scalar_std"], dtype=np.float32),
        scalar,
    )
    return data


@torch.no_grad()
def score_indices(
    model: TVTCandidateMatcher,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    scores = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        q = torch.from_numpy(data["query_gr"][idx].astype(np.float32)).to(device)
        c = torch.from_numpy(data["candidate_gr"][idx].astype(np.float32)).to(device)
        tr = torch.from_numpy(data["trajectory"][idx].astype(np.float32)).to(device)
        sc = torch.from_numpy(data["candidate_scalar"][idx].astype(np.float32)).to(device)
        raw = torch.from_numpy(data["raw_gr_similarity"][idx].astype(np.float32)).to(device)
        out = model(q, c, tr, sc, raw)
        scores.append(out.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(scores, axis=0)


def make_candidate_table(data: dict[str, np.ndarray], indices: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    rows = []
    n, k = scores.shape
    true = data["true_tvt"][indices].astype(np.float32)
    anchor = data["anchor_tvt"][indices].astype(np.float32)
    cand = data["candidate_tvt"][indices].astype(np.float32)
    ctype = data["candidate_type"][indices].astype(np.int16)
    raw = data["raw_gr_similarity"][indices].astype(np.float32)
    prob = torch.softmax(torch.from_numpy(scores), dim=1).numpy()
    rank = np.argsort(np.argsort(-scores, axis=1), axis=1) + 1
    for j in range(k):
        rows.append(
            pd.DataFrame(
                {
                    "dataset_index": indices,
                    "candidate": j,
                    "well_id": data["well_id"][indices].astype(str),
                    "md": data["md"][indices].astype(np.float32),
                    "candidate_tvt": cand[:, j],
                    "true_tvt": true,
                    "anchor_tvt": anchor,
                    "error_ft": np.abs(cand[:, j] - true),
                    "delta_anchor_ft": cand[:, j] - anchor,
                    "candidate_type": ctype[:, j],
                    "candidate_type_name": [TYPE_NAMES.get(int(x), str(int(x))) for x in ctype[:, j]],
                    "score": scores[:, j],
                    "prob": prob[:, j],
                    "rank": rank[:, j],
                    "raw_gr_similarity": raw[:, j],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    total = np.sum(w)
    if not np.isfinite(total) or total <= 0:
        return float(v[len(v) // 2])
    cdf = np.cumsum(w) / total
    return float(v[np.searchsorted(cdf, 0.5, side="left")])


def expected_rows(candidate_df: pd.DataFrame, temperatures: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for dataset_index, group in candidate_df.groupby("dataset_index", sort=False):
        scores = group["score"].to_numpy(np.float64)
        tvt = group["candidate_tvt"].to_numpy(np.float64)
        true_tvt = float(group["true_tvt"].iloc[0])
        row: dict[str, float | int] = {"dataset_index": int(dataset_index)}
        for temp in temperatures:
            scaled = scores / max(float(temp), 1e-6)
            scaled = scaled - np.max(scaled)
            prob = np.exp(scaled)
            prob = prob / max(float(np.sum(prob)), 1e-12)
            expected_tvt = float(np.sum(prob * tvt))
            median_tvt = weighted_median(tvt, prob)
            std_tvt = float(np.sqrt(max(float(np.sum(prob * (tvt - expected_tvt) ** 2)), 0.0)))
            row[metric_key("expected_tvt", temp)] = expected_tvt
            row[metric_key("expected_error_ft", temp)] = abs(expected_tvt - true_tvt)
            row[metric_key("expected_std_ft", temp)] = std_tvt
            row[metric_key("weighted_median_tvt", temp)] = median_tvt
            row[metric_key("weighted_median_error_ft", temp)] = abs(median_tvt - true_tvt)
        rows.append(row)
    return pd.DataFrame(rows)


def make_query_table(candidate_df: pd.DataFrame, expected_temperatures: tuple[float, ...]) -> pd.DataFrame:
    pred = candidate_df.sort_values(["dataset_index", "score"], ascending=[True, False]).groupby("dataset_index").head(1)
    oracle = candidate_df.sort_values(["dataset_index", "error_ft"], ascending=[True, True]).groupby("dataset_index").head(1)
    raw = (
        candidate_df.sort_values(["dataset_index", "raw_gr_similarity"], ascending=[True, False])
        .groupby("dataset_index")
        .head(1)
    )
    pos = candidate_df[candidate_df["candidate_type"] == TYPE_POSITIVE].copy()
    pos = pos.sort_values(["dataset_index", "error_ft"]).groupby("dataset_index").head(1)
    out = pred[
        [
            "dataset_index",
            "well_id",
            "md",
            "candidate",
            "candidate_tvt",
            "true_tvt",
            "anchor_tvt",
            "error_ft",
            "candidate_type",
            "candidate_type_name",
            "score",
            "prob",
            "delta_anchor_ft",
        ]
    ].rename(
        columns={
            "candidate": "pred_candidate",
            "candidate_tvt": "pred_tvt",
            "error_ft": "pred_error_ft",
            "candidate_type": "pred_type",
            "candidate_type_name": "pred_type_name",
            "score": "pred_score",
            "prob": "pred_prob",
            "delta_anchor_ft": "pred_delta_anchor_ft",
        }
    )
    out = out.merge(
        oracle[["dataset_index", "candidate", "candidate_tvt", "error_ft", "candidate_type_name"]].rename(
            columns={
                "candidate": "oracle_candidate",
                "candidate_tvt": "oracle_tvt",
                "error_ft": "oracle_error_ft",
                "candidate_type_name": "oracle_type_name",
            }
        ),
        on="dataset_index",
        how="left",
    )
    out = out.merge(
        raw[["dataset_index", "candidate", "candidate_tvt", "error_ft"]].rename(
            columns={"candidate": "raw_candidate", "candidate_tvt": "raw_tvt", "error_ft": "raw_error_ft"}
        ),
        on="dataset_index",
        how="left",
    )
    out = out.merge(
        pos[["dataset_index", "candidate", "candidate_tvt", "error_ft", "score", "prob", "rank"]].rename(
            columns={
                "candidate": "pos_candidate",
                "candidate_tvt": "pos_tvt",
                "error_ft": "pos_error_ft",
                "score": "pos_score",
                "prob": "pos_prob",
                "rank": "pos_rank",
            }
        ),
        on="dataset_index",
        how="left",
    )
    out["score_gap_pred_pos"] = out["pred_score"] - out["pos_score"]
    out["pred_minus_oracle_ft"] = out["pred_error_ft"] - out["oracle_error_ft"]
    if expected_temperatures:
        out = out.merge(expected_rows(candidate_df, expected_temperatures), on="dataset_index", how="left")
    return out


def summarize(
    query_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    out_dir: Path,
    expected_temperatures: tuple[float, ...],
) -> dict:
    summary = {
        "n_queries": int(len(query_df)),
        "pred_rmse": float(np.sqrt(np.mean(np.square(query_df["pred_error_ft"])))),
        "pred_mae": float(query_df["pred_error_ft"].mean()),
        "pred_median_abs": float(query_df["pred_error_ft"].median()),
        "raw_rmse": float(np.sqrt(np.mean(np.square(query_df["raw_error_ft"])))),
        "oracle_rmse": float(np.sqrt(np.mean(np.square(query_df["oracle_error_ft"])))),
        "pos_rank_mean": float(query_df["pos_rank"].mean()),
        "pos_rank_median": float(query_df["pos_rank"].median()),
    }
    expected_summary = []
    for temp in expected_temperatures:
        exp_col = metric_key("expected_error_ft", temp)
        med_col = metric_key("weighted_median_error_ft", temp)
        std_col = metric_key("expected_std_ft", temp)
        exp_err = query_df[exp_col].to_numpy(np.float32)
        med_err = query_df[med_col].to_numpy(np.float32)
        row = {
            "temperature": float(temp),
            "expected_rmse": float(np.sqrt(np.mean(exp_err * exp_err))),
            "expected_mae": float(np.mean(exp_err)),
            "expected_median_abs": float(np.median(exp_err)),
            "expected_hit5": float(np.mean(exp_err <= 5.0)),
            "expected_hit10": float(np.mean(exp_err <= 10.0)),
            "expected_hit20": float(np.mean(exp_err <= 20.0)),
            "weighted_median_rmse": float(np.sqrt(np.mean(med_err * med_err))),
            "weighted_median_mae": float(np.mean(med_err)),
            "weighted_median_abs": float(np.median(med_err)),
            "weighted_median_hit5": float(np.mean(med_err <= 5.0)),
            "weighted_median_hit10": float(np.mean(med_err <= 10.0)),
            "weighted_median_hit20": float(np.mean(med_err <= 20.0)),
            "expected_std_mean": float(query_df[std_col].mean()),
        }
        expected_summary.append(row)
        for key, value in row.items():
            if key != "temperature":
                summary[metric_key(key, temp)] = value
    pd.DataFrame(expected_summary).to_csv(out_dir / "summary_expected_tvt.csv", index=False)
    summary["expected_tvt"] = expected_summary
    by_type = (
        query_df.groupby("pred_type_name")
        .agg(
            n=("dataset_index", "size"),
            pred_rmse=("pred_error_ft", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            pred_mae=("pred_error_ft", "mean"),
            median_abs=("pred_error_ft", "median"),
            pos_rank=("pos_rank", "mean"),
            score_gap_pred_pos=("score_gap_pred_pos", "mean"),
        )
        .reset_index()
    )
    by_type["frac"] = by_type["n"] / max(len(query_df), 1)
    by_type.to_csv(out_dir / "summary_by_pred_type.csv", index=False)

    rank_by_type = (
        candidate_df.pivot_table(index="candidate_type_name", columns="rank", values="dataset_index", aggfunc="count")
        .fillna(0)
        .astype(int)
    )
    rank_by_type.to_csv(out_dir / "rank_histogram_by_candidate_type.csv")

    summary["by_pred_type"] = by_type.to_dict(orient="records")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def select_examples(query_df: pd.DataFrame, per_category: int) -> dict[str, pd.DataFrame]:
    q = query_df.copy()
    wrong = q["pred_error_ft"] > q["oracle_error_ft"] + 1.0
    return {
        "positive_wins": q[q["pred_type"] == TYPE_POSITIVE].nsmallest(per_category, "pred_error_ft"),
        "anchor_wrong": q[(q["pred_type"] == TYPE_ANCHOR) & wrong].nlargest(per_category, "pred_minus_oracle_ft"),
        "near_wrong": q[(q["pred_type"] == TYPE_NEAR_NEG) & wrong].nlargest(per_category, "pred_minus_oracle_ft"),
        "hard_wrong": q[q["pred_type"].isin([TYPE_HARD_GR_NEG, TYPE_FAR_NEG])].nlargest(per_category, "pred_error_ft"),
        "high_conf_wrong": q[(q["pred_prob"] > 0.65) & (q["pred_error_ft"] > 10.0)].nlargest(
            per_category, "pred_prob"
        ),
    }


def plot_example(
    data: dict[str, np.ndarray],
    candidate_df: pd.DataFrame,
    dataset_index: int,
    out_path: Path,
) -> None:
    cdf = candidate_df[candidate_df["dataset_index"] == dataset_index].sort_values("candidate")
    idx = int(dataset_index)
    q = data["query_gr"][idx]
    cand_gr = data["candidate_gr"][idx]
    pred = int(cdf.sort_values("score", ascending=False).iloc[0]["candidate"])
    pos_rows = cdf[cdf["candidate_type"] == TYPE_POSITIVE]
    pos = int(pos_rows.sort_values("error_ft").iloc[0]["candidate"]) if len(pos_rows) else pred
    anchor_rows = cdf[cdf["candidate_type"] == TYPE_ANCHOR]
    anchor = int(anchor_rows.iloc[0]["candidate"]) if len(anchor_rows) else pred
    near_rows = cdf[cdf["candidate_type"] == TYPE_NEAR_NEG].sort_values("score", ascending=False)
    near = int(near_rows.iloc[0]["candidate"]) if len(near_rows) else pred
    show = []
    for x in [pos, pred, anchor, near]:
        if x not in show:
            show.append(x)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    xq = np.arange(len(q))
    ax[0, 0].plot(xq, q, color="black", lw=2)
    ax[0, 0].set_title("Query GR_h window")
    ax[0, 0].grid(alpha=0.2)

    for c in show:
        row = cdf[cdf["candidate"] == c].iloc[0]
        name = TYPE_NAMES.get(int(row["candidate_type"]), str(row["candidate_type"]))
        suffix = []
        if c == pred:
            suffix.append("pred")
        if c == pos:
            suffix.append("pos")
        if c == anchor:
            suffix.append("anchor")
        label = (
            f"c{c} {name} {'/'.join(suffix)} "
            f"err={row['error_ft']:.1f} score={row['score']:.2f}"
        )
        ax[0, 1].plot(xq, cand_gr[c], lw=1.7, label=label, color=TYPE_COLORS.get(int(row["candidate_type"]), None))
    ax[0, 1].set_title("Selected candidate GR_type windows")
    ax[0, 1].grid(alpha=0.2)
    ax[0, 1].legend(fontsize=8)

    colors = [TYPE_COLORS.get(int(t), "#666666") for t in cdf["candidate_type"]]
    ax[1, 0].bar(cdf["candidate"], cdf["score"], color=colors)
    ax[1, 0].set_title("Model score by candidate")
    ax[1, 0].set_xlabel("candidate")
    ax[1, 0].grid(axis="y", alpha=0.2)

    ax[1, 1].scatter(cdf["candidate_tvt"], cdf["score"], c=colors, s=80)
    true_tvt = float(cdf["true_tvt"].iloc[0])
    anchor_tvt = float(cdf["anchor_tvt"].iloc[0])
    ax[1, 1].axvline(true_tvt, color="green", lw=2, label="true")
    ax[1, 1].axvline(anchor_tvt, color="blue", lw=2, linestyle="--", label="anchor")
    for _, row in cdf.iterrows():
        ax[1, 1].annotate(str(int(row["candidate"])), (row["candidate_tvt"], row["score"]), fontsize=8)
    ax[1, 1].set_title("Score vs TVT candidate")
    ax[1, 1].set_xlabel("TVT")
    ax[1, 1].grid(alpha=0.2)
    ax[1, 1].legend(fontsize=8)

    well = str(cdf["well_id"].iloc[0])
    md = float(cdf["md"].iloc[0])
    err = float(cdf.sort_values("score", ascending=False).iloc[0]["error_ft"])
    fig.suptitle(f"{well} idx={dataset_index} MD={md:.1f} pred_err={err:.1f} ft")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(summary: dict, out_dir: Path, examples: dict[str, pd.DataFrame]) -> None:
    lines = [
        "# TVT Candidate Matcher Error Audit",
        "",
        f"- queries: {summary['n_queries']}",
        f"- pred RMSE: {summary['pred_rmse']:.4f} ft",
        f"- pred MAE: {summary['pred_mae']:.4f} ft",
        f"- pred median abs: {summary['pred_median_abs']:.4f} ft",
        f"- raw GR RMSE: {summary['raw_rmse']:.4f} ft",
        f"- oracle candidate RMSE: {summary['oracle_rmse']:.4f} ft",
        f"- positive rank median: {summary['pos_rank_median']:.2f}",
        "",
        "## Expected TVT",
        "",
    ]
    for row in summary.get("expected_tvt", []):
        lines.append(
            f"- temp={row['temperature']:g}: expected rmse={row['expected_rmse']:.3f}, "
            f"median={row['expected_median_abs']:.3f}; weighted median rmse={row['weighted_median_rmse']:.3f}, "
            f"median={row['weighted_median_abs']:.3f}; std={row['expected_std_mean']:.3f}"
        )
    lines.extend(
        [
            "",
        "## By Predicted Type",
        "",
        ]
    )
    for row in summary["by_pred_type"]:
        lines.append(
            f"- {row['pred_type_name']}: n={int(row['n'])}, frac={row['frac']:.3f}, "
            f"rmse={row['pred_rmse']:.3f}, median={row['median_abs']:.3f}"
        )
    lines.extend(["", "## Example Figures", ""])
    for name, df in examples.items():
        lines.append(f"- {name}: {len(df)} examples in `examples/{name}/`")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path("outputs/tvt_matching_candidate_dataset_full"))
    p.add_argument("--run-dir", type=Path, default=Path("outputs/tvt_candidate_matcher_v1"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_candidate_matcher_v1_error_audit"))
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--examples-per-category", type=int, default=8)
    p.add_argument("--expected-temperatures", default="0.5,1.0,2.0")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, ckpt = load_model(args.run_dir, device)
    data = prepare_arrays(args.dataset_dir, ckpt)
    val_pred = pd.read_csv(args.run_dir / "val_predictions.csv")
    indices = val_pred["dataset_index"].to_numpy(np.int64)
    scores = score_indices(model, data, indices, device, args.batch_size)
    candidate_df = make_candidate_table(data, indices, scores)
    expected_temperatures = parse_float_list(args.expected_temperatures)
    query_df = make_query_table(candidate_df, expected_temperatures)
    candidate_df.to_csv(args.out_dir / "candidate_scores_val.csv", index=False)
    query_df.to_csv(args.out_dir / "query_error_table.csv", index=False)
    summary = summarize(query_df, candidate_df, args.out_dir, expected_temperatures)

    examples = select_examples(query_df, int(args.examples_per_category))
    root = args.out_dir / "examples"
    for name, df in examples.items():
        ex_dir = root / name
        ex_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(ex_dir / "selected_examples.csv", index=False)
        for r, (_, row) in enumerate(df.iterrows()):
            plot_example(data, candidate_df, int(row["dataset_index"]), ex_dir / f"{r:02d}_{int(row['dataset_index'])}.png")

    write_report(summary, args.out_dir, examples)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
