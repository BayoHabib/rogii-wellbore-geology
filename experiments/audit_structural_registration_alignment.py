#!/usr/bin/env python3
"""Audit why structural deformable registration alignment succeeds or fails.

The audit is deliberately numeric-only so it can run on pods without plotting
dependencies.  It measures three things:

1. Whether the target trajectory is inside each stage search radius.
2. Whether the learned correlation field points toward the target offset.
3. Whether encoded GR features score the target path better than the model path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_structural_deformable_registration_real import (  # noqa: E402
    TrainConfig,
    build_case,
    list_npz_paths,
    masked_rmse,
    tensor_array,
    torch_array,
    write_csv,
)
from models.structural_deformable_registration import (  # noqa: E402
    StructuralDeformableRegistration,
    StructuralRegistrationConfig,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: dict, key: str, default: float = float("nan")) -> float:
    try:
        return float(row[key])
    except Exception:
        return default


def finite_rmse(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values * values))) if len(values) else float("nan")


def finite_mae(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(np.abs(values))) if len(values) else float("nan")


def finite_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def finite_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    aa = a[ok] - float(np.mean(a[ok]))
    bb = b[ok] - float(np.mean(b[ok]))
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    if denom <= 1.0e-12:
        return float("nan")
    return float(np.sum(aa * bb) / denom)


def build_model(checkpoint: dict, device: torch.device) -> StructuralDeformableRegistration:
    cfg = checkpoint.get("cfg", {})
    model = StructuralDeformableRegistration(
        StructuralRegistrationConfig(
            h_in=3,
            t_in=3,
            hidden=int(cfg.get("hidden", 48)),
            embedding_dim=int(cfg.get("embedding_dim", 24)),
            stage_hidden=int(cfg.get("stage_hidden", 48)),
            dropout=float(cfg.get("dropout", 0.05)),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def score_path(
    model: StructuralDeformableRegistration,
    horizontal_x: torch.Tensor,
    typewell_x: torch.Tensor,
    tvt_type: torch.Tensor,
    horizontal_z: torch.Tensor,
    trajectory_s: torch.Tensor,
) -> torch.Tensor:
    h_features = model.encoder.encode_horizontal(horizontal_x)
    t_features = model.encoder.encode_typewell(typewell_x)
    return model._alignment_similarity(h_features, t_features, tvt_type, horizontal_z, trajectory_s)


def stage_offset_metrics(
    stage_name: str,
    stage_index: int,
    corr: np.ndarray,
    stage_cfg,
    target_s: np.ndarray,
    pre_s: np.ndarray,
    stage_valid_fraction: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | str | int]:
    offsets = np.linspace(-stage_cfg.radius_s, stage_cfg.radius_s, stage_cfg.n_offsets, dtype=float)
    n_metric_groups = 2 * len(stage_cfg.feature_levels)
    length = corr.shape[0]
    scores = corr.reshape(length, n_metric_groups, stage_cfg.n_offsets).mean(axis=1)
    best_idx = np.argmax(scores, axis=1)
    best_offset = offsets[best_idx]
    needed_offset = target_s - pre_s
    closest_idx = np.argmin(np.abs(offsets[None, :] - needed_offset[:, None]), axis=1)
    oracle_offset = offsets[closest_idx]
    best_score = scores[np.arange(length), best_idx]
    oracle_score = scores[np.arange(length), closest_idx]

    ok = mask.astype(bool) & np.isfinite(needed_offset) & np.isfinite(best_offset)
    active = ok & (np.abs(needed_offset) > 1.0)
    inside = ok & (np.abs(needed_offset) <= stage_cfg.radius_s)
    sign_ok = np.sign(best_offset[active]) == np.sign(needed_offset[active])
    return {
        "stage": stage_name,
        "stage_index": stage_index,
        "radius_s": float(stage_cfg.radius_s),
        "n_offsets": int(stage_cfg.n_offsets),
        "inside_radius_frac": float(inside.sum() / max(ok.sum(), 1)),
        "needed_offset_mae": finite_mae(needed_offset[ok]),
        "needed_offset_rmse": finite_rmse(needed_offset[ok]),
        "best_offset_mae_vs_needed": finite_mae(best_offset[ok] - needed_offset[ok]),
        "oracle_offset_mae_vs_needed": finite_mae(oracle_offset[ok] - needed_offset[ok]),
        "best_offset_corr_needed": finite_corr(best_offset[ok], needed_offset[ok]),
        "direction_accuracy": float(sign_ok.mean()) if active.sum() else float("nan"),
        "best_score_minus_oracle_mean": finite_mean(best_score[ok] - oracle_score[ok]),
        "valid_fraction_mean": finite_mean(stage_valid_fraction[ok]),
        "best_abs_offset_mean": finite_mean(np.abs(best_offset[ok])),
        "needed_abs_offset_mean": finite_mean(np.abs(needed_offset[ok])),
    }


@torch.no_grad()
def audit_case(
    model: StructuralDeformableRegistration,
    case: dict,
    metric_row: dict,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    batch = {
        "horizontal_x": torch_array(case["horizontal_x"]).unsqueeze(0).to(device),
        "typewell_x": torch_array(case["typewell_x"]).unsqueeze(0).to(device),
        "horizontal_md": torch_array(case["horizontal_md"]).unsqueeze(0).to(device),
        "horizontal_z": torch_array(case["horizontal_z"]).unsqueeze(0).to(device),
        "tvt_type": torch_array(case["tvt_type"]).unsqueeze(0).to(device),
        "geometry_s": torch_array(case["geometry_s"]).unsqueeze(0).to(device),
    }
    out = model(
        batch["horizontal_x"],
        batch["typewell_x"],
        batch["horizontal_md"],
        batch["horizontal_z"],
        batch["tvt_type"],
        batch["geometry_s"],
        return_stage_correlations=True,
    )

    pred = tensor_array(out["final_tvt"])[0]
    final_s = tensor_array(out["final_s"])[0]
    stage_s = tensor_array(out["stage_s"])[0]
    stage_valid = tensor_array(out["stage_valid_fraction"])[0]
    target_tvt = np.asarray(case["target_tvt"], dtype=float)
    z = np.asarray(case["horizontal_z"], dtype=float)
    target_s = target_tvt + z
    geometry_s = np.asarray(case["geometry_s"], dtype=float)
    hold_s = np.asarray(case["hold_tvt"], dtype=float) + z
    mask = np.asarray(case["target_mask"], dtype=bool)

    target_sim = tensor_array(
        score_path(model, batch["horizontal_x"], batch["typewell_x"], batch["tvt_type"], batch["horizontal_z"], torch_array(target_s).unsqueeze(0).to(device))
    )[0]
    geom_sim = tensor_array(
        score_path(model, batch["horizontal_x"], batch["typewell_x"], batch["tvt_type"], batch["horizontal_z"], batch["geometry_s"])
    )[0]
    hold_sim = tensor_array(
        score_path(model, batch["horizontal_x"], batch["typewell_x"], batch["tvt_type"], batch["horizontal_z"], torch_array(hold_s).unsqueeze(0).to(device))
    )[0]
    model_sim = tensor_array(out["final_alignment_similarity"])[0]

    row = {
        "well": case["well"],
        "rmse_hold": f(metric_row, "rmse_hold"),
        "rmse_geometry": f(metric_row, "rmse_geometry"),
        "rmse_model": f(metric_row, "rmse_model"),
        "gain_vs_hold": f(metric_row, "rmse_hold") - f(metric_row, "rmse_model"),
        "gain_vs_geometry": f(metric_row, "rmse_geometry") - f(metric_row, "rmse_model"),
        "model_error_mae": finite_mae((pred - target_tvt)[mask]),
        "model_error_bias": finite_mean((pred - target_tvt)[mask]),
        "model_error_abs_p90": float(np.nanpercentile(np.abs((pred - target_tvt)[mask]), 90)),
        "final_s_mae": finite_mae((final_s - target_s)[mask]),
        "target_similarity_mean": finite_mean(target_sim[mask]),
        "model_similarity_mean": finite_mean(model_sim[mask]),
        "geometry_similarity_mean": finite_mean(geom_sim[mask]),
        "hold_similarity_mean": finite_mean(hold_sim[mask]),
        "target_minus_model_similarity": finite_mean((target_sim - model_sim)[mask]),
        "target_minus_geometry_similarity": finite_mean((target_sim - geom_sim)[mask]),
        "model_better_than_hold": int(f(metric_row, "rmse_model") < f(metric_row, "rmse_hold")),
        "model_better_than_geometry": int(f(metric_row, "rmse_model") < f(metric_row, "rmse_geometry")),
    }

    pre_stage_s = [geometry_s]
    for i in range(stage_s.shape[0] - 1):
        pre_stage_s.append(stage_s[i])

    stage_rows = []
    correlations = out["stage_correlations"]
    for i, stage_cfg in enumerate(model.cfg.stages):
        corr = tensor_array(correlations[stage_cfg.name])[0]
        rec = stage_offset_metrics(
            stage_name=stage_cfg.name,
            stage_index=i,
            corr=corr,
            stage_cfg=stage_cfg,
            target_s=target_s,
            pre_s=pre_stage_s[i],
            stage_valid_fraction=stage_valid[i],
            mask=mask,
        )
        rec["well"] = case["well"]
        rec["rmse_model"] = row["rmse_model"]
        rec["gain_vs_hold"] = row["gain_vs_hold"]
        rec["gain_vs_geometry"] = row["gain_vs_geometry"]
        stage_rows.append(rec)
    return row, stage_rows


def summarize(rows: list[dict], stage_rows: list[dict]) -> dict:
    def mean_key(items: list[dict], key: str) -> float:
        return finite_mean(np.asarray([float(x[key]) for x in items], dtype=float))

    summary = {
        "n_wells": len(rows),
        "beats_hold": int(sum(int(r["model_better_than_hold"]) for r in rows)),
        "beats_geometry": int(sum(int(r["model_better_than_geometry"]) for r in rows)),
        "rmse_model_mean": mean_key(rows, "rmse_model"),
        "rmse_hold_mean": mean_key(rows, "rmse_hold"),
        "rmse_geometry_mean": mean_key(rows, "rmse_geometry"),
        "target_minus_model_similarity_mean": mean_key(rows, "target_minus_model_similarity"),
        "target_minus_geometry_similarity_mean": mean_key(rows, "target_minus_geometry_similarity"),
        "stage_summary": {},
    }
    for stage in sorted({r["stage"] for r in stage_rows}):
        part = [r for r in stage_rows if r["stage"] == stage]
        summary["stage_summary"][stage] = {
            "inside_radius_frac_mean": mean_key(part, "inside_radius_frac"),
            "best_offset_mae_vs_needed_mean": mean_key(part, "best_offset_mae_vs_needed"),
            "oracle_offset_mae_vs_needed_mean": mean_key(part, "oracle_offset_mae_vs_needed"),
            "best_offset_corr_needed_mean": mean_key(part, "best_offset_corr_needed"),
            "direction_accuracy_mean": mean_key(part, "direction_accuracy"),
            "best_score_minus_oracle_mean": mean_key(part, "best_score_minus_oracle_mean"),
            "valid_fraction_mean": mean_key(part, "valid_fraction_mean"),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/structural_deformable_registration_real")
    parser.add_argument("--data-root", default="data/npz/rogii")
    parser.add_argument("--out-dir", default="outputs/structural_deformable_registration_real/alignment_audit")
    parser.add_argument("--top-failures", type=int, default=0, help="Audit only the worst model wells when >0.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    model = build_model(checkpoint, device)
    train_cfg = TrainConfig(**{**checkpoint.get("cfg", {}), "data_root": args.data_root})

    metric_rows = read_csv(run_dir / "val_well_metrics_best.csv")
    if args.top_failures > 0:
        metric_rows = sorted(metric_rows, key=lambda r: f(r, "rmse_model"), reverse=True)[: args.top_failures]

    path_by_well = {p.stem: p for p in list_npz_paths(Path(args.data_root), train_cfg.split, 0, train_cfg.seed)}
    case_rows: list[dict] = []
    stage_rows: list[dict] = []
    for rank, metric_row in enumerate(metric_rows, 1):
        path = path_by_well.get(metric_row["well"])
        if path is None:
            continue
        case = build_case(path, train_cfg)
        if case is None:
            continue
        case_row, case_stage_rows = audit_case(model, case, metric_row, device)
        case_row["rank"] = rank
        case_rows.append(case_row)
        stage_rows.extend(case_stage_rows)
        print(
            json.dumps(
                {
                    "rank": rank,
                    "well": case_row["well"],
                    "rmse_model": case_row["rmse_model"],
                    "gain_vs_hold": case_row["gain_vs_hold"],
                    "target_minus_model_similarity": case_row["target_minus_model_similarity"],
                }
            ),
            flush=True,
        )

    write_csv(out_dir / "per_well_alignment.csv", case_rows)
    write_csv(out_dir / "per_stage_alignment.csv", stage_rows)
    summary = summarize(case_rows, stage_rows)
    summary["config"] = {"run_dir": str(run_dir), "data_root": args.data_root, "device": str(device)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
