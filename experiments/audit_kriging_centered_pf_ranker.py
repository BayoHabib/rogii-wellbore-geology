#!/usr/bin/env python3
"""Score PF-guided corrections around an OOF structural-kriging trajectory."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for location in (ROOT, ROOT / "experiments"):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory  # noqa: E402
from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    build_global_curve_bank,
    collate_global_curve_banks,
    select_diverse_curve_indices,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--kriging-config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--directions", type=int, default=21)
    parser.add_argument("--alphas", type=float, nargs="+", default=(0.25, 0.50, 0.75))
    return parser.parse_args()


def _pooled(rows: list[dict[str, float | str]], key: str) -> float:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return float(np.sqrt(np.mean(values**2)))


def _kriging_config(path: Path) -> AuditConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    return AuditConfig(**{key: value for key, value in payload.items() if key in fields})


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation", shuffle_candidates=False, cache_wells=2
    )
    kriging_config = _kriging_config(args.kriging_config)
    rows: list[dict[str, float | str]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        record = dataset.records[index]
        well_id = str(record.get("well_id", Path(record["file"]).stem))
        npz_path = args.npz_root / f"{well_id}.npz"
        with np.load(npz_path, allow_pickle=False) as archive:
            baseline = build_kriging_trajectory(archive, kriging_config)
        if baseline is None:
            continue
        md = sample["md"].float().numpy()
        truth = sample["true_tvt"].float().numpy()
        raw_pf = sample["candidate_tvt"].float().numpy()
        prior = sample.get("candidate_prior_score")
        prior_score = (
            prior.float().numpy() if prior is not None
            else np.linspace(0.0, 1.0, len(raw_pf), dtype=np.float32)
        )
        direction_index = select_diverse_curve_indices(
            raw_pf, np.nan_to_num(prior_score, nan=-1.0e6), min(args.directions, len(raw_pf))
        )
        kriging = np.interp(
            md,
            baseline["md"][baseline["eval_idx"]],
            baseline["tvt_krig"],
            left=float(baseline["anchor_tvt"]),
            right=float(baseline["tvt_krig"][-1]),
        ).astype(np.float32)
        candidates = [kriging]
        for direction in raw_pf[direction_index]:
            for alpha in args.alphas:
                candidates.append(kriging + float(alpha) * (direction - kriging))
        candidate_array = np.asarray(candidates[:64], dtype=np.float32)
        case = load_pf_real_case(npz_path)
        observed = np.interp(md, case["md"], case["gr"])
        centered_sample = build_global_curve_bank(
            md=md,
            observed_gr=observed,
            candidate_tvt=candidate_array,
            typewell_tvt=case["typewell_tvt"],
            typewell_gr=case["typewell_gr"],
            true_tvt=truth,
            max_points=len(md),
        )
        raw_batch = _move(collate_global_curve_banks([sample]), device)
        centered_batch = _move(collate_global_curve_banks([centered_sample]), device)
        with torch.inference_mode():
            raw_output = model(raw_batch)
            centered_output = model(centered_batch)
        raw_selected = int(raw_output["selection_score"][0].argmax())
        centered_selected = int(centered_output["selection_score"][0].argmax())
        raw_error = sample["candidate_error_ft"].float().numpy()
        centered_error = centered_sample["candidate_error_ft"].float().numpy()
        rows.append(
            {
                "well_id": well_id,
                "kriging_rmse_ft": float(np.sqrt(np.mean((kriging - truth) ** 2))),
                "raw_pf_v3_rmse_ft": float(raw_error[raw_selected]),
                "raw_pf_oracle_rmse_ft": float(np.min(raw_error)),
                "krig_pf_v3_rmse_ft": float(centered_error[centered_selected]),
                "krig_pf_oracle_rmse_ft": float(np.min(centered_error)),
                "selected_alpha": float(
                    0.0 if centered_selected == 0
                    else args.alphas[(centered_selected - 1) % len(args.alphas)]
                ),
            }
        )
        if (index + 1) % 10 == 0 or index + 1 == len(dataset):
            print(f"wells [{index + 1}/{len(dataset)}]", flush=True)
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(rows),
        "kriging_rmse_ft": _pooled(rows, "kriging_rmse_ft"),
        "raw_pf_v3_rmse_ft": _pooled(rows, "raw_pf_v3_rmse_ft"),
        "raw_pf_oracle_rmse_ft": _pooled(rows, "raw_pf_oracle_rmse_ft"),
        "krig_pf_v3_rmse_ft": _pooled(rows, "krig_pf_v3_rmse_ft"),
        "krig_pf_oracle_rmse_ft": _pooled(rows, "krig_pf_oracle_rmse_ft"),
        "v3_improved_over_kriging": int(
            sum(float(row["krig_pf_v3_rmse_ft"]) < float(row["kriging_rmse_ft"]) for row in rows)
        ),
        "v3_degraded_from_kriging": int(
            sum(float(row["krig_pf_v3_rmse_ft"]) > float(row["kriging_rmse_ft"]) for row in rows)
        ),
        "selected_kriging_count": int(sum(float(row["selected_alpha"]) == 0.0 for row in rows)),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
