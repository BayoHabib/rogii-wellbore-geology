#!/usr/bin/env python3
"""Visualize how the current global ranker assesses an intact kriging curve."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--kriging-config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=7)
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _kriging_config(path: Path) -> AuditConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    return AuditConfig(**{key: value for key, value in payload.items() if key in fields})


def _smooth(values: np.ndarray, md: np.ndarray, width_ft: float) -> np.ndarray:
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    kernel = max(1, int(round(width_ft / step)) | 1)
    kernel = min(kernel, len(values) if len(values) % 2 else max(len(values) - 1, 1))
    if kernel <= 1:
        return values.copy()
    radius = kernel // 2
    return np.convolve(
        np.pad(values, (radius, radius), mode="edge"),
        np.ones(kernel) / kernel,
        mode="valid",
    )


def _robust_z(values: np.ndarray) -> np.ndarray:
    center = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - center)))
    scale = max(scale, float(np.std(values)), 1.0e-6)
    return (values - center) / scale


def _ncc(left: np.ndarray, right: np.ndarray) -> float:
    left = left - left.mean()
    right = right - right.mean()
    denominator = float(np.sqrt(np.sum(left**2) * np.sum(right**2)))
    return float(np.sum(left * right) / max(denominator, 1.0e-8))


def _plot(record: dict[str, object], path: Path) -> None:
    md = np.asarray(record["md"])
    truth = np.asarray(record["truth"])
    kriging = np.asarray(record["kriging"])
    selected = np.asarray(record["selected"])
    observed = np.asarray(record["observed"])
    projected = np.asarray(record["projected"])
    selected_gr = np.asarray(record["selected_gr"])
    observed_z = np.asarray(record["observed_z"])
    projected_z = np.asarray(record["projected_z"])
    evidence = np.asarray(record["evidence"])
    attention = np.asarray(record["attention"])

    figure, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    axes[0].plot(md, truth, color="#16a34a", lw=1.4, label="TVT vrai (audit)")
    axes[0].plot(md, kriging, color="#dc2626", lw=1.2, label="TVT kriging")
    axes[0].plot(md, selected, color="#2563eb", lw=0.9, alpha=0.75, label="meilleur score neural")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].set_title(
        f"{record['well_id']} | krig rank={record['kriging_rank']}/64 "
        f"p={record['kriging_probability']:.3f} | TVT RMSE={record['kriging_tvt_rmse_ft']:.2f} ft"
    )

    axes[1].plot(md, observed, color="black", lw=0.9, label="GR_h")
    axes[1].plot(md, projected, color="#dc2626", lw=1.0, label="Typewell(TVT_krig)")
    axes[1].plot(md, selected_gr, color="#2563eb", lw=0.8, alpha=0.65, label="Typewell(TVT_best)")
    axes[1].set_ylabel("GR brut")
    axes[1].legend(ncol=3, fontsize=8)

    axes[2].plot(md, observed_z, color="black", lw=0.9, label="GR_h z, lisse 4 ft")
    axes[2].plot(md, projected_z, color="#dc2626", lw=1.0, label="GR_krig z, lisse 4 ft")
    axes[2].fill_between(
        md, 0.0, observed_z - projected_z, color="#f59e0b", alpha=0.25, label="residu"
    )
    axes[2].set_ylabel("GR normalise")
    axes[2].legend(ncol=3, fontsize=8)
    axes[2].set_title(
        f"NCC={record['gr_ncc']:.3f} | RMSE_z={record['gr_rmse_z']:.3f}"
    )

    axes[3].plot(md, evidence, color="#7c3aed", lw=1.0, label="evidence locale du modele")
    axes[3].plot(md, attention, color="#0891b2", lw=1.0, label="attention temporelle")
    axes[3].axhline(0.0, color="0.3", lw=0.5)
    axes[3].set_ylabel("Diagnostic")
    axes[3].set_xlabel("MD (ft)")
    axes[3].legend(ncol=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation", shuffle_candidates=False, cache_wells=2
    )
    kriging_config = _kriging_config(args.kriging_config)
    records: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        metadata = dataset.records[index]
        well_id = str(metadata.get("well_id", Path(metadata["file"]).stem))
        npz_path = args.npz_root / f"{well_id}.npz"
        with np.load(npz_path, allow_pickle=False) as archive:
            baseline = build_kriging_trajectory(archive, kriging_config)
        if baseline is None:
            continue
        case = load_pf_real_case(npz_path)
        md = sample["md"].float().numpy()
        truth = sample["true_tvt"].float().numpy()
        kriging = np.interp(
            md,
            baseline["md"][baseline["eval_idx"]],
            baseline["tvt_krig"],
            left=float(baseline["anchor_tvt"]),
            right=float(baseline["tvt_krig"][-1]),
        ).astype(np.float32)
        raw_pf = sample["candidate_tvt"].float().numpy()
        candidate_tvt = np.concatenate([kriging[None], raw_pf[:63]], axis=0)
        observed = np.interp(md, case["md"], case["gr"]).astype(np.float32)
        rank_sample = build_global_curve_bank(
            md=md,
            observed_gr=observed,
            candidate_tvt=candidate_tvt,
            typewell_tvt=case["typewell_tvt"],
            typewell_gr=case["typewell_gr"],
            true_tvt=truth,
            max_points=len(md),
        )
        batch = _move(collate_global_curve_banks([rank_sample]), device)
        with torch.inference_mode():
            output = model(batch)
        score = output["score"][0].float().cpu().numpy()
        probability = output["probability"][0].float().cpu().numpy()
        selected_index = int(np.argmax(score))
        rank = int(1 + np.sum(score > score[0]))
        projected = np.interp(kriging, case["typewell_tvt"], case["typewell_gr"])
        selected_gr = np.interp(
            candidate_tvt[selected_index], case["typewell_tvt"], case["typewell_gr"]
        )
        observed_z = _robust_z(_smooth(observed, md, args.smooth_ft))
        projected_z = _robust_z(_smooth(projected, md, args.smooth_ft))
        token_md = np.linspace(md[0], md[-1], len(output["local_evidence"][0, 0]))
        evidence = np.interp(
            md, token_md, output["local_evidence"][0, 0].float().cpu().numpy()
        )
        attention = np.interp(
            md, token_md, output["token_attention"][0, 0].float().cpu().numpy()
        )
        attention = attention / max(float(np.max(attention)), 1.0e-8)
        row = {
            "well_id": well_id,
            "kriging_rank": rank,
            "kriging_score": float(score[0]),
            "kriging_probability": float(probability[0]),
            "kriging_tvt_rmse_ft": float(np.sqrt(np.mean((kriging - truth) ** 2))),
            "gr_ncc": _ncc(observed_z, projected_z),
            "gr_rmse_z": float(np.sqrt(np.mean((observed_z - projected_z) ** 2))),
        }
        rows.append(row)
        records.append(
            {
                **row,
                "md": md,
                "truth": truth,
                "kriging": kriging,
                "selected": candidate_tvt[selected_index],
                "observed": observed,
                "projected": projected,
                "selected_gr": selected_gr,
                "observed_z": observed_z,
                "projected_z": projected_z,
                "evidence": evidence,
                "attention": attention,
            }
        )
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    order = np.argsort([float(record["kriging_score"]) for record in records])
    positions = np.linspace(0, len(order) - 1, min(args.examples, len(order))).round().astype(int)
    selected_records = [records[int(order[position])] for position in positions]
    for quantile, record in enumerate(selected_records):
        _plot(record, args.out_dir / f"q{quantile:02d}_{record['well_id']}.png")

    score = np.asarray([float(row["kriging_score"]) for row in rows])
    rank = np.asarray([float(row["kriging_rank"]) for row in rows])
    error = np.asarray([float(row["kriging_tvt_rmse_ft"]) for row in rows])
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(rows),
        "score_vs_tvt_error_correlation": float(np.corrcoef(score, error)[0, 1]),
        "rank_vs_tvt_error_correlation": float(np.corrcoef(rank, error)[0, 1]),
        "gr_ncc_vs_tvt_error_correlation": float(
            np.corrcoef([float(row["gr_ncc"]) for row in rows], error)[0, 1]
        ),
        "median_kriging_rank": float(np.median(rank)),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
