#!/usr/bin/env python3
"""Visualize structural deformable registration cases from a checkpoint."""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_structural_deformable_registration_real import (  # noqa: E402
    TrainConfig,
    build_case,
    list_npz_paths,
    tensor_array,
    torch_array,
)
from models.structural_deformable_registration import (  # noqa: E402
    StructuralDeformableRegistration,
    StructuralRegistrationConfig,
)


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except Exception:
        return float("nan")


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


def run_case(model: StructuralDeformableRegistration, case: dict, device: torch.device) -> dict[str, np.ndarray]:
    batch = {
        "horizontal_x": torch_array(case["horizontal_x"]).unsqueeze(0).to(device),
        "typewell_x": torch_array(case["typewell_x"]).unsqueeze(0).to(device),
        "horizontal_md": torch_array(case["horizontal_md"]).unsqueeze(0).to(device),
        "horizontal_z": torch_array(case["horizontal_z"]).unsqueeze(0).to(device),
        "tvt_type": torch_array(case["tvt_type"]).unsqueeze(0).to(device),
        "geometry_s": torch_array(case["geometry_s"]).unsqueeze(0).to(device),
    }
    with torch.no_grad():
        out = model(
            batch["horizontal_x"],
            batch["typewell_x"],
            batch["horizontal_md"],
            batch["horizontal_z"],
            batch["tvt_type"],
            batch["geometry_s"],
        )
    return {
        "pred": tensor_array(out["final_tvt"])[0],
        "residual_rate": tensor_array(out["residual_rate_s_per_md"])[0],
        "final_rate": tensor_array(out["final_rate_s_per_md"])[0],
        "similarity": tensor_array(out["final_alignment_similarity"])[0],
    }


def plot_case(row: dict, case: dict, pred: dict[str, np.ndarray], out_path: Path) -> None:
    md = np.asarray(case["horizontal_md"], dtype=float)
    target = np.asarray(case["target_tvt"], dtype=float)
    hold = np.asarray(case["hold_tvt"], dtype=float)
    geom = np.asarray(case["geometry_tvt"], dtype=float)
    model = np.asarray(pred["pred"], dtype=float)
    mask = np.asarray(case["target_mask"], dtype=bool)
    x = md - float(md[0])

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    ax = axes[0]
    ax.plot(x, target, color="black", lw=1.8, label="target TVT")
    ax.plot(x, hold, color="#8c8c8c", lw=1.2, ls="--", label="hold/anchor")
    ax.plot(x, geom, color="#2c7fb8", lw=1.2, label="geometry S-Z")
    ax.plot(x, model, color="#d95f02", lw=1.5, label="model")
    ax.set_ylabel("TVT")
    ax.legend(loc="best", ncol=4, fontsize=9)
    ax.set_title(
        f"{row['well']} | model={f(row,'rmse_model'):.2f} hold={f(row,'rmse_hold'):.2f} "
        f"geom={f(row,'rmse_geometry'):.2f} gain_hold={f(row,'rmse_hold')-f(row,'rmse_model'):.2f}"
    )

    ax = axes[1]
    ax.axhline(0.0, color="black", lw=0.8)
    ax.plot(x[mask], (hold - target)[mask], color="#8c8c8c", lw=1.0, ls="--", label="hold-target")
    ax.plot(x[mask], (geom - target)[mask], color="#2c7fb8", lw=1.0, label="geometry-target")
    ax.plot(x[mask], (model - target)[mask], color="#d95f02", lw=1.2, label="model-target")
    ax.set_ylabel("error")
    ax.legend(loc="best", ncol=3, fontsize=9)

    ax = axes[2]
    ax.plot(x, np.asarray(pred["residual_rate"], dtype=float), color="#d95f02", lw=1.2, label="learned residual dS/dMD")
    ax.plot(x, np.asarray(pred["final_rate"], dtype=float), color="#1b9e77", lw=1.0, label="final dS/dMD")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("rate")
    ax.legend(loc="best", ncol=2, fontsize=9)

    ax = axes[3]
    h_gr = np.asarray(case["horizontal_x"][0], dtype=float)
    t_gr = np.asarray(case["typewell_x"][0], dtype=float)
    similarity = np.asarray(pred["similarity"], dtype=float)
    ax.plot(x, h_gr, color="#4d4d4d", lw=0.9, label="horizontal GR z")
    ax.plot(x, similarity, color="#7570b3", lw=1.0, label="alignment similarity")
    ax.set_ylabel("signal")
    ax.set_xlabel("MD offset")
    ax.legend(loc="best", ncol=2, fontsize=9)

    twin = ax.twinx()
    tvt_type = np.asarray(case["tvt_type"], dtype=float)
    pred_tvt = np.clip(model, np.nanmin(tvt_type), np.nanmax(tvt_type))
    t_gr_on_path = np.interp(pred_tvt, tvt_type, t_gr)
    twin.plot(x, t_gr_on_path, color="#66a61e", lw=0.8, alpha=0.8, label="typewell GR on model path")
    twin.set_ylabel("typewell GR")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/structural_deformable_registration_real")
    parser.add_argument("--data-root", default="data/npz/rogii")
    parser.add_argument("--out-dir", default="outputs/structural_deformable_registration_real/figures_model_beats")
    parser.add_argument("--top-n", type=int, default=16)
    parser.add_argument("--criterion", choices=["hold", "geometry"], default="hold")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    rows = read_rows(run_dir / "val_well_metrics_best.csv")
    baseline_key = "rmse_hold" if args.criterion == "hold" else "rmse_geometry"
    rows = [r for r in rows if f(r, baseline_key) > f(r, "rmse_model")]
    rows = sorted(rows, key=lambda r: f(r, baseline_key) - f(r, "rmse_model"), reverse=True)[: args.top_n]

    checkpoint = torch.load(run_dir / "best_model.pt", map_location=args.device)
    device = torch.device(args.device)
    model = build_model(checkpoint, device)
    train_cfg = TrainConfig(**{**checkpoint.get("cfg", {}), "data_root": args.data_root})
    path_by_well = {p.stem: p for p in list_npz_paths(Path(args.data_root), train_cfg.split, 0, train_cfg.seed)}

    out_dir = Path(args.out_dir)
    index_rows = []
    for rank, row in enumerate(rows, 1):
        path = path_by_well.get(row["well"])
        if path is None:
            continue
        case = build_case(path, train_cfg)
        if case is None:
            continue
        pred = run_case(model, case, device)
        out_path = out_dir / f"{rank:02d}_{row['well']}_gain_{f(row, baseline_key)-f(row, 'rmse_model'):.2f}.png"
        plot_case(row, case, pred, out_path)
        rec = {
            "rank": rank,
            "well": row["well"],
            "figure": str(out_path),
            "criterion": args.criterion,
            "gain": f(row, baseline_key) - f(row, "rmse_model"),
            "rmse_hold": f(row, "rmse_hold"),
            "rmse_geometry": f(row, "rmse_geometry"),
            "rmse_model": f(row, "rmse_model"),
        }
        index_rows.append(rec)
        print(json.dumps(rec), flush=True)

    with (out_dir / "index.csv").open("w", newline="", encoding="utf-8") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=list(index_rows[0].keys()) if index_rows else ["rank"])
        writer.writeheader()
        writer.writerows(index_rows)


if __name__ == "__main__":
    main()
