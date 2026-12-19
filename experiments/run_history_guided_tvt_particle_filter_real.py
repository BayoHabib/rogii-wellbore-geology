#!/usr/bin/env python3
"""Run the 1-ft TVT-grid, history-selected particle filter on real wells."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_segment_typewell_particle_filter_real import (  # noqa: E402
    load_case,
    project_for_plot,
    rmse,
)
from models.history_guided_tvt_particle_filter import (  # noqa: E402
    HistoryGuidedTVTPFConfig,
    run_history_guided_tvt_particle_filter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--well-id", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/history_guided_tvt_pf_real"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--tvt-step-ft", type=float, default=1.0)
    parser.add_argument("--history-before-anchor-ft", type=float, default=128.0)
    parser.add_argument("--anchor-history-mass", type=float, default=0.30)
    parser.add_argument("--likelihood-scale", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20260724)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    case_path = args.npz_root / f"{args.well_id}.npz"
    if not case_path.exists():
        raise FileNotFoundError(case_path)
    case = load_case(case_path)
    cfg = HistoryGuidedTVTPFConfig(
        n_particles=args.particles,
        tvt_grid_step_ft=args.tvt_step_ft,
        history_before_anchor_ft=args.history_before_anchor_ft,
        anchor_history_mass=args.anchor_history_mass,
        likelihood_scale=args.likelihood_scale,
    )
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    started = time.perf_counter()
    result = run_history_guided_tvt_particle_filter(
        case["md"],
        case["z"],
        case["gr"],
        case["typewell_tvt"],
        case["typewell_gr"],
        case["input_tvt"],
        case["visible"],
        cfg=cfg,
        device=device,
        generator=generator,
    )
    elapsed = time.perf_counter() - started
    md = np.asarray(case["md"])
    true = np.asarray(case["true_tvt"])
    visible = np.asarray(case["visible"], dtype=bool)
    future = ~visible
    anchor = float(np.asarray(case["input_tvt"])[np.flatnonzero(visible)[-1]])
    anchor_path = np.full_like(true, anchor)
    anchor_path[visible] = np.asarray(case["input_tvt"])[visible]
    map_path = result.tvt_map.numpy()
    mean_path = result.tvt_mean.numpy()
    projected_map = project_for_plot(case, map_path)
    projected_true = project_for_plot(case, true)
    metrics = {
        "well_id": args.well_id,
        "device": str(device),
        "particles": args.particles,
        "tvt_step_ft": args.tvt_step_ft,
        "elapsed_sec": elapsed,
        "anchor_rmse": rmse(anchor_path, true, future),
        "map_rmse": rmse(map_path, true, future),
        "mean_rmse": rmse(mean_path, true, future),
        "resampling_count": int(result.resampled.sum()),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    table = pd.DataFrame(
        {
            "MD": md,
            "Z": case["z"],
            "GR_h": case["gr"],
            "TVT_true": true,
            "visible": visible,
            "anchor": anchor_path,
            "PF_map": map_path,
            "PF_mean": mean_path,
            "PF_std": result.tvt_std.numpy(),
            "GR_typewell_at_map": projected_map,
            "GR_typewell_at_true": projected_true,
        }
    )
    table.to_csv(args.out_dir / f"{args.well_id}_path.csv", index=False)
    future_md = md[future]
    history = pd.DataFrame(
        {
            "MD": future_md,
            "history_best_NCC": result.history_best_ncc.numpy(),
            "history_mean_NCC": result.history_mean_ncc.numpy(),
            "ESS": result.ess.numpy(),
            "resampled": result.resampled.numpy(),
        }
    )
    history.to_csv(args.out_dir / f"{args.well_id}_history.csv", index=False)

    figure, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True, constrained_layout=True)
    axes[0].plot(md, true, color="black", lw=1.3, label="TVT vrai (audit)")
    axes[0].plot(md, anchor_path, color="0.6", lw=0.9, label="ancre")
    axes[0].plot(md, map_path, color="#d1495b", lw=1.0, label="PF MAP grille 1 ft")
    axes[0].plot(md, mean_path, color="#f4a261", lw=0.9, label="PF moyenne")
    axes[0].fill_between(
        md,
        mean_path - 2.0 * result.tvt_std.numpy(),
        mean_path + 2.0 * result.tvt_std.numpy(),
        color="#f4a261",
        alpha=0.15,
    )
    axes[0].set_ylabel("TVT")
    axes[0].legend(fontsize=8, ncol=4)
    axes[0].set_title(
        f"{args.well_id}: delta TVT={args.tvt_step_ft:g} ft, "
        f"RMSE MAP={metrics['map_rmse']:.2f}, mean={metrics['mean_rmse']:.2f}"
    )
    axes[1].plot(md, case["gr"], color="#2a9d8f", lw=0.8, label="GR_h")
    axes[1].plot(md, projected_map, color="#d1495b", lw=0.8, label="Typewell(TVT MAP)")
    axes[1].plot(md, projected_true, color="black", lw=0.7, alpha=0.7, label="Typewell(TVT vrai)")
    axes[1].set_ylabel("GR")
    axes[1].legend(fontsize=8, ncol=3)
    axes[2].plot(future_md, result.history_best_ncc.numpy(), label="NCC historique MAP")
    axes[2].plot(future_md, result.history_mean_ncc.numpy(), label="NCC historique moyenne")
    ess_axis = axes[2].twinx()
    ess_axis.plot(future_md, result.ess.numpy(), color="0.5", alpha=0.35, label="ESS")
    axes[2].set_ylabel("NCC")
    ess_axis.set_ylabel("ESS")
    axes[2].set_xlabel("MD")
    axes[2].legend(fontsize=8, loc="lower left")
    figure.savefig(args.out_dir / f"{args.well_id}_diagnostic.png", dpi=160)
    plt.close(figure)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
