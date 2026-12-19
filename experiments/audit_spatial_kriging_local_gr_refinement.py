#!/usr/bin/env python3
"""Audit continuous GR refinement around regularized spatial kriging paths."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.segment_typewell_particle_filter import interpolate_typewell_path
from models.spatial_kriging_gr_refiner import (
    SpatialGRRefinementConfig,
    refine_spatial_kriging_path,
)
from models.typewell_matching_loss_search import (
    fit_fixed_visible_normalization,
    smooth_signal_physical,
)


def prediction_directory(root: Path) -> Path:
    found = [path for path in [root / "loo_selected", *root.glob("fold*")] if path.is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one prediction split under {root}, found {found}")
    return found[0]


def fill_signal(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        raise ValueError("GR contains fewer than two finite values")
    index = np.arange(values.size)
    return np.interp(index, index[valid], values[valid])


def rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(left) - np.asarray(right)) ** 2)))


def pooled(frame: pd.DataFrame, column: str) -> float:
    return float(np.sqrt(np.average(np.square(frame[column].to_numpy()), weights=frame.n)))


def prepare_well(npz_path: Path, prediction_path: Path, visible_history_ft: float, device: str) -> dict:
    prediction = pd.read_csv(prediction_path)
    with np.load(npz_path, allow_pickle=False) as data:
        md_all = np.asarray(data["h_MD"], dtype=np.float64)
        gr_all = fill_signal(data["h_GR"])
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        tw_tvt = np.asarray(data["t_TVT"], dtype=np.float64)
        tw_gr = np.asarray(data["t_GR"], dtype=np.float64)
    anchor_index = int(np.flatnonzero(visible)[-1])
    eval_md = prediction.MD.to_numpy(dtype=np.float64)
    eval_gr = np.interp(eval_md, md_all, gr_all)
    visible_indices = np.flatnonzero(visible & (md_all >= md_all[anchor_index] - visible_history_ft))
    target_step = max(float(np.median(np.diff(eval_md))), 1.0e-6)
    source_step = max(float(np.median(np.diff(md_all[visible_indices]))), 1.0e-6)
    visible_indices = visible_indices[:: max(1, int(round(target_step / source_step)))]
    order = np.argsort(tw_tvt, kind="stable")
    tw_tvt, unique = np.unique(tw_tvt[order], return_index=True)
    tw_gr = tw_gr[order][unique]
    visible_projected = np.interp(tvt_input[visible_indices], tw_tvt, tw_gr)
    normalization = fit_fixed_visible_normalization(
        torch.as_tensor(gr_all[visible_indices], dtype=torch.float32, device=device),
        torch.as_tensor(visible_projected, dtype=torch.float32, device=device),
        torch.as_tensor(md_all[visible_indices], dtype=torch.float32, device=device),
        smoothing_ft=4.0,
    )
    return {
        "prediction": prediction,
        "md": torch.as_tensor(eval_md.copy(), dtype=torch.float32, device=device),
        "gr": torch.as_tensor(eval_gr, dtype=torch.float32, device=device),
        "tw_tvt": torch.as_tensor(tw_tvt, dtype=torch.float32, device=device),
        "tw_gr": torch.as_tensor(tw_gr, dtype=torch.float32, device=device),
        "initial": torch.as_tensor(prediction.TVT_spatial_kriging.to_numpy().copy(), dtype=torch.float32, device=device),
        "sigma": torch.as_tensor(prediction.sigma_A.to_numpy().copy(), dtype=torch.float32, device=device),
        "truth": prediction.TVT_true_audit.to_numpy(dtype=np.float64),
        "anchor_md": float(md_all[anchor_index]),
        "normalization": normalization,
    }


def save_audit_figure(frame: pd.DataFrame, details: dict[str, dict], out_dir: Path, count: int) -> None:
    ordered = frame.sort_values("delta_rmse")
    take = max(1, count // 2)
    selected = pd.concat([ordered.head(take), ordered.tail(take)]).drop_duplicates("well")
    for rank, row in enumerate(selected.itertuples()):
        detail = details[row.well]
        figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True, constrained_layout=True)
        axes[0].plot(detail["md"], detail["truth"], color="black", lw=1.4, label="TVT true (audit)")
        axes[0].plot(detail["md"], detail["initial"], color="#059669", lw=1.0,
                     label=f"Kriging regularized {row.rmse_initial:.2f} ft")
        axes[0].plot(detail["md"], detail["refined"], color="#dc2626", lw=1.0,
                     label=f"Local GR refinement {row.rmse_refined:.2f} ft")
        axes[0].set_ylabel("TVT (ft)")
        axes[0].legend(fontsize=8)
        axes[0].set_title(
            f"{row.well} | delta RMSE={row.delta_rmse:+.2f} ft | "
            f"transition {row.score_initial:.4f} -> {row.score_refined:.4f}"
        )
        axes[1].plot(detail["md"], detail["observed"], color="black", lw=0.9, label="GR_h normalized")
        axes[1].plot(detail["md"], detail["projected_initial"], color="#059669", lw=0.8,
                     label="Typewell(kriging)")
        axes[1].plot(detail["md"], detail["projected_refined"], color="#dc2626", lw=0.8,
                     label="Typewell(refined)")
        axes[1].set_xlabel("MD (ft)")
        axes[1].set_ylabel("Fixed-visible normalized GR")
        axes[1].legend(fontsize=8)
        figure.savefig(out_dir / f"case_{rank:02d}_{row.well}.png", dpi=170)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--visible-history-ft", type=float, default=512.0)
    parser.add_argument("--knot-spacing-ft", type=float, default=512.0)
    parser.add_argument("--max-delta-ft", type=float, default=8.0)
    parser.add_argument("--spatial-weight", type=float, default=0.3)
    parser.add_argument("--slope-weight", type=float, default=0.05)
    parser.add_argument("--curvature-weight", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--plot-cases", type=int, default=8)
    args = parser.parse_args()
    config = SpatialGRRefinementConfig(
        knot_spacing_ft=args.knot_spacing_ft,
        max_delta_ft=args.max_delta_ft,
        spatial_weight=args.spatial_weight,
        slope_weight=args.slope_weight,
        curvature_weight=args.curvature_weight,
        steps=args.steps,
        learning_rate=args.learning_rate,
    )
    prediction_dir = prediction_directory(args.prediction_root)
    paths = sorted(prediction_dir.glob("*_predictions.csv"))
    if args.max_wells > 0:
        paths = paths[: args.max_wells]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, details, failures = [], {}, {}
    for index, prediction_path in enumerate(paths, start=1):
        well = prediction_path.name.replace("_predictions.csv", "")
        try:
            item = prepare_well(args.data_dir / f"{well}.npz", prediction_path,
                                args.visible_history_ft, args.device)
            result = refine_spatial_kriging_path(
                item["md"], item["gr"], item["tw_tvt"], item["tw_gr"],
                item["initial"], item["sigma"], item["normalization"],
                anchor_md=item["anchor_md"], config=config,
            )
            initial = item["initial"].detach().cpu().numpy()
            refined = result.tvt.cpu().numpy()
            prediction = item["prediction"].copy()
            prediction["TVT_spatial_gr_refined"] = refined
            prediction["GR_refinement_delta"] = result.delta.cpu().numpy()
            prediction.to_csv(args.out_dir / f"{well}_predictions.csv", index=False)
            row = {
                "well": well, "n": len(initial),
                "rmse_initial": rmse(initial, item["truth"]),
                "rmse_refined": rmse(refined, item["truth"]),
                "score_initial": result.initial_score,
                "score_refined": result.final_score,
                "mean_abs_delta": float(np.mean(np.abs(refined - initial))),
                "max_abs_delta": float(np.max(np.abs(refined - initial))),
            }
            row["delta_rmse"] = row["rmse_refined"] - row["rmse_initial"]
            rows.append(row)
            with torch.inference_mode():
                projected, _ = interpolate_typewell_path(
                    torch.stack([item["initial"], result.tvt]), item["tw_tvt"], item["tw_gr"]
                )
                observed = smooth_signal_physical(
                    item["gr"], item["md"], item["normalization"].smoothing_ft
                )
                projected = smooth_signal_physical(
                    projected, item["md"], item["normalization"].smoothing_ft
                )
            norm = item["normalization"]
            details[well] = {
                "md": item["md"].cpu().numpy(), "truth": item["truth"],
                "initial": initial, "refined": refined,
                "observed": ((observed - norm.observed_center) / norm.observed_scale).cpu().numpy(),
                "projected_initial": ((projected[0] - norm.projected_center) / norm.projected_scale).cpu().numpy(),
                "projected_refined": ((projected[1] - norm.projected_center) / norm.projected_scale).cpu().numpy(),
            }
            print(json.dumps({"progress": f"{index}/{len(paths)}", **row}), flush=True)
        except Exception as error:
            failures[well] = repr(error)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No wells evaluated: {failures}")
    frame.to_csv(args.out_dir / "well_metrics.csv", index=False)
    summary = {
        "config": vars(args), "refinement": config.__dict__, "wells": len(frame),
        "failures": len(failures), "pooled_initial": pooled(frame, "rmse_initial"),
        "pooled_refined": pooled(frame, "rmse_refined"),
        "improved_wells": int((frame.delta_rmse < 0.0).sum()),
        "degraded_wells": int((frame.delta_rmse > 0.0).sum()),
        "mean_score_gain": float((frame.score_refined - frame.score_initial).mean()),
    }
    summary["config"] = {key: str(value) if isinstance(value, Path) else value
                         for key, value in summary["config"].items()}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    save_audit_figure(frame, details, args.out_dir, args.plot_cases)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
