#!/usr/bin/env python3
"""Feasibility audit: correct kriging drift with sparse GR pseudo-anchors.

The pseudo-anchor detector uses both the true local TVT shape and its absolute
origin to construct the translated candidate family.  Hidden TVT is therefore
oracle information for this feasibility audit.  The calibrated GR observation
score only selects an offset inside that oracle-centered family; an inference
system must later replace this family with candidates generated without truth.
"""

from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_alias_free_gr_segments import (
    Config as AliasConfig,
    analyze_window,
    calibrate_observation_operator,
    fill_finite,
    finite_sorted,
    parse_floats,
)
from audit_explicit_gr_roof_refinement import linear_basis, load_kriging_config
from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    out_dir: str = "outputs/gr_pseudo_anchor_kriging_probe"
    wells: str = "febb4411,4f3eb9e9,7acda2df,796dbd4c,70e1788b,f5d8aab6,272abef3,44a94013"
    jobs: int = 4
    windows_md_ft: str = "64,128,256"
    stride_md_ft: float = 16.0
    minimum_anchor_spacing_md_ft: float = 128.0
    maximum_pseudo_anchors: int = 12
    correction_controls: int = 5
    smoothness: float = 1.0
    ridge: float = 0.05
    max_correction_ft: float = 40.0


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    valid = np.isfinite(prediction) & np.isfinite(target)
    return float(np.sqrt(np.mean((prediction[valid] - target[valid]) ** 2)))


def select_pseudo_anchors(rows: list[dict], cfg: Config) -> list[dict]:
    candidates = [row for row in rows if bool(row["alias_free"])]
    candidates.sort(key=lambda row: float(row["observed_margin"]), reverse=True)
    selected: list[dict] = []
    for row in candidates:
        if all(abs(float(row["md_center"]) - float(other["md_center"])) >= cfg.minimum_anchor_spacing_md_ft for other in selected):
            selected.append(row)
        if len(selected) >= cfg.maximum_pseudo_anchors:
            break
    return sorted(selected, key=lambda row: float(row["md_center"]))


def fit_correction(
    eval_md: np.ndarray,
    anchor_md: float,
    pseudo_md: np.ndarray,
    pseudo_residual: np.ndarray,
    pseudo_margin: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    if len(pseudo_md) == 0:
        return np.zeros_like(eval_md), np.zeros(cfg.correction_controls)
    basis = linear_basis(eval_md, anchor_md, cfg.correction_controls)
    columns = basis[:, 1:]
    sampled = np.column_stack([
        np.interp(pseudo_md, eval_md, columns[:, column]) for column in range(columns.shape[1])
    ])
    weights = np.clip(pseudo_margin / 0.10, 1.0, 10.0)
    weighted = sampled * np.sqrt(weights[:, None])
    target = pseudo_residual * np.sqrt(weights)
    difference = np.diff(np.eye(cfg.correction_controls), n=2, axis=0)[:, 1:]
    system = weighted.T @ weighted
    system += float(cfg.smoothness) * (difference.T @ difference)
    system += float(cfg.ridge) * np.eye(columns.shape[1])
    rhs = weighted.T @ target
    free = np.linalg.solve(system, rhs)
    coefficients = np.r_[0.0, free]
    coefficients = np.clip(coefficients, -cfg.max_correction_ft, cfg.max_correction_ft)
    return basis @ coefficients, coefficients


def process_well(path_string: str, cfg_dict: dict, kriging_dict: dict) -> tuple[dict | None, str | None]:
    cfg = Config(**cfg_dict)
    alias_cfg = AliasConfig(
        data_dir=cfg.data_dir,
        well_id=Path(path_string).stem,
        windows_md_ft=cfg.windows_md_ft,
        stride_md_ft=cfg.stride_md_ft,
    )
    kriging_cfg = AuditConfig(**kriging_dict)
    try:
        path = Path(path_string)
        with np.load(path, allow_pickle=False) as data:
            md = np.asarray(data["h_MD"], dtype=np.float64)
            tvt = np.asarray(data["h_TVT"], dtype=np.float64)
            tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
            gr_h = fill_finite(data["h_GR"])
            visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
            evaluation = np.asarray(data["h_eval_mask"], dtype=bool) & np.isfinite(tvt)
            tw_tvt, tw_gr = finite_sorted(data["t_TVT"], data["t_GR"])
            baseline = build_kriging_trajectory(data, kriging_cfg)
        if baseline is None:
            return None, None
        operator = calibrate_observation_operator(
            md,
            gr_h,
            tvt_input,
            visible,
            tw_tvt,
            tw_gr,
            parse_floats(alias_cfg.calibration_blurs_md_ft),
        )
        eval_indices = np.flatnonzero(evaluation)
        step_md = max(float(np.median(np.diff(md))), 1.0e-6)
        stride_rows = max(1, int(round(cfg.stride_md_ft / step_md)))
        rows: list[dict] = []
        for window_ft in parse_floats(cfg.windows_md_ft):
            width = max(16, int(round(window_ft / step_md)))
            for start in range(int(eval_indices[0]), int(eval_indices[-1]) - width + 2, stride_rows):
                stop = start + width
                if stop > len(md) or not evaluation[start:stop].all():
                    continue
                row = analyze_window(start, stop, md, tvt, gr_h, tw_tvt, tw_gr, operator, alias_cfg)
                row["window_md_ft"] = window_ft
                rows.append(row)
        pseudo = select_pseudo_anchors(rows, cfg)

        eval_idx = np.asarray(baseline["eval_idx"], dtype=int)
        eval_md = md[eval_idx]
        true_eval = tvt[eval_idx]
        kriging = np.asarray(baseline["tvt_krig"], dtype=np.float64)
        pseudo_md = np.asarray([row["md_center"] for row in pseudo], dtype=np.float64)
        pseudo_truth = np.interp(pseudo_md, md, tvt) if len(pseudo) else np.empty(0)
        pseudo_tvt = pseudo_truth + np.asarray([row["best_offset_tvt_ft"] for row in pseudo], dtype=np.float64)
        pseudo_kriging = np.interp(pseudo_md, eval_md, kriging) if len(pseudo) else np.empty(0)
        pseudo_residual = pseudo_tvt - pseudo_kriging
        pseudo_margin = np.asarray([row["observed_margin"] for row in pseudo], dtype=np.float64)
        correction, coefficients = fit_correction(
            eval_md,
            baseline["anchor_md"],
            pseudo_md,
            pseudo_residual,
            pseudo_margin,
            cfg,
        )
        corrected = kriging + correction
        row = {
            "well": path.stem,
            "n_windows": len(rows),
            "n_alias_free_windows": int(sum(bool(item["alias_free"]) for item in rows)),
            "n_pseudo_anchors": len(pseudo),
            "rmse_kriging": rmse(kriging, true_eval),
            "rmse_corrected": rmse(corrected, true_eval),
            "maximum_abs_correction": float(np.max(np.abs(correction))),
            "coefficients": json.dumps(coefficients.tolist()),
            "operator": operator,
            "pseudo_anchors": [
                {
                    "md": float(pseudo_md[index]),
                    "estimated_tvt": float(pseudo_tvt[index]),
                    "true_tvt_audit": float(pseudo_truth[index]),
                    "kriging_tvt": float(pseudo_kriging[index]),
                    "residual": float(pseudo_residual[index]),
                    "margin": float(pseudo_margin[index]),
                    "window_md_ft": float(pseudo[index]["window_md_ft"]),
                }
                for index in range(len(pseudo))
            ],
            "_md": eval_md,
            "_truth": true_eval,
            "_kriging": kriging,
            "_corrected": corrected,
        }
        row["rmse_delta"] = row["rmse_corrected"] - row["rmse_kriging"]
        return row, None
    except Exception:
        return None, traceback.format_exc()


def save_figure(record: dict, out_dir: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    axes[0].plot(record["_md"], record["_truth"], color="black", lw=1.4, label="TVT true (audit)")
    axes[0].plot(record["_md"], record["_kriging"], color="#dc2626", lw=1.0, label="kriging")
    axes[0].plot(record["_md"], record["_corrected"], color="#2563eb", lw=1.1, label="pseudo-anchor correction")
    for anchor in record["pseudo_anchors"]:
        axes[0].scatter(anchor["md"], anchor["estimated_tvt"], color="#16a34a", s=35, zorder=5)
    axes[0].legend(ncol=4)
    axes[0].set_ylabel("TVT (ft)")
    axes[0].set_title(
        f"{record['well']} | {record['n_pseudo_anchors']} pseudo-anchors | "
        f"RMSE {record['rmse_kriging']:.2f} -> {record['rmse_corrected']:.2f} ft"
    )
    axes[1].plot(record["_md"], record["_corrected"] - record["_kriging"], color="#2563eb")
    axes[1].axhline(0.0, color="black", lw=0.6)
    axes[1].set_ylabel("TVT correction (ft)")
    axes[1].set_xlabel("MD (ft)")
    figure.tight_layout()
    figure.savefig(out_dir / f"{record['well']}_pseudo_anchor_correction.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    cfg = Config(**vars(parser.parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = [well.strip() for well in cfg.wells.split(",") if well.strip()]
    paths = [Path(cfg.data_dir) / f"{well}.npz" for well in wells]
    kriging = load_kriging_config(Path(cfg.kriging_config))
    records, failures = [], {}
    with ProcessPoolExecutor(max_workers=min(cfg.jobs, len(paths))) as pool:
        futures = {
            pool.submit(process_well, str(path), asdict(cfg), asdict(kriging)): path
            for path in paths
        }
        for future in as_completed(futures):
            record, error = future.result()
            if record is not None:
                records.append(record)
            if error:
                failures[futures[future].stem] = error
    records.sort(key=lambda row: row["well"])
    for record in records:
        save_figure(record, out_dir)
    table = pd.DataFrame([
        {key: value for key, value in record.items() if not key.startswith("_") and key not in {"operator", "pseudo_anchors"}}
        for record in records
    ])
    table.to_csv(out_dir / "per_well.csv", index=False)
    all_truth = np.concatenate([record["_truth"] for record in records])
    all_kriging = np.concatenate([record["_kriging"] for record in records])
    all_corrected = np.concatenate([record["_corrected"] for record in records])
    summary = {
        "config": asdict(cfg),
        "wells": len(records),
        "failures": failures,
        "wells_with_pseudo_anchors": int(sum(record["n_pseudo_anchors"] > 0 for record in records)),
        "total_pseudo_anchors": int(sum(record["n_pseudo_anchors"] for record in records)),
        "wells_improved": int(sum(record["rmse_delta"] < 0 for record in records)),
        "pooled_rmse_kriging": rmse(all_kriging, all_truth),
        "pooled_rmse_corrected": rmse(all_corrected, all_truth),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "details.json").write_text(json.dumps([
        {key: value for key, value in record.items() if not key.startswith("_")} for record in records
    ], indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
