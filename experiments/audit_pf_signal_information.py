#!/usr/bin/env python3
"""Ablate signal information for ranking the same operational PF curve banks.

No candidate truth is injected. Held-out TVT is read only after scoring to
measure the rank and RMSE of the bank oracle.
"""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_real_pf_aliases import _history_energy  # noqa: E402
from experiments.audit_stratigraphic_energy import (  # noqa: E402
    _component_energy,
    _fit_anchor_affine,
    _prediction_mask,
    _rank,
    _rmse,
)
from models.global_pf_curve_data import CachedGlobalCurveBankDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--window-ft", type=float, default=32.0)
    parser.add_argument("--history-ft", type=float, default=512.0)
    parser.add_argument("--alignment-ft", type=float, default=4.0)
    parser.add_argument("--alignment-step-ft", type=float, default=1.0)
    parser.add_argument("--examples", type=int, default=6)
    return parser.parse_args()


def _standardize_components(components: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.stack(components, axis=1)
    mean = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1.0e-6)
    return mean, scale, ((values - mean[None]) / scale[None]).sum(axis=1)


def _shift_rows(rows: np.ndarray, md: np.ndarray, shift_ft: float) -> np.ndarray:
    return np.stack([np.interp(md + shift_ft, md, row) for row in rows])


def _metrics(error: np.ndarray, score: np.ndarray, oracle: int, subset: np.ndarray | None = None) -> dict[str, float]:
    indices = np.arange(len(error)) if subset is None else subset
    local_oracle = int(np.flatnonzero(indices == oracle)[0]) if np.any(indices == oracle) else -1
    selected = int(indices[np.argmin(score[indices])])
    return {
        "selected_error_ft": float(error[selected]),
        "oracle_rank": float(_rank(score[indices], local_oracle)) if local_oracle >= 0 else float("nan"),
        "oracle_top1": float(selected == oracle),
    }


def _summary(rows: list[dict], prefix: str) -> dict[str, float]:
    selected = np.asarray([row[f"{prefix}_selected_error_ft"] for row in rows], dtype=float)
    rank = np.asarray([row[f"{prefix}_oracle_rank"] for row in rows], dtype=float)
    top1 = np.asarray([row[f"{prefix}_oracle_top1"] for row in rows], dtype=float)
    return {
        "selected_rmse_ft": _rmse(selected),
        "oracle_top1_rate": float(np.nanmean(top1)),
        "median_oracle_rank": float(np.nanmedian(rank)),
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", args.split, shuffle_candidates=False, cache_wells=4
    )
    shifts = np.arange(-args.alignment_ft, args.alignment_ft + 0.5 * args.alignment_step_ft, args.alignment_step_ft)
    rows: list[dict] = []
    examples: list[dict] = []
    for position in range(len(dataset)):
        sample = dataset[position]
        valid = sample["candidate_valid"].numpy().astype(bool)
        paths = sample["candidate_tvt"].numpy()[valid]
        projected = sample["candidates"][:, 0].numpy()[valid]
        error = sample["candidate_error_ft"].numpy()[valid]
        md = sample["md"].numpy()
        observed = sample["horizontal"][0].numpy()
        if len(paths) < 2:
            continue
        prediction = _prediction_mask(paths, np.ones(len(paths), dtype=bool))
        known = ~prediction
        if prediction.sum() < 6 or known.sum() < 4:
            continue
        slope, intercept = _fit_anchor_affine(projected[0], observed, known)
        base_components = _component_energy(observed, projected, md, prediction, slope, intercept, args.window_ft)
        component_mean, component_scale, base = _standardize_components(base_components)
        aligned_by_shift = []
        for shift in shifts:
            shifted = _shift_rows(projected, md, float(shift))
            components = _component_energy(observed, shifted, md, prediction, slope, intercept, args.window_ft)
            values = np.stack(components, axis=1)
            aligned_by_shift.append(((values - component_mean[None]) / component_scale[None]).sum(axis=1))
        aligned_matrix = np.stack(aligned_by_shift, axis=1)
        aligned = aligned_matrix.min(axis=1)
        chosen_shift = shifts[aligned_matrix.argmin(axis=1)]
        history = _history_energy(observed, projected, md, prediction, slope, intercept, args.history_ft)
        combined = 0.5 * aligned + 0.5 * history
        oracle = int(np.argmin(error))

        # Real aliases: signal-equivalent to the operational oracle, yet
        # physically separated in held-out TVT. Used only for evaluation.
        alias = np.flatnonzero(np.abs(base - base[oracle]) <= 0.25)
        alias = alias[error[alias] >= error[oracle]]
        if not np.any(alias == oracle):
            alias = np.append(alias, oracle)
        if np.max(error[alias]) - error[oracle] < 6.0:
            alias = np.empty(0, dtype=np.int64)

        record = dataset.records[position]
        row: dict[str, float | int | str] = {
            "well_id": str(record.get("well_id", Path(record["file"]).stem)),
            "oracle_error_ft": float(error[oracle]),
            "alias_count": int(len(alias)),
        }
        for label, score in (("base", base), ("aligned", aligned), ("history", history), ("combined", combined)):
            row.update({f"{label}_{key}": value for key, value in _metrics(error, score, oracle).items()})
            if len(alias) > 1:
                row.update({f"alias_{label}_{key}": value for key, value in _metrics(error, score, oracle, alias).items()})
            else:
                row.update({f"alias_{label}_{key}": float("nan") for key in ("selected_error_ft", "oracle_rank", "oracle_top1")})
        rows.append(row)
        examples.append({
            "well_id": row["well_id"], "md": md, "paths": paths, "projected": projected,
            "observed": observed, "error": error, "oracle": oracle, "base": base,
            "aligned": aligned, "history": history, "combined": combined, "alias": alias,
            "chosen_shift": chosen_shift,
        })
        print(json.dumps({"processed": position + 1, "wells": len(rows)}), flush=True)
    if not rows:
        raise RuntimeError("No valid operational PF banks found")
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"wells": len(rows), "methods": {}}
    for label in ("base", "aligned", "history", "combined"):
        summary["methods"][label] = _summary(rows, label)
    alias_rows = [row for row in rows if int(row["alias_count"]) > 1]
    summary["real_alias_groups"] = len(alias_rows)
    summary["aliases"] = {
        label: _summary(alias_rows, f"alias_{label}") if alias_rows else {}
        for label in ("base", "aligned", "history", "combined")
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    examples.sort(key=lambda item: item["base"][item["base"].argmin()] - item["base"][item["oracle"]])
    shown = examples[: min(args.examples, len(examples))]
    figure, axes = plt.subplots(len(shown), 3, figsize=(18, 4 * len(shown)))
    axes = np.asarray(axes).reshape(len(shown), 3)
    for axis_row, item in zip(axes, shown):
        base_choice = int(np.argmin(item["base"]))
        aligned_choice = int(np.argmin(item["aligned"]))
        history_choice = int(np.argmin(item["history"]))
        combined_choice = int(np.argmin(item["combined"]))
        axis_row[0].plot(item["md"], item["paths"][item["oracle"]], color="#16a34a", label="PF oracle")
        for choice, color, label in ((base_choice, "#dc2626", "base"), (aligned_choice, "#7c3aed", "aligned"), (history_choice, "#ea580c", "history"), (combined_choice, "#0f766e", "combined")):
            axis_row[0].plot(item["md"], item["paths"][choice], color=color, lw=0.8, label=label)
        axis_row[0].set_title(str(item["well_id"]))
        axis_row[0].set_ylabel("TVT (ft)")
        axis_row[0].legend(fontsize=7)
        axis_row[1].plot(item["md"], item["observed"], color="#2563eb", lw=0.7, label="GR_h")
        axis_row[1].plot(item["md"], item["projected"][item["oracle"]], color="#16a34a", lw=0.7, label="oracle")
        axis_row[1].plot(item["md"], item["projected"][combined_choice], color="#0f766e", lw=0.7, label="combined")
        axis_row[1].legend(fontsize=7)
        axis_row[2].scatter(item["error"], item["base"], s=12, alpha=0.55, label="base")
        axis_row[2].scatter(item["error"], item["combined"], s=12, alpha=0.55, label="combined")
        axis_row[2].scatter([item["error"][item["oracle"]]], [item["base"][item["oracle"]]], color="#16a34a", s=50, label="oracle")
        axis_row[2].set_xlabel("candidate TVT RMSE (ft)")
        axis_row[2].set_ylabel("energy")
        axis_row[2].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(args.out_dir / "information_ablation.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
