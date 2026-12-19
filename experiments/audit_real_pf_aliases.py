#!/usr/bin/env python3
"""Audit whether explicit GR energies discriminate real PF aliases.

An alias is operational: it is a PF curve whose signal energy is close to the
bank oracle's signal energy but whose held-out TVT error is materially worse.
TVT error is used only after scoring, to evaluate the discriminator.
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

from experiments.audit_stratigraphic_energy import (  # noqa: E402
    _component_energy,
    _fit_anchor_affine,
    _huber,
    _prediction_mask,
    _rank,
    _rmse,
    _zscore,
)
from models.global_pf_curve_data import CachedGlobalCurveBankDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--window-ft", type=float, default=32.0)
    parser.add_argument(
        "--signal-gap", type=float, default=0.75,
        help="Maximum standardized GR-energy gap from the bank oracle.",
    )
    parser.add_argument(
        "--min-error-gap-ft", type=float, default=6.0,
        help="Minimum held-out TVT separation for a distractor to be an alias.",
    )
    parser.add_argument("--history-ft", type=float, default=512.0)
    parser.add_argument("--examples", type=int, default=6)
    return parser.parse_args()


def _history_energy(
    observed: np.ndarray,
    projected: np.ndarray,
    md: np.ndarray,
    prediction: np.ndarray,
    slope: float,
    offset: float,
    history_ft: float,
) -> np.ndarray:
    """Anchor-weighted observation energy, without a geometric path prior.

    Its only additional assumption is operational: early evidence is better
    constrained by the visible anchor and must not be discarded when a later
    alias locally resembles the GR signal.
    """
    distance = md - md[prediction][0]
    weight = np.exp(-np.maximum(distance, 0.0) / max(history_ft, 1.0))
    weight = weight * prediction
    weight /= max(float(weight.sum()), 1.0e-8)
    calibrated = slope * projected + offset
    residual = (_huber(calibrated - observed[None]) * weight[None]).sum(axis=1)

    derivative_weight = 0.5 * (weight[1:] + weight[:-1])
    derivative_mask = prediction[1:] & prediction[:-1]
    derivative_weight *= derivative_mask
    derivative_weight /= max(float(derivative_weight.sum()), 1.0e-8)
    event = (
        _huber(
            np.diff(calibrated, axis=1) - np.diff(observed)[None], delta=0.15
        )
        * derivative_weight[None]
    ).sum(axis=1)
    return _zscore(residual) + _zscore(event)


def _prepare(sample: dict, window_ft: float, history_ft: float) -> dict | None:
    required = {"typewell_tvt", "typewell_gr", "candidate_error_ft", "true_tvt"}
    if not required.issubset(sample):
        raise RuntimeError("This audit requires a raw-Typewell cache with held-out TVT.")
    valid = sample["candidate_valid"].numpy().astype(bool)
    paths = sample["candidate_tvt"].numpy()[valid]
    projected = sample["candidates"][:, 0].numpy()[valid]
    error = sample["candidate_error_ft"].numpy()[valid]
    if len(paths) < 2:
        return None
    md = sample["md"].numpy()
    observed = sample["horizontal"][0].numpy()
    prediction = _prediction_mask(paths, np.ones(len(paths), dtype=bool))
    known = ~prediction
    if prediction.sum() < 6 or known.sum() < 4:
        return None
    slope, offset = _fit_anchor_affine(projected[0], observed, known)
    residual, motif, event = _component_energy(
        observed, projected, md, prediction, slope, offset, window_ft
    )
    signal = _zscore(residual) + _zscore(motif) + _zscore(event)
    history = _history_energy(
        observed, projected, md, prediction, slope, offset, history_ft
    )
    return {
        "paths": paths,
        "projected": projected,
        "error": error,
        "md": md,
        "observed": observed,
        "truth": sample["true_tvt"].numpy(),
        "signal": signal,
        "history": history,
        "prediction": prediction,
    }


def _plot(examples: list[dict], out_path: Path) -> None:
    figure, axes = plt.subplots(len(examples), 3, figsize=(18, 4 * len(examples)))
    axes = np.asarray(axes).reshape(len(examples), 3)
    for row, item in enumerate(examples):
        aliases = item["aliases"]
        oracle = item["oracle"]
        signal_choice = item["signal_choice"]
        history_choice = item["history_choice"]
        md = item["md"]
        ax = axes[row, 0]
        ax.plot(md, item["truth"], color="black", lw=1.2, label="truth")
        for candidate in aliases:
            ax.plot(md, item["paths"][candidate], color="#94a3b8", lw=0.5, alpha=0.6)
        ax.plot(md, item["paths"][oracle], color="#16a34a", lw=1.0, label="bank oracle")
        ax.plot(md, item["paths"][signal_choice], color="#dc2626", lw=0.9, label="GR energy")
        ax.plot(md, item["paths"][history_choice], color="#7c3aed", lw=0.9, label="history energy")
        ax.set_title(f"{item['well_id']} | {len(aliases)} aliases")
        ax.set_ylabel("TVT (ft)")
        ax.legend(fontsize=7)

        ax = axes[row, 1]
        ax.plot(md, item["observed"], color="#2563eb", lw=0.7, label="GR_h")
        ax.plot(md, item["projected"][oracle], color="#16a34a", lw=0.7, label="oracle projection")
        ax.plot(md, item["projected"][signal_choice], color="#dc2626", lw=0.7, label="GR energy")
        ax.plot(md, item["projected"][history_choice], color="#7c3aed", lw=0.7, label="history energy")
        ax.legend(fontsize=7)

        ax = axes[row, 2]
        ax.scatter(item["error"], item["signal"], color="#cbd5e1", s=12, label="bank")
        ax.scatter(item["error"][aliases], item["signal"][aliases], color="#64748b", s=18, label="real aliases")
        ax.scatter(item["error"][oracle], item["signal"][oracle], color="#16a34a", s=50, label="oracle")
        ax.scatter(item["error"][signal_choice], item["signal"][signal_choice], color="#dc2626", s=50, label="GR choice")
        ax.set_xlabel("candidate TVT RMSE (ft)")
        ax.set_ylabel("GR energy")
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", args.split, shuffle_candidates=False, cache_wells=4
    )
    rows: list[dict] = []
    examples: list[dict] = []
    for position in range(len(dataset)):
        item = _prepare(dataset[position], args.window_ft, args.history_ft)
        if item is None:
            continue
        error, signal, history = item["error"], item["signal"], item["history"]
        oracle = int(np.argmin(error))
        # The group is centered on the held-out bank oracle only for audit.
        # At inference the same operation is centered on the current leader.
        aliases = np.flatnonzero(np.abs(signal - signal[oracle]) <= args.signal_gap)
        aliases = aliases[(error[aliases] - error[oracle]) >= 0.0]
        distractors = aliases[error[aliases] >= error[oracle] + args.min_error_gap_ft]
        if len(aliases) < 2 or len(distractors) == 0:
            continue
        signal_choice = int(aliases[np.argmin(signal[aliases])])
        history_choice = int(aliases[np.argmin(history[aliases])])
        record = dataset.records[position]
        well_id = str(record.get("well_id", Path(record["file"]).stem))
        rows.append({
            "well_id": well_id,
            "alias_count": int(len(aliases)),
            "oracle_error_ft": float(error[oracle]),
            "signal_selected_error_ft": float(error[signal_choice]),
            "history_selected_error_ft": float(error[history_choice]),
            "signal_oracle_rank": _rank(signal[aliases], int(np.where(aliases == oracle)[0][0])),
            "history_oracle_rank": _rank(history[aliases], int(np.where(aliases == oracle)[0][0])),
            "signal_selected_is_oracle": int(signal_choice == oracle),
            "history_selected_is_oracle": int(history_choice == oracle),
            "max_alias_error_gap_ft": float(error[distractors].max() - error[oracle]),
        })
        item.update({
            "well_id": well_id,
            "aliases": aliases,
            "oracle": oracle,
            "signal_choice": signal_choice,
            "history_choice": history_choice,
            "difficulty": float(error[signal_choice] - error[oracle]),
        })
        examples.append(item)
        print(json.dumps({"processed": position + 1, "aliases": len(rows)}), flush=True)
    if not rows:
        raise RuntimeError("No real alias groups matched the requested thresholds.")
    with (args.out_dir / "per_alias_group.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    signal_error = np.asarray([row["signal_selected_error_ft"] for row in rows])
    history_error = np.asarray([row["history_selected_error_ft"] for row in rows])
    summary = {
        "alias_groups": len(rows),
        "signal_selected_rmse_ft": _rmse(signal_error),
        "history_selected_rmse_ft": _rmse(history_error),
        "signal_oracle_top1": float(np.mean([row["signal_selected_is_oracle"] for row in rows])),
        "history_oracle_top1": float(np.mean([row["history_selected_is_oracle"] for row in rows])),
        "signal_median_oracle_rank": float(np.median([row["signal_oracle_rank"] for row in rows])),
        "history_median_oracle_rank": float(np.median([row["history_oracle_rank"] for row in rows])),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    examples.sort(key=lambda item: item["difficulty"], reverse=True)
    _plot(examples[: min(args.examples, len(examples))], args.out_dir / "real_aliases.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
