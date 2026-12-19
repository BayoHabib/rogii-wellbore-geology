#!/usr/bin/env python3
"""Rank an injected true TVT path with the canonical checkpoint-31 readout."""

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

from experiments.score_full_pf_curves_by_canonical_readout import (  # noqa: E402
    build_base,
    moving_average,
    patch_starts,
    project_curves,
    reconstruct_full_signal,
    reconstruction_components,
)
from experiments.train_multiresolution_typewell_matcher import amp_dtype  # noqa: E402
from models.global_pf_curve_data import CachedGlobalCurveBankDataset  # noqa: E402
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
)


def _load_historical_checkpoint(
    checkpoint: dict[str, object], device: torch.device
) -> MultiResolutionTypewellMatcher:
    """Load the pre-texture architecture without weakening state validation."""
    model = MultiResolutionTypewellMatcher(
        MultiResolutionMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    state = dict(checkpoint["state_dict"])
    remapped = {
        ("common_encoder." + key.removeprefix("horizontal_encoder."))
        if key.startswith("horizontal_encoder.") else key: value
        for key, value in state.items()
    }
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    allowed_missing = (
        "texture_encoder.",
        "horizontal_head.",
        "texture_head.",
    )
    invalid_missing = [key for key in missing if not key.startswith(allowed_missing)]
    if invalid_missing or unexpected:
        raise RuntimeError(
            f"incompatible checkpoint: missing={invalid_missing}, unexpected={unexpected}"
        )
    return model.eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--patch-stride-ft", type=float, default=64.0)
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    return parser.parse_args()


def _smooth_width(md: np.ndarray, width_ft: float) -> int:
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    width = max(1, int(round(float(width_ft) / step)))
    return width if width % 2 else width + 1


def _plot(record: dict[str, object], path: Path) -> None:
    md = np.asarray(record["md"])
    truth = np.asarray(record["truth"])
    selected = np.asarray(record["selected"])
    readout = np.asarray(record["readout"])
    truth_gr = np.asarray(record["truth_gr"])
    selected_gr = np.asarray(record["selected_gr"])
    errors = np.asarray(record["errors"])
    shape = np.asarray(record["shape"])

    figure, axes = plt.subplots(3, 1, figsize=(15, 9))
    axes[0].plot(md, truth, color="#16a34a", lw=1.4, label="TVT vraie injectee")
    axes[0].plot(md, selected, color="#dc2626", lw=1.0, label="selection E_shape")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend()
    axes[0].set_title(
        f"{record['well_id']} | rang verite={record['truth_rank']}/{record['candidate_count']} | "
        f"selection={record['selected_rmse_ft']:.2f} ft"
    )

    axes[1].plot(md, readout, color="#2563eb", lw=0.9, label="GR canonique reconstruit")
    axes[1].plot(md, truth_gr, color="#16a34a", lw=0.9, label="Typewell(TVT vraie)")
    axes[1].plot(md, selected_gr, color="#dc2626", lw=0.8, label="Typewell(TVT choisie)")
    axes[1].set_ylabel("GR lisse")
    axes[1].legend(ncol=3)

    axes[2].scatter(errors[1:], shape[1:], s=15, alpha=0.55, label="PF")
    axes[2].scatter([errors[0]], [shape[0]], s=75, color="#16a34a", label="verite")
    selected_index = int(record["selected_index"])
    axes[2].scatter(
        [errors[selected_index]], [shape[selected_index]],
        s=75, marker="x", color="#dc2626", label="selection",
    )
    axes[2].set_xlabel("RMSE TVT candidate (ft)")
    axes[2].set_ylabel("E_shape (plus bas = meilleur)")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    dtype = amp_dtype(args.amp) if device.type == "cuda" else None
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = _load_historical_checkpoint(checkpoint, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", args.split, shuffle_candidates=False, cache_wells=2
    )

    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for index in range(len(dataset)):
        cached = dataset[index]
        metadata = dataset.records[index]
        well_id = str(metadata.get("well_id", Path(metadata["file"]).stem))
        well_path = args.npz_root / f"{well_id}.npz"
        md = cached["md"].float().numpy()
        truth = cached["true_tvt"].float().numpy()
        pf_paths = cached["candidate_tvt"].float().numpy()
        paths = np.concatenate([truth[None], pf_paths], axis=0)

        base = build_base(well_path)
        sample = base[0]
        case_md = np.asarray(base.cases[0]["md"], dtype=np.float32)
        starts = patch_starts(
            float(md[0]), float(md[-1]), float(case_md[0]), float(case_md[-1]),
            float(args.patch_stride_ft),
        )
        readout, readout_valid = reconstruct_full_signal(
            model, base, md, starts, args.patch_batch_size, device, dtype
        )
        if not np.all(readout_valid):
            valid = np.flatnonzero(readout_valid)
            readout = np.interp(np.arange(len(readout)), valid, readout[valid]).astype(np.float32)

        projected, projected_valid = project_curves(
            paths,
            sample["tvt_grid"].numpy().astype(np.float32),
            sample["t_gr"].numpy().astype(np.float32),
        )
        width = _smooth_width(md, args.smooth_ft)
        readout_smooth = moving_average(readout[None], width)[0]
        projected_smooth = moving_average(projected, width)
        common = projected_valid & readout_valid[None]
        shape = reconstruction_components(projected_smooth, readout_smooth, common)["shape_rmse"]
        errors = np.sqrt(np.mean((paths - truth[None]) ** 2, axis=1))
        selected = int(np.argmin(shape))
        truth_rank = int(1 + np.sum(shape[1:] < shape[0]))
        row = {
            "well_id": well_id,
            "truth_rank": truth_rank,
            "candidate_count": len(shape),
            "truth_shape_error": float(shape[0]),
            "selected_index": selected,
            "selected_rmse_ft": float(errors[selected]),
            "truth_selected": selected == 0,
        }
        rows.append(row)
        if selected != 0:
            failures.append(
                {
                    **row,
                    "md": md,
                    "truth": truth,
                    "selected": paths[selected],
                    "readout": readout_smooth,
                    "truth_gr": projected_smooth[0],
                    "selected_gr": projected_smooth[selected],
                    "errors": errors,
                    "shape": shape,
                }
            )
        print(f"[{index + 1:03d}/{len(dataset):03d}] {well_id} rank={truth_rank}", flush=True)

    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ranks = np.asarray([int(row["truth_rank"]) for row in rows])
    errors = np.asarray([float(row["selected_rmse_ft"]) for row in rows])
    summary = {
        "checkpoint_epoch_zero_based": int(checkpoint["epoch"]),
        "wells": len(rows),
        "candidates_per_well": int(rows[0]["candidate_count"]),
        "truth_top1_rate": float(np.mean(ranks <= 1)),
        "truth_top3_rate": float(np.mean(ranks <= 3)),
        "truth_top5_rate": float(np.mean(ranks <= 5)),
        "truth_top10_rate": float(np.mean(ranks <= 10)),
        "median_truth_rank": float(np.median(ranks)),
        "worst_truth_rank": int(np.max(ranks)),
        "pooled_selected_rmse_ft": float(np.sqrt(np.mean(errors**2))),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    failures.sort(key=lambda item: int(item["truth_rank"]), reverse=True)
    for rank, record in enumerate(failures[: max(args.examples, 0)]):
        _plot(record, args.out_dir / f"failure_{rank:02d}_{record['well_id']}.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
