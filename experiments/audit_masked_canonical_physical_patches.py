#!/usr/bin/env python3
"""Audit physical patch and canonical-mask sampling before long training."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    CanonicalMaskSamplingConfig,
    MaskedCanonicalPatchDataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/masked_canonical_physical_patch_audit")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--patch-width-ft", type=float, default=1600.0)
    parser.add_argument("--core-width-ft", type=float, default=800.0)
    parser.add_argument("--anchor-width-ft", type=float, default=400.0)
    parser.add_argument("--allow-synthetic-canonical-context", action="store_true")
    parser.add_argument("--seed", type=int, default=9187)
    return parser.parse_args()


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(array)),
        "q10": float(np.quantile(array, 0.10)),
        "median": float(np.median(array)),
        "q90": float(np.quantile(array, 0.90)),
        "max": float(np.max(array)),
    }


def save_examples(examples: dict[str, dict[str, object]], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), 1, figsize=(17, 3.5 * len(examples)), squeeze=False)
    for row, (mode, sample) in enumerate(sorted(examples.items())):
        md = sample["md"].numpy()
        observed = sample["h_gr"].numpy()
        target = sample["clean_gr"].numpy()
        known = sample["known_canonical_gr"].numpy()
        mask = sample["canonical_mask"].numpy() > 0.5
        core = sample["supervision_region"].numpy() > 0.5
        axis = axes[row, 0]
        axis.plot(md, observed, color="0.7", lw=0.7, label="GR_h")
        axis.plot(md, target, color="black", lw=1.0, label="GR_clean cible")
        axis.plot(md[mask], known[mask], color="tab:green", lw=0, marker=".", ms=3, label="GR_clean connu")
        axis.fill_between(md, -5, 5, where=(~mask) & core, color="tab:red", alpha=0.06, label="cache supervise")
        axis.fill_between(md, -5, 5, where=~core, color="0.5", alpha=0.025, label="halo")
        axis.set_title(f"{sample['well_id']} | {mode} | span={md[-1]-md[0]:.1f} ft")
        axis.legend(fontsize=7, ncol=5)
    figure.tight_layout()
    figure.savefig(out_dir / "mask_families.png", dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, _ = split_real_well_fold(paths, args.fold, 5)
    repeats = max(2, int(np.ceil(args.samples / max(len(train_paths), 1))))
    base = CanonicalSignalRealWellDataset(
        train_paths,
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=repeats,
        generate_synthetic_variants=False,
        seed=args.seed,
    )
    dataset = MaskedCanonicalPatchDataset(
        base,
        patch_length=128,
        core_length=64,
        anchor_length=32,
        patch_width_ft=args.patch_width_ft,
        core_width_ft=args.core_width_ft,
        anchor_width_ft=args.anchor_width_ft,
        training=True,
        allow_synthetic_canonical_context=args.allow_synthetic_canonical_context,
        mask_config=CanonicalMaskSamplingConfig(),
        seed=args.seed,
    )
    rows = []
    examples: dict[str, dict[str, object]] = {}
    count = min(args.samples, len(dataset))
    for index in range(count):
        sample = dataset[index]
        md = sample["md"].numpy()
        core = sample["supervision_region"].numpy() > 0.5
        available = sample["canonical_mask"].numpy() > 0.5
        step = float(np.median(np.diff(md)))
        hidden_core = core & ~available
        visible_end_md = float(sample["visible_end_md"])
        future_leak = available & (md > visible_end_md + 1.0e-4)
        mode = str(sample["mask_mode"])
        rows.append(
            {
                "well_id": sample["well_id"],
                "mask_mode": mode,
                "patch_span_ft": float(md[-1] - md[0]),
                "grid_step_ft": step,
                "core_points": int(core.sum()),
                "core_support_ft": float(core.sum() * step),
                "hidden_core_points": int(hidden_core.sum()),
                "hidden_core_support_ft": float(hidden_core.sum() * step),
                "hidden_core_fraction": float(hidden_core.sum() / max(core.sum(), 1)),
                "future_canonical_leak_points": int(future_leak.sum()),
                "anchor_valid_points": int(sample["anchor_mask"].sum()),
            }
        )
        examples.setdefault(mode, sample)

    mode_counts = {
        mode: sum(row["mask_mode"] == mode for row in rows)
        for mode in sorted({row["mask_mode"] for row in rows})
    }
    summary = {
        "samples": len(rows),
        "train_wells": len(base.cases),
        "eligible_wells": len(dataset.valid_case_indices),
        "excluded_short_wells": dataset.excluded_short_wells,
        "protocol": (
            "masked-context" if args.allow_synthetic_canonical_context
            else "conditional-clean"
        ),
        "future_canonical_leak_points": int(
            sum(row["future_canonical_leak_points"] for row in rows)
        ),
        "requested_patch_width_ft": args.patch_width_ft,
        "requested_core_width_ft": args.core_width_ft,
        "requested_anchor_width_ft": args.anchor_width_ft,
        "mode_counts": mode_counts,
        "mode_fractions": {key: value / max(len(rows), 1) for key, value in mode_counts.items()},
        "patch_span_ft": quantiles([row["patch_span_ft"] for row in rows]),
        "grid_step_ft": quantiles([row["grid_step_ft"] for row in rows]),
        "core_support_ft": quantiles([row["core_support_ft"] for row in rows]),
        "hidden_core_support_ft": quantiles([row["hidden_core_support_ft"] for row in rows]),
        "hidden_core_fraction": quantiles([row["hidden_core_fraction"] for row in rows]),
    }
    with (args.out_dir / "patches.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_examples(examples, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
