#!/usr/bin/env python3
"""Plot a compact visual audit panel for complete-PF checkpoint results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = []
    for case_dir in sorted(path for path in args.audit_root.iterdir() if path.is_dir()):
        archive_path = case_dir / "full_pf_shape_scores.npz"
        summary_path = case_dir / "summary.json"
        if not archive_path.exists() or not summary_path.exists():
            continue
        archive = np.load(archive_path, allow_pickle=False)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cases.append((case_dir.name, archive, summary))
    if not cases:
        raise RuntimeError(f"no complete-PF audits found below {args.audit_root}")

    columns = 2
    rows = int(np.ceil(len(cases) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(17, 4.5 * rows), squeeze=False)
    for axis, (well_id, archive, summary) in zip(axes.flat, cases):
        md = np.asarray(archive["md"], dtype=np.float32)
        paths = np.asarray(archive["paths"], dtype=np.float32)
        truth = np.asarray(archive["truth"], dtype=np.float32)
        shape_index = int(summary["shape_selected_index"])
        oracle_index = int(summary["bank_oracle_index"])
        pf_index = int(summary["pf_lineage_selected_index"])
        axis.plot(md, paths[0], color="#2563eb", lw=1.0, alpha=0.75, label="anchor candidate")
        axis.plot(md, paths[pf_index], color="#f59e0b", lw=0.9, alpha=0.75, label="PF selected")
        axis.plot(md, paths[shape_index], color="#dc2626", lw=1.5, label="shape selected", zorder=3)
        axis.plot(md, paths[oracle_index], color="#16a34a", lw=1.25, ls="--", label="bank oracle", zorder=4)
        axis.plot(md, truth, color="black", lw=2.0, label="truth", zorder=5)
        axis.set_title(
            f"{well_id} | selected {summary['shape_selected_rmse_ft']:.2f} ft | "
            f"oracle {summary['bank_oracle_rmse_ft']:.2f} ft | "
            f"truth rank {summary['truth_shape_rank']}"
        )
        axis.set_xlabel("MD (ft)")
        axis.set_ylabel("TVT (ft)")
        axis.grid(alpha=0.18)
    for axis in axes.flat[len(cases):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.972),
        ncol=5,
        frameon=True,
    )
    figure.suptitle("Checkpoint epoch 31: complete-PF visual audit", y=0.995, fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
