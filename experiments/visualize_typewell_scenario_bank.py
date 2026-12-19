#!/usr/bin/env python3
"""Render one validation example per synthetic TVT scenario family."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.synthetic_typewell_scenarios import FAMILY_NAMES, load_scenario_bank, render_scenario  # noqa: E402


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = max(1.4826 * mad, float(np.std(values)), 1.0e-6)
    return ((values - median) / scale).astype(np.float32)


def load_typewell(npz_root: Path, n_tvt: int) -> tuple[np.ndarray, np.ndarray]:
    for path in sorted(npz_root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            tvt = np.asarray(payload["t_TVT"], dtype=np.float64)
            gr = np.asarray(payload["t_GR"], dtype=np.float64)
        valid = np.isfinite(tvt) & np.isfinite(gr)
        if int(valid.sum()) < 32:
            continue
        order = np.argsort(tvt[valid], kind="stable")
        tvt, gr = tvt[valid][order], gr[valid][order]
        unique, index = np.unique(tvt, return_index=True)
        gr = gr[index]
        if len(unique) < 32:
            continue
        grid = np.linspace(float(unique[0]), float(unique[-1]), n_tvt)
        return grid.astype(np.float32), robust_z(np.interp(grid, unique, gr))
    raise RuntimeError(f"No valid typewell found under {npz_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=ROOT / "data/scenarios/typewell_pretrain_scenarios_v4.npz")
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/typewell_scenario_bank_v4_visual")
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--seed", type=int, default=700)
    args = parser.parse_args()

    bank = load_scenario_bank(args.bank)
    tvt_grid, typewell = load_typewell(args.npz_root, args.n_tvt)
    validation = bank.indices("validation")
    selected = [int(validation[bank.family_id[validation] == family_id][0]) for family_id in range(len(FAMILY_NAMES))]

    rows = (len(FAMILY_NAMES) + 1) // 2
    fig_path, axes_path = plt.subplots(rows, 2, figsize=(15, 3.1 * rows), constrained_layout=True)
    fig_signal, axes_signal = plt.subplots(rows, 2, figsize=(15, 3.1 * rows), constrained_layout=True)
    axes_path = np.asarray(axes_path).reshape(-1)
    axes_signal = np.asarray(axes_signal).reshape(-1)

    for family_id, (name, scenario_index) in enumerate(zip(FAMILY_NAMES, selected)):
        sample = render_scenario(
            bank,
            scenario_index,
            typewell,
            n_md=args.n_md,
            augmentation_seed=args.seed + family_id,
        )
        md = np.linspace(0.0, float(bank.md_length_ft[scenario_index]), args.n_md)
        path_tvt = np.interp(sample["path"], np.arange(args.n_tvt), tvt_grid)
        n_layers = int(bank.layer_count[scenario_index])
        boundaries = bank.layer_boundaries[scenario_index, : n_layers - 1]
        boundary_tvt = np.interp(boundaries * (args.n_tvt - 1), np.arange(args.n_tvt), tvt_grid)

        ax = axes_path[family_id]
        ax.plot(md, path_tvt, color="#111827", lw=1.5)
        for boundary in boundary_tvt:
            ax.axhline(boundary, color="#dc2626", lw=0.8, alpha=0.55)
        ax.set_title(f"{name} | scenario {scenario_index}")
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.15)

        ax = axes_signal[family_id]
        ax.plot(md, sample["horizontal_gr"], color="0.45", lw=0.8, label="GR_h observed")
        ax.plot(md, sample["clean_gr"], color="#2563eb", lw=1.0, label="Typewell read at true TVT")
        ax.set_title(f"{name} | scenario {scenario_index}")
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("robust-z GR")
        ax.grid(alpha=0.15)
        if family_id == 0:
            ax.legend(fontsize=8)

    for ax in axes_path[len(FAMILY_NAMES) :]:
        ax.axis("off")
    for ax in axes_signal[len(FAMILY_NAMES) :]:
        ax.axis("off")
    fig_path.suptitle("Synthetic TVT paths by scenario family; red lines are geological layer boundaries")
    fig_signal.suptitle("Synthetic horizontal GR and direct Typewell readings")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_path.savefig(args.out_dir / "tvt_paths_by_family.png", dpi=170)
    fig_signal.savefig(args.out_dir / "gr_signals_by_family.png", dpi=170)
    plt.close(fig_path)
    plt.close(fig_signal)
    print(args.out_dir)


if __name__ == "__main__":
    main()
