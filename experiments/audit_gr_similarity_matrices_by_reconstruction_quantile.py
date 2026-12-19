#!/usr/bin/env python3
"""Compare learned GR/Typewell similarity matrices by reconstruction difficulty."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_masked_canonical_denoiser_run import load_model, metrics, predict  # noqa: E402
from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
    split_real_well_typewell_grouped_fold,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    build_physical_anchor,
    normalize_xy_to_anchor,
)
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    physical_overlapping_canonical_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best_rmse_model.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quantiles", default="0,0.1,0.25,0.5,0.75,0.9,1")
    return parser.parse_args()


@torch.inference_mode()
def learned_similarity(
    model,
    signal: torch.Tensor,
    typewell: torch.Tensor,
    clean: torch.Tensor,
    visible: torch.Tensor,
    md: np.ndarray,
    training_args: dict,
    device: torch.device,
) -> np.ndarray:
    """Return the model's pre-U-Net mean grouped correlation on a complete well."""
    horizontal = signal.to(device)[None]
    canonical = clean.to(device)[None]
    mask = visible.to(device)[None].float()
    typewell = typewell.to(device)[None]
    known = canonical * mask
    channels = torch.stack(
        [horizontal, known, mask, (horizontal - known) * mask], dim=1
    )
    horizontal_features = model.horizontal_encoder(channels)
    anchor = build_physical_anchor(
        signal, clean, visible, md,
        int(training_args["anchor_samples"]),
        float(training_args["anchor_width_ft"]),
    )
    scale, shift = model.anchor_encoder(
        anchor[0].to(device)[None],
        anchor[1].to(device)[None],
        anchor[2].to(device)[None],
    )
    horizontal_features = horizontal_features * (1.0 + scale[:, :, None])
    horizontal_features = horizontal_features + shift[:, :, None]
    typewell_features = model.typewell_encoder(typewell)
    similarity = model.correlation(horizontal_features, typewell_features).mean(dim=1)
    return similarity[0].float().cpu().numpy()


@torch.inference_mode()
def final_matching_probabilities(
    model,
    signal: torch.Tensor,
    typewell: torch.Tensor,
    clean: torch.Tensor,
    visible: torch.Tensor,
    md_values: np.ndarray,
    training_args: dict,
    device: torch.device,
    horizontal_xy: torch.Tensor | None = None,
) -> np.ndarray:
    """Run the exact physical-window overlap-add inference for one input signal."""
    signal = signal.to(device)[None]
    typewell = typewell.to(device)[None]
    clean = clean.to(device)[None]
    visible = visible.to(device)[None]
    md = torch.as_tensor(md_values, dtype=torch.float32, device=device)[None]
    anchor = build_physical_anchor(
        signal[0].cpu(), clean[0].cpu(), visible[0].cpu(), md_values,
        int(training_args["anchor_samples"]),
        float(training_args["anchor_width_ft"]),
    )
    output = physical_overlapping_canonical_reconstruction(
        model, md, signal, typewell, clean * visible, visible,
        anchor[0].to(device)[None], anchor[1].to(device)[None], anchor[2].to(device)[None],
        patch_width_ft=float(training_args["patch_width_ft"]),
        core_width_ft=float(training_args["core_width_ft"]),
        stride_ft=float(training_args["inference_stride_ft"]),
        patch_samples=int(training_args["patch_samples"]),
        window_batch_size=int(training_args["validation_window_batch_size"]),
        return_probabilities=True,
        horizontal_xy=horizontal_xy,
    )
    return output["probabilities"][0].float().cpu().numpy()


def row_percentile_ranks(similarity: np.ndarray) -> np.ndarray:
    order = np.argsort(similarity, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    row = np.arange(similarity.shape[0])[:, None]
    ranks[row, order] = np.linspace(0.0, 1.0, similarity.shape[1], dtype=np.float32)[None]
    return ranks


def similarity_metrics(
    similarity: np.ndarray,
    tvt_grid: np.ndarray,
    true_tvt: np.ndarray,
    future: np.ndarray,
) -> dict[str, float]:
    nearest = np.abs(tvt_grid[None] - true_tvt[:, None]).argmin(axis=1)
    true_score = similarity[np.arange(len(similarity)), nearest]
    true_rank = (similarity <= true_score[:, None]).mean(axis=1)
    output = {
        "true_rank_median": float(np.median(true_rank[future])),
        "true_rank_q10": float(np.quantile(true_rank[future], 0.10)),
        "argmax_rmse_ft": float(
            np.sqrt(np.mean(np.square(tvt_grid[similarity.argmax(axis=1)][future] - true_tvt[future])))
        ),
    }
    for top_k in (20, 64):
        indices = np.argpartition(similarity, -top_k, axis=1)[:, -top_k:]
        distance = np.min(np.abs(tvt_grid[indices] - true_tvt[:, None]), axis=1)
        for tolerance in (1.0, 2.0, 5.0):
            output[f"recall{top_k}_{int(tolerance)}ft"] = float(
                np.mean(distance[future] <= tolerance)
            )
    return output


def select_quantiles(rows: list[dict], quantiles: list[float]) -> list[tuple[float, dict]]:
    errors = np.asarray([float(row["reconstruction_rmse"]) for row in rows])
    selected: list[tuple[float, dict]] = []
    used: set[int] = set()
    for quantile in quantiles:
        target = float(np.quantile(errors, quantile))
        candidates = np.argsort(np.abs(errors - target))
        index = next((int(i) for i in candidates if int(i) not in used), int(candidates[0]))
        used.add(index)
        selected.append((quantile, rows[index]))
    return selected


def save_figure(selected, records, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        len(selected), 4, figsize=(25, 3.65 * len(selected)), squeeze=False,
        gridspec_kw={"width_ratios": [1.15, 1.0, 1.0, 1.0]},
    )
    labels = (("observed", "GR_h"), ("target", "GR_clean"), ("prediction", "GR_recons"))
    for row_index, (quantile, row) in enumerate(selected):
        record = records[row["well_id"]]
        md = record["md"]
        future = ~record["visible"]
        trace_axis = axes[row_index, 0]
        trace_axis.plot(md, record["observed"], color="0.65", lw=0.65, label="GR_h")
        trace_axis.plot(md, record["target"], color="black", lw=1.0, label="GR_clean")
        trace_axis.plot(md, record["prediction"], color="#2563eb", lw=0.9, label="GR_recons")
        trace_axis.axvspan(md[future][0], md[future][-1], color="#dc2626", alpha=0.035)
        trace_axis.set_title(
            f"Q{quantile:.2f} | {row['well_id']} | RMSE={row['reconstruction_rmse']:.3f}"
        )
        trace_axis.set_xlabel("MD (ft)")
        trace_axis.legend(fontsize=7, ncol=3)

        for column, (_, label) in enumerate(labels, start=1):
            axis = axes[row_index, column]
            matrix = row_percentile_ranks(record[f"similarity_{label}"])
            axis.imshow(
                matrix,
                origin="lower",
                aspect="auto",
                extent=[record["tvt_grid"][0], record["tvt_grid"][-1], md[0], md[-1]],
                cmap="magma",
                vmin=0.90,
                vmax=1.0,
                interpolation="nearest",
            )
            axis.plot(record["true_tvt"], md, color="#22d3ee", lw=0.9, label="TVT vrai")
            best = record["tvt_grid"][record[f"similarity_{label}"].argmax(axis=1)]
            axis.plot(best, md, color="white", lw=0.45, alpha=0.7, label="argmax")
            metric = row[f"{label}_metrics"]
            axis.set_title(
                f"{label} | rang vrai med={metric['true_rank_median']:.3f} | "
                f"R64@5={metric['recall64_5ft']:.3f}"
            )
            axis.set_xlabel("TVT (ft)")
            if column == 1:
                axis.set_ylabel("MD (ft)")
    figure.suptitle(
        "Matrice probabiliste finale GR-Typewell par quantile de RMSE\n"
        "Couleur = rang du candidat dans chaque ligne (top 10 % affiche); cyan = TVT vrai; blanc = argmax",
        fontsize=15,
        y=0.998,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.986))
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.run_dir / args.checkpoint, device)
    training_args = checkpoint["training_args"]
    paths = sorted(args.npz_root.glob("*.npz"))
    if training_args.get("split_mode", "well") == "typewell-exact":
        _, validation_paths = split_real_well_typewell_grouped_fold(
            paths, int(training_args["fold"]), int(training_args["n_folds"]),
            int(training_args.get("split_seed", training_args["seed"])),
        )
    else:
        _, validation_paths = split_real_well_fold(
            paths, int(training_args["fold"]), int(training_args["n_folds"])
        )
    cases = CanonicalSignalRealWellDataset(
        validation_paths, int(training_args["n_md"]), int(training_args["n_tvt"]),
        float(training_args["visible_frac"]), 1, False, int(training_args["seed"]),
    )
    records = predict(model, cases, device, training_args)
    rows: list[dict] = []
    for index, case in enumerate(cases.cases):
        well_id = str(case["well_id"])
        record = records[well_id]
        sample = cases[index]
        normalized_xy = normalize_xy_to_anchor(
            sample["h_xy"].float(), sample["visible_mask"].float(),
            float(training_args.get("xy_scale_ft", training_args["patch_width_ft"])),
        ).to(device)[None]
        record["t_gr"] = sample["t_gr"].numpy()
        reconstruction_metrics = metrics(record, record["prediction"])
        row: dict = {
            "well_id": well_id,
            "reconstruction_rmse": reconstruction_metrics["rmse"],
        }
        for signal_key, label in (("observed", "GR_h"), ("target", "GR_clean"), ("prediction", "GR_recons")):
            if label == "GR_h":
                similarity = record["probabilities"]
            else:
                similarity = final_matching_probabilities(
                    model,
                    torch.from_numpy(record[signal_key]).float(),
                    sample["t_gr"].float(),
                    sample["clean_gr"].float(),
                    sample["visible_mask"].float(),
                    np.asarray(case["md"], dtype=np.float32),
                    training_args,
                    device,
                    normalized_xy if model.config.use_xy_geometry else None,
                )
            record[f"similarity_{label}"] = similarity
            diagnostic = similarity_metrics(
                similarity, record["tvt_grid"], record["true_tvt"], ~record["visible"]
            )
            row[f"{label}_metrics"] = diagnostic
            row.update({f"{label}_{key}": value for key, value in diagnostic.items()})
        rows.append(row)

    quantile_values = [float(value) for value in args.quantiles.split(",")]
    selected = select_quantiles(rows, quantile_values)
    save_figure(selected, records, args.out_dir / "similarity_matrices_by_rmse_quantile.png")

    flat_rows = [{key: value for key, value in row.items() if not key.endswith("_metrics")} for row in rows]
    with (args.out_dir / "per_well_similarity_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_wells": len(rows),
        "selected": [
            {"quantile": quantile, **{key: value for key, value in row.items() if key.endswith("rmse") or key == "well_id"}}
            for quantile, row in selected
        ],
        "aggregate": {
            label: {
                metric: float(np.mean([row[f"{label}_{metric}"] for row in rows]))
                for metric in ("true_rank_median", "true_rank_q10", "argmax_rmse_ft", "recall20_1ft", "recall20_2ft", "recall20_5ft", "recall64_1ft", "recall64_2ft", "recall64_5ft")
            }
            for label in ("GR_h", "GR_clean", "GR_recons")
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
