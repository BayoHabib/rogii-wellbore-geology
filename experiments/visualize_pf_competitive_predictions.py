#!/usr/bin/env python3
"""Visualize listwise PF selections on easy and difficult validation wells."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geological_signal_encoder import GeologicalSignalEncoder, GeologicalSignalEncoderConfig  # noqa: E402
from models.pf_competitive_trajectory_scorer import PFCompetitiveTrajectoryScorer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--easy-count", type=int, default=3)
    parser.add_argument("--hard-count", type=int, default=3)
    parser.add_argument("--selected-wells", nargs="*", default=())
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def anchor_rmse(segments: list[dict[str, torch.Tensor]]) -> float:
    squared, count = 0.0, 0
    for segment in segments:
        anchor = int(segment["anchor_indicator"].to(torch.int64).argmax())
        error = float(segment["candidate_error_ft"][anchor])
        length = int(segment["candidate_tvt"].shape[-1])
        squared += length * error * error
        count += length
    return float(np.sqrt(squared / max(count, 1)))


def select_wells(cache: Path, easy_count: int, hard_count: int) -> list[dict[str, object]]:
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for record in manifest["wells"]:
        if record["split"] != "validation":
            continue
        shard = cache / record["file"]
        if not shard.exists():
            continue
        payload = torch.load(shard, map_location="cpu", weights_only=True)
        rows.append({
            "well_id": record["well_id"],
            "file": record["file"],
            "segments": int(record["segments"]),
            "anchor_rmse_ft": anchor_rmse(payload["segments"]),
        })
    rows.sort(key=lambda row: float(row["anchor_rmse_ft"]))
    easy = [{**row, "difficulty": "easy"} for row in rows[: int(easy_count)]]
    hard = [{**row, "difficulty": "difficult"} for row in rows[-int(hard_count) :]]
    return easy + hard


def load_model(checkpoint_path: Path, device: torch.device) -> PFCompetitiveTrajectoryScorer:
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(**checkpoint["encoder_config"]))
    model = PFCompetitiveTrajectoryScorer(encoder)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def batch_segment(segment: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value[None].to(device)
        for key, value in segment.items()
        if key not in {"start_md", "end_md"}
    }


@torch.inference_mode()
def evaluate_well(model, segments, device):
    paths = {"md": [], "true": [], "selected": [], "physical": [], "anchor": []}
    rows = []
    for number, segment in enumerate(segments):
        batch = batch_segment(segment, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            learned_score = model(batch)["score"][0].float().cpu()
        error = segment["candidate_error_ft"].float()
        learned = int(learned_score.argmax())
        physical = int(segment["physical_score"].argmax())
        oracle = int(error.argmin())
        anchor = int(segment["anchor_indicator"].to(torch.int64).argmax())
        length = int(segment["candidate_tvt"].shape[-1])
        start, end = float(segment["start_md"]), float(segment["end_md"])
        md = np.linspace(start + (end - start) / length, end, length)
        paths["md"].append(md)
        for name, index in (("true", oracle), ("selected", learned), ("physical", physical), ("anchor", anchor)):
            paths[name].append(segment["candidate_tvt"][index].float().numpy())
        rows.append({
            "segment": number,
            "start_md": start,
            "end_md": end,
            "selected_rmse_ft": float(error[learned]),
            "physical_rmse_ft": float(error[physical]),
            "anchor_rmse_ft": float(error[anchor]),
            "selected_anchor": int(learned == anchor),
        })
    return {name: np.concatenate(value) for name, value in paths.items()}, rows


def pooled(rows, key):
    return float(np.sqrt(np.mean([float(row[key]) ** 2 for row in rows])))


def plot_well(paths, rows, well_id, difficulty, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(15, 8), gridspec_kw={"height_ratios": [2.3, 1]}, constrained_layout=True)
    ax = axes[0]
    ax.plot(paths["md"], paths["true"], color="black", lw=2.0, label="TVT vrai")
    ax.plot(paths["md"], paths["selected"], color="#d62728", lw=1.4, label=f"Scorer appris ({pooled(rows, 'selected_rmse_ft'):.2f} ft)")
    ax.plot(paths["md"], paths["physical"], color="#1f77b4", lw=1.1, alpha=0.85, label=f"Score PF ({pooled(rows, 'physical_rmse_ft'):.2f} ft)")
    ax.plot(paths["md"], paths["anchor"], color="#2ca02c", lw=1.1, label=f"Ancre ({pooled(rows, 'anchor_rmse_ft'):.2f} ft)")
    for row in rows[1:]:
        ax.axvline(row["start_md"], color="0.75", lw=0.5)
    ax.set_title(f"{well_id} - validation {difficulty}")
    ax.set_ylabel("TVT (ft)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, fontsize=9)
    x = np.arange(len(rows))
    width = 0.27
    axes[1].bar(x - width, [row["selected_rmse_ft"] for row in rows], width, color="#d62728", label="Scorer")
    axes[1].bar(x, [row["physical_rmse_ft"] for row in rows], width, color="#1f77b4", label="PF")
    axes[1].bar(x + width, [row["anchor_rmse_ft"] for row in rows], width, color="#2ca02c", label="Ancre")
    axes[1].set_xlabel("Segment de 256 ft")
    axes[1].set_ylabel("RMSE TVT (ft)")
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(ncol=3, fontsize=9)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selection = select_wells(args.cache, args.easy_count, args.hard_count)
    (args.out_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)
    if args.selection_only:
        return
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --selection-only is used")
    selected_ids = set(args.selected_wells) if args.selected_wells else {row["well_id"] for row in selection}
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    model = load_model(args.checkpoint, device)
    summaries = []
    for row in selection:
        if row["well_id"] not in selected_ids:
            continue
        payload = torch.load(args.cache / row["file"], map_location="cpu", weights_only=True)
        paths, segment_rows = evaluate_well(model, payload["segments"], device)
        plot_well(paths, segment_rows, row["well_id"], row["difficulty"], args.out_dir / f"{row['well_id']}_{row['difficulty']}.png")
        summaries.append({
            **row,
            "selected_rmse_ft": pooled(segment_rows, "selected_rmse_ft"),
            "physical_rmse_ft": pooled(segment_rows, "physical_rmse_ft"),
            "anchor_recomputed_rmse_ft": pooled(segment_rows, "anchor_rmse_ft"),
            "anchor_selection_rate": float(np.mean([item["selected_anchor"] for item in segment_rows])),
        })
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
