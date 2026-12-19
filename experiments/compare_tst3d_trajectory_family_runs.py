#!/usr/bin/env python3
"""Compare trained TST3D trajectory-family runs on matched validation samples."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_geological_feature_pyramid_real_npz_audit import RealWellStore, mean_rows, split_indices  # noqa: E402
from experiments.run_hiformer_typewell_reader_npz import build_gpu_well_cache  # noqa: E402
from experiments.train_tst3d_learned_matcher_npz import evaluate  # noqa: E402
from models.tst3d_neural_reader import TST3DLearnedMatcher, TST3DLearnedMatcherConfig  # noqa: E402


def load_run_args(run_dir: Path, overrides: argparse.Namespace) -> SimpleNamespace:
    cfg_path = run_dir / "config.json"
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = dict(payload["args"])
    args["data_root"] = overrides.data_root or args.get("data_root", "data/npz/rogii")
    args["val_samples"] = overrides.val_samples
    args["eval_batch_size"] = overrides.eval_batch_size
    args["crop_len"] = overrides.crop_len or args.get("crop_len", 512)
    args["points"] = overrides.points or args.get("points", 64)
    args["max_val_wells"] = overrides.max_val_wells or args.get("max_val_wells", 128)
    args["cache_wells"] = overrides.cache_wells
    return SimpleNamespace(**args)


def load_model(run_dir: Path, device: torch.device) -> TST3DLearnedMatcher:
    checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    cfg_payload = dict(checkpoint["config"])
    valid_fields = {field.name for field in fields(TST3DLearnedMatcherConfig)}
    cfg = TST3DLearnedMatcherConfig(**{k: v for k, v in cfg_payload.items() if k in valid_fields})
    model = TST3DLearnedMatcher(cfg).to(device)
    state = {
        key: value
        for key, value in checkpoint["model"].items()
        if not key.startswith("candidate_")
    }
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted({key for row in rows for key in row if key not in {"eval_seed"}})
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows if key in row and math.isfinite(float(row[key]))], dtype=float)
        if values.size == 0:
            continue
        out[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return out


def compare_run(
    name: str,
    run_dir: Path,
    store: RealWellStore,
    gpu_cache: dict[int, dict[str, torch.Tensor | str]] | None,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, object]:
    run_args = load_run_args(run_dir, args)
    model = load_model(run_dir, device)
    _, val_indices = split_indices(
        len(store),
        run_args.val_fraction,
        run_args.seed,
        run_args.max_train_wells,
        run_args.max_val_wells,
    )
    rows = []
    for eval_seed in args.eval_seeds:
        row = evaluate(model, store, val_indices, gpu_cache, run_args, device, int(eval_seed))
        row["eval_seed"] = float(eval_seed)
        rows.append(row)
    summary = summarize(rows)
    return {
        "name": name,
        "run_dir": str(run_dir),
        "checkpoint_step": int(torch.load(run_dir / "best.pt", map_location="cpu").get("step", -1)),
        "rows": rows,
        "summary": summary,
    }


def parse_run(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        return name, Path(path)
    path = Path(value)
    return path.name, path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="name=path or path. Can be repeated.")
    p.add_argument("--out", default="outputs/tst3d_family_comparison.json")
    p.add_argument("--data-root", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu-data-cache", action="store_true")
    p.add_argument("--cache-wells", type=int, default=768)
    p.add_argument("--val-samples", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=96)
    p.add_argument("--crop-len", type=int, default=0)
    p.add_argument("--points", type=int, default=0)
    p.add_argument("--max-val-wells", type=int, default=0)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505, 606, 707, 808])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    runs = [parse_run(item) for item in args.run]
    first_args = load_run_args(runs[0][1], args)
    store = RealWellStore(Path(first_args.data_root), max_cache=args.cache_wells)
    gpu_cache = None
    if args.gpu_data_cache:
        gpu_cache = build_gpu_well_cache(store, list(range(len(store))), device=device)

    result = {
        "eval_seeds": args.eval_seeds,
        "val_samples": args.val_samples,
        "runs": [compare_run(name, run_dir, store, gpu_cache, device, args) for name, run_dir in runs],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
