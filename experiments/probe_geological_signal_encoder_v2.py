#!/usr/bin/env python3
"""Measure end-to-end throughput for candidate-conditioned encoder batches."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_geological_signal_encoder import load_grouped_typewells  # noqa: E402
from experiments.train_geological_signal_encoder_v2 import run_phase  # noqa: E402
from models.geological_encoder_hybrid_data import (  # noqa: E402
    CpuGeologicalBatchStream,
    build_geological_batch_loader,
)
from models.geological_encoder_pretraining_v2 import (  # noqa: E402
    CandidateConditionedGeologicalPretrainer,
    GeologicalEncoderV2LossConfig,
)
from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.synthetic_typewell_scenarios import load_scenario_bank  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typewell-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--scenario-bank",
        type=Path,
        default=Path("data/scenarios/typewell_pretrain_scenarios_v5.npz"),
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(64, 128, 256, 512))
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=12)
    parser.add_argument("--window-points", type=int, default=256)
    parser.add_argument("--window-length-ft", type=float, default=256.0)
    parser.add_argument("--offset-ft", nargs="+", type=float, default=(-8.0, -4.0, 4.0, 8.0))
    parser.add_argument("--train-offset-count", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--max-typewells", type=int, default=None)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def shutdown_loader(loader) -> None:
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    typewells, _, _ = load_grouped_typewells(
        args.typewell_dir, 0.05, args.max_typewells, args.seed
    )
    bank = load_scenario_bank(args.scenario_bank)
    amp_dtype = (
        None
        if args.amp == "off"
        else torch.bfloat16
        if args.amp == "bf16"
        else torch.float16
    )
    results: list[dict[str, object]] = []
    for batch_size in args.batch_sizes:
        loader = None
        try:
            stream = CpuGeologicalBatchStream(
                typewells,
                bank,
                batch_size=batch_size,
                window_points=args.window_points,
                window_length_ft=args.window_length_ft,
                offset_ft=tuple(args.offset_ft),
                offset_count=args.train_offset_count,
                seed=args.seed + batch_size,
            )
            loader = build_geological_batch_loader(
                stream,
                workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                pin_memory=device.type == "cuda",
            )
            config = GeologicalSignalEncoderConfig(
                sample_spacing_ft=args.window_length_ft / max(args.window_points - 1, 1)
            )
            model = CandidateConditionedGeologicalPretrainer(
                GeologicalSignalEncoder(config)
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4)
            loss_config = GeologicalEncoderV2LossConfig()
            run_phase(
                model,
                loader,
                optimizer,
                None,
                loss_config,
                device=device,
                steps=args.warmup_steps,
                train=True,
                amp_dtype=amp_dtype,
                grad_clip=1.0,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            metrics, timing = run_phase(
                model,
                loader,
                optimizer,
                None,
                loss_config,
                device=device,
                steps=args.measure_steps,
                train=True,
                amp_dtype=amp_dtype,
                grad_clip=1.0,
            )
            result = {
                "batch_size": batch_size,
                "status": "ok",
                "loss": metrics["loss"],
                **timing,
                "peak_cuda_memory_mb": (
                    float(torch.cuda.max_memory_allocated(device) / 1024**2)
                    if device.type == "cuda"
                    else None
                ),
            }
        except torch.cuda.OutOfMemoryError as error:
            result = {"batch_size": batch_size, "status": "oom", "error": str(error)}
        finally:
            if loader is not None:
                shutdown_loader(loader)
            if "model" in locals():
                del model
            if "optimizer" in locals():
                del optimizer
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results.append(result)
        print(json.dumps(result), flush=True)
    valid = [result for result in results if result["status"] == "ok"]
    selected = max(valid, key=lambda item: item["examples_per_second"]) if valid else None
    report = {"selected": selected, "results": results}
    print(json.dumps({"selected": selected}, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
