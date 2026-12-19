#!/usr/bin/env python3
"""Benchmark vectorized coarse candidates and physical patches on Torch devices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.contextual_typewell_candidates import (  # noqa: E402
    ContextualCandidateConfig,
    horizontal_physical_patches,
    scalar_topk_candidates,
    warped_typewell_patches,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    config = ContextualCandidateConfig()
    offsets = torch.tensor(config.md_offsets_ft, device=device)
    rates = torch.tensor(config.rate_bank, device=device)
    results = []
    for batch_size in args.batch_sizes:
        signal = torch.randn(batch_size, args.n_md, device=device, dtype=dtype)
        residual = torch.randn_like(signal)
        typewell = torch.randn(batch_size, args.n_tvt, device=device, dtype=dtype)
        md = torch.linspace(0.0, 5000.0, args.n_md, device=device).repeat(batch_size, 1)
        tvt = torch.linspace(10000.0, 11000.0, args.n_tvt, device=device).repeat(batch_size, 1)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for iteration in range(args.repeats + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            candidates = scalar_topk_candidates(signal, typewell, tvt, config.coarse_top_k)
            horizontal, horizontal_mask = horizontal_physical_patches(
                torch.stack([signal, residual], dim=1), md, offsets
            )
            warped, warped_mask = warped_typewell_patches(
                typewell, tvt, candidates["candidate_tvt"], rates, offsets
            )
            checksum = (
                horizontal.square().mean()
                + warped.square().mean()
                + horizontal_mask.float().mean()
                + warped_mask.float().mean()
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            duration = time.perf_counter() - started
            if iteration > 0:
                elapsed.append(duration)
        results.append(
            {
                "batch_size": batch_size,
                "mean_ms": 1000.0 * sum(elapsed) / len(elapsed),
                "examples_per_second": batch_size / (sum(elapsed) / len(elapsed)),
                "peak_memory_mb": (
                    torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
                ),
                "warped_shape": list(warped.shape),
                "checksum": float(checksum.cpu()),
            }
        )
        del signal, residual, typewell, md, tvt, candidates, horizontal, warped
    report = {"device": str(device), "dtype": args.dtype, "results": results}
    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
