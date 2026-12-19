#!/usr/bin/env python3
"""Build a compact, stratified synthetic scenario bank offline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.synthetic_typewell_scenarios import (  # noqa: E402
    DEFAULT_FAMILY_WEIGHTS,
    FAMILY_NAMES,
    generate_scenario_bank,
    save_scenario_bank,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priors", type=Path, default=ROOT / "outputs/trajectory_priors/velocity_priors.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data/scenarios/typewell_pretrain_scenarios_v5.npz")
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--knot-count", type=int, default=48)
    parser.add_argument("--max-layers", type=int, default=6)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--mcmc-fraction", type=float, default=0.20)
    parser.add_argument("--mcmc-burn-in", type=int, default=120)
    parser.add_argument("--mcmc-thin", type=int, default=5)
    parser.add_argument("--family-weights-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.priors.read_text(encoding="utf-8"))
    population = payload.get("population", payload)
    weights = dict(DEFAULT_FAMILY_WEIGHTS)
    if args.family_weights_json:
        weights.update(json.loads(args.family_weights_json))
    start = time.perf_counter()
    bank = generate_scenario_bank(
        size=args.size,
        seed=args.seed,
        population=population,
        family_weights=weights,
        knot_count=args.knot_count,
        max_layers=args.max_layers,
        validation_fraction=args.validation_fraction,
        mcmc_fraction=args.mcmc_fraction,
        mcmc_burn_in=args.mcmc_burn_in,
        mcmc_thin=args.mcmc_thin,
    )
    save_scenario_bank(bank, args.out)
    summary = {
        "path": str(args.out),
        "size": len(bank),
        "train": int((bank.split == 0).sum()),
        "validation": int((bank.split == 1).sum()),
        "mcmc_sampled": int(bank.mcmc_sampled.sum()),
        "families": {
            name: {
                "total": int((bank.family_id == family_id).sum()),
                "validation": int(((bank.family_id == family_id) & (bank.split == 1)).sum()),
            }
            for family_id, name in enumerate(FAMILY_NAMES)
        },
        "seconds": time.perf_counter() - start,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
