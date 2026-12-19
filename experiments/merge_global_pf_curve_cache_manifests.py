#!/usr/bin/env python3
"""Merge independently generated PF cache shard manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pattern", default="manifest.shard*.json")
    parser.add_argument("--output", default="manifest.json")
    args = parser.parse_args()
    paths = sorted(args.cache.glob(args.pattern))
    if not paths:
        raise FileNotFoundError(f"no manifests matching {args.pattern}")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    records: dict[str, dict] = {}
    failures: list[dict] = []
    for payload in payloads:
        for record in payload["wells"]:
            records[str(record["well_id"])] = record
        failures.extend(payload.get("failures", []))
    merged = dict(payloads[0])
    merged["wells"] = sorted(records.values(), key=lambda row: row["well_id"])
    merged["failures"] = failures
    merged["merged_shards"] = [path.name for path in paths]
    output = args.cache / args.output
    output.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    counts = {
        split: sum(record["split"] == split for record in merged["wells"])
        for split in ("train", "validation")
    }
    print(
        json.dumps(
            {
                "output": str(output),
                "wells": len(merged["wells"]),
                "failures": len(failures),
                **counts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
