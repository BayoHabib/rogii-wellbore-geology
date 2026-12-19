from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def format_record(record: dict[str, object], total_epochs: int) -> str:
    epoch = int(record["epoch"])
    elapsed = float(record.get("sec", 0.0))
    eta_hours = elapsed / max(1, epoch) * max(0, total_epochs - epoch) / 3600.0
    improved = " | BEST" if bool(record.get("improved", False)) else ""
    return (
        f"epoch {epoch:03d}/{total_epochs:03d} | "
        f"loss {float(record['train_loss']):.5f} | "
        f"future_rmse {float(record['score']):.5f} | "
        f"best {float(record['best_score']):.5f} | "
        f"lr {float(record['lr']):.2e} | "
        f"{float(record['train_samples_per_sec']):.1f} samples/s | "
        f"gpu {float(record['peak_gpu_memory_gb']):.1f} GB | "
        f"epoch {float(record['train_epoch_sec']):.1f}s | "
        f"ETA {eta_hours:.2f}h{improved}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a compact training log from JSONL progress.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    args = parser.parse_args()

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    total_epochs = int(config["epochs"])
    source = args.run_dir / "training_progress.jsonl"
    destination = args.run_dir / "progress.log"
    seen = 0
    destination.write_text("", encoding="utf-8")

    while True:
        if source.exists():
            lines = source.read_text(encoding="utf-8").splitlines()
            fresh = lines[seen:]
            if fresh:
                with destination.open("a", encoding="utf-8") as output:
                    for line in fresh:
                        output.write(format_record(json.loads(line), total_epochs) + "\n")
                seen = len(lines)
        if (args.run_dir / "summary.json").exists():
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
