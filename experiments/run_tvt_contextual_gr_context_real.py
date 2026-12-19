#!/usr/bin/env python3
"""Train ContextualTVTModel on real NPZ wells with optional GR context channels.

This runner is intentionally small and diagnostic.  It answers one question:
do explicit local GR amplitude/envelope channels improve the supervised
ContextualTVT formulation compared with the H0 anchor prior?
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models" / "tvt_contextual_dl"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_tvt_hypothesis_bundle_real import Config as BundleConfig  # noqa: E402
from run_tvt_hypothesis_bundle_real import load_case  # noqa: E402
from tvt_contextual import (  # noqa: E402
    ContextualTVTModel,
    build_single_well_batch,
    compute_supervised_losses,
    gr_context_feature_names,
)
from tvt_contextual.data import anchor_values  # noqa: E402


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/tvt_contextual_gr_context_real"
    max_wells: int = 96
    val_frac: float = 0.20
    folds: int = 1
    fold_index: int = 0
    epochs: int = 6
    seed: int = 13
    md_stride: int = 8
    typewell_step_ft: float = 4.0
    include_gr_context_features: bool = True
    amp_windows: str = "80,160,320,640"
    gr_context_smooth_width: float = 32.0
    feature_dim: int = 16
    context_dim: int = 16
    matching_window: int = 7
    corridor_max_velocity: float = 0.80
    corridor_base_width: float = 4.0
    geometry_weight: float = 0.10
    transition_weight: float = 0.05
    static_speed_weight: float = 0.02
    speed_grid: str = "-0.60,-0.35,-0.18,0.0,0.18,0.35,0.60"
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    log_every: int = 10
    device: str = "cuda"


def parse_floats(text: str) -> tuple[float, ...]:
    values = tuple(float(x.strip()) for x in str(text).split(",") if x.strip())
    if not values:
        raise ValueError(f"Empty float list: {text!r}")
    return values


def discover(data_dir: Path, max_wells: int) -> list[Path]:
    paths = sorted(data_dir.glob("*.npz"))
    if max_wells > 0:
        paths = paths[: int(max_wells)]
    if not paths:
        raise FileNotFoundError(f"No NPZ found in {data_dir}")
    return paths


def split_paths(paths: list[Path], cfg: Config) -> tuple[list[Path], list[Path]]:
    rng = random.Random(int(cfg.seed))
    paths = list(paths)
    rng.shuffle(paths)
    if int(cfg.folds) > 1:
        folds = int(cfg.folds)
        fold_index = int(cfg.fold_index)
        if not (0 <= fold_index < folds):
            raise ValueError("fold_index doit verifier 0 <= fold_index < folds.")
        val_paths = [p for i, p in enumerate(paths) if i % folds == fold_index]
        train_paths = [p for i, p in enumerate(paths) if i % folds != fold_index]
        return train_paths, val_paths
    n_val = max(1, int(round(len(paths) * float(cfg.val_frac))))
    return paths[n_val:], paths[:n_val]


def make_batch(path: Path, cfg: Config, device: torch.device, amp_windows: tuple[float, ...]):
    bundle_cfg = BundleConfig(
        data_dir=cfg.data_dir,
        md_stride=cfg.md_stride,
        typewell_step_ft=cfg.typewell_step_ft,
    )
    well, typewell = load_case(path, bundle_cfg)
    batch = build_single_well_batch(
        md=well.md,
        x=well.x,
        y=well.y,
        z=well.z,
        gr_h=well.gr,
        tvt_input=well.tvt_input,
        anchor_index=well.anchor_index,
        tvt_type=typewell.tvt,
        gr_type=typewell.gr,
        type_step=cfg.typewell_step_ft,
        include_gr_context_features=cfg.include_gr_context_features,
        amp_windows=amp_windows,
        gr_context_smooth_width=cfg.gr_context_smooth_width,
        device=device,
    )
    tvt_true = torch.tensor(well.tvt_true.tolist(), dtype=torch.float32, device=device)[None, :]
    return well.name, batch, tvt_true


def masked_rmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    with torch.no_grad():
        diff = pred[mask] - target[mask]
        if diff.numel() == 0:
            return float("nan")
        return float(torch.sqrt(torch.mean(diff.square())).detach().cpu())


def h0_rmse(batch, tvt_true: torch.Tensor) -> float:
    anchor = anchor_values(batch)
    pred = anchor[:, None].expand_as(tvt_true)
    return masked_rmse(pred, tvt_true, ~batch.observed_mask.bool())


def run_epoch(
    model: ContextualTVTModel,
    paths: list[Path],
    cfg: Config,
    device: torch.device,
    speed_grid: torch.Tensor,
    amp_windows: tuple[float, ...],
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    totals: dict[str, float] = {
        "loss": 0.0,
        "rmse": 0.0,
        "h0_rmse": 0.0,
        "state_ce": 0.0,
        "tvt": 0.0,
        "speed": 0.0,
        "kinematic": 0.0,
    }
    n_ok = 0
    n_err = 0
    order = list(paths)
    if train:
        random.shuffle(order)
    for step, path in enumerate(order, start=1):
        try:
            _, batch, tvt_true = make_batch(path, cfg, device, amp_windows)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                out = compute_supervised_losses(
                    model=model,
                    batch=batch,
                    tvt_true=tvt_true,
                    speed_grid=speed_grid,
                )
                if train:
                    out.total_loss.backward()
                    if cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
            mask = ~batch.observed_mask.bool()
            rmse = masked_rmse(out.expected_tvt, tvt_true, mask)
            base = h0_rmse(batch, tvt_true)
            totals["loss"] += float(out.total_loss.detach().cpu())
            totals["rmse"] += rmse
            totals["h0_rmse"] += base
            for key, value in out.losses.items():
                totals[key] += float(value.detach().cpu())
            n_ok += 1
            if train and (step == 1 or step % int(cfg.log_every) == 0):
                print(
                    f"[ctx-gr] ep={epoch:03d} step={step:04d}/{len(order)} "
                    f"loss={totals['loss']/n_ok:.4f} rmse={totals['rmse']/n_ok:.2f} "
                    f"h0={totals['h0_rmse']/n_ok:.2f}",
                    flush=True,
                )
        except Exception as exc:
            n_err += 1
            print(f"[ctx-gr][warn] {path.name}: {exc}", flush=True)
    denom = max(n_ok, 1)
    return {k: v / denom for k, v in totals.items()} | {"n_ok": float(n_ok), "n_err": float(n_err)}


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    amp_windows = parse_floats(cfg.amp_windows)
    feature_count = len(gr_context_feature_names(amp_windows)) if cfg.include_gr_context_features else 1
    speed_grid = torch.tensor(parse_floats(cfg.speed_grid), dtype=torch.float32, device=device)
    paths = discover(Path(cfg.data_dir), cfg.max_wells)
    train_paths, val_paths = split_paths(paths, cfg)

    model = ContextualTVTModel(
        feature_dim=cfg.feature_dim,
        context_dim=cfg.context_dim,
        matching_window=cfg.matching_window,
        geometry_weight=cfg.geometry_weight,
        transition_weight=cfg.transition_weight,
        static_speed_weight=cfg.static_speed_weight,
        corridor_max_velocity=cfg.corridor_max_velocity,
        corridor_base_width=cfg.corridor_base_width,
        gr_input_channels=feature_count,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    print(
        f"[ctx-gr] device={device} feature_count={feature_count} "
        f"train={len(train_paths)} val={len(val_paths)} speed_grid={speed_grid.detach().cpu().tolist()}",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    best_val = math.inf
    best_path = out_dir / "best_model.pt"
    for epoch in range(1, int(cfg.epochs) + 1):
        train = run_epoch(model, train_paths, cfg, device, speed_grid, amp_windows, optimizer, epoch)
        with torch.no_grad():
            val = run_epoch(model, val_paths, cfg, device, speed_grid, amp_windows, None, epoch)
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train.items()},
            **{f"val_{k}": v for k, v in val.items()},
        }
        row["val_gain_vs_h0"] = row["val_h0_rmse"] - row["val_rmse"]
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
        print(
            f"[ctx-gr] ep={epoch:03d} train_rmse={row['train_rmse']:.3f} "
            f"val_rmse={row['val_rmse']:.3f} val_h0={row['val_h0_rmse']:.3f} "
            f"gain={row['val_gain_vs_h0']:.3f}",
            flush=True,
        )
        if row["val_rmse"] < best_val:
            best_val = row["val_rmse"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "feature_count": feature_count,
                    "amp_windows": amp_windows,
                    "speed_grid": speed_grid.detach().cpu(),
                    "epoch": epoch,
                    "val_rmse": best_val,
                },
                best_path,
            )
    summary = {
        "best_val_rmse": best_val,
        "best_epoch": int(pd.DataFrame(rows)["val_rmse"].idxmin() + 1) if rows else None,
        "final": rows[-1] if rows else None,
        "best_checkpoint": str(best_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for key, value in asdict(defaults).items():
        arg = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(arg, action="store_true" if not value else "store_false")
        else:
            parser.add_argument(arg, type=type(value), default=value)
    return parser


def main() -> None:
    run(Config(**vars(build_parser().parse_args())))


if __name__ == "__main__":
    main()
