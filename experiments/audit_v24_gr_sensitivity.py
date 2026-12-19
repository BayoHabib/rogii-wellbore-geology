#!/usr/bin/env python3
"""Scientific audit for v24 feature sensitivity.

This is not a training script. It loads a trained v24 checkpoint and measures
how much the similarity matrix and decoded TVT change when specific feature
families are perturbed. The goal is to make the model's dependence on GR,
trajectory, and anchor features explicit before changing the architecture.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v24_dense_gr_typewell_alignment import (  # noqa: E402
    CFG as TrainCFG,
    DenseGRTypewellAligner,
    add_anchor_boost,
    load_index,
    make_loaders,
    rmse,
    split_fold,
    viterbi_decode,
)


@dataclass
class CFG:
    checkpoint_dir: str = "outputs/v24_dense_gr_typewell_alignment_mini_gpu"
    fold: int = 0
    out_dir: str = "outputs/audit_v24_gr_sensitivity"
    max_val_wells: int = 8
    device: str = "cuda"
    seed: int = 123
    noise_sigma: float = 0.35


H_GR_CHANNELS = [0, 1, 2, 3, 4]
H_HIGH_FREQ_CHANNELS = [1, 2, 4]
H_GEO_CHANNELS = [6, 7, 8, 9, 10, 11, 12, 13]
H_ANCHOR_CHANNELS = [14, 15, 16]
T_GR_CHANNELS = [0, 1, 2, 3, 4]
T_HIGH_FREQ_CHANNELS = [1, 2, 4]


def assert_true(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def load_train_cfg(checkpoint_dir: Path, audit_cfg: CFG) -> TrainCFG:
    cfg_path = checkpoint_dir / "config.json"
    assert_true(cfg_path.exists(), f"missing config: {cfg_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    valid_keys = set(TrainCFG.__dataclass_fields__.keys())
    train_cfg = TrainCFG(**{k: v for k, v in raw.items() if k in valid_keys})
    train_cfg.max_val_wells = audit_cfg.max_val_wells
    train_cfg.num_workers = 0
    return train_cfg


def zero_channels(x: torch.Tensor, channels: list[int]) -> torch.Tensor:
    y = x.clone()
    y[:, channels, :] = 0.0
    return y


def add_noise(x: torch.Tensor, channels: list[int], sigma: float, generator: torch.Generator) -> torch.Tensor:
    y = x.clone()
    noise = torch.randn(y[:, channels, :].shape, generator=generator, device=y.device, dtype=y.dtype)
    y[:, channels, :] = y[:, channels, :] + float(sigma) * noise
    return y


def decode_logits(logits: np.ndarray, batch: dict, train_cfg: TrainCFG) -> dict[str, np.ndarray | float]:
    logits = np.asarray(logits, dtype=np.float32)
    logits_t = torch.from_numpy(logits)
    probs = torch.softmax(logits_t, dim=-1).numpy()
    tvt_grid = batch["tvt_grid"][0].numpy()
    target_tvt = batch["target_tvt_ft"][0].numpy()
    eval_mask = batch["eval_mask"][0].numpy() > 0.5
    anchor_idx = batch["anchor_idx"][0].numpy()
    anchor_mask = batch["anchor_mask"][0].numpy() > 0.5

    argmax_idx = probs.argmax(axis=1)
    argmax_tvt = tvt_grid[argmax_idx]
    expected_tvt = probs @ tvt_grid
    boosted = add_anchor_boost(
        logits,
        anchor_idx,
        anchor_mask,
        train_cfg.anchor_decode_boost,
        train_cfg.soft_sigma_bins,
    )
    path_idx = viterbi_decode(boosted, train_cfg.decode_band, train_cfg.transition_penalty)
    path_tvt = tvt_grid[path_idx]
    return {
        "argmax_idx": argmax_idx,
        "argmax_tvt": argmax_tvt,
        "expected_tvt": expected_tvt,
        "path_tvt": path_tvt,
        "rmse_argmax": rmse(target_tvt, argmax_tvt, eval_mask),
        "rmse_expected": rmse(target_tvt, expected_tvt, eval_mask),
        "rmse_path": rmse(target_tvt, path_tvt, eval_mask),
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = []
    for mode, g in df.groupby("mode", sort=False):
        rec = {"mode": mode, "n_wells": int(len(g))}
        for col in [
            "rmse_argmax",
            "rmse_expected",
            "rmse_path",
            "logit_mae",
            "logit_rmse",
            "top1_changed_frac",
            "expected_shift_rmse_ft",
            "path_shift_rmse_ft",
        ]:
            vals = g[col].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            rec[f"mean_{col}"] = float(np.mean(vals)) if len(vals) else float("nan")
            rec[f"median_{col}"] = float(np.median(vals)) if len(vals) else float("nan")
        metrics.append(rec)
    return pd.DataFrame(metrics)


def main() -> None:
    audit_cfg = CFG(**vars(build_argparser().parse_args()))
    out_dir = Path(audit_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(audit_cfg.checkpoint_dir)
    train_cfg = load_train_cfg(checkpoint_dir, audit_cfg)

    device = torch.device(audit_cfg.device if audit_cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(audit_cfg.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(audit_cfg.seed)

    paths = load_index(Path(train_cfg.npz_root), "train")
    if train_cfg.max_wells:
        paths = paths[: int(train_cfg.max_wells)]
    train_paths, val_paths = split_fold(paths, audit_cfg.fold, train_cfg.n_folds)
    _, val_ds, _, val_loader = make_loaders(train_paths, val_paths, train_cfg)
    assert_true(len(val_ds) > 0, "empty validation dataset")

    sample = val_ds[0]
    model = DenseGRTypewellAligner(
        int(sample["h_feat"].shape[0]),
        int(sample["t_feat"].shape[0]),
        train_cfg.hidden,
        train_cfg.emb_dim,
        train_cfg.dropout,
    ).to(device)
    ckpt = checkpoint_dir / f"fold{audit_cfg.fold}" / "model_best.pt"
    assert_true(ckpt.exists(), f"missing checkpoint: {ckpt}")
    try:
        state = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    perturbations: dict[str, Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = {
        "baseline": lambda h, t: (h, t),
        "drop_h_gr": lambda h, t: (zero_channels(h, H_GR_CHANNELS), t),
        "drop_t_gr": lambda h, t: (h, zero_channels(t, T_GR_CHANNELS)),
        "drop_h_highfreq": lambda h, t: (zero_channels(h, H_HIGH_FREQ_CHANNELS), t),
        "drop_t_highfreq": lambda h, t: (h, zero_channels(t, T_HIGH_FREQ_CHANNELS)),
        "drop_h_geo": lambda h, t: (zero_channels(h, H_GEO_CHANNELS), t),
        "drop_h_anchor": lambda h, t: (zero_channels(h, H_ANCHOR_CHANNELS), t),
        "noise_h_gr": lambda h, t: (add_noise(h, H_GR_CHANNELS, audit_cfg.noise_sigma, generator), t),
        "noise_t_gr": lambda h, t: (h, add_noise(t, T_GR_CHANNELS, audit_cfg.noise_sigma, generator)),
    }

    rows: list[dict] = []
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= audit_cfg.max_val_wells:
                break
            h = batch["h_feat"].to(device)
            t = batch["t_feat"].to(device)
            well_id = batch["well_id"][0] if isinstance(batch["well_id"], list) else str(batch["well_id"])
            base_logits = model(h, t)["logits"][0].detach().cpu().numpy()
            base_decoded = decode_logits(base_logits, batch, train_cfg)
            base_expected = np.asarray(base_decoded["expected_tvt"], dtype=float)
            base_path = np.asarray(base_decoded["path_tvt"], dtype=float)
            base_argmax_idx = np.asarray(base_decoded["argmax_idx"], dtype=np.int64)

            for mode, fn in perturbations.items():
                hp, tp = fn(h, t)
                logits = model(hp, tp)["logits"][0].detach().cpu().numpy()
                decoded = decode_logits(logits, batch, train_cfg)
                delta = logits - base_logits
                rows.append(
                    {
                        "well": well_id,
                        "mode": mode,
                        "rmse_argmax": decoded["rmse_argmax"],
                        "rmse_expected": decoded["rmse_expected"],
                        "rmse_path": decoded["rmse_path"],
                        "logit_mae": float(np.mean(np.abs(delta))),
                        "logit_rmse": float(np.sqrt(np.mean(delta**2))),
                        "top1_changed_frac": float(np.mean(np.asarray(decoded["argmax_idx"]) != base_argmax_idx)),
                        "expected_shift_rmse_ft": float(np.sqrt(np.mean((np.asarray(decoded["expected_tvt"]) - base_expected) ** 2))),
                        "path_shift_rmse_ft": float(np.sqrt(np.mean((np.asarray(decoded["path_tvt"]) - base_path) ** 2))),
                    }
                )

    per_well = pd.DataFrame(rows)
    summary = summarize(rows)
    per_well.to_csv(out_dir / "per_well_sensitivity.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    payload = {
        "audit_cfg": asdict(audit_cfg),
        "checkpoint": str(ckpt),
        "device": str(device),
        "n_val_wells": int(per_well["well"].nunique()) if not per_well.empty else 0,
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


if __name__ == "__main__":
    main()
