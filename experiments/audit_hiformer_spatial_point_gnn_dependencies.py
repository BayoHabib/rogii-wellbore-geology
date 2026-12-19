#!/usr/bin/env python3
"""Dependency ablations for the trained HiFormer spatial point GNN."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))

import run_hiformer_spatial_point_gnn_oof as runner  # noqa: E402
import run_hiformer_tvt_plus_z_oof as surface_runner  # noqa: E402
from models.hiformer_spatial_point_gnn import HiFormerSpatialPointGNN, SpatialPointGNNConfig  # noqa: E402


def apply_mode(batch: dict[str, torch.Tensor], mode: str) -> dict[str, torch.Tensor]:
    out = {key: value.clone() for key, value in batch.items()}
    if mode == "no_support_s":
        out["support_s_relative"].zero_()
    elif mode == "no_hiformer_tokens":
        out["query_token"].zero_(); out["support_token"].zero_()
    elif mode == "no_edge_geometry":
        out["edge_features"].zero_()
    elif mode == "no_target_gr":
        out["query_features"][:, 0].zero_()
        out["query_features"][:, 9].zero_()
    elif mode == "no_raw_gr":
        out["query_features"][:, 0].zero_()
        out["query_features"][:, 9].zero_()
        out["support_features"][:, :, 0].zero_()
        out["support_features"][:, :, 9].zero_()
    elif mode != "full":
        raise ValueError(mode)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--config", required=True)
    p.add_argument("--out", required=True); p.add_argument("--wells", type=int, default=24)
    cli = p.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = json.loads(Path(cli.config).read_text(encoding="utf-8")); model_cfg = saved.pop("model")
    args = SimpleNamespace(**saved)
    all_wells = surface_runner.available_wells(args); folds = surface_runner.load_fold_map(args, all_wells)
    train_wells = [w for w in all_wells if folds.get(w) != args.fold]
    val_wells = [w for w in all_wells if folds.get(w) == args.fold][:cli.wells]
    store = surface_runner.Store(args); hiformer = runner.load_hiformer(Path(args.hiformer_checkpoint), device)
    token_store = runner.TokenStore(hiformer, store, Path(args.token_cache), args.token_chunk, args.token_overlap, device)
    cloud = runner.SupportCloud(train_wells, store, token_store, args.support_stride)
    checkpoint = torch.load(cli.checkpoint, map_location=device, weights_only=False)
    model = HiFormerSpatialPointGNN(SpatialPointGNNConfig(**model_cfg)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    modes = ["full", "no_support_s", "no_hiformer_tokens", "no_edge_geometry",
             "no_target_gr", "no_raw_gr"]
    rows = []
    with torch.no_grad():
        for well in val_wells:
            w = store.get(well); embedding = token_store.get(well)["tokens"]; ids_all = np.flatnonzero(w["eval_mask"])
            pred = {mode: np.full(len(w["md"]), np.nan, np.float32) for mode in modes}
            for lo in range(0, len(ids_all), args.eval_batch_points):
                ids = ids_all[lo:lo + args.eval_batch_points]
                base = runner.graph_tensors(w, embedding, ids, cloud, -1, args, device)
                for mode in modes:
                    pred[mode][ids] = model(**apply_mode(base, mode))["delta_s"].float().cpu().numpy()
            for mode in modes:
                tvt = w["anchor_s"] + pred[mode] - w["z"]
                far = w["eval_mask"] & (
                    (w["md"] - w["md"][w["anchor_idx"]]) >= getattr(args, "far_start_ft", 4000.0)
                )
                rows.append({"well": well, "mode": mode,
                             "rmse": surface_runner.rmse(tvt[w["eval_mask"]] - w["tvt"][w["eval_mask"]]),
                             "rmse_far": surface_runner.rmse(tvt[far] - w["tvt"][far]) if far.any() else np.nan})
    frame = pd.DataFrame(rows); full = frame[frame["mode"].eq("full")].set_index("well").rmse
    summary = frame.groupby("mode").rmse.agg(["mean", "median", "count"]).reset_index()
    far_summary = frame.groupby("mode").rmse_far.agg(mean_far="mean", median_far="median").reset_index()
    summary = summary.merge(far_summary, on="mode", how="left")
    summary["degradation_vs_full"] = summary["mode"].map(
        lambda mode: float((frame[frame["mode"].eq(mode)].set_index("well").rmse - full).mean()))
    full_far = frame[frame["mode"].eq("full")].set_index("well").rmse_far
    summary["degradation_far_vs_full"] = summary["mode"].map(
        lambda mode: float((frame[frame["mode"].eq(mode)].set_index("well").rmse_far - full_far).mean()))
    out = Path(cli.out); out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out.with_suffix(".csv"), index=False); out.write_text(summary.to_string(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
