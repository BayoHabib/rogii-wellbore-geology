#!/usr/bin/env python3
"""OOF HiFormer point embeddings -> spatial inter-well GNN -> delta-S."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import run_hiformer_tvt_plus_z_oof as surface_runner  # noqa: E402
from models.hiformer_spatial_point_gnn import HiFormerSpatialPointGNN, SpatialPointGNNConfig  # noqa: E402
from models.hiformer_tvt_plus_z_regressor import HiFormerTVTPlusZConfig, HiFormerTVTPlusZRegressor  # noqa: E402


def windowed_slope(values: np.ndarray, coordinates: np.ndarray, half_window: int) -> np.ndarray:
    """Centered finite-difference slope over a geological, not 1-sample, support."""
    values = np.asarray(values, dtype=np.float64)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    n = len(values); radius = max(int(half_window), 1)
    left = np.maximum(np.arange(n) - radius, 0); right = np.minimum(np.arange(n) + radius, n - 1)
    denominator = coordinates[right] - coordinates[left]
    slope = (values[right] - values[left]) / np.maximum(denominator, 1.0)
    return np.nan_to_num(slope, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_hiformer(checkpoint: Path, device: torch.device) -> HiFormerTVTPlusZRegressor:
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = HiFormerTVTPlusZRegressor(HiFormerTVTPlusZConfig(**saved["model_config"])).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class TokenStore:
    def __init__(self, model: nn.Module, wells: surface_runner.Store, cache_dir: Path,
                 chunk: int, overlap: int, device: torch.device):
        self.model, self.wells, self.cache_dir = model, wells, cache_dir
        self.chunk, self.overlap, self.device = chunk, overlap, device
        cache_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def get(self, well: str) -> dict[str, np.ndarray]:
        path = self.cache_dir / f"{well}.npz"
        if path.exists():
            with np.load(path) as z:
                return {"tokens": z["tokens"].astype(np.float32), "base_delta": z["base_delta"].astype(np.float32)}
        w = self.wells.get(well)
        n = len(w["md"])
        token_sum = np.zeros((n, self.model.cfg.out_dim), np.float64)
        delta_sum = np.zeros(n, np.float64)
        weight = np.zeros(n, np.float64)
        stride = max(1, self.chunk - self.overlap)
        starts = list(range(0, max(n - self.chunk + 1, 1), stride)) + [max(0, n - self.chunk)]
        tx = torch.tensor(w["t_x"][None], device=self.device)
        for lo in sorted(set(starts)):
            hi = min(n, lo + self.chunk)
            hx = torch.tensor(w["h_x"][:, lo:hi][None], device=self.device)
            out = self.model(hx, tx)
            token = out["read_tokens"][0].float().cpu().numpy()
            delta = out["delta_s"][0].float().cpu().numpy()
            win = np.ones(hi - lo)
            edge = min(self.overlap // 2, (hi - lo) // 4)
            if edge:
                ramp = np.linspace(0.1, 1.0, edge)
                if lo: win[:edge] = ramp
                if hi < n: win[-edge:] = ramp[::-1]
            token_sum[lo:hi] += token * win[:, None]
            delta_sum[lo:hi] += delta * win
            weight[lo:hi] += win
        tokens = (token_sum / np.maximum(weight[:, None], 1e-8)).astype(np.float16)
        base_delta = (delta_sum / np.maximum(weight, 1e-8)).astype(np.float32)
        np.savez_compressed(path, tokens=tokens, base_delta=base_delta)
        return {"tokens": tokens.astype(np.float32), "base_delta": base_delta}


class SupportCloud:
    def __init__(self, train_wells: list[str], store: surface_runner.Store, tokens: TokenStore, stride: int):
        xy, z, surface, slope_s, slope_tvt, latent, features, owner = [], [], [], [], [], [], [], []
        self.well_index = {well: index for index, well in enumerate(train_wells)}
        for index, well in enumerate(train_wells):
            w = store.get(well)
            embedding = tokens.get(well)["tokens"]
            valid = np.flatnonzero(np.isfinite(w["tvt"]) & np.isfinite(w["x"]) & np.isfinite(w["y"]))
            ids = valid[::max(stride, 1)]
            if len(valid) and (not len(ids) or ids[-1] != valid[-1]):
                ids = np.r_[ids, valid[-1]]
            xy.append(np.c_[w["x"][ids], w["y"][ids]])
            z.append(w["z"][ids]); surface.append((w["tvt"][ids] + w["z"][ids]))
            support_s = w["tvt"] + w["z"]
            slope_s.append(windowed_slope(support_s, w["md"], 32)[ids])
            slope_tvt.append(windowed_slope(w["tvt"], w["md"], 32)[ids])
            latent.append(embedding[ids]); features.append(w["h_x"][:, ids].T)
            owner.append(np.full(len(ids), index, np.int32))
            if (index + 1) % 100 == 0:
                print(f"[spatial-gnn] support embeddings {index + 1}/{len(train_wells)}", flush=True)
        self.xy = np.concatenate(xy).astype(np.float32)
        self.z = np.concatenate(z).astype(np.float32)
        self.surface = np.concatenate(surface).astype(np.float32)
        self.slope_s = np.concatenate(slope_s).astype(np.float32)
        self.slope_tvt = np.concatenate(slope_tvt).astype(np.float32)
        self.tokens = np.concatenate(latent).astype(np.float32)
        self.features = np.concatenate(features).astype(np.float32)
        self.owner = np.concatenate(owner)
        self.tree = cKDTree(self.xy)
        print(f"[spatial-gnn] support cloud points={len(self.xy)}", flush=True)

    def neighbors(self, x: np.ndarray, y: np.ndarray, owner: int, count: int, distinct_wells: bool = False) -> np.ndarray:
        # A dense trajectory can occupy hundreds of the closest point slots.
        # Query a wider pool, then enforce that messages come from other wells.
        candidates = min(len(self.xy), max(count + 1024, count * 64))
        _, raw = self.tree.query(np.c_[x, y], k=candidates, workers=-1)
        raw = np.asarray(raw)
        if raw.ndim == 1:
            raw = raw[:, None]
        result = np.empty((len(x), count), np.int64)
        for row in range(len(x)):
            ids = raw[row]
            if owner >= 0:
                ids = ids[self.owner[ids] != owner]
            if distinct_wells:
                selected = []
                seen: set[int] = set()
                for point in ids:
                    support_owner = int(self.owner[point])
                    if support_owner not in seen:
                        selected.append(int(point)); seen.add(support_owner)
                    if len(selected) == count:
                        break
                ids = np.asarray(selected, dtype=np.int64)
            if len(ids) == 0:
                raise RuntimeError("No inter-well support neighbor found after self-well exclusion")
            if len(ids) < count:
                ids = np.pad(ids, (0, count - len(ids)), mode="edge")
            result[row] = ids[:count]
        return result


def graph_tensors(w: dict, embedding: np.ndarray, ids: np.ndarray, cloud: SupportCloud,
                  owner: int, args: argparse.Namespace, device: torch.device) -> dict[str, torch.Tensor]:
    neighbors = cloud.neighbors(
        w["x"][ids], w["y"][ids], owner, args.neighbors,
        distinct_wells=bool(getattr(args, "distinct_support_wells", False)),
    )
    sx, sy = cloud.xy[neighbors, 0], cloud.xy[neighbors, 1]
    dx = sx - w["x"][ids, None]; dy = sy - w["y"][ids, None]
    dz = cloud.z[neighbors] - w["z"][ids, None]
    distance = np.sqrt(dx * dx + dy * dy)
    qdx = w["h_x"][7, ids]; qdy = w["h_x"][8, ids]
    qnorm = np.maximum(np.sqrt(qdx * qdx + qdy * qdy), 1e-6)
    directional = (dx * qdx[:, None] + dy * qdy[:, None]) / (np.maximum(distance, 1.0) * qnorm[:, None])
    edge_parts = [
        dx / args.edge_xy_scale, dy / args.edge_xy_scale, dz / args.edge_z_scale,
        distance / args.edge_xy_scale,
        np.log1p(distance) / np.log1p(args.edge_xy_scale * 2.0), directional,
    ]
    rbf_count = int(getattr(args, "edge_rbf_count", 0))
    if rbf_count > 0:
        centers = np.geomspace(100.0, args.edge_xy_scale * 3.0, rbf_count)
        widths = np.maximum(centers * 0.65, 150.0)
        edge_parts.extend([np.exp(-0.5 * ((distance - center) / width) ** 2) for center, width in zip(centers, widths)])
    edge = np.stack(edge_parts, axis=-1).astype(np.float32)
    support_state = (cloud.surface[neighbors] - w["anchor_s"]) / args.output_scale_ft
    if bool(getattr(args, "use_support_slopes", False)):
        support_state = np.stack([
            support_state,
            np.clip(cloud.slope_s[neighbors] * 5.0, -5.0, 5.0),
            np.clip(cloud.slope_tvt[neighbors], -3.0, 3.0),
        ], axis=-1)
    return {
        "query_token": torch.tensor(embedding[ids], device=device),
        "query_features": torch.tensor(w["h_x"][:, ids].T, device=device),
        "support_token": torch.tensor(cloud.tokens[neighbors], device=device),
        "support_features": torch.tensor(cloud.features[neighbors], device=device),
        "support_s_relative": torch.tensor(support_state, device=device),
        "edge_features": torch.tensor(edge, device=device),
    }


def tvt_sign_labels(tvt: np.ndarray, md: np.ndarray, ids: np.ndarray, deadzone: float,
                    half_window: int = 1) -> torch.Tensor:
    slope = windowed_slope(tvt, md, half_window)
    labels = np.ones(len(ids), np.int64)
    labels[slope[ids] < -deadzone] = 0; labels[slope[ids] > deadzone] = 2
    return torch.from_numpy(labels)


@torch.no_grad()
def predict(model: nn.Module, w: dict, embedding: np.ndarray, cloud: SupportCloud, owner: int,
            args: argparse.Namespace, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval(); pred = np.full(len(w["md"]), np.nan, np.float32); sign = np.full(len(w["md"]), -1, np.int8)
    graph_only = np.full(len(w["md"]), np.nan, np.float32)
    eval_ids = np.flatnonzero(w["eval_mask"])
    for lo in range(0, len(eval_ids), args.eval_batch_points):
        ids = eval_ids[lo:lo + args.eval_batch_points]
        batch = graph_tensors(w, embedding, ids, cloud, owner, args, device)
        out = model(**batch)
        graph_batch = dict(batch); graph_batch["query_token"] = torch.zeros_like(batch["query_token"])
        graph_out = model(**graph_batch)
        pred[ids] = out["delta_s"].float().cpu().numpy()
        graph_only[ids] = graph_out["delta_s"].float().cpu().numpy()
        sign[ids] = out["sign_logits"].argmax(-1).cpu().numpy().astype(np.int8)
    return pred, sign, graph_only


@torch.no_grad()
def validate(model: nn.Module, wells: list[str], store: surface_runner.Store, token_store: TokenStore,
             cloud: SupportCloud, args: argparse.Namespace, device: torch.device, max_wells: int | None,
             export: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, frames = [], []
    for wi, well in enumerate(wells[:max_wells]):
        w = store.get(well); emb = token_store.get(well)
        owner = cloud.well_index.get(well, -1)
        delta, sign, graph_delta = predict(model, w, emb["tokens"], cloud, owner, args, device)
        tvt_pred = w["anchor_s"] + delta - w["z"]
        tvt_graph_only = w["anchor_s"] + graph_delta - w["z"]
        tvt_hiformer = w["anchor_s"] + emb["base_delta"] - w["z"]
        tvt_constant_s = w["anchor_s"] - w["z"]
        tvt_anchor = np.full(len(w["tvt"]), w["anchor_tvt"])
        mask = w["eval_mask"] & np.isfinite(tvt_pred)
        true_sign = tvt_sign_labels(
            w["tvt"], w["md"], np.flatnonzero(mask), args.slope_deadzone,
            int(getattr(args, "sign_half_window", 1)),
        ).numpy()
        rows.append({"well": well, "n_eval": int(mask.sum()),
            "rmse_gnn": surface_runner.rmse(tvt_pred[mask] - w["tvt"][mask]),
            "rmse_graph_only": surface_runner.rmse(tvt_graph_only[mask] - w["tvt"][mask]),
            "rmse_hiformer": surface_runner.rmse(tvt_hiformer[mask] - w["tvt"][mask]),
            "rmse_anchor": surface_runner.rmse(tvt_anchor[mask] - w["tvt"][mask]),
            "rmse_constant_s": surface_runner.rmse(tvt_constant_s[mask] - w["tvt"][mask]),
            "sign_accuracy": float(np.mean(sign[mask] == true_sign))})
        if export:
            frames.append(pd.DataFrame({"well": well, "MD": w["md"], "TVT_true": w["tvt"],
                "TVT_gnn": tvt_pred, "TVT_hiformer": tvt_hiformer, "TVT_anchor": tvt_anchor,
                "TVT_graph_only": tvt_graph_only,
                "eval_mask": mask.astype(np.int8)}))
        if (wi + 1) % 20 == 0:
            print(f"[spatial-gnn] validated {wi + 1}/{len(wells[:max_wells])}", flush=True)
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(args: argparse.Namespace) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wells = surface_runner.available_wells(args)
    folds = surface_runner.load_fold_map(args, wells)
    train_wells = [w for w in wells if folds.get(w) != args.fold]
    val_wells = [w for w in wells if folds.get(w) == args.fold]
    if args.limit_wells:
        train_wells = train_wells[:args.limit_wells]; val_wells = val_wells[:max(2, args.limit_wells // 4)]
    print(f"[spatial-gnn] device={device} train={len(train_wells)} val={len(val_wells)}", flush=True)
    store = surface_runner.Store(args)
    hiformer = load_hiformer(Path(args.hiformer_checkpoint), device)
    token_store = TokenStore(hiformer, store, Path(args.token_cache), args.token_chunk, args.token_overlap, device)
    cloud = SupportCloud(train_wells, store, token_store, args.support_stride)
    sequence_dilations = tuple(int(value) for value in str(args.sequence_dilations).split(",") if value.strip())
    gr_context_dilations = tuple(
        int(value) for value in str(args.gr_context_dilations).split(",") if value.strip()
    )
    cfg = SpatialPointGNNConfig(token_dim=hiformer.cfg.out_dim, query_feature_dim=12, support_feature_dim=12,
        support_state_dim=3 if args.use_support_slopes else 1,
        edge_dim=6 + args.edge_rbf_count, hidden=args.hidden, layers=args.layers, dropout=args.dropout,
        output_scale_ft=args.output_scale_ft, sequence_dilations=sequence_dilations,
        gr_context_dilations=gr_context_dilations,
        far_md_start_norm=args.far_start_ft / max(args.md_scale_ft, 1.0),
        far_md_transition_norm=args.far_transition_ft / max(args.md_scale_ft, 1.0))
    model = HiFormerSpatialPointGNN(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp = bool(args.amp and device.type == "cuda"); scaler = torch.cuda.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(args.seed + 1907)
    out_dir = Path(args.out_dir) / f"fold{args.fold}"; out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "model": asdict(cfg)}, indent=2), encoding="utf-8")
    best = float("inf")
    for step in range(1, args.train_steps + 1):
        optimizer.zero_grad(set_to_none=True); losses = []
        for _ in range(args.target_wells_per_step):
            well = train_wells[int(rng.integers(len(train_wells)))]; w = store.get(well); emb = token_store.get(well)
            valid = np.flatnonzero(w["eval_mask"])
            far_valid = valid[(w["md"][valid] - w["md"][w["anchor_idx"]]) >= args.far_start_ft]
            center_pool = far_valid if len(far_valid) and rng.random() < args.far_sample_prob else valid
            center = int(rng.choice(center_pool)); lo = max(0, center - args.query_points // 2); hi = min(len(w["md"]), lo + args.query_points)
            ids = np.arange(lo, hi); ids = ids[w["eval_mask"][ids]]
            batch = graph_tensors(w, emb["tokens"], ids, cloud, cloud.well_index[well], args, device)
            target = torch.tensor(w["delta_s"][ids], device=device)
            labels = tvt_sign_labels(w["tvt"], w["md"], ids, args.slope_deadzone, args.sign_half_window).to(device)
            with torch.cuda.amp.autocast(enabled=amp):
                if step <= args.graph_pretrain_steps:
                    batch["query_token"] = torch.zeros_like(batch["query_token"])
                elif args.target_token_dropout > 0:
                    drop = torch.rand(len(ids), device=device) < args.target_token_dropout
                    batch["query_token"] = batch["query_token"].masked_fill(drop[:, None], 0.0)
                prediction = model(**batch)
                point_reg = nn.functional.smooth_l1_loss(
                    prediction["delta_s"], target, beta=args.huber_beta, reduction="none"
                )
                distance_weight = 1.0 + args.far_loss_weight * prediction["far_weight"].detach()
                reg = torch.sum(point_reg * distance_weight) / distance_weight.sum().clamp_min(1.0)
                sign_loss = nn.functional.cross_entropy(prediction["sign_logits"], labels)
                loss = reg + args.w_sign * sign_loss
                if args.far_gr_aux_weight > 0 and prediction["gr_context"] is not None:
                    far_point_reg = nn.functional.smooth_l1_loss(
                        prediction["far_delta_s"], target, beta=args.huber_beta, reduction="none"
                    )
                    far_weight = prediction["far_weight"].detach()
                    far_reg = torch.sum(far_point_reg * far_weight) / far_weight.sum().clamp_min(1.0)
                    loss = loss + args.far_gr_aux_weight * far_reg
                if step > args.graph_pretrain_steps and args.graph_aux_weight > 0:
                    graph_batch = dict(batch)
                    graph_batch["query_token"] = torch.zeros_like(batch["query_token"])
                    graph_prediction = model(**graph_batch)["delta_s"]
                    graph_reg = nn.functional.smooth_l1_loss(graph_prediction, target, beta=args.huber_beta)
                    loss = loss + args.graph_aux_weight * graph_reg
            losses.append(loss)
        total = torch.stack(losses).mean(); scaler.scale(total).backward(); scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip); scaler.step(optimizer); scaler.update()
        if step % args.log_every == 0:
            print(f"[spatial-gnn] step={step}/{args.train_steps} loss={float(total.detach()):.4f}", flush=True)
        if step % args.val_every == 0 or step == args.train_steps:
            metrics, _ = validate(model, val_wells, store, token_store, cloud, args, device, args.quick_val_wells or None)
            full_score = float(metrics.rmse_gnn.mean())
            graph_score = float(metrics.rmse_graph_only.mean())
            score = full_score + args.select_graph_weight * graph_score
            phase = "graph-pretrain" if step <= args.graph_pretrain_steps else "joint"
            print(f"[spatial-gnn] val step={step} phase={phase} gnn={full_score:.3f} graph={graph_score:.3f} hiformer={metrics.rmse_hiformer.mean():.3f} anchor={metrics.rmse_anchor.mean():.3f} sign={metrics.sign_accuracy.mean():.3f}", flush=True)
            saved = {"model_state_dict": model.state_dict(), "model_config": asdict(cfg), "args": vars(args), "step": step, "score": score}
            torch.save(saved, out_dir / "last.pt")
            if score < best:
                best = score; torch.save(saved, out_dir / "best.pt")
    checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, predictions = validate(model, val_wells, store, token_store, cloud, args, device, None, export=True)
    metrics.to_csv(out_dir / "per_well_metrics.csv", index=False); predictions.to_csv(out_dir / "oof_predictions.csv", index=False)
    summary = {"fold": args.fold, "step": checkpoint["step"], "n_wells": len(metrics),
        "mean_rmse_gnn": float(metrics.rmse_gnn.mean()), "median_rmse_gnn": float(metrics.rmse_gnn.median()),
        "mean_rmse_graph_only": float(metrics.rmse_graph_only.mean()),
        "mean_rmse_hiformer": float(metrics.rmse_hiformer.mean()), "mean_rmse_anchor": float(metrics.rmse_anchor.mean()),
        "wins_vs_hiformer": int((metrics.rmse_gnn < metrics.rmse_hiformer).sum()),
        "wins_vs_anchor": int((metrics.rmse_gnn < metrics.rmse_anchor).sum()),
        "mean_sign_accuracy": float(metrics.sign_accuracy.mean())}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def parser() -> argparse.ArgumentParser:
    p = surface_runner.parser()
    p.set_defaults(out_dir="outputs/hiformer_spatial_point_gnn_oof_v1")
    p.add_argument("--hiformer-checkpoint", required=True); p.add_argument("--token-cache", required=True)
    p.add_argument("--support-stride", type=int, default=32); p.add_argument("--neighbors", type=int, default=16)
    p.add_argument("--hidden", type=int, default=128); p.add_argument("--layers", type=int, default=3)
    p.add_argument("--train-steps", type=int, default=2500); p.add_argument("--target-wells-per-step", type=int, default=4)
    p.add_argument("--graph-pretrain-steps", type=int, default=0)
    p.add_argument("--target-token-dropout", type=float, default=0.0)
    p.add_argument("--graph-aux-weight", type=float, default=0.0)
    p.add_argument("--select-graph-weight", type=float, default=0.0)
    p.add_argument("--query-points", type=int, default=256); p.add_argument("--eval-batch-points", type=int, default=1024)
    p.add_argument("--val-every", type=int, default=250); p.add_argument("--quick-val-wells", type=int, default=24)
    p.add_argument("--edge-xy-scale", type=float, default=5000.0); p.add_argument("--edge-z-scale", type=float, default=1000.0)
    p.add_argument("--distinct-support-wells", action="store_true")
    p.add_argument("--use-support-slopes", action="store_true")
    p.add_argument("--edge-rbf-count", type=int, default=0)
    p.add_argument("--sequence-dilations", default="")
    p.add_argument("--gr-context-dilations", default="1,2,4,8,16,32")
    p.add_argument("--far-start-ft", type=float, default=4000.0)
    p.add_argument("--far-transition-ft", type=float, default=1000.0)
    p.add_argument("--far-sample-prob", type=float, default=0.5)
    p.add_argument("--far-loss-weight", type=float, default=1.0)
    p.add_argument("--far-gr-aux-weight", type=float, default=0.5)
    p.add_argument("--sign-half-window", type=int, default=1)
    p.set_defaults(lr=2e-4, weight_decay=1e-4, dropout=0.05, output_scale_ft=100.0,
                   huber_beta=5.0, w_sign=0.2, grad_clip=1.0, log_every=25)
    p.add_argument("--token-chunk", type=int, default=768); p.add_argument("--token-overlap", type=int, default=128)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
