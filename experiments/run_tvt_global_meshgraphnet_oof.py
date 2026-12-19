#!/usr/bin/env python3
"""Global inter-well MeshGraphNet for OOF post-anchor TVT prediction.

Support trajectory nodes first exchange edge-conditioned messages across wells
at homologous trajectory phases. The target graph then consumes these globally
enriched support nodes. Target-well TVT channels are masked before global
message passing during training to prevent indirect label leakage.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from run_tvt_hierarchical_well_attention_oof import load_dataset
from run_tvt_meshgraphnet_oof import (
    Config as BaseConfig,
    TrajectoryMeshGraphNet,
    evaluate,
    plot_examples,
    record_tensors,
)


@dataclass
class Config(BaseConfig):
    out_dir: str = "outputs/tvt_global_meshgraphnet_fold0"
    support_graph_layers: int = 2
    support_graph_neighbors: int = 8
    support_graph_tangent_weight: float = 0.5


class GlobalSupportBlock(nn.Module):
    edge_dim = 6

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.LayerNorm(hidden * 2 + self.edge_dim),
            nn.Linear(hidden * 2 + self.edge_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.aggregate = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.update = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.out_norm = nn.LayerNorm(hidden)

    def forward(
        self,
        nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        neighbors = nodes[neighbor_indices]
        center = nodes[:, None, :].expand_as(neighbors)
        messages = self.message(torch.cat([center, neighbors, edge_features], dim=-1))
        mean = messages.mean(dim=1)
        maximum = messages.max(dim=1).values
        std = messages.var(dim=1, unbiased=False).add(1e-6).sqrt()
        aggregate = self.aggregate(torch.cat([mean, maximum, std], dim=-1))
        update = self.update(torch.cat([nodes, aggregate], dim=-1))
        return self.out_norm(nodes + update)


class GlobalTrajectoryMeshGraphNet(TrajectoryMeshGraphNet):
    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.global_blocks = nn.ModuleList(
            [GlobalSupportBlock(cfg.hidden, cfg.dropout) for _ in range(cfg.support_graph_layers)]
        )
        self.register_buffer("support_neighbor_indices", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("support_edge_features", torch.empty(0, 0, GlobalSupportBlock.edge_dim), persistent=False)

    @torch.no_grad()
    def set_support_graph(
        self,
        support_xyz: torch.Tensor,
        support_tangent: torch.Tensor,
    ) -> None:
        wells, tokens, _ = support_xyz.shape
        k = min(int(self.cfg.support_graph_neighbors), wells - 1)
        if k < 1:
            raise ValueError("The global support graph requires at least two wells")
        neighbors = torch.empty(wells, tokens, k, dtype=torch.long, device=support_xyz.device)
        edges = torch.empty(
            wells,
            tokens,
            k,
            GlobalSupportBlock.edge_dim,
            dtype=support_xyz.dtype,
            device=support_xyz.device,
        )
        xy_scale = max(float(self.cfg.geometry_xy_scale), 1.0)
        z_scale = max(float(self.cfg.geometry_z_scale), 1.0)
        diagonal = torch.arange(wells, device=support_xyz.device)
        for token in range(tokens):
            xyz = support_xyz[:, token]
            tangent = support_tangent[:, token]
            delta = xyz[None, :, :] - xyz[:, None, :]
            tangent_dot = torch.einsum("ih,jh->ij", tangent, tangent).clamp(-1.0, 1.0)
            score = (
                delta[..., 0].square() / (xy_scale * xy_scale)
                + delta[..., 1].square() / (xy_scale * xy_scale)
                + delta[..., 2].square() / (z_scale * z_scale)
                + float(self.cfg.support_graph_tangent_weight) * (1.0 - tangent_dot)
            )
            score[diagonal, diagonal] = torch.inf
            selected_score, selected_wells = torch.topk(score, k=k, dim=1, largest=False)
            selected_xyz = xyz[selected_wells]
            selected_tangent = tangent[selected_wells]
            selected_delta = selected_xyz - xyz[:, None, :]
            xy_distance = torch.linalg.vector_norm(selected_delta[..., :2], dim=-1)
            selected_dot = (selected_tangent * tangent[:, None, :]).sum(dim=-1).clamp(-1.0, 1.0)
            neighbors[:, token] = selected_wells * tokens + token
            edges[:, token] = torch.cat(
                [
                    selected_delta[..., :2] / 5000.0,
                    selected_delta[..., 2:3] / 500.0,
                    (torch.log1p(xy_distance) / 9.0)[..., None],
                    selected_dot[..., None],
                    selected_score.sqrt()[..., None],
                ],
                dim=-1,
            )
        self.support_neighbor_indices = neighbors.reshape(wells * tokens, k)
        self.support_edge_features = edges.reshape(wells * tokens, k, GlobalSupportBlock.edge_dim)

    def encode_support(self, support: torch.Tensor) -> torch.Tensor:
        nodes = super().encode_support(support)
        shape = nodes.shape
        flat = nodes.reshape(-1, shape[-1])
        if self.support_neighbor_indices.numel() == 0:
            raise RuntimeError("set_support_graph must be called before support encoding")
        for block in self.global_blocks:
            flat = block(flat, self.support_neighbor_indices, self.support_edge_features)
        return flat.reshape(shape)


def train(
    cfg: Config,
    model_class: type[GlobalTrajectoryMeshGraphNet] = GlobalTrajectoryMeshGraphNet,
) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    records, folds = load_dataset(cfg)
    train_records = [record for record in records if folds[record.well] != cfg.fold]
    val_records = [record for record in records if folds[record.well] == cfg.fold]
    if cfg.max_val_wells:
        val_records = val_records[: cfg.max_val_wells]
    if len(train_records) < 2 or not val_records:
        raise RuntimeError(f"Insufficient split: train={len(train_records)} val={len(val_records)}")
    print(f"[global-meshgnn] device={device} train_wells={len(train_records)} val_wells={len(val_records)}", flush=True)

    support_features = torch.from_numpy(np.stack([record.support for record in train_records])).to(device)
    support_xyz = torch.from_numpy(np.stack([record.support_xyz for record in train_records])).to(device)
    support_tangent = torch.from_numpy(np.stack([record.support_tangent for record in train_records])).to(device)
    contexts = torch.from_numpy(np.stack([record.context for record in train_records])).to(device)
    model = model_class(cfg).to(device)
    model.set_support_graph(support_xyz, support_tangent)
    print(
        f"[global-meshgnn] support_nodes={support_features.shape[0] * support_features.shape[1]} "
        f"support_edges={model.support_neighbor_indices.numel()}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed + 7127)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    losses: list[float] = []
    best_val = float("inf")

    for step in range(1, cfg.train_steps + 1):
        target_indices = rng.choice(
            len(train_records),
            size=min(cfg.target_wells_per_step, len(train_records)),
            replace=False,
        )
        optimizer.zero_grad(set_to_none=True)
        masked_support = support_features.clone()
        masked_support[target_indices, :, 4:6] = 0.0
        support_encoded = model.encode_support(masked_support)
        target_losses = []
        regression_losses = []
        slope_losses = []
        direct_sign_losses = []
        for raw_index in target_indices:
            target_index = int(raw_index)
            record = train_records[target_index]
            window = min(int(cfg.window_size), len(record.query))
            start = int(rng.integers(0, len(record.query) - window + 1))
            ids = np.arange(start, start + window)
            query, query_xyz, query_tangent, query_md, target = record_tensors(record, ids, device)
            pred, _, _, _ = model.predict_encoded(
                query,
                query_xyz,
                query_tangent,
                contexts[target_index],
                support_features,
                support_xyz,
                support_tangent,
                support_encoded,
                float(record.query[:, 4].max()),
                excluded_index=target_index,
            )
            regression_loss = nn.functional.smooth_l1_loss(pred, target, beta=5.0)
            if len(pred) > 1:
                delta_md = (query_md[1:] - query_md[:-1]).clamp_min(1.0)
                pred_slope = (pred[1:] - pred[:-1]) / delta_md * 100.0
                true_slope = (target[1:] - target[:-1]) / delta_md * 100.0
                slope_loss = nn.functional.smooth_l1_loss(pred_slope, true_slope, beta=0.5)
                active = true_slope.abs() >= cfg.slope_sign_deadzone
                if active.any():
                    signed_margin = true_slope[active].sign() * pred_slope[active]
                    direct_sign_loss = nn.functional.softplus(
                        -signed_margin / max(float(cfg.slope_sign_temperature), 1e-3)
                    ).mean()
                else:
                    direct_sign_loss = pred.new_zeros(())
            else:
                slope_loss = pred.new_zeros(())
                direct_sign_loss = pred.new_zeros(())
            target_loss = (
                regression_loss
                + cfg.slope_weight * slope_loss
                + cfg.direct_slope_sign_weight * direct_sign_loss
            )
            target_losses.append(target_loss)
            regression_losses.append(regression_loss.detach())
            slope_losses.append(slope_loss.detach())
            direct_sign_losses.append(direct_sign_loss.detach())
        loss = torch.stack(target_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 50 == 0:
            print(
                f"[global-meshgnn] step={step}/{cfg.train_steps} loss={np.mean(losses[-50:]):.4f} "
                f"reg={float(torch.stack(regression_losses).mean().cpu()):.4f} "
                f"slope={float(torch.stack(slope_losses).mean().cpu()):.4f} "
                f"direct_sign={float(torch.stack(direct_sign_losses).mean().cpu()):.4f}",
                flush=True,
            )
        if cfg.val_every and step % cfg.val_every == 0:
            quick, _, _ = evaluate(model, train_records, val_records, cfg, device, max_wells=cfg.quick_val_wells)
            val_rmse = float(quick["rmse_pred"].mean())
            val_sign = float(quick["slope_sign_accuracy"].mean())
            print(f"[global-meshgnn] quick-val step={step} rmse={val_rmse:.4f} sign={val_sign:.4f}", flush=True)
            if val_rmse < best_val:
                best_val = val_rmse
                torch.save(
                    {"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": step, "quick_val_rmse": best_val},
                    out_dir / "best_model.pt",
                )

    torch.save(
        {"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": cfg.train_steps},
        out_dir / "final_model.pt",
    )
    best_path = out_dir / "best_model.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[global-meshgnn] evaluating best checkpoint step={checkpoint['step']}", flush=True)
    summary, predictions, graph_supports = evaluate(model, train_records, val_records, cfg, device, collect_predictions=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "graph_supports.json").write_text(json.dumps(graph_supports, indent=2), encoding="utf-8")
    plot_examples(predictions, summary, {record.well: record for record in val_records}, out_dir)
    report = [
        f"# Global trajectory MeshGraphNet fold {cfg.fold}",
        "",
        f"wells={len(summary)}",
        f"hold_mean={summary['rmse_hold'].mean():.3f} pred_mean={summary['rmse_pred'].mean():.3f}",
        f"hold_median={summary['rmse_hold'].median():.3f} pred_median={summary['rmse_pred'].median():.3f}",
        f"win_rate={float((summary['gain'] > 0).mean()):.3f}",
        f"slope_sign_accuracy_mean={summary['slope_sign_accuracy'].mean():.3f}",
        f"graph_node_switch_rate_mean={summary['graph_node_switch_rate'].mean():.3f}",
        "",
        summary.nlargest(10, "gain").round(3).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print(f"[global-meshgnn] wrote {out_dir}", flush=True)


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        name = f"--{field.name.replace('_', '-')}"
        default = field.default
        if isinstance(default, int):
            parser.add_argument(name, type=int, default=default)
        elif isinstance(default, float):
            parser.add_argument(name, type=float, default=default)
        else:
            parser.add_argument(name, default=default)
    return Config(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
