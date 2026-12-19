#!/usr/bin/env python3
"""Dual-channel global MeshGraphNet preserving local and inter-well states."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
from torch import nn

from run_tvt_global_meshgraphnet_oof import (
    Config as GlobalConfig,
    GlobalTrajectoryMeshGraphNet,
    train as train_global,
)
from run_tvt_meshgraphnet_oof import TrajectoryMeshGraphNet


@dataclass
class Config(GlobalConfig):
    out_dir: str = "outputs/tvt_dual_channel_global_meshgraphnet_fold0"


class DualChannelTargetBlock(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, chain_edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.support_message = nn.Sequential(
            nn.LayerNorm(hidden * 3 + edge_dim),
            nn.Linear(hidden * 3 + edge_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.support_pna = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.chain_message = nn.Sequential(
            nn.LayerNorm(hidden * 2 + chain_edge_dim),
            nn.Linear(hidden * 2 + chain_edge_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.update = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.out_norm = nn.LayerNorm(hidden)

    def forward(
        self,
        target: torch.Tensor,
        local_neighbors: torch.Tensor,
        global_neighbors: torch.Tensor,
        edge_features: torch.Tensor,
        forward_edges: torch.Tensor,
    ) -> torch.Tensor:
        q, k, _ = local_neighbors.shape
        target_expanded = target[:, None, :].expand(-1, k, -1)
        messages = self.support_message(
            torch.cat([target_expanded, local_neighbors, global_neighbors, edge_features], dim=-1)
        )
        mean = messages.mean(dim=1)
        maximum = messages.max(dim=1).values
        std = messages.var(dim=1, unbiased=False).add(1e-6).sqrt()
        support_aggregate = self.support_pna(torch.cat([mean, maximum, std], dim=-1))

        chain_sum = torch.zeros_like(target)
        degree = torch.zeros(q, 1, device=target.device, dtype=target.dtype)
        if q > 1:
            forward = self.chain_message(torch.cat([target[:-1], target[1:], forward_edges], dim=-1))
            backward = self.chain_message(torch.cat([target[1:], target[:-1], -forward_edges], dim=-1))
            chain_sum[1:] += forward
            chain_sum[:-1] += backward
            degree[1:] += 1.0
            degree[:-1] += 1.0
        chain_aggregate = chain_sum / degree.clamp_min(1.0)
        update = self.update(torch.cat([target, support_aggregate, chain_aggregate], dim=-1))
        return self.out_norm(target + update)


class DualChannelGlobalMeshGraphNet(GlobalTrajectoryMeshGraphNet):
    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.graph_blocks = nn.ModuleList(
            [
                DualChannelTargetBlock(
                    cfg.hidden,
                    self.edge_dim,
                    self.chain_edge_dim,
                    cfg.dropout,
                )
                for _ in range(cfg.graph_layers)
            ]
        )
        self.local_support_encoded: torch.Tensor | None = None

    def encode_support(self, support: torch.Tensor) -> torch.Tensor:
        local = TrajectoryMeshGraphNet.encode_support(self, support)
        shape = local.shape
        global_nodes = local.reshape(-1, shape[-1])
        if self.support_neighbor_indices.numel() == 0:
            raise RuntimeError("set_support_graph must be called before support encoding")
        for block in self.global_blocks:
            global_nodes = block(global_nodes, self.support_neighbor_indices, self.support_edge_features)
        self.local_support_encoded = local
        return global_nodes.reshape(shape)

    def predict_encoded(
        self,
        query: torch.Tensor,
        query_xyz: torch.Tensor,
        query_tangent: torch.Tensor,
        context: torch.Tensor,
        support_features: torch.Tensor,
        support_xyz: torch.Tensor,
        support_tangent: torch.Tensor,
        support_encoded: torch.Tensor,
        query_extent: float,
        excluded_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.local_support_encoded is None:
            raise RuntimeError("encode_support must be called before target prediction")
        flat_indices, edge_features, chain_edges, selected_wells = self.build_edges(
            query,
            query_xyz,
            query_tangent,
            support_features,
            support_xyz,
            support_tangent,
            query_extent,
            excluded_index,
        )
        local_neighbors = self.local_support_encoded.reshape(-1, self.local_support_encoded.shape[-1])[flat_indices]
        global_neighbors = support_encoded.reshape(-1, support_encoded.shape[-1])[flat_indices]
        context_encoded = self.encode_context(context)
        query_encoded = self.query_input(query)
        target = self.query_context(
            torch.cat([query_encoded, context_encoded[None, :].expand(len(query), -1)], dim=-1)
        )
        for block in self.graph_blocks:
            target = block(target, local_neighbors, global_neighbors, edge_features, chain_edges)
        prediction = self.regression_head(target).squeeze(-1) * float(self.cfg.output_scale)
        return prediction, selected_wells, flat_indices, edge_features[..., -1]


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
    train_global(parse_args(), model_class=DualChannelGlobalMeshGraphNet)
