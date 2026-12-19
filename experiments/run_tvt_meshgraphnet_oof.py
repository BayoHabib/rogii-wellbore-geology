#!/usr/bin/env python3
"""OOF TVT prediction with a trajectory-aware bipartite MeshGraphNet.

The graph contains ordered target nodes and geometry-selected support nodes.
Support trajectories are encoded with residual 1D convolutions. Edge-conditioned
messages are aggregated with mean/max/std statistics, without attention weights,
GR, surfaces, an anchor blend, cKDTree, or TVT-derived edge supervision.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from run_tvt_hierarchical_well_attention_oof import WellRecord, load_dataset, rmse


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_meshgraphnet_fold0"
    fold: int = 0
    n_folds: int = 5
    seed: int = 0
    context_tokens: int = 64
    support_tokens: int = 32
    query_stride: int = 8
    hidden: int = 160
    graph_layers: int = 5
    graph_wells: int = 16
    geometry_chunk_wells: int = 64
    geometry_xy_scale: float = 2000.0
    geometry_z_scale: float = 250.0
    edge_progress_weight: float = 4.0
    edge_tangent_weight: float = 0.5
    window_size: int = 256
    target_wells_per_step: int = 8
    train_steps: int = 2500
    val_every: int = 250
    quick_val_wells: int = 16
    max_val_wells: int = 0
    lr: float = 2e-4
    weight_decay: float = 1e-4
    dropout: float = 0.05
    output_scale: float = 80.0
    slope_weight: float = 0.5
    direct_slope_sign_weight: float = 1.0
    slope_sign_temperature: float = 0.5
    slope_sign_deadzone: float = 0.25
    max_wells: int = 0
    device: str = "auto"


class TrajectoryConvBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        update = self.conv(self.norm(nodes).transpose(1, 2)).transpose(1, 2)
        return nodes + self.out(update)


class MeshGraphBlock(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, chain_edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.support_message = nn.Sequential(
            nn.LayerNorm(hidden * 2 + edge_dim),
            nn.Linear(hidden * 2 + edge_dim, hidden),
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
        support_neighbors: torch.Tensor,
        edge_features: torch.Tensor,
        forward_edges: torch.Tensor,
    ) -> torch.Tensor:
        q, k, _ = support_neighbors.shape
        target_expanded = target[:, None, :].expand(-1, k, -1)
        messages = self.support_message(torch.cat([target_expanded, support_neighbors, edge_features], dim=-1))
        mean = messages.mean(dim=1)
        maximum = messages.max(dim=1).values
        std = messages.var(dim=1, unbiased=False).add(1e-6).sqrt()
        support_aggregate = self.support_pna(torch.cat([mean, maximum, std], dim=-1))

        chain_sum = torch.zeros_like(target)
        degree = torch.zeros(q, 1, device=target.device, dtype=target.dtype)
        if q > 1:
            forward = self.chain_message(
                torch.cat([target[:-1], target[1:], forward_edges], dim=-1)
            )
            backward = self.chain_message(
                torch.cat([target[1:], target[:-1], -forward_edges], dim=-1)
            )
            chain_sum[1:] += forward
            chain_sum[:-1] += backward
            degree[1:] += 1.0
            degree[:-1] += 1.0
        chain_aggregate = chain_sum / degree.clamp_min(1.0)
        update = self.update(torch.cat([target, support_aggregate, chain_aggregate], dim=-1))
        return self.out_norm(target + update)


class TrajectoryMeshGraphNet(nn.Module):
    edge_dim = 9
    chain_edge_dim = 5

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.context_input = nn.Sequential(nn.Linear(5, h), nn.LayerNorm(h), nn.GELU())
        self.context_blocks = nn.ModuleList([TrajectoryConvBlock(h, cfg.dropout) for _ in range(2)])
        self.context_fusion = nn.Sequential(nn.Linear(h * 2, h), nn.LayerNorm(h), nn.GELU())
        self.support_input = nn.Sequential(nn.Linear(7, h), nn.LayerNorm(h), nn.GELU())
        self.support_blocks = nn.ModuleList([TrajectoryConvBlock(h, cfg.dropout) for _ in range(3)])
        self.query_input = nn.Sequential(nn.Linear(5, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h))
        self.query_context = nn.Sequential(nn.Linear(h * 2, h), nn.LayerNorm(h), nn.GELU())
        self.graph_blocks = nn.ModuleList(
            [MeshGraphBlock(h, self.edge_dim, self.chain_edge_dim, cfg.dropout) for _ in range(cfg.graph_layers)]
        )
        self.regression_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def encode_context(self, context: torch.Tensor) -> torch.Tensor:
        nodes = self.context_input(context).unsqueeze(0)
        for block in self.context_blocks:
            nodes = block(nodes)
        nodes = nodes.squeeze(0)
        return self.context_fusion(torch.cat([nodes[-1], nodes.mean(dim=0)], dim=-1))

    def encode_support(self, support: torch.Tensor) -> torch.Tensor:
        nodes = self.support_input(support)
        for block in self.support_blocks:
            nodes = block(nodes)
        return nodes

    def build_edges(
        self,
        query: torch.Tensor,
        query_xyz: torch.Tensor,
        query_tangent: torch.Tensor,
        support_features: torch.Tensor,
        support_xyz: torch.Tensor,
        support_tangent: torch.Tensor,
        query_extent: float,
        excluded_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q = len(query)
        nearest_scores = []
        nearest_tokens = []
        xy_scale = max(float(self.cfg.geometry_xy_scale), 1.0)
        z_scale = max(float(self.cfg.geometry_z_scale), 1.0)
        query_progress = query[:, 4] / max(float(query_extent), 1e-6)
        chunk = max(1, int(self.cfg.geometry_chunk_wells))
        with torch.no_grad():
            for lo in range(0, len(support_xyz), chunk):
                xyz = support_xyz[lo : lo + chunk]
                delta = xyz[None, :, :, :] - query_xyz[:, None, None, :]
                geometry_score = (
                    delta[..., 0].square() / (xy_scale * xy_scale)
                    + delta[..., 1].square() / (xy_scale * xy_scale)
                    + delta[..., 2].square() / (z_scale * z_scale)
                )
                progress_difference = support_features[lo : lo + chunk, :, 6][None, :, :] - query_progress[:, None, None]
                tangent_dot = (
                    support_tangent[lo : lo + chunk][None, :, :, :] * query_tangent[:, None, None, :]
                ).sum(dim=-1).clamp(-1.0, 1.0)
                topology_score = (
                    geometry_score
                    + float(self.cfg.edge_progress_weight) * progress_difference.square()
                    + float(self.cfg.edge_tangent_weight) * (1.0 - tangent_dot)
                )
                values, tokens = topology_score.min(dim=2)
                nearest_scores.append(values)
                nearest_tokens.append(tokens)
            scores = torch.cat(nearest_scores, dim=1)
            tokens = torch.cat(nearest_tokens, dim=1)
            if 0 <= excluded_index < scores.shape[1]:
                scores[:, excluded_index] = torch.inf
            k = min(int(self.cfg.graph_wells), scores.shape[1] - int(0 <= excluded_index < scores.shape[1]))
            selected_score, selected_wells = torch.topk(scores, k=k, dim=1, largest=False)
            selected_tokens = tokens.gather(1, selected_wells)

        flat_indices = selected_wells * support_features.shape[1] + selected_tokens
        selected_features = support_features.reshape(-1, support_features.shape[-1])[flat_indices]
        selected_xyz = support_xyz.reshape(-1, 3)[flat_indices]
        selected_tangent = support_tangent.reshape(-1, 3)[flat_indices]
        delta = selected_xyz - query_xyz[:, None, :]
        xy_distance = torch.linalg.vector_norm(delta[..., :2], dim=-1)
        tangent_dot = (selected_tangent * query_tangent[:, None, :]).sum(dim=-1).clamp(-1.0, 1.0)
        md_difference = selected_features[..., 3] - query[:, None, 4]
        progress_difference = selected_features[..., 6] - query_progress[:, None]
        edge_features = torch.cat(
            [
                delta[..., :2] / 5000.0,
                delta[..., 2:3] / 500.0,
                (torch.log1p(xy_distance) / 9.0)[..., None],
                (delta[..., 2].abs() / 500.0)[..., None],
                tangent_dot[..., None],
                md_difference[..., None],
                progress_difference[..., None],
                selected_score.sqrt()[..., None],
            ],
            dim=-1,
        )
        if q > 1:
            chain_delta = query_xyz[1:] - query_xyz[:-1]
            chain_dot = (query_tangent[1:] * query_tangent[:-1]).sum(dim=-1).clamp(-1.0, 1.0)
            forward_edges = torch.cat(
                [
                    chain_delta[..., :2] / 5000.0,
                    chain_delta[..., 2:3] / 500.0,
                    (query[1:, 4] - query[:-1, 4])[:, None],
                    chain_dot[:, None],
                ],
                dim=-1,
            )
        else:
            forward_edges = query.new_zeros((0, self.chain_edge_dim))
        return flat_indices, edge_features, forward_edges, selected_wells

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
        support_neighbors = support_encoded.reshape(-1, support_encoded.shape[-1])[flat_indices]
        context_encoded = self.encode_context(context)
        query_encoded = self.query_input(query)
        target = self.query_context(
            torch.cat([query_encoded, context_encoded[None, :].expand(len(query), -1)], dim=-1)
        )
        for block in self.graph_blocks:
            target = block(target, support_neighbors, edge_features, chain_edges)
        prediction = self.regression_head(target).squeeze(-1) * float(self.cfg.output_scale)
        graph_distance = edge_features[..., -1]
        return prediction, selected_wells, flat_indices, graph_distance


def record_tensors(record: WellRecord, ids: np.ndarray | slice, device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(record.query[ids]).to(device),
        torch.from_numpy(record.query_xyz[ids]).to(device),
        torch.from_numpy(record.query_tangent[ids]).to(device),
        torch.from_numpy(record.query_md[ids]).to(device),
        torch.from_numpy(record.target[ids]).to(device),
    )


def evaluate(
    model: TrajectoryMeshGraphNet,
    support_records: list[WellRecord],
    targets: list[WellRecord],
    cfg: Config,
    device: torch.device,
    max_wells: int = 0,
    collect_predictions: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[dict[str, float | str]]]]:
    model.eval()
    support_features = torch.from_numpy(np.stack([r.support for r in support_records])).to(device)
    support_xyz = torch.from_numpy(np.stack([r.support_xyz for r in support_records])).to(device)
    support_tangent = torch.from_numpy(np.stack([r.support_tangent for r in support_records])).to(device)
    names = [r.well for r in support_records]
    summaries: list[dict[str, float | int | str]] = []
    predictions: list[pd.DataFrame] = []
    graph_supports: dict[str, list[dict[str, float | str]]] = {}
    chosen_targets = targets[:max_wells] if max_wells else targets
    with torch.no_grad():
        support_encoded = model.encode_support(support_features)
        for record in chosen_targets:
            query, query_xyz, query_tangent, _, _ = record_tensors(record, slice(None), device)
            context = torch.from_numpy(record.context).to(device)
            pred, selected_wells, selected_nodes, graph_distance = model.predict_encoded(
                query,
                query_xyz,
                query_tangent,
                context,
                support_features,
                support_xyz,
                support_tangent,
                support_encoded,
                float(record.query[:, 4].max()),
            )
            delta_pred = pred.cpu().numpy()
            selected_np = selected_wells.cpu().numpy()
            selected_nodes_np = selected_nodes.cpu().numpy()
            distance_np = graph_distance.cpu().numpy()
            top_support = selected_np[:, 0]
            top_node = selected_nodes_np[:, 0]
            tvt_pred = record.anchor_tvt + delta_pred
            error = tvt_pred - record.tvt
            hold_error = record.anchor_tvt - record.tvt
            delta_md = np.diff(record.query_md)
            true_slope = np.diff(record.target) / delta_md * 100.0
            pred_slope = np.diff(delta_pred) / delta_md * 100.0
            active = np.abs(true_slope) >= cfg.slope_sign_deadzone
            slope_sign_accuracy = float((np.sign(pred_slope[active]) == np.sign(true_slope[active])).mean()) if active.any() else float("nan")
            summaries.append(
                {
                    "well": record.well,
                    "n_eval": len(record.target),
                    "rmse_hold": rmse(hold_error),
                    "rmse_pred": rmse(error),
                    "gain": rmse(hold_error) - rmse(error),
                    "slope_sign_accuracy": slope_sign_accuracy,
                    "graph_switch_rate": float(np.mean(top_support[1:] != top_support[:-1])) if len(top_support) > 1 else 0.0,
                    "graph_node_switch_rate": float(np.mean(top_node[1:] != top_node[:-1])) if len(top_node) > 1 else 0.0,
                    "graph_support_diversity": int(len(np.unique(selected_np))),
                    "graph_distance_mean": float(distance_np.mean()),
                }
            )
            counts = np.bincount(selected_np.reshape(-1), minlength=len(support_records))
            ordered = np.argsort(counts)[::-1]
            graph_supports[record.well] = [
                {"well": names[int(index)], "edge_fraction": float(counts[index] / selected_np.size)}
                for index in ordered
                if counts[index] > 0
            ]
            if collect_predictions:
                predictions.append(
                    pd.DataFrame(
                        {
                            "well": record.well,
                            "MD": record.query_md,
                            "TVT": record.tvt,
                            "TVT_pred": tvt_pred,
                            "TVT_hold": record.anchor_tvt,
                            "DeltaTVT": record.target,
                            "DeltaTVT_pred": delta_pred,
                            "NearestGraphSupport": [names[int(index)] for index in top_support],
                            "NearestGraphDistance": distance_np[:, 0],
                        }
                    )
                )
    model.train()
    return pd.DataFrame(summaries), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), graph_supports


def plot_examples(predictions: pd.DataFrame, summary: pd.DataFrame, records: dict[str, WellRecord], out_dir: Path) -> None:
    chosen = pd.concat([summary.nlargest(3, "gain"), summary.nsmallest(3, "gain")]).drop_duplicates("well")
    for row in chosen.itertuples():
        record = records[row.well]
        hidden = predictions[predictions["well"].eq(row.well)].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        axes[0].plot(record.visible_md, record.visible_tvt, color="black", label="TVT known")
        axes[0].plot(hidden["MD"], hidden["TVT"], color="black", label="TVT true hidden")
        axes[0].plot(hidden["MD"], hidden["TVT_pred"], color="#b2182b", label=f"MeshGraphNet {row.rmse_pred:.1f}")
        axes[0].axhline(record.anchor_tvt, color="gray", linestyle="--", label=f"hold {row.rmse_hold:.1f}")
        axes[0].legend(fontsize=8)
        axes[0].set_title(f"{row.well} gain={row.gain:.2f}, slope sign={row.slope_sign_accuracy:.2f}")
        axes[1].plot(hidden["MD"], hidden["DeltaTVT"], color="black", label="true delta TVT")
        axes[1].plot(hidden["MD"], hidden["DeltaTVT_pred"], color="#b2182b", label="predicted delta TVT")
        axes[1].axhline(0.0, color="gray", linewidth=1)
        axes[1].legend(fontsize=8)
        axes[1].set_xlabel("MD")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{row.well}_meshgraphnet.png", dpi=170)
        plt.close(fig)


def train(cfg: Config) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    records, folds = load_dataset(cfg)
    train_records = [r for r in records if folds[r.well] != cfg.fold]
    val_records = [r for r in records if folds[r.well] == cfg.fold]
    if cfg.max_val_wells:
        val_records = val_records[: cfg.max_val_wells]
    if len(train_records) < 2 or not val_records:
        raise RuntimeError(f"Insufficient split: train={len(train_records)} val={len(val_records)}")
    print(f"[meshgnn] device={device} train_wells={len(train_records)} val_wells={len(val_records)}", flush=True)

    support_features = torch.from_numpy(np.stack([r.support for r in train_records])).to(device)
    support_xyz = torch.from_numpy(np.stack([r.support_xyz for r in train_records])).to(device)
    support_tangent = torch.from_numpy(np.stack([r.support_tangent for r in train_records])).to(device)
    contexts = torch.from_numpy(np.stack([r.context for r in train_records])).to(device)
    model = TrajectoryMeshGraphNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed + 2909)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    losses: list[float] = []
    best_val = float("inf")

    for step in range(1, cfg.train_steps + 1):
        target_indices = rng.choice(len(train_records), size=min(cfg.target_wells_per_step, len(train_records)), replace=False)
        optimizer.zero_grad(set_to_none=True)
        support_encoded = model.encode_support(support_features)
        target_losses = []
        regression_losses = []
        direct_sign_losses = []
        slope_losses = []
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
            direct_sign_losses.append(direct_sign_loss.detach())
            slope_losses.append(slope_loss.detach())
        loss = torch.stack(target_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 50 == 0:
            print(
                f"[meshgnn] step={step}/{cfg.train_steps} loss={np.mean(losses[-50:]):.4f} "
                f"reg={float(torch.stack(regression_losses).mean().cpu()):.4f} "
                f"direct_sign={float(torch.stack(direct_sign_losses).mean().cpu()):.4f} "
                f"slope={float(torch.stack(slope_losses).mean().cpu()):.4f}",
                flush=True,
            )
        if cfg.val_every and step % cfg.val_every == 0:
            quick, _, _ = evaluate(model, train_records, val_records, cfg, device, max_wells=cfg.quick_val_wells)
            val_rmse = float(quick["rmse_pred"].mean())
            val_sign = float(quick["slope_sign_accuracy"].mean())
            print(f"[meshgnn] quick-val step={step} rmse={val_rmse:.4f} sign={val_sign:.4f}", flush=True)
            if val_rmse < best_val:
                best_val = val_rmse
                torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": step, "quick_val_rmse": best_val}, out_dir / "best_model.pt")

    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": cfg.train_steps}, out_dir / "final_model.pt")
    best_path = out_dir / "best_model.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[meshgnn] evaluating best checkpoint step={checkpoint['step']}", flush=True)
    summary, predictions, graph_supports = evaluate(model, train_records, val_records, cfg, device, collect_predictions=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "graph_supports.json").write_text(json.dumps(graph_supports, indent=2), encoding="utf-8")
    plot_examples(predictions, summary, {r.well: r for r in val_records}, out_dir)
    report = [
        f"# Trajectory MeshGraphNet fold {cfg.fold}",
        "",
        f"wells={len(summary)}",
        f"hold_mean={summary['rmse_hold'].mean():.3f} pred_mean={summary['rmse_pred'].mean():.3f}",
        f"hold_median={summary['rmse_hold'].median():.3f} pred_median={summary['rmse_pred'].median():.3f}",
        f"win_rate={float((summary['gain'] > 0).mean()):.3f}",
        f"slope_sign_accuracy_mean={summary['slope_sign_accuracy'].mean():.3f}",
        f"graph_switch_rate_mean={summary['graph_switch_rate'].mean():.3f}",
        f"graph_node_switch_rate_mean={summary['graph_node_switch_rate'].mean():.3f}",
        "",
        summary.nlargest(10, "gain").round(3).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print(f"[meshgnn] wrote {out_dir}", flush=True)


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
