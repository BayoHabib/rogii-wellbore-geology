#!/usr/bin/env python3
"""Leakage-safe local TIN-field graph decoder for post-anchor TVT."""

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
from scipy.spatial import Delaunay
from torch import nn

from run_tvt_hierarchical_well_attention_oof import (
    WellRecord,
    assign_grouped_folds,
    load_dataset,
    rmse,
)
from run_tvt_meshgraphnet_oof import TrajectoryConvBlock


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_tin_field_graph_fold0"
    fold: int = 0
    n_folds: int = 5
    inner_folds: int = 4
    seed: int = 0
    context_tokens: int = 64
    support_tokens: int = 32
    query_stride: int = 8
    xy_round_ft: float = 1.0
    hidden: int = 160
    graph_layers: int = 5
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


@dataclass
class TinMesh:
    xy: np.ndarray
    values: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    triangulation: Delaunay


@dataclass
class FieldRecord:
    record: WellRecord
    vertex_features: np.ndarray
    field_features: np.ndarray
    tin_delta: np.ndarray


def build_mesh(records: list[WellRecord], cfg: Config) -> TinMesh:
    xyz = np.concatenate([record.support_xyz for record in records])
    values = np.concatenate(
        [record.anchor_tvt + record.support[:, 4] * 100.0 + record.support_xyz[:, 2] for record in records]
    )
    points = pd.DataFrame({"X": xyz[:, 0], "Y": xyz[:, 1], "A": values})
    quantum = max(float(cfg.xy_round_ft), 1e-6)
    points["xq"] = np.round(points["X"] / quantum) * quantum
    points["yq"] = np.round(points["Y"] / quantum) * quantum
    points = points.groupby(["xq", "yq"], as_index=False).agg(X=("X", "mean"), Y=("Y", "mean"), A=("A", "mean"))
    xy = points[["X", "Y"]].to_numpy(np.float64)
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1.0)
    triangulation = Delaunay((xy - center) / scale)
    return TinMesh(xy, points["A"].to_numpy(np.float64), center, scale, triangulation)


def nearest_vertices_exact(mesh: TinMesh, query_xy: np.ndarray) -> np.ndarray:
    indices = np.empty(len(query_xy), dtype=np.int64)
    for index, point in enumerate(query_xy):
        distance_sq = np.sum((mesh.xy - point[None, :]) ** 2, axis=1)
        indices[index] = int(np.argmin(distance_sq))
    return indices


def query_triangles(mesh: TinMesh, query_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normalized = (np.asarray(query_xy, dtype=np.float64) - mesh.center) / mesh.scale
    simplex = mesh.triangulation.find_simplex(normalized)
    inside = simplex >= 0
    vertices = np.empty((len(normalized), 3), dtype=np.int64)
    barycentric = np.zeros((len(normalized), 3), dtype=np.float64)
    if inside.any():
        selected_simplex = simplex[inside]
        vertices[inside] = mesh.triangulation.simplices[selected_simplex]
        transform = mesh.triangulation.transform[selected_simplex]
        local = np.einsum("qij,qj->qi", transform[:, :2, :], normalized[inside] - transform[:, 2, :])
        barycentric[inside, :2] = local
        barycentric[inside, 2] = 1.0 - local.sum(axis=1)
    if (~inside).any():
        nearest = nearest_vertices_exact(mesh, query_xy[~inside])
        vertices[~inside] = np.repeat(nearest[:, None], 3, axis=1)
        barycentric[~inside, 0] = 1.0
    return vertices, barycentric, inside


def interpolate_mesh(mesh: TinMesh, query_xy: np.ndarray) -> np.ndarray:
    vertices, barycentric, _ = query_triangles(mesh, query_xy)
    return np.sum(mesh.values[vertices] * barycentric, axis=1)


def context_absolute_xyz(record: WellRecord) -> np.ndarray:
    return record.anchor_xyz[None, :] + np.column_stack(
        [record.context[:, 0] * 5000.0, record.context[:, 1] * 5000.0, record.context[:, 2] * 500.0]
    )


def build_field_record(record: WellRecord, mesh: TinMesh) -> FieldRecord:
    context_xyz = context_absolute_xyz(record)
    context_prediction = interpolate_mesh(mesh, context_xyz[:, :2])
    context_truth = record.anchor_tvt + record.context[:, 4] * 100.0 + context_xyz[:, 2]
    offset = float(np.median(context_truth - context_prediction))

    vertices, barycentric, inside = query_triangles(mesh, record.query_xyz[:, :2])
    vertex_xy = mesh.xy[vertices]
    vertex_values = mesh.values[vertices] + offset
    query_xy = record.query_xyz[:, None, :2]
    delta_xy = vertex_xy - query_xy
    radius = np.linalg.norm(delta_xy, axis=-1)
    anchor_a = record.anchor_tvt + record.anchor_xyz[2]
    interpolated_a = np.sum(vertex_values * barycentric, axis=1)
    centered_values = vertex_values - interpolated_a[:, None]
    vertex_features = np.stack(
        [
            delta_xy[..., 0] / 2000.0,
            delta_xy[..., 1] / 2000.0,
            radius / 2000.0,
            barycentric,
            (vertex_values - anchor_a) / 100.0,
            centered_values / 100.0,
        ],
        axis=-1,
    ).astype(np.float32)
    edge_a = vertex_values[:, 1] - vertex_values[:, 0]
    edge_b = vertex_values[:, 2] - vertex_values[:, 0]
    spread = np.std(vertex_values, axis=1)
    triangle_cross = (
        (vertex_xy[:, 1, 0] - vertex_xy[:, 0, 0]) * (vertex_xy[:, 2, 1] - vertex_xy[:, 0, 1])
        - (vertex_xy[:, 1, 1] - vertex_xy[:, 0, 1]) * (vertex_xy[:, 2, 0] - vertex_xy[:, 0, 0])
    )
    area = np.abs(triangle_cross) * 0.5
    tin_delta = interpolated_a - record.query_xyz[:, 2] - record.anchor_tvt
    field_features = np.column_stack(
        [
            tin_delta / 100.0,
            spread / 100.0,
            np.log1p(area) / 16.0,
            inside.astype(np.float32),
            edge_a / 100.0,
            edge_b / 100.0,
        ]
    ).astype(np.float32)
    return FieldRecord(record, vertex_features, field_features, tin_delta.astype(np.float32))


def build_oof_field_records(
    train_records: list[WellRecord],
    val_records: list[WellRecord],
    cfg: Config,
) -> tuple[list[FieldRecord], list[FieldRecord]]:
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    path_by_well = {path.name.split("__", 1)[0]: path for path in paths}
    inner_paths = [path_by_well[record.well] for record in train_records]
    inner_assignment = assign_grouped_folds(inner_paths, cfg.inner_folds, cfg.seed + 101)
    train_fields: dict[str, FieldRecord] = {}
    for inner_fold in range(cfg.inner_folds):
        sources = [record for record in train_records if inner_assignment[record.well] != inner_fold]
        targets = [record for record in train_records if inner_assignment[record.well] == inner_fold]
        mesh = build_mesh(sources, cfg)
        print(
            f"[tin-field] inner_fold={inner_fold} source_wells={len(sources)} "
            f"target_wells={len(targets)} vertices={len(mesh.xy)}",
            flush=True,
        )
        for record in targets:
            train_fields[record.well] = build_field_record(record, mesh)
    validation_mesh = build_mesh(train_records, cfg)
    print(f"[tin-field] validation_mesh vertices={len(validation_mesh.xy)} faces={len(validation_mesh.triangulation.simplices)}", flush=True)
    validation_fields = [build_field_record(record, validation_mesh) for record in val_records]
    return [train_fields[record.well] for record in train_records], validation_fields


class FieldChainBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.chain_message = nn.Sequential(
            nn.LayerNorm(hidden * 2 + 5),
            nn.Linear(hidden * 2 + 5, hidden),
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

    def forward(self, target: torch.Tensor, field: torch.Tensor, chain_edges: torch.Tensor) -> torch.Tensor:
        count = len(target)
        chain_sum = torch.zeros_like(target)
        degree = torch.zeros(count, 1, dtype=target.dtype, device=target.device)
        if count > 1:
            forward = self.chain_message(torch.cat([target[:-1], target[1:], chain_edges], dim=-1))
            backward = self.chain_message(torch.cat([target[1:], target[:-1], -chain_edges], dim=-1))
            chain_sum[1:] += forward
            chain_sum[:-1] += backward
            degree[1:] += 1.0
            degree[:-1] += 1.0
        chain = chain_sum / degree.clamp_min(1.0)
        update = self.update(torch.cat([target, field, chain], dim=-1))
        return self.out_norm(target + update)


class TinFieldGraphNet(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        h = cfg.hidden
        self.cfg = cfg
        self.context_input = nn.Sequential(nn.Linear(5, h), nn.LayerNorm(h), nn.GELU())
        self.context_blocks = nn.ModuleList([TrajectoryConvBlock(h, cfg.dropout) for _ in range(2)])
        self.context_fusion = nn.Sequential(nn.Linear(h * 2, h), nn.LayerNorm(h), nn.GELU())
        self.vertex_encoder = nn.Sequential(nn.Linear(6, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h))
        self.vertex_pool = nn.Sequential(nn.LayerNorm(h * 4), nn.Linear(h * 4, h), nn.GELU(), nn.Linear(h, h))
        self.query_encoder = nn.Sequential(nn.Linear(11, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h))
        self.query_context = nn.Sequential(nn.Linear(h * 2, h), nn.LayerNorm(h), nn.GELU())
        self.blocks = nn.ModuleList([FieldChainBlock(h, cfg.dropout) for _ in range(cfg.graph_layers)])
        self.regression_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def encode_context(self, context: torch.Tensor) -> torch.Tensor:
        nodes = self.context_input(context).unsqueeze(0)
        for block in self.context_blocks:
            nodes = block(nodes)
        nodes = nodes.squeeze(0)
        return self.context_fusion(torch.cat([nodes[-1], nodes.mean(dim=0)], dim=-1))

    def encode_field(self, vertex_features: torch.Tensor) -> torch.Tensor:
        vertices = self.vertex_encoder(vertex_features)
        barycentric = vertex_features[..., 3]
        weighted = torch.sum(vertices * barycentric[..., None], dim=1)
        mean = vertices.mean(dim=1)
        maximum = vertices.max(dim=1).values
        std = vertices.var(dim=1, unbiased=False).add(1e-6).sqrt()
        return self.vertex_pool(torch.cat([weighted, mean, maximum, std], dim=-1))

    @staticmethod
    def chain_features(query: torch.Tensor, query_xyz: torch.Tensor, query_tangent: torch.Tensor) -> torch.Tensor:
        if len(query) < 2:
            return query.new_zeros((0, 5))
        delta = query_xyz[1:] - query_xyz[:-1]
        tangent_dot = (query_tangent[1:] * query_tangent[:-1]).sum(dim=-1).clamp(-1.0, 1.0)
        return torch.cat(
            [
                delta[:, :2] / 5000.0,
                delta[:, 2:3] / 500.0,
                (query[1:, 4] - query[:-1, 4])[:, None],
                tangent_dot[:, None],
            ],
            dim=-1,
        )

    def forward(
        self,
        query: torch.Tensor,
        query_xyz: torch.Tensor,
        query_tangent: torch.Tensor,
        context: torch.Tensor,
        vertex_features: torch.Tensor,
        field_features: torch.Tensor,
    ) -> torch.Tensor:
        context_encoded = self.encode_context(context)
        field = self.encode_field(vertex_features)
        query_encoded = self.query_encoder(torch.cat([query, field_features], dim=-1))
        target = self.query_context(
            torch.cat([query_encoded, context_encoded[None, :].expand(len(query), -1)], dim=-1)
        )
        chain_edges = self.chain_features(query, query_xyz, query_tangent)
        for block in self.blocks:
            target = block(target, field, chain_edges)
        return self.regression_head(target).squeeze(-1) * float(self.cfg.output_scale)


def tensor_slice(field: FieldRecord, indices: np.ndarray | slice, device: torch.device) -> tuple[torch.Tensor, ...]:
    record = field.record
    return (
        torch.from_numpy(record.query[indices]).to(device),
        torch.from_numpy(record.query_xyz[indices]).to(device),
        torch.from_numpy(record.query_tangent[indices]).to(device),
        torch.from_numpy(record.query_md[indices]).to(device),
        torch.from_numpy(record.target[indices]).to(device),
        torch.from_numpy(field.vertex_features[indices]).to(device),
        torch.from_numpy(field.field_features[indices]).to(device),
    )


def evaluate(
    model: TinFieldGraphNet,
    fields: list[FieldRecord],
    cfg: Config,
    device: torch.device,
    max_wells: int = 0,
    collect_predictions: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    summaries = []
    predictions = []
    selected = fields[:max_wells] if max_wells else fields
    with torch.no_grad():
        for field in selected:
            record = field.record
            query, xyz, tangent, md, target, vertices, surface = tensor_slice(field, slice(None), device)
            context = torch.from_numpy(record.context).to(device)
            pred = model(query, xyz, tangent, context, vertices, surface).cpu().numpy()
            error = pred - record.target
            delta_md = np.diff(record.query_md)
            true_slope = np.diff(record.target) / delta_md * 100.0
            pred_slope = np.diff(pred) / delta_md * 100.0
            active = np.abs(true_slope) >= cfg.slope_sign_deadzone
            summaries.append(
                {
                    "well": record.well,
                    "n_eval": len(record.target),
                    "rmse_hold": rmse(record.target),
                    "rmse_tin": rmse(field.tin_delta - record.target),
                    "rmse_pred": rmse(error),
                    "gain": rmse(record.target) - rmse(error),
                    "slope_sign_accuracy": float(np.mean(np.sign(true_slope[active]) == np.sign(pred_slope[active]))),
                    "tin_slope_sign_accuracy": float(
                        np.mean(
                            np.sign(true_slope[active])
                            == np.sign((np.diff(field.tin_delta) / delta_md * 100.0)[active])
                        )
                    ),
                    "outside_fraction": float(1.0 - field.field_features[:, 3].mean()),
                }
            )
            if collect_predictions:
                predictions.append(
                    pd.DataFrame(
                        {
                            "well": record.well,
                            "MD": record.query_md,
                            "DeltaTVT": record.target,
                            "DeltaTVT_tin": field.tin_delta,
                            "DeltaTVT_pred": pred,
                            "TVT": record.tvt,
                            "TVT_pred": record.anchor_tvt + pred,
                        }
                    )
                )
    model.train()
    return pd.DataFrame(summaries), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def plot_examples(predictions: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    chosen = pd.concat([summary.nlargest(3, "gain"), summary.nsmallest(3, "gain")]).drop_duplicates("well")
    for row in chosen.itertuples():
        data = predictions[predictions["well"].eq(row.well)].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        axes[0].plot(data["MD"], data["DeltaTVT"], color="black", label="true delta TVT")
        axes[0].plot(data["MD"], data["DeltaTVT_tin"], color="gray", alpha=0.65, label=f"raw TIN {row.rmse_tin:.1f}")
        axes[0].plot(data["MD"], data["DeltaTVT_pred"], color="#1b7837", label=f"TIN-field graph {row.rmse_pred:.1f}")
        axes[0].axhline(0.0, color="gray", linewidth=1)
        axes[0].legend(fontsize=8)
        axes[0].set_title(f"{row.well} gain={row.gain:.2f}, slope sign={row.slope_sign_accuracy:.2f}")
        true_slope = np.gradient(data["DeltaTVT"], data["MD"]) * 100.0
        pred_slope = np.gradient(data["DeltaTVT_pred"], data["MD"]) * 100.0
        axes[1].plot(data["MD"], true_slope, color="black", label="true slope")
        axes[1].plot(data["MD"], pred_slope, color="#1b7837", label="predicted slope")
        axes[1].axhline(0.0, color="gray", linewidth=1)
        axes[1].legend(fontsize=8)
        axes[1].set_xlabel("MD")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{row.well}_tin_field_graph.png", dpi=170)
        plt.close(fig)


def train(cfg: Config) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))
    records, folds = load_dataset(cfg)
    train_records = [record for record in records if folds[record.well] != cfg.fold]
    val_records = [record for record in records if folds[record.well] == cfg.fold]
    if cfg.max_val_wells:
        val_records = val_records[: cfg.max_val_wells]
    train_fields, val_fields = build_oof_field_records(train_records, val_records, cfg)
    print(f"[tin-field] device={device} train_wells={len(train_fields)} val_wells={len(val_fields)}", flush=True)

    model = TinFieldGraphNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    contexts = torch.from_numpy(np.stack([field.record.context for field in train_fields])).to(device)
    rng = np.random.default_rng(cfg.seed + 8803)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    losses = []
    best_val = float("inf")

    for step in range(1, cfg.train_steps + 1):
        target_indices = rng.choice(len(train_fields), size=min(cfg.target_wells_per_step, len(train_fields)), replace=False)
        optimizer.zero_grad(set_to_none=True)
        target_losses = []
        regression_losses = []
        slope_losses = []
        sign_losses = []
        for raw_index in target_indices:
            index = int(raw_index)
            field = train_fields[index]
            count = min(cfg.window_size, len(field.record.query))
            start = int(rng.integers(0, len(field.record.query) - count + 1))
            ids = np.arange(start, start + count)
            query, xyz, tangent, md, target, vertices, surface = tensor_slice(field, ids, device)
            pred = model(query, xyz, tangent, contexts[index], vertices, surface)
            regression_loss = nn.functional.smooth_l1_loss(pred, target, beta=5.0)
            if len(pred) > 1:
                delta_md = (md[1:] - md[:-1]).clamp_min(1.0)
                pred_slope = (pred[1:] - pred[:-1]) / delta_md * 100.0
                true_slope = (target[1:] - target[:-1]) / delta_md * 100.0
                slope_loss = nn.functional.smooth_l1_loss(pred_slope, true_slope, beta=0.5)
                active = true_slope.abs() >= cfg.slope_sign_deadzone
                if active.any():
                    margin = true_slope[active].sign() * pred_slope[active]
                    sign_loss = nn.functional.softplus(
                        -margin / max(cfg.slope_sign_temperature, 1e-3)
                    ).mean()
                else:
                    sign_loss = pred.new_zeros(())
            else:
                slope_loss = pred.new_zeros(())
                sign_loss = pred.new_zeros(())
            target_loss = regression_loss + cfg.slope_weight * slope_loss + cfg.direct_slope_sign_weight * sign_loss
            target_losses.append(target_loss)
            regression_losses.append(regression_loss.detach())
            slope_losses.append(slope_loss.detach())
            sign_losses.append(sign_loss.detach())
        loss = torch.stack(target_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 50 == 0:
            print(
                f"[tin-field] step={step}/{cfg.train_steps} loss={np.mean(losses[-50:]):.4f} "
                f"reg={float(torch.stack(regression_losses).mean().cpu()):.4f} "
                f"slope={float(torch.stack(slope_losses).mean().cpu()):.4f} "
                f"sign={float(torch.stack(sign_losses).mean().cpu()):.4f}",
                flush=True,
            )
        if cfg.val_every and step % cfg.val_every == 0:
            quick, _ = evaluate(model, val_fields, cfg, device, max_wells=cfg.quick_val_wells)
            val_rmse = float(quick["rmse_pred"].mean())
            val_sign = float(quick["slope_sign_accuracy"].mean())
            print(f"[tin-field] quick-val step={step} rmse={val_rmse:.4f} sign={val_sign:.4f}", flush=True)
            if val_rmse < best_val:
                best_val = val_rmse
                torch.save(
                    {"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": step, "quick_val_rmse": best_val},
                    out_dir / "best_model.pt",
                )
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "step": cfg.train_steps}, out_dir / "final_model.pt")
    if (out_dir / "best_model.pt").exists():
        checkpoint = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[tin-field] evaluating best checkpoint step={checkpoint['step']}", flush=True)
    summary, predictions = evaluate(model, val_fields, cfg, device, collect_predictions=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    plot_examples(predictions, summary, out_dir)
    report = [
        f"# TIN-field graph fold {cfg.fold}",
        "",
        f"wells={len(summary)}",
        f"hold_mean={summary['rmse_hold'].mean():.3f} tin_mean={summary['rmse_tin'].mean():.3f} pred_mean={summary['rmse_pred'].mean():.3f}",
        f"hold_median={summary['rmse_hold'].median():.3f} tin_median={summary['rmse_tin'].median():.3f} pred_median={summary['rmse_pred'].median():.3f}",
        f"win_rate={float((summary['gain'] > 0).mean()):.3f}",
        f"slope_sign_accuracy={summary['slope_sign_accuracy'].mean():.3f}",
        f"tin_slope_sign_accuracy={summary['tin_slope_sign_accuracy'].mean():.3f}",
        "",
        summary.nlargest(10, "gain").round(3).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print(f"[tin-field] wrote {out_dir}", flush=True)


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
