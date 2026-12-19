"""Dependency-light visual diagnostics for geological encoder pretraining."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor


def _finite_range(values: list[np.ndarray], padding: float = 0.08) -> tuple[float, float]:
    merged = np.concatenate([value[np.isfinite(value)] for value in values])
    if merged.size == 0:
        return -1.0, 1.0
    low, high = float(np.quantile(merged, 0.01)), float(np.quantile(merged, 0.99))
    span = max(high - low, 1.0e-3)
    return low - padding * span, high + padding * span


def _draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str) -> None:
    left, top, right, bottom = box
    draw.rectangle(box, outline=(165, 170, 176), width=1)
    draw.text((left + 5, top + 4), title, fill=(25, 28, 32))


def _draw_lines(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[np.ndarray, tuple[int, int, int], str]],
    title: str,
) -> None:
    _draw_axes(draw, box, title)
    left, top, right, bottom = box
    plot = (left + 8, top + 22, right - 8, bottom - 15)
    low, high = _finite_range([values for values, _, _ in series])
    for values, color, _ in series:
        values = np.asarray(values, dtype=np.float32)
        if len(values) < 2:
            continue
        x = np.linspace(plot[0], plot[2], len(values))
        y = plot[3] - (np.clip(values, low, high) - low) / (high - low) * (plot[3] - plot[1])
        points = [(int(px), int(py)) for px, py in zip(x, y) if np.isfinite(py)]
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
    legend_x = left + 8
    for _, color, label in series:
        draw.line((legend_x, bottom - 8, legend_x + 12, bottom - 8), fill=color, width=2)
        draw.text((legend_x + 15, bottom - 14), label, fill=(45, 48, 52))
        legend_x += 18 + 6 * len(label)


def _draw_offset_distances(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    offsets: np.ndarray,
    distances: np.ndarray,
    positive: float,
) -> None:
    _draw_axes(draw, box, "Distance embedding vs offset TVT")
    left, top, right, bottom = box
    all_offsets = np.concatenate(([0.0], offsets))
    all_distances = np.concatenate(([positive], distances))
    order = np.argsort(all_offsets)
    all_offsets, all_distances = all_offsets[order], all_distances[order]
    high = max(float(np.max(all_distances)) * 1.1, 1.0e-4)
    x = np.linspace(left + 20, right - 20, len(all_offsets))
    for px, offset, distance in zip(x, all_offsets, all_distances):
        py = bottom - 24 - float(distance) / high * max(bottom - top - 55, 1)
        color = (35, 120, 80) if offset == 0.0 else (196, 80, 65)
        draw.line((int(px), bottom - 24, int(px), int(py)), fill=color, width=5)
        draw.text((int(px) - 12, bottom - 20), f"{offset:g}", fill=(45, 48, 52))


def _similarity_image(similarity: np.ndarray, size: int) -> Image.Image:
    indices = np.linspace(0, similarity.shape[0] - 1, min(size, similarity.shape[0])).astype(int)
    matrix = similarity[np.ix_(indices, indices)]
    low, high = np.quantile(matrix, (0.02, 0.98))
    normalized = np.clip((matrix - low) / max(float(high - low), 1.0e-6), 0.0, 1.0)
    red = (255.0 * normalized).astype(np.uint8)
    blue = (255.0 * (1.0 - normalized)).astype(np.uint8)
    green = (170.0 * (1.0 - np.abs(2.0 * normalized - 1.0))).astype(np.uint8)
    rgb = np.stack([red, green, blue], axis=-1)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


@torch.inference_mode()
def save_geological_encoder_debug(
    model,
    batch: dict[str, Tensor],
    out_dir: Path,
    epoch: int,
    offset_factor: float,
    max_examples: int = 4,
) -> dict[str, object]:
    model.eval()
    output = model(batch)
    horizontal = output["horizontal"]
    canonical = output["canonical"]
    h = horizontal["final"].float()
    t = canonical["final"].float()
    candidates = output["candidate_final"].float()
    mask = batch["horizontal_mask"] & batch["canonical_mask"]
    point_positive = (h - t).square().sum(dim=1)
    positive_distance = (point_positive * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
    candidate_mask = batch["offset_mask"] & batch["horizontal_mask"][:, None, :]
    candidate_point = (h[:, None] - candidates).square().sum(dim=2)
    candidate_distance = (candidate_point * candidate_mask).sum(dim=-1) / candidate_mask.sum(dim=-1).clamp_min(1)
    valid_candidate = candidate_mask.float().mean(dim=-1) >= 0.90
    ordered = (candidate_distance > positive_distance[:, None]) & valid_candidate
    order_rate = float(ordered.sum() / valid_candidate.sum().clamp_min(1))

    samples = h.transpose(1, 2)[mask]
    centered = samples - samples.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / max(samples.shape[0] - 1, 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    probability = eigenvalues / eigenvalues.sum().clamp_min(1.0e-8)
    effective_rank = float(torch.exp(-(probability * probability.clamp_min(1.0e-12).log()).sum()))
    component_std = float(centered.std(dim=0, unbiased=False).mean())

    similarity = torch.einsum("bcl,bcm->blm", h, t)
    diagonal = similarity.diagonal(dim1=-2, dim2=-1)
    diagonal_similarity = float((diagonal * mask).sum() / mask.sum().clamp_min(1))
    position = torch.arange(similarity.shape[-1], device=similarity.device)[None, :]
    diagonal_top1 = float(((similarity.argmax(dim=-1) == position) & mask).sum() / mask.sum().clamp_min(1))

    reconstruction = output["reconstruction"].float()
    target = batch["canonical"][:, 0].float()
    observed = batch["horizontal"][:, 0].float()
    reconstruction_rmse = float(torch.sqrt(((reconstruction - target).square() * mask).sum() / mask.sum().clamp_min(1)))
    input_rmse = float(torch.sqrt(((observed - target).square() * mask).sum() / mask.sum().clamp_min(1)))
    warnings: list[str] = []
    if effective_rank < 4.0:
        warnings.append("EMBEDDING_COLLAPSE")
    if offset_factor > 0.0 and order_rate < 0.55:
        warnings.append("OFFSET_ORDER_WEAK")
    if epoch >= 3 and reconstruction_rmse >= input_rmse:
        warnings.append("READOUT_NO_GAIN")

    metrics: dict[str, object] = {
        "epoch": int(epoch),
        "offset_factor": float(offset_factor),
        "offset_order_rate": order_rate,
        "effective_rank": effective_rank,
        "component_std": component_std,
        "diagonal_similarity": diagonal_similarity,
        "diagonal_top1": diagonal_top1,
        "reconstruction_rmse": reconstruction_rmse,
        "input_rmse": input_rmse,
        "warnings": warnings,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"epoch_{epoch:03d}"
    (out_dir / f"{stem}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    count = min(int(max_examples), h.shape[0])
    row_height = 230
    widths = (480, 260, 210, 360)
    canvas = Image.new("RGB", (sum(widths) + 25, 35 + count * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        f"epoch {epoch} | order={order_rate:.3f} rank={effective_rank:.1f} "
        f"recon={reconstruction_rmse:.3f} input={input_rmse:.3f} "
        f"warnings={','.join(warnings) if warnings else 'none'}",
        fill=(15, 18, 22),
    )
    offsets = batch["offset_ft"].detach().float().cpu().numpy()
    for index in range(count):
        top = 35 + index * row_height
        first = (5, top, widths[0], top + row_height - 8)
        _draw_lines(
            draw,
            first,
            [
                (observed[index].cpu().numpy(), (35, 135, 105), "GR_h"),
                (target[index].cpu().numpy(), (25, 28, 32), "GR_clean"),
                (reconstruction[index].cpu().numpy(), (205, 70, 60), "recon"),
            ],
            f"Example {index}: signal canonical",
        )
        left = widths[0] + 10
        second = (left, top, left + widths[1], top + row_height - 8)
        _draw_offset_distances(
            draw,
            second,
            offsets,
            candidate_distance[index].cpu().numpy(),
            float(positive_distance[index]),
        )
        left += widths[1] + 10
        heat_size = min(190, row_height - 36)
        draw.text((left + 4, top + 4), "cos(H_i,T_j)", fill=(25, 28, 32))
        heat = _similarity_image(similarity[index].cpu().numpy(), heat_size)
        canvas.paste(heat, (left + 4, top + 24))
        left += widths[2] + 10
        fourth = (left, top, left + widths[3], top + row_height - 8)
        _draw_lines(
            draw,
            fourth,
            [
                (horizontal["confidence"][index].float().cpu().numpy(), (35, 110, 190), "q_h"),
                (canonical["confidence"][index].float().cpu().numpy(), (225, 135, 45), "q_t"),
            ],
            "Confiance locale",
        )
    canvas.save(out_dir / f"{stem}.png")
    return metrics


__all__ = ["save_geological_encoder_debug"]
