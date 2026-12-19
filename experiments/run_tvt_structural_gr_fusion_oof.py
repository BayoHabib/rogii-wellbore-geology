#!/usr/bin/env python3
"""Fuse high-resolution GR alignment into the frozen aligned structural v11 latent."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import run_tvt_hierarchical_well_attention_aligned_tcn_oof as structural  # noqa: E402
from models.contextual_typewell_reader import ContextualReaderConfig, MultiScaleGREncoder  # noqa: E402


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    hiformer_cache_dir: str = ""
    structural_checkpoint: str = "outputs/tvt_hierarchical_well_attention_aligned_tcn_fold0_v11/best_model.pt"
    out_dir: str = "outputs/tvt_structural_gr_fusion_fold0_v1"
    fold: int = 0
    seed: int = 0
    typewell_tokens: int = 512
    gr_hidden: int = 64
    gr_blocks: int = 4
    gr_temperature: float = 0.10
    alignment_sigma_ft: float = 20.0
    window_size: int = 256
    target_wells_per_step: int = 4
    train_steps: int = 2500
    val_every: int = 250
    quick_val_wells: int = 16
    max_val_wells: int = 0
    lr: float = 2e-4
    weight_decay: float = 1e-4
    dropout: float = 0.05
    sign_weight: float = 1.0
    slope_weight: float = 0.25
    gr_only_weight: float = 0.25
    alignment_weight: float = 0.10
    max_wells: int = 0
    device: str = "auto"


@dataclass
class GRRecord:
    horizontal_x: np.ndarray
    typewell_x: np.ndarray
    typewell_tvt: np.ndarray


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    median = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - median)))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-6 else float(np.nanstd(values))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return np.nan_to_num((values - median) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def interpolate_valid(md: np.ndarray, values: np.ndarray, query_md: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(md) & np.isfinite(values)
    if valid.sum() < 2:
        return np.zeros(len(query_md), dtype=np.float32), np.zeros(len(query_md), dtype=np.float32)
    order = np.argsort(md[valid])
    source_md = md[valid][order]
    source_values = values[valid][order]
    interpolated = np.interp(query_md, source_md, source_values).astype(np.float32)
    inside = ((query_md >= source_md[0]) & (query_md <= source_md[-1])).astype(np.float32)
    return interpolated, inside


def load_gr_record(record: structural.WellRecord, cfg: Config) -> GRRecord:
    cache_path = Path(cfg.hiformer_cache_dir) / f"train__{record.well}_article_v3_xyz.npz" if cfg.hiformer_cache_dir else None
    if cache_path is not None and cache_path.exists():
        cache = np.load(cache_path)
        h_md = cache["md"].astype(float)
        h_gr = cache["h_gr"].astype(float)
        type_tvt = cache["tvt_type"].astype(float)
        type_gr = cache["t_gr"].astype(float)
    else:
        root = Path(cfg.data_dir)
        horizontal = pd.read_csv(root / f"{record.well}__horizontal_well.csv", usecols=["MD", "GR"])
        h_md = horizontal["MD"].to_numpy(float)
        h_gr = horizontal["GR"].to_numpy(float)
        typewell = pd.read_csv(root / f"{record.well}__typewell.csv", usecols=["TVT", "GR"])
        type_tvt = typewell["TVT"].to_numpy(float)
        type_gr = typewell["GR"].to_numpy(float)
    query_gr, query_valid = interpolate_valid(h_md, h_gr, record.query_md.astype(float))
    horizontal_x = np.stack(
        [robust_z(query_gr), record.query[:, 5].astype(np.float32) * 2.0 - 1.0, query_valid], axis=0
    ).astype(np.float32)

    valid = np.flatnonzero(np.isfinite(type_tvt) & np.isfinite(type_gr))
    if len(valid) < 8:
        raise RuntimeError(f"Insufficient typewell GR for {record.well}")
    order = valid[np.argsort(type_tvt[valid])]
    sampled = structural.evenly_spaced_indices(order, min(cfg.typewell_tokens, len(order)))
    sampled_tvt = type_tvt[sampled].astype(np.float32)
    span = max(float(sampled_tvt[-1] - sampled_tvt[0]), 1.0)
    typewell_x = np.stack(
        [
            robust_z(type_gr[sampled]),
            ((sampled_tvt - sampled_tvt[0]) / span * 2.0 - 1.0).astype(np.float32),
            np.ones(len(sampled), dtype=np.float32),
        ],
        axis=0,
    )
    return GRRecord(horizontal_x=horizontal_x, typewell_x=typewell_x, typewell_tvt=sampled_tvt)


class GRAlignmentBranch(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        encoder_cfg = ContextualReaderConfig(
            h_in=3,
            t_in=3,
            hidden=cfg.gr_hidden,
            n_blocks=cfg.gr_blocks,
            dropout=cfg.dropout,
        )
        self.horizontal_encoder = MultiScaleGREncoder(3, encoder_cfg, name="horizontal_gr")
        self.typewell_encoder = MultiScaleGREncoder(3, encoder_cfg, name="typewell_gr")
        self.query = nn.Linear(cfg.gr_hidden, cfg.gr_hidden, bias=False)
        self.key = nn.Linear(cfg.gr_hidden, cfg.gr_hidden, bias=False)
        self.value = nn.Linear(cfg.gr_hidden, cfg.gr_hidden, bias=False)
        self.temperature = float(cfg.gr_temperature)

    def forward(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        typewell_tvt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        horizontal, _ = self.horizontal_encoder(horizontal_x[None, ...])
        typewell, _ = self.typewell_encoder(typewell_x[None, ...])
        query = nn.functional.normalize(self.query(horizontal), dim=-1)
        key = nn.functional.normalize(self.key(typewell), dim=-1)
        logits = torch.einsum("bqd,bkd->bqk", query, key).squeeze(0) / max(self.temperature, 1e-4)
        weights = torch.softmax(logits, dim=-1)
        gr_latent = torch.einsum("qk,bkd->qd", weights, self.value(typewell))
        expected_tvt = torch.sum(weights * typewell_tvt[None, :], dim=-1)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1) / np.log(max(weights.shape[-1], 2))
        return gr_latent, expected_tvt, entropy, logits


class StructuralGRFusion(nn.Module):
    def __init__(self, structural_hidden: int, cfg: Config) -> None:
        super().__init__()
        self.gr = GRAlignmentBranch(cfg)
        adapter_hidden = structural_hidden
        self.adapter = nn.Sequential(
            nn.LayerNorm(structural_hidden + cfg.gr_hidden + 2),
            nn.Linear(structural_hidden + cfg.gr_hidden + 2, adapter_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(adapter_hidden, structural_hidden),
        )
        self.gr_head = nn.Sequential(
            nn.LayerNorm(cfg.gr_hidden + 2),
            nn.Linear(cfg.gr_hidden + 2, cfg.gr_hidden),
            nn.GELU(),
            nn.Linear(cfg.gr_hidden, 1),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(
        self,
        structural_latent: torch.Tensor,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        typewell_tvt: torch.Tensor,
        anchor_tvt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gr_latent, expected_tvt, entropy, logits = self.gr(horizontal_x, typewell_x, typewell_tvt)
        expected_delta = (expected_tvt - float(anchor_tvt)) / 100.0
        gr_features = torch.cat([gr_latent, expected_delta[:, None], entropy[:, None]], dim=-1)
        correction = self.adapter(torch.cat([structural_latent, gr_features], dim=-1))
        fused_latent = structural_latent + correction
        gr_delta = self.gr_head(gr_features).squeeze(-1) * 80.0
        return fused_latent, gr_delta, logits, expected_tvt


@torch.no_grad()
def extract_structural_latent(
    model: structural.HierarchicalWellAttention,
    query: torch.Tensor,
    context: torch.Tensor,
    anchor: torch.Tensor,
    support_anchors: torch.Tensor,
    support_tokens: torch.Tensor,
    support_encoded: torch.Tensor,
    support_summary: torch.Tensor,
    support_xy: torch.Tensor,
    excluded_index: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_context = model.encode_target(context)
    query_encoded = model.query_encoder(query)
    selected, weights, dense_weights = model.select_wells_per_query(
        query,
        query_encoded,
        target_context,
        anchor,
        support_anchors,
        support_summary,
        support_xy,
        excluded_index,
    )
    aligned_all = model.interpolate_support_progress(support_encoded, support_tokens, query[:, 5])
    aligned_selected = torch.gather(
        aligned_all,
        1,
        selected[:, :, None].expand(-1, -1, aligned_all.shape[-1]),
    )
    aligned = torch.sum(weights[:, :, None] * aligned_selected, dim=1)
    interwell = torch.einsum("qw,wh->qh", dense_weights, support_summary)
    latent = model.fusion(
        torch.cat(
            [
                query_encoded,
                aligned,
                target_context[None, :].expand(len(query), -1),
                interwell,
            ],
            dim=-1,
        )
    )
    prediction = model.regression_head(latent).squeeze(-1) * float(model.cfg.output_scale)
    return latent, prediction


def alignment_loss(logits: torch.Tensor, typewell_tvt: torch.Tensor, target_tvt: torch.Tensor, sigma: float) -> torch.Tensor:
    target_logits = -0.5 * ((typewell_tvt[None, :] - target_tvt[:, None]) / max(float(sigma), 1.0)).square()
    target_probability = torch.softmax(target_logits, dim=-1)
    return -(target_probability * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def evaluate(
    base: structural.HierarchicalWellAttention,
    fusion: StructuralGRFusion,
    support_records: list[structural.WellRecord],
    targets: list[structural.WellRecord],
    gr_records: dict[str, GRRecord],
    cfg: Config,
    device: torch.device,
    max_wells: int = 0,
    collect_predictions: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base.eval()
    fusion.eval()
    support_tokens = torch.from_numpy(np.stack([record.support for record in support_records])).to(device)
    support_anchors = torch.from_numpy(np.stack([record.anchor_xy for record in support_records])).to(device)
    with torch.no_grad():
        support_encoded, support_summary = base.encode_support_bank(support_tokens)
        support_xy = base.support_absolute_xy(support_anchors, support_tokens)
        summaries = []
        predictions = []
        chosen = targets[:max_wells] if max_wells else targets
        for record in chosen:
            query_all = torch.from_numpy(record.query).to(device)
            context = torch.from_numpy(record.context).to(device)
            anchor = torch.from_numpy(record.anchor_xy).to(device)
            latent_chunks = []
            base_chunks = []
            for lo in range(0, len(query_all), 512):
                latent, base_prediction = extract_structural_latent(
                    base,
                    query_all[lo : lo + 512],
                    context,
                    anchor,
                    support_anchors,
                    support_tokens,
                    support_encoded,
                    support_summary,
                    support_xy,
                )
                latent_chunks.append(latent)
                base_chunks.append(base_prediction)
            structural_latent = torch.cat(latent_chunks)
            base_prediction = torch.cat(base_chunks)
            gr = gr_records[record.well]
            horizontal_x = torch.from_numpy(gr.horizontal_x).to(device)
            typewell_x = torch.from_numpy(gr.typewell_x).to(device)
            typewell_tvt = torch.from_numpy(gr.typewell_tvt).to(device)
            fused_latent, gr_prediction, _, _ = fusion(
                structural_latent,
                horizontal_x,
                typewell_x,
                typewell_tvt,
                record.anchor_tvt,
            )
            fused_prediction = base.regression_head(fused_latent).squeeze(-1) * float(base.cfg.output_scale)
            true_delta = record.target
            base_np = base_prediction.cpu().numpy()
            gr_np = gr_prediction.cpu().numpy()
            fused_np = fused_prediction.cpu().numpy()
            active = np.abs(true_delta) >= base.cfg.sign_deadzone
            summaries.append(
                {
                    "well": record.well,
                    "n_eval": len(true_delta),
                    "rmse_hold": structural.rmse(true_delta),
                    "rmse_structure": structural.rmse(base_np - true_delta),
                    "rmse_gr": structural.rmse(gr_np - true_delta),
                    "rmse_fused": structural.rmse(fused_np - true_delta),
                    "gain_vs_structure": structural.rmse(base_np - true_delta) - structural.rmse(fused_np - true_delta),
                    "sign_structure": float(np.mean(np.sign(base_np[active]) == np.sign(true_delta[active]))) if active.any() else np.nan,
                    "sign_gr": float(np.mean(np.sign(gr_np[active]) == np.sign(true_delta[active]))) if active.any() else np.nan,
                    "sign_fused": float(np.mean(np.sign(fused_np[active]) == np.sign(true_delta[active]))) if active.any() else np.nan,
                }
            )
            if collect_predictions:
                predictions.append(
                    pd.DataFrame(
                        {
                            "well": record.well,
                            "MD": record.query_md,
                            "TVT": record.tvt,
                            "TVT_structure": record.anchor_tvt + base_np,
                            "TVT_gr": record.anchor_tvt + gr_np,
                            "TVT_fused": record.anchor_tvt + fused_np,
                        }
                    )
                )
    fusion.train()
    return pd.DataFrame(summaries), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def plot_examples(predictions: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    chosen = pd.concat([summary.nlargest(3, "gain_vs_structure"), summary.nsmallest(3, "gain_vs_structure")]).drop_duplicates("well")
    for row in chosen.itertuples():
        data = predictions[predictions["well"].eq(row.well)].sort_values("MD")
        fig, axis = plt.subplots(figsize=(12, 5))
        axis.plot(data["MD"], data["TVT"], color="black", linewidth=2, label="true")
        axis.plot(data["MD"], data["TVT_structure"], color="#667085", linestyle="--", label=f"structure {row.rmse_structure:.1f}")
        axis.plot(data["MD"], data["TVT_gr"], color="#B54708", alpha=0.8, label=f"GR {row.rmse_gr:.1f}")
        axis.plot(data["MD"], data["TVT_fused"], color="#087E5B", label=f"fused {row.rmse_fused:.1f}")
        axis.set(title=f"{row.well} fused gain={row.gain_vs_structure:+.2f} ft", xlabel="MD (ft)", ylabel="TVT (ft)")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{row.well}_structural_gr_fusion.png", dpi=170)
        plt.close(fig)


def train(cfg: Config) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))

    checkpoint = torch.load(cfg.structural_checkpoint, map_location=device, weights_only=False)
    structural_cfg = structural.Config(**checkpoint["config"])
    structural_cfg.data_dir = cfg.data_dir
    structural_cfg.fold = cfg.fold
    structural_cfg.max_wells = cfg.max_wells
    structural_cfg.max_val_wells = cfg.max_val_wells
    records, folds = structural.load_dataset(structural_cfg)
    train_records = [record for record in records if folds[record.well] != cfg.fold]
    val_records = [record for record in records if folds[record.well] == cfg.fold]
    if cfg.max_val_wells:
        val_records = val_records[: cfg.max_val_wells]
    print(f"[gr-fusion] device={device} train_wells={len(train_records)} val_wells={len(val_records)}", flush=True)

    gr_records = {}
    for index, record in enumerate(records, 1):
        gr_records[record.well] = load_gr_record(record, cfg)
        if index % 100 == 0:
            print(f"[gr-fusion] loaded GR {index}/{len(records)}", flush=True)

    base = structural.HierarchicalWellAttention(structural_cfg).to(device)
    base.load_state_dict(checkpoint["model_state_dict"])
    base.eval()
    for parameter in base.parameters():
        parameter.requires_grad_(False)

    fusion = StructuralGRFusion(structural_cfg.hidden, cfg).to(device)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    support_tokens = torch.from_numpy(np.stack([record.support for record in train_records])).to(device)
    support_anchors = torch.from_numpy(np.stack([record.anchor_xy for record in train_records])).to(device)
    contexts = torch.from_numpy(np.stack([record.context for record in train_records])).to(device)
    with torch.no_grad():
        support_encoded, support_summary = base.encode_support_bank(support_tokens)
        support_xy = base.support_absolute_xy(support_anchors, support_tokens)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    rng = np.random.default_rng(cfg.seed + 4401)
    best_val = float("inf")
    rolling = []
    for step in range(1, cfg.train_steps + 1):
        target_indices = rng.choice(len(train_records), min(cfg.target_wells_per_step, len(train_records)), replace=False)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        diagnostics = []
        for raw_index in target_indices:
            target_index = int(raw_index)
            record = train_records[target_index]
            length = min(cfg.window_size, len(record.query))
            start = int(rng.integers(0, max(1, len(record.query) - length + 1)))
            ids = np.arange(start, start + length)
            query = torch.from_numpy(record.query[ids]).to(device)
            target = torch.from_numpy(record.target[ids]).to(device)
            target_tvt = torch.from_numpy(record.tvt[ids]).to(device)
            query_md = torch.from_numpy(record.query_md[ids]).to(device)
            structural_latent, base_prediction = extract_structural_latent(
                base,
                query,
                contexts[target_index],
                support_anchors[target_index],
                support_anchors,
                support_tokens,
                support_encoded,
                support_summary,
                support_xy,
                excluded_index=target_index,
            )
            gr = gr_records[record.well]
            horizontal_x = torch.from_numpy(gr.horizontal_x[:, ids]).to(device)
            typewell_x = torch.from_numpy(gr.typewell_x).to(device)
            typewell_tvt = torch.from_numpy(gr.typewell_tvt).to(device)
            fused_latent, gr_prediction, logits, _ = fusion(
                structural_latent,
                horizontal_x,
                typewell_x,
                typewell_tvt,
                record.anchor_tvt,
            )
            fused_prediction = base.regression_head(fused_latent).squeeze(-1) * float(base.cfg.output_scale)
            regression = nn.functional.smooth_l1_loss(fused_prediction, target, beta=5.0)
            sign = nn.functional.cross_entropy(base.sign_head(fused_latent), structural.sign_labels(target, base.cfg.sign_deadzone))
            gr_only = nn.functional.smooth_l1_loss(gr_prediction, target, beta=5.0)
            align = alignment_loss(logits, typewell_tvt, target_tvt, cfg.alignment_sigma_ft)
            if length > 1:
                delta_md = (query_md[1:] - query_md[:-1]).clamp_min(1.0)
                pred_slope = (fused_prediction[1:] - fused_prediction[:-1]) / delta_md * 100.0
                true_slope = (target[1:] - target[:-1]) / delta_md * 100.0
                slope = nn.functional.smooth_l1_loss(pred_slope, true_slope, beta=0.5)
            else:
                slope = regression.new_zeros(())
            loss = regression + cfg.sign_weight * sign + cfg.slope_weight * slope + cfg.gr_only_weight * gr_only + cfg.alignment_weight * align
            losses.append(loss)
            diagnostics.append([regression.detach(), gr_only.detach(), align.detach(), slope.detach(), base_prediction.abs().mean().detach()])
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fusion.parameters(), 2.0)
        optimizer.step()
        rolling.append(float(loss.detach().cpu()))
        if step % 50 == 0:
            values = torch.stack([torch.stack(row) for row in diagnostics]).mean(dim=0).cpu().numpy()
            print(
                f"[gr-fusion] step={step}/{cfg.train_steps} loss={np.mean(rolling[-50:]):.4f} "
                f"reg={values[0]:.4f} gr={values[1]:.4f} align={values[2]:.4f} slope={values[3]:.4f}",
                flush=True,
            )
        if cfg.val_every and step % cfg.val_every == 0:
            quick, _ = evaluate(base, fusion, train_records, val_records, gr_records, cfg, device, max_wells=cfg.quick_val_wells)
            val_rmse = float(quick["rmse_fused"].mean())
            print(
                f"[gr-fusion] quick-val step={step} structure={quick['rmse_structure'].mean():.4f} "
                f"gr={quick['rmse_gr'].mean():.4f} fused={val_rmse:.4f} sign={quick['sign_fused'].mean():.4f}",
                flush=True,
            )
            if val_rmse < best_val:
                best_val = val_rmse
                torch.save({"config": asdict(cfg), "model_state_dict": fusion.state_dict(), "step": step, "quick_val_rmse": best_val}, out_dir / "best_model.pt")

    torch.save({"config": asdict(cfg), "model_state_dict": fusion.state_dict(), "step": cfg.train_steps}, out_dir / "final_model.pt")
    best_path = out_dir / "best_model.pt"
    if best_path.exists():
        best = torch.load(best_path, map_location=device, weights_only=False)
        fusion.load_state_dict(best["model_state_dict"])
        print(f"[gr-fusion] evaluating best checkpoint step={best['step']}", flush=True)
    summary, predictions = evaluate(base, fusion, train_records, val_records, gr_records, cfg, device, collect_predictions=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    plot_examples(predictions, summary, out_dir)
    report = [
        f"# Structural + GR latent fusion fold {cfg.fold}",
        "",
        f"wells={len(summary)}",
        f"structure_mean={summary['rmse_structure'].mean():.3f}",
        f"gr_mean={summary['rmse_gr'].mean():.3f}",
        f"fused_mean={summary['rmse_fused'].mean():.3f}",
        f"fused_median={summary['rmse_fused'].median():.3f}",
        f"fused_beats_structure={float((summary['gain_vs_structure'] > 0).mean()):.3f}",
        f"sign_structure={summary['sign_structure'].mean():.3f}",
        f"sign_gr={summary['sign_gr'].mean():.3f}",
        f"sign_fused={summary['sign_fused'].mean():.3f}",
        "",
        summary.nlargest(10, "gain_vs_structure").round(3).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print(f"[gr-fusion] wrote {out_dir}", flush=True)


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
