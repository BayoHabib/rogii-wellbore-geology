"""Diagnostic figures for the reference-calibrated Typewell model."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from models.reference_calibrated_typewell_model import ReferenceCalibratedTypewellModel


def _tensor_batch(batch: Mapping[str, object], device: torch.device) -> dict[str, Tensor]:
    return {
        name: value.to(device, non_blocking=True)
        for name, value in batch.items()
        if torch.is_tensor(value)
    }


@torch.no_grad()
def save_debug_figures(
    model: ReferenceCalibratedTypewellModel,
    loader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    out_dir: Path,
    label: str,
    max_pool_cases: int = 32,
    selected_cases: int = 6,
) -> list[Path]:
    """Save best/median/worst future-TVT cases and their internal signals."""
    model.eval()
    records: list[dict[str, np.ndarray | float | str]] = []
    for raw_batch in loader:
        batch = _tensor_batch(raw_batch, device)
        path = batch.get("path", batch.get("target_position"))
        if path is None:
            raise KeyError("debug batch needs path or target_position")
        horizontal = batch["h_gr"].unsqueeze(1)
        typewell = batch["t_gr"].unsqueeze(1)
        visible = batch["visible_mask"]
        visible_position = batch.get("visible_position", path * visible)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model(horizontal, typewell, visible_position, visible)
        future = 1.0 - visible
        rmse = torch.sqrt(
            ((output["expected_position"] - path).square() * future).sum(dim=1)
            / future.sum(dim=1).clamp_min(1.0)
        )
        identifiers = raw_batch.get("well_id")
        for index in range(horizontal.shape[0]):
            records.append(
                {
                    "rmse": float(rmse[index]),
                    "well_id": str(identifiers[index]) if identifiers is not None else f"synthetic_{len(records):04d}",
                    "horizontal": horizontal[index, 0].float().cpu().numpy(),
                    "typewell": typewell[index, 0].float().cpu().numpy(),
                    "clean": batch["clean_gr"][index].float().cpu().numpy(),
                    "visible": visible[index].float().cpu().numpy(),
                    "path": path[index].float().cpu().numpy(),
                    "denoised": output["denoised_gr"][index, 0].float().cpu().numpy(),
                    "readout": output["canonical_readout"][index, 0].float().cpu().numpy(),
                    "reconstruction": output["reconstructed_observation"][index, 0].float().cpu().numpy(),
                    "expected": output["expected_position"][index].float().cpu().numpy(),
                    "map": output["position_probabilities"][index].argmax(dim=-1).float().cpu().numpy(),
                    "probability": output["position_probabilities"][index].float().cpu().numpy(),
                    "entropy": output["position_entropy"][index].float().cpu().numpy(),
                    "position_std": output["position_variance"][index].sqrt().float().cpu().numpy(),
                    "denoise_std": torch.exp(0.5 * output["denoising_log_variance"][index, 0]).float().cpu().numpy(),
                }
            )
            if len(records) >= max_pool_cases:
                break
        if len(records) >= max_pool_cases:
            break
    if not records:
        return []

    order = np.argsort([float(record["rmse"]) for record in records])
    quantiles = np.linspace(0.0, 1.0, min(selected_cases, len(records)))
    selected = sorted({int(order[round(q * (len(order) - 1))]) for q in quantiles})
    destination = out_dir / "debug" / label
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for rank, record_index in enumerate(selected):
        record = records[record_index]
        md = np.arange(len(record["path"]))
        figure, axes = plt.subplots(4, 1, figsize=(16, 15), constrained_layout=True)

        axes[0].plot(md, record["horizontal"], color="0.68", lw=0.8, label="GR_h observe")
        axes[0].plot(md, record["clean"], color="black", lw=1.1, label="canonique cible")
        axes[0].plot(md, record["denoised"], color="#0072B2", lw=1.0, label="D_eta(GR_h)")
        axes[0].plot(md, record["readout"], color="#D55E00", lw=0.9, label="lecture Typewell")
        axes[0].plot(md, record["reconstruction"], color="#009E73", lw=0.8, alpha=0.8, label="A_psi(lecture)")
        axes[0].set_ylabel("GR normalise")
        axes[0].legend(ncol=5, fontsize=8)

        axes[1].plot(md, record["path"], color="black", lw=1.4, label="TVT vrai")
        axes[1].plot(md, record["expected"], color="#0072B2", lw=1.1, label="esperance")
        axes[1].plot(md, record["map"], color="#D55E00", lw=0.8, alpha=0.8, label="MAP")
        visible_indices = np.flatnonzero(np.asarray(record["visible"]) > 0.5)
        if visible_indices.size:
            axes[1].axvspan(visible_indices[0], visible_indices[-1], color="#F0E442", alpha=0.18, label="visible")
        axes[1].set_ylabel("bin TVT")
        axes[1].legend(ncol=4, fontsize=8)

        image = axes[2].imshow(
            np.asarray(record["probability"]).T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
        )
        axes[2].plot(md, record["path"], color="cyan", lw=1.0, label="TVT vrai")
        axes[2].plot(md, record["expected"], color="white", lw=0.8, label="esperance")
        axes[2].set_ylabel("bin TVT")
        axes[2].legend(fontsize=8)
        figure.colorbar(image, ax=axes[2], label="P(TVT | MD)")

        axes[3].plot(md, record["entropy"], color="#CC79A7", lw=0.9, label="entropie position")
        axes[3].plot(md, record["position_std"], color="#E69F00", lw=0.9, label="ecart-type TVT")
        axes[3].plot(md, record["denoise_std"], color="#56B4E9", lw=0.9, label="incertitude denoising")
        axes[3].set_xlabel("index MD")
        axes[3].set_ylabel("incertitude")
        axes[3].legend(ncol=3, fontsize=8)

        figure.suptitle(
            f"{record['well_id']} | RMSE futur={float(record['rmse']):.2f} bins | quantile {rank + 1}/{len(selected)}"
        )
        path = destination / f"case_{rank:02d}_rmse_{float(record['rmse']):07.2f}.png"
        figure.savefig(path, dpi=145)
        plt.close(figure)
        written.append(path)
    return written


__all__ = ["save_debug_figures"]
