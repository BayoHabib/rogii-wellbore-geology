#!/usr/bin/env python3
"""Visualize explicit signal-matching proxies produced by the volume denoiser."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_real_typewell_reconstruction_finetune import (  # noqa: E402
    RealFineTuneDataset,
    split_fold,
)
from models.learned_matching_volume_denoiser import (  # noqa: E402
    LearnedMatchingVolumeDenoiser,
    LearnedVolumeDenoiserConfig,
)
from models.typewell_matching_image import build_matching_image_torch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--source", choices=["validation-real", "train-generated"], default="validation-real")
    parser.add_argument("--amp", choices=["off", "fp16", "bf16"], default="fp16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def make_dataset(args: argparse.Namespace) -> RealFineTuneDataset:
    paths = sorted(args.npz_root.glob("*.npz"))
    training, validation = split_fold(paths, args.fold, args.n_folds)
    generated = args.source == "train-generated"
    selected = training[: args.cases] if generated else validation[: args.cases]
    return RealFineTuneDataset(
        selected,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=1,
        augment=generated,
        seed=args.seed,
        geological_probability=0.70,
        layer_gain_std=0.10,
        layer_offset_std=0.15,
        tool_probability=0.70,
        tool_blur_max=3.0,
        tool_noise_max=0.18,
        tool_drift_max=0.12,
        tool_gap_probability=0.25,
    )


def row_normalize(score: np.ndarray) -> np.ndarray:
    minimum = score.min(axis=-1, keepdims=True)
    maximum = score.max(axis=-1, keepdims=True)
    return (score - minimum) / np.maximum(maximum - minimum, 1.0e-6)


def true_score_percentile(score: np.ndarray, true_path: np.ndarray) -> float:
    indices = np.clip(np.rint(true_path).astype(np.int64), 0, score.shape[-1] - 1)
    true_scores = score[np.arange(score.shape[0]), indices]
    percentiles = (score <= true_scores[:, None]).mean(axis=-1)
    return float(np.median(percentiles) * 100.0)


def soft_typewell_readout(
    score: np.ndarray, typewell: np.ndarray, temperature: float = 0.05
) -> np.ndarray:
    logits = score.astype(np.float64) / max(float(temperature), 1.0e-6)
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1.0e-12)
    return (weights @ typewell.astype(np.float64)).astype(np.float32)


def plot_signal_readout(
    destination: Path,
    well_id: str,
    horizontal: np.ndarray,
    clean_signal: np.ndarray,
    typewell: np.ndarray,
    visible: np.ndarray,
    raw_score: np.ndarray,
    denoised_score: np.ndarray,
    learned_score: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    md = np.arange(len(horizontal))
    anchor = max(int(visible.sum()) - 1, 0)
    future = md > anchor
    raw_readout = soft_typewell_readout(raw_score, typewell)
    denoised_readout = soft_typewell_readout(denoised_score, typewell)
    learned_readout = soft_typewell_readout(learned_score, typewell)

    def rmse(prediction: np.ndarray) -> float:
        mask = future if future.any() else np.ones_like(future)
        return float(np.sqrt(np.mean((prediction[mask] - clean_signal[mask]) ** 2)))

    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    axes[0].plot(md, horizontal, color="#999999", lw=0.7, alpha=0.7, label="GR_h observe")
    axes[0].plot(md, clean_signal, color="black", lw=1.5, label="Typewell(TVT vrai)")
    axes[0].plot(
        md,
        raw_readout,
        color="#e67e22",
        lw=0.9,
        label=f"readout brut (RMSE={rmse(raw_readout):.3f})",
    )
    axes[0].plot(
        md,
        denoised_readout,
        color="#2878b5",
        lw=1.1,
        label=f"readout denoise (RMSE={rmse(denoised_readout):.3f})",
    )
    axes[0].plot(
        md,
        learned_readout,
        color="#7a5195",
        lw=0.8,
        alpha=0.8,
        label=f"readout correlation apprise (RMSE={rmse(learned_readout):.3f})",
    )
    axes[0].axvline(anchor, color="#d1495b", ls="--", lw=0.8, label="ancre")
    axes[0].set_ylabel("GR normalise")
    axes[0].set_title("Superposition des lectures derivees du volume")
    axes[0].legend(fontsize=8, ncol=3)

    axes[1].plot(md, raw_readout - clean_signal, color="#e67e22", lw=0.8, label="brut - cible")
    axes[1].plot(md, denoised_readout - clean_signal, color="#2878b5", lw=0.9, label="denoise - cible")
    axes[1].plot(md, learned_readout - clean_signal, color="#7a5195", lw=0.7, label="appris - cible")
    axes[1].axhline(0.0, color="black", lw=0.6)
    axes[1].axvline(anchor, color="#d1495b", ls="--", lw=0.8)
    axes[1].set_xlabel("MD bin")
    axes[1].set_ylabel("residu GR")
    axes[1].set_title("Residus apres l'ancre")
    axes[1].legend(fontsize=8)
    figure.suptitle(
        f"{well_id} | readout diagnostique, non optimise par la loss actuelle | softmax T=0.05",
        fontsize=13,
    )
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def plot_case(
    destination: Path,
    well_id: str,
    horizontal: np.ndarray,
    clean_signal: np.ndarray,
    typewell: np.ndarray,
    true_path: np.ndarray,
    visible: np.ndarray,
    raw_score: np.ndarray,
    denoised_score: np.ndarray,
    learned_score: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    md = np.arange(len(horizontal))
    anchor = max(int(visible.sum()) - 1, 0)
    raw_path = raw_score.argmax(axis=-1)
    denoised_path = denoised_score.argmax(axis=-1)
    learned_path = learned_score.argmax(axis=-1)
    figure, axes = plt.subplots(2, 3, figsize=(20, 10))

    axes[0, 0].plot(md, horizontal, color="#2878b5", lw=0.9, label="GR_h")
    axes[0, 0].plot(md, clean_signal, color="black", lw=1.1, label="Typewell@TVT vrai")
    axes[0, 0].axvline(anchor, color="#d1495b", ls="--", lw=0.8, label="ancre")
    axes[0, 0].set_title("Signaux dans le domaine MD")
    axes[0, 0].set_xlabel("MD bin")
    axes[0, 0].set_ylabel("GR")
    axes[0, 0].legend(fontsize=8)

    matrices = (
        (axes[0, 1], raw_score, "Similarite brute GR", raw_path),
        (axes[0, 2], denoised_score, "Similarite apres denoiser", denoised_path),
        (axes[1, 0], learned_score, "Correlation apprise (proxy)", learned_path),
    )
    for axis, score, title, local_path in matrices:
        image = axis.imshow(
            row_normalize(score).T,
            origin="upper",
            aspect="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        axis.plot(md, true_path, color="white", lw=1.3, label="TVT vrai")
        axis.plot(md, local_path, color="#ff4d4d", lw=0.55, alpha=0.8, label="argmax local")
        axis.axvline(anchor, color="white", ls="--", lw=0.7)
        percentile = true_score_percentile(score, true_path)
        axis.set_title(f"{title} | percentile vrai median={percentile:.1f}")
        axis.set_xlabel("MD bin")
        axis.set_ylabel("TVT bin")
        axis.legend(fontsize=7, loc="upper right")
        figure.colorbar(image, ax=axis, fraction=0.046)

    axes[1, 1].plot(md, true_path, color="black", lw=1.7, label="TVT vrai")
    axes[1, 1].plot(md, raw_path, color="#e67e22", lw=0.65, alpha=0.7, label="argmax brut")
    axes[1, 1].plot(md, denoised_path, color="#2878b5", lw=0.8, label="argmax denoise")
    axes[1, 1].plot(md, learned_path, color="#7a5195", lw=0.7, label="argmax appris")
    axes[1, 1].axvline(anchor, color="#d1495b", ls="--", lw=0.8)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Argmax locaux: ambiguite sans decodeur joint")
    axes[1, 1].set_xlabel("MD bin")
    axes[1, 1].set_ylabel("TVT bin")
    axes[1, 1].legend(fontsize=7, ncol=2)

    future_start = min(anchor + 1, len(md) - 1)
    selected_md = np.unique(
        np.linspace(future_start, len(md) - 1, 4).round().astype(int)
    )
    tvt = np.arange(len(typewell))
    colors = ("#0072b2", "#e69f00", "#009e73", "#cc79a7")
    for color, md_index in zip(colors, selected_md):
        profile = row_normalize(denoised_score[md_index : md_index + 1])[0]
        axes[1, 2].plot(profile, tvt, color=color, lw=1.0, label=f"MD {md_index}")
        axes[1, 2].scatter(
            np.interp(true_path[md_index], tvt, profile),
            true_path[md_index],
            color=color,
            edgecolor="black",
            linewidth=0.3,
            s=24,
        )
    axes[1, 2].invert_yaxis()
    axes[1, 2].set_title("Profils denoises; points = positions vraies")
    axes[1, 2].set_xlabel("score normalise")
    axes[1, 2].set_ylabel("TVT bin")
    axes[1, 2].legend(fontsize=8)

    figure.suptitle(
        f"{well_id} | diagnostic de matching du denoiser (pas le decodeur final)",
        fontsize=14,
    )
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = LearnedMatchingVolumeDenoiser(
        LearnedVolumeDenoiserConfig(**payload["model_config"])
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    dataset = make_dataset(args)
    loader = DataLoader(dataset, batch_size=min(args.cases, len(dataset)), shuffle=False)
    batch = next(iter(loader))
    numeric = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    visible_position = numeric["visible_position"]
    noisy_image = build_matching_image_torch(
        numeric["h_gr"], numeric["t_gr"], visible_position, numeric["visible_mask"]
    )
    amp_dtype = None
    if device.type == "cuda" and args.amp != "off":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
    ):
        output = model(
            numeric["h_gr"],
            numeric["t_gr"],
            visible_position,
            numeric["visible_mask"],
            noisy_image,
        )
    raw_score = noisy_image[:, 0].float().cpu().numpy()
    denoised_score = output["cleaned_appearance"][:, 0].float().cpu().numpy()
    learned_score = output["learned_correlation"].float().amax(dim=1).cpu().numpy()
    for index, well_id in enumerate(batch["well_id"]):
        stem = f"{index:02d}_{well_id}"
        plot_case(
            args.out_dir / f"{stem}_matching.png",
            str(well_id),
            batch["h_gr"][index].numpy(),
            batch["clean_gr"][index].numpy(),
            batch["t_gr"][index].numpy(),
            batch["target_position"][index].numpy(),
            batch["visible_mask"][index].numpy() > 0.5,
            raw_score[index],
            denoised_score[index],
            learned_score[index],
        )
        plot_signal_readout(
            args.out_dir / f"{stem}_gr_overlay.png",
            str(well_id),
            batch["h_gr"][index].numpy(),
            batch["clean_gr"][index].numpy(),
            batch["t_gr"][index].numpy(),
            batch["visible_mask"][index].numpy() > 0.5,
            raw_score[index],
            denoised_score[index],
            learned_score[index],
        )
    print(f"saved {len(batch['well_id'])} matching figures to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
