#!/usr/bin/env python3
"""Train the whole-well, listwise PF curve ranker."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    FLAT_ALIAS_CANDIDATE,
    MICRO_OFFSET_CANDIDATE,
    PF_CANDIDATE,
    TRUTH_CANDIDATE,
    collate_global_curve_banks,
)
from models.global_pf_curve_ranker import (  # noqa: E402
    GlobalCurveRankerConfig,
    GlobalCurveRankingLossConfig,
    GlobalPFCurveRanker,
    global_curve_ranking_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument(
        "--init-ranker-checkpoint",
        type=Path,
        help="resume all ranker weights while allowing a new selection configuration",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--validation-batch-size",
        type=int,
        default=1,
        help="use one well by default so adaptive pooling is not changed by cross-well padding",
    )
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-wells-per-worker", type=int, default=8)
    parser.add_argument(
        "--train-candidates",
        type=int,
        default=128,
        help="must exceed retrieval-topk so shortlist membership is learnable",
    )
    parser.add_argument("--train-repeats", type=int, default=4)
    parser.add_argument("--truth-probability", type=float, default=0.25)
    parser.add_argument("--micro-offset-probability", type=float, default=0.5)
    parser.add_argument("--flat-aliases", type=int, default=4)
    parser.add_argument("--near-pf-fraction", type=float, default=0.25)
    parser.add_argument("--signal-alias-fraction", type=float, default=0.25)
    parser.add_argument("--signal-alias-gap-ft", type=float, default=5.0)
    parser.add_argument("--head-lr", type=float, default=3.0e-4)
    parser.add_argument("--encoder-lr", type=float, default=2.0e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--target-tau-ft", type=float, default=2.0)
    parser.add_argument("--hard-alias-gap-ft", type=float, default=5.0)
    parser.add_argument("--hard-alias-topk", type=int, default=8)
    parser.add_argument("--retrieval-topk", type=int, default=64)
    parser.add_argument("--retrieval-tolerance-ft", type=float, default=5.0)
    parser.add_argument("--recall-mass-weight", type=float, default=1.0)
    parser.add_argument("--topk-membership-weight", type=float, default=0.5)
    parser.add_argument("--listwise-weight", type=float, default=0.25)
    parser.add_argument("--hard-alias-weight", type=float, default=0.25)
    parser.add_argument("--risk-weight", type=float, default=0.05)
    parser.add_argument("--global-tokens", type=int, default=64)
    parser.add_argument("--hidden-channels", type=int, default=96)
    # 2026-07-25 architecture/loss additions (defaults = v2 behavior)
    parser.add_argument("--divergence-weighted-pooling", action="store_true")
    parser.add_argument("--divergence-pool-strength", type=float, default=1.0)
    parser.add_argument("--use-strat-position", action="store_true")
    parser.add_argument("--pairwise-shortlist", type=int, default=0)
    parser.add_argument("--pairwise-divergence-threshold-ft", type=float,
                        default=2.0)
    parser.add_argument("--neighbor-margin-weight", type=float, default=0.0)
    parser.add_argument("--neighbor-margin-per-ft", type=float, default=0.05)
    parser.add_argument("--neighbor-margin-cap-ft", type=float, default=20.0)
    parser.add_argument("--pairwise-weight", type=float, default=0.0)
    parser.add_argument("--candidate-extra-dim", type=int, default=0)
    parser.add_argument("--field-context-dim", type=int, default=0)
    parser.add_argument("--absolute-scoring", action="store_true")
    parser.add_argument("--quality-regression-weight", type=float, default=0.0)
    parser.add_argument("--quality-tau-ft", type=float, default=8.0)
    parser.add_argument("--local-info-channel", action="store_true")
    parser.add_argument("--local-info-pool", action="store_true")
    parser.add_argument("--local-info-pool-strength", type=float, default=1.0)
    parser.add_argument(
        "--angle-tiebreak-shortlist",
        type=int,
        default=0,
        help="v3: rank neural top-K candidates by anchor-relative angle; 0 disables",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("none", "fp16", "bf16"), default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


def _load_encoder(path: Path | None) -> tuple[GeologicalSignalEncoder, dict[str, object]]:
    if path is None:
        config = GeologicalSignalEncoderConfig()
        return GeologicalSignalEncoder(config), {"source": "random"}
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config_payload = checkpoint.get("encoder_config")
    if config_payload is None:
        raise KeyError("initial checkpoint has no encoder_config")
    config = GeologicalSignalEncoderConfig(**config_payload)
    encoder = GeologicalSignalEncoder(config)
    if "encoder" in checkpoint:
        state = checkpoint["encoder"]
    else:
        model_state = checkpoint.get("model", checkpoint.get("model_state_dict"))
        if model_state is None:
            raise KeyError("initial checkpoint has no encoder or model state")
        state = {
            key.removeprefix("encoder."): value
            for key, value in model_state.items()
            if key.startswith("encoder.")
        }
    encoder.load_state_dict(state)
    return encoder, {"source": str(path), "epoch": checkpoint.get("epoch")}


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(
            device=device,
            dtype=torch.float32 if value.is_floating_point() else value.dtype,
            non_blocking=True,
        )
        for key, value in batch.items()
    }


def _cosine_factor(epoch: int, epochs: int, floor: float) -> float:
    progress = min(max(epoch / max(epochs, 1), 0.0), 1.0)
    return float(floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_epoch(
    model: GlobalPFCurveRanker,
    loader: DataLoader,
    *,
    head_optimizer: torch.optim.Optimizer | None,
    encoder_optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    loss_config: GlobalCurveRankingLossConfig,
    accumulate: int,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    training = head_optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    samples = 0
    accumulate = max(int(accumulate), 1)
    if training:
        head_optimizer.zero_grad(set_to_none=True)
        if encoder_optimizer is not None:
            encoder_optimizer.zero_grad(set_to_none=True)
    for step, cpu_batch in enumerate(loader, start=1):
        batch = _move(cpu_batch, device)
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            output = model(batch)
            loss, metrics = global_curve_ranking_loss(batch, output, loss_config)
            if "candidate_kind" in batch:
                kinds = batch["candidate_kind"]
                metrics["bank_truth_rate"] = (
                    (kinds == TRUTH_CANDIDATE).any(dim=1).float().mean().detach()
                )
                metrics["bank_micro_rate"] = (
                    (kinds == MICRO_OFFSET_CANDIDATE).any(dim=1).float().mean().detach()
                )
                metrics["bank_flat_count"] = (
                    (kinds == FLAT_ALIAS_CANDIDATE).sum(dim=1).float().mean().detach()
                )
                metrics["bank_pf_count"] = (
                    (kinds == PF_CANDIDATE).sum(dim=1).float().mean().detach()
                )
            backward_loss = loss / accumulate
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(backward_loss).backward()
            else:
                backward_loss.backward()
            if step % accumulate == 0 or step == len(loader):
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(head_optimizer)
                    if encoder_optimizer is not None:
                        scaler.unscale_(encoder_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler is not None and scaler.is_enabled():
                    scaler.step(head_optimizer)
                else:
                    head_optimizer.step()
                head_optimizer.zero_grad(set_to_none=True)
                if encoder_optimizer is not None:
                    if scaler is not None and scaler.is_enabled():
                        scaler.step(encoder_optimizer)
                    else:
                        encoder_optimizer.step()
                    encoder_optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.update()
        count = int(batch["horizontal"].shape[0])
        samples += count
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * count
    aggregated = {key: value / max(samples, 1) for key, value in totals.items()}
    selected_mse = aggregated.pop("selected_mse_ft2", None)
    raw_selected_mse = aggregated.pop("raw_selected_mse_ft2", None)
    oracle_mse = aggregated.pop("oracle_mse_ft2", None)
    if selected_mse is not None:
        aggregated["selected_rmse_ft"] = math.sqrt(max(selected_mse, 0.0))
    if raw_selected_mse is not None:
        aggregated["raw_selected_rmse_ft"] = math.sqrt(max(raw_selected_mse, 0.0))
    if oracle_mse is not None:
        aggregated["oracle_rmse_ft"] = math.sqrt(max(oracle_mse, 0.0))
    retrieval_label = max(int(loss_config.retrieval_topk), 1)
    for tolerance in loss_config.recall_tolerances_ft:
        key = str(float(tolerance)).rstrip("0").rstrip(".")
        recall_name = f"top{retrieval_label}_recall_{key}ft"
        bank_name = f"bank_recall_{key}ft"
        conditional_name = f"top{retrieval_label}_conditional_recall_{key}ft"
        if recall_name in aggregated and bank_name in aggregated:
            aggregated[conditional_name] = (
                aggregated[recall_name] / max(aggregated[bank_name], 1.0e-12)
            )
    return aggregated


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    encoder_source = args.init_ranker_checkpoint or args.init_checkpoint
    encoder, initialization = _load_encoder(encoder_source)
    model_config = GlobalCurveRankerConfig(
        hidden_channels=args.hidden_channels,
        global_tokens=args.global_tokens,
        angle_tiebreak_shortlist=args.angle_tiebreak_shortlist,
        divergence_weighted_pooling=args.divergence_weighted_pooling,
        divergence_pool_strength=args.divergence_pool_strength,
        use_strat_position=args.use_strat_position,
        pairwise_shortlist=args.pairwise_shortlist,
        pairwise_divergence_threshold_ft=args.pairwise_divergence_threshold_ft,
        candidate_extra_dim=args.candidate_extra_dim,
        field_context_dim=args.field_context_dim,
        absolute_scoring=args.absolute_scoring,
        local_info_channel=args.local_info_channel,
        local_info_pool=args.local_info_pool,
        local_info_pool_strength=args.local_info_pool_strength,
    )
    loss_config = GlobalCurveRankingLossConfig(
        target_tau_ft=args.target_tau_ft,
        hard_alias_gap_ft=args.hard_alias_gap_ft,
        hard_alias_topk=args.hard_alias_topk,
        retrieval_topk=args.retrieval_topk,
        retrieval_tolerance_ft=args.retrieval_tolerance_ft,
        recall_mass_weight=args.recall_mass_weight,
        topk_membership_weight=args.topk_membership_weight,
        listwise_weight=args.listwise_weight,
        hard_alias_weight=args.hard_alias_weight,
        risk_weight=args.risk_weight,
        neighbor_margin_weight=args.neighbor_margin_weight,
        neighbor_margin_per_ft=args.neighbor_margin_per_ft,
        neighbor_margin_cap_ft=args.neighbor_margin_cap_ft,
        pairwise_weight=args.pairwise_weight,
        quality_regression_weight=args.quality_regression_weight,
        quality_tau_ft=args.quality_tau_ft,
    )
    model = GlobalPFCurveRanker(encoder, model_config).to(device)
    if args.init_ranker_checkpoint is not None:
        ranker_checkpoint = torch.load(
            args.init_ranker_checkpoint, map_location="cpu", weights_only=False
        )
        model.load_state_dict(ranker_checkpoint["model"])
        initialization = {
            "source": str(args.init_ranker_checkpoint),
            "epoch": ranker_checkpoint.get("epoch"),
            "full_ranker": True,
        }

    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in encoder_ids
    ]
    head_optimizer = torch.optim.AdamW(
        head_parameters, lr=args.head_lr, weight_decay=args.weight_decay
    )
    encoder_optimizer = torch.optim.AdamW(
        encoder_parameters, lr=args.encoder_lr, weight_decay=args.weight_decay
    )
    train_data = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json",
        "train",
        shuffle_candidates=True,
        cache_wells=args.cache_wells_per_worker,
        candidate_count=args.train_candidates,
        repeats=args.train_repeats,
        truth_probability=args.truth_probability,
        micro_offset_probability=args.micro_offset_probability,
        flat_aliases=args.flat_aliases,
        near_pf_fraction=args.near_pf_fraction,
        signal_alias_fraction=args.signal_alias_fraction,
        signal_alias_gap_ft=args.signal_alias_gap_ft,
    )
    validation_data = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json",
        "validation",
        shuffle_candidates=False,
        cache_wells=args.cache_wells_per_worker,
    )
    if len(train_data) == 0 or len(validation_data) == 0:
        raise ValueError(
            "cache must contain at least one train well and one validation well"
        )
    if args.train_candidates <= args.retrieval_topk:
        raise ValueError(
            "train-candidates must exceed retrieval-topk; otherwise every "
            "candidate belongs to the target shortlist"
        )
    loader_options: dict[str, object] = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
        "collate_fn": collate_global_curve_banks,
    }
    if args.workers > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_data) >= args.batch_size,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.validation_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_options,
    )
    amp_dtype = (
        None if args.amp == "none"
        else torch.float16 if args.amp == "fp16"
        else torch.bfloat16
    )
    executable_model = torch.compile(model, dynamic=True) if args.compile else model
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device={device} parameters={parameter_count:,} "
        f"train_wells={len(train_data.records)} train_examples={len(train_data)} "
        f"validation_wells={len(validation_data.records)} "
        f"initialization={initialization['source']}",
        flush=True,
    )

    metrics_path = args.out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    initial_validation = run_epoch(
        executable_model,
        validation_loader,
        head_optimizer=None,
        encoder_optimizer=None,
        device=device,
        amp_dtype=None,
        loss_config=loss_config,
        accumulate=1,
        scaler=None,
    )
    initial_payload = {
        "epoch": 0,
        "model": model.state_dict(),
        "encoder": model.encoder.state_dict(),
        "encoder_config": asdict(model.encoder.config),
        "model_config": asdict(model_config),
        "loss_config": asdict(loss_config),
        "initialization": initialization,
        "arguments": vars(args),
        "validation": initial_validation,
    }
    torch.save(initial_payload, args.out_dir / "best.pt")
    torch.save(initial_payload, args.out_dir / "last.pt")
    with metrics_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"epoch": 0, "validation": initial_validation}) + "\n")
    print(
        f"epoch=000 initial=1 val={initial_validation['loss']:.4f} "
        f"selected={initial_validation['selected_rmse_ft']:.2f}ft "
        f"raw={initial_validation['raw_selected_rmse_ft']:.2f}ft "
        f"oracle={initial_validation['oracle_rmse_ft']:.2f}ft",
        flush=True,
    )
    retrieval_prefix = f"top{args.retrieval_topk}"
    recall_key = f"{retrieval_prefix}_recall_5ft"
    precision_key = f"{retrieval_prefix}_precision_5ft"
    # In pure per-curve scorer mode the trained objective is absolute quality
    # calibration, not shortlist retrieval, so select the checkpoint on the
    # calibration metric (score<->error rank agreement) instead of recall.
    scorer_selection = bool(args.absolute_scoring)
    best_recall = initial_validation[recall_key]
    best_precision = initial_validation[precision_key]
    best_rmse = initial_validation["selected_rmse_ft"]
    best_spearman = initial_validation.get("score_error_spearman", float("-inf"))
    best_loss = initial_validation["loss"]
    for epoch in range(1, args.epochs + 1):
        encoder_frozen = epoch <= args.freeze_encoder_epochs
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(not encoder_frozen)
        factor = _cosine_factor(epoch - 1, args.epochs, args.min_lr_ratio)
        head_optimizer.param_groups[0]["lr"] = args.head_lr * factor
        encoder_optimizer.param_groups[0]["lr"] = args.encoder_lr * factor
        train_metrics = run_epoch(
            executable_model,
            train_loader,
            head_optimizer=head_optimizer,
            encoder_optimizer=None if encoder_frozen else encoder_optimizer,
            device=device,
            amp_dtype=amp_dtype,
            loss_config=loss_config,
            accumulate=args.accumulate,
            scaler=scaler,
        )
        validation_metrics = run_epoch(
            executable_model,
            validation_loader,
            head_optimizer=None,
            encoder_optimizer=None,
            device=device,
            # Candidate rankings can flip under BF16 when score margins are small.
            amp_dtype=None,
            loss_config=loss_config,
            accumulate=1,
            scaler=None,
        )
        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "encoder": model.encoder.state_dict(),
            "encoder_config": asdict(model.encoder.config),
            "model_config": asdict(model_config),
            "loss_config": asdict(loss_config),
            "initialization": initialization,
            "arguments": vars(args),
            "validation": validation_metrics,
        }
        torch.save(payload, args.out_dir / "last.pt")
        current_rmse = validation_metrics["selected_rmse_ft"]
        current_loss = validation_metrics["loss"]
        current_recall = validation_metrics[recall_key]
        current_precision = validation_metrics[precision_key]
        current_spearman = validation_metrics.get(
            "score_error_spearman", float("-inf"))
        if scorer_selection:
            # calibration first (score<->error rank agreement), then RMSE of
            # the argmax, then loss; recall is irrelevant to a scorer.
            better_spearman = current_spearman > best_spearman + 1.0e-6
            tied_spearman = abs(current_spearman - best_spearman) <= 1.0e-6
            better_rmse = current_rmse < best_rmse - 1.0e-6
            tied_rmse = abs(current_rmse - best_rmse) <= 1.0e-6
            is_best = (
                better_spearman
                or (tied_spearman and better_rmse)
                or (tied_spearman and tied_rmse and current_loss < best_loss)
            )
        else:
            better_recall = current_recall > best_recall + 1.0e-6
            tied_recall = abs(current_recall - best_recall) <= 1.0e-6
            better_precision = current_precision > best_precision + 1.0e-6
            tied_precision = abs(current_precision - best_precision) <= 1.0e-6
            better_rmse = current_rmse < best_rmse - 1.0e-6
            tied_rmse = abs(current_rmse - best_rmse) <= 1.0e-6
            is_best = (
                better_recall
                or (tied_recall and better_precision)
                or (tied_recall and tied_precision and better_rmse)
                or (
                    tied_recall
                    and tied_precision
                    and tied_rmse
                    and current_loss < best_loss
                )
            )
        if is_best:
            best_recall = current_recall
            best_precision = current_precision
            best_rmse = current_rmse
            best_loss = current_loss
            best_spearman = current_spearman
            torch.save(payload, args.out_dir / "best.pt")
        row = {
            "epoch": epoch,
            "encoder_frozen": encoder_frozen,
            "head_lr": head_optimizer.param_groups[0]["lr"],
            "encoder_lr": encoder_optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": validation_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(
            f"epoch={epoch:03d} frozen={int(encoder_frozen)} "
            f"train={train_metrics['loss']:.4f} val={validation_metrics['loss']:.4f} "
            f"top1={validation_metrics['top1_accuracy']:.3f} "
            f"selected={validation_metrics['selected_rmse_ft']:.2f}ft "
            f"raw={validation_metrics['raw_selected_rmse_ft']:.2f}ft "
            f"oracle={validation_metrics['oracle_rmse_ft']:.2f}ft "
            f"R5@5={validation_metrics['top5_recall_5ft']:.3f} "
            f"R{args.retrieval_topk}@5={validation_metrics[recall_key]:.3f} "
            f"P{args.retrieval_topk}@5={validation_metrics[precision_key]:.3f} "
            f"Pceil={validation_metrics[f'bank_top{args.retrieval_topk}_precision_ceiling_5ft']:.3f} "
            f"spearman={validation_metrics.get('score_error_spearman', float('nan')):.3f} "
            f"confidence={validation_metrics['mean_confidence']:.3f}"
            + (" *" if scorer_selection else ""),
            f"train_mix=T{train_metrics.get('bank_truth_rate', float('nan')):.2f}/"
            f"M{train_metrics.get('bank_micro_rate', float('nan')):.2f}/"
            f"F{train_metrics.get('bank_flat_count', float('nan')):.1f}/"
            f"PF{train_metrics.get('bank_pf_count', float('nan')):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
