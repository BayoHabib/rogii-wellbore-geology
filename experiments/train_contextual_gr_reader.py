#!/usr/bin/env python3
'''Train GR_h-first contextual reading over banks of projected Typewell paths.'''

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.contextual_gr_reader import (  # noqa: E402
    ContextualGRReader,
    ContextualGRReaderConfig,
    ContextualGRReaderLossConfig,
    contextual_gr_reader_loss,
)
from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    collate_global_curve_banks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--init-ranker', type=Path)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--train-candidates', type=int, default=96)
    parser.add_argument('--validation-candidates', type=int, default=512)
    parser.add_argument('--train-repeats', type=int, default=4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3.0e-4)
    parser.add_argument('--state-lr', type=float)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--hidden-channels', type=int, default=96)
    parser.add_argument('--tcn-layers', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--readout-weight', type=float, default=1.0)
    parser.add_argument('--derivative-weight', type=float, default=0.25)
    parser.add_argument('--multiscale-weight', type=float, default=0.25)
    parser.add_argument('--global-listwise-weight', type=float, default=0.50)
    parser.add_argument('--local-alignment-weight', type=float, default=0.10)
    parser.add_argument('--state-position-weight', type=float, default=1.0)
    parser.add_argument('--state-slope-weight', type=float, default=0.25)
    parser.add_argument('--state-curvature-weight', type=float, default=0.05)
    parser.add_argument('--selected-projection-weight', type=float, default=0.75)
    parser.add_argument('--selected-projection-derivative-weight', type=float, default=0.25)
    parser.add_argument('--observation-readout-weight', type=float, default=0.20)
    parser.add_argument('--projection-width-weight', type=float, default=0.01)
    parser.add_argument('--projection-smooth-weight', type=float, default=0.01)
    parser.add_argument('--debug-every', type=int, default=1)
    parser.add_argument('--seed', type=int, default=20260726)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def _move(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _rmse_sum(output: dict[str, Tensor], batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    mask = output['prediction_mask'].bool() & batch['mask'].bool()
    square = (output['reconstructed_gr'].float() - batch['horizontal'][:, 0].float()).square()
    return (square * mask).sum(), mask.sum()


def _epoch(
    model: ContextualGRReader,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    state_optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    loss_config: ContextualGRReaderLossConfig,
) -> tuple[dict[str, float], tuple[dict[str, Tensor], dict[str, Tensor]] | None]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    batches = 0
    square_sum = 0.0
    point_count = 0.0
    selected_square = 0.0
    oracle_square = 0.0
    state_square_sum = 0.0
    state_point_count = 0.0
    wells = 0
    debug = None
    amp_enabled = device.type == 'cuda'
    for batch_cpu in loader:
        batch = _move(batch_cpu, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
            if state_optimizer is not None:
                state_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            output = model(batch)
            loss, metrics = contextual_gr_reader_loss(output, batch, loss_config)
        if training:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if state_optimizer is not None:
                    scaler.unscale_(state_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                if state_optimizer is not None:
                    scaler.step(state_optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if state_optimizer is not None:
                    state_optimizer.step()
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().float().item())
        squared, count = _rmse_sum(output, batch)
        square_sum += float(squared.detach().float().item())
        point_count += float(count.detach().float().item())
        selected_square += float(metrics['selected_error_ft'].detach().float().item()) ** 2 * batch['horizontal'].shape[0]
        oracle_square += float(metrics['oracle_error_ft'].detach().float().item()) ** 2 * batch['horizontal'].shape[0]
        if 'true_tvt' in batch:
            state_mask = output['prediction_mask'].bool() & batch['mask'].bool()
            state_square_sum += float(
                ((output['continuous_tvt'].float() - batch['true_tvt'].float()).square() * state_mask).sum().detach().float().item()
            )
            state_point_count += float(state_mask.sum().detach().float().item())
        wells += batch['horizontal'].shape[0]
        batches += 1
        if debug is None:
            debug = ({key: value.detach().cpu() for key, value in output.items()}, {
                key: value.detach().cpu() for key, value in batch.items()
            })
    summary = {key: value / max(batches, 1) for key, value in totals.items()}
    summary['readout_rmse'] = float(np.sqrt(square_sum / max(point_count, 1.0)))
    summary['selected_rmse_ft'] = float(np.sqrt(selected_square / max(wells, 1)))
    summary['oracle_rmse_ft'] = float(np.sqrt(oracle_square / max(wells, 1)))
    summary['state_tvt_rmse_ft'] = float(np.sqrt(state_square_sum / max(state_point_count, 1.0)))
    return summary, debug


def _save_debug(payload: tuple[dict[str, Tensor], dict[str, Tensor]], path: Path, epoch: int) -> None:
    output, batch = payload
    length = int(batch['mask'][0].sum().item())
    probabilities = output['probability'][0, :, :length].numpy()
    top = probabilities.mean(axis=1).argsort()[-8:][::-1]
    figure, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    axes[0].plot(batch['md'][0, :length], batch['horizontal'][0, 0, :length], color='#2563eb', lw=0.8, label='GR_h')
    axes[0].plot(batch['md'][0, :length], output['reconstructed_gr'][0, :length], color='#dc2626', lw=0.9, label='readout')
    axes[0].plot(batch['md'][0, :length], output['selected_gr'][0, :length], color='#0f766e', lw=0.8, label='selected GR')
    if 'candidate_error_ft' in batch:
        oracle = int(batch['candidate_error_ft'][0].argmin().item())
        axes[0].plot(
            batch['md'][0, :length],
            output['candidate_clean_gr'][0, oracle, :length],
            color='#16a34a',
            lw=0.75,
            label='oracle GR',
        )
    axes[0].legend()
    axes[0].set_title(f'epoch {epoch}: constrained GR readout')
    image = axes[1].imshow(
        probabilities[top],
        aspect='auto',
        interpolation='nearest',
        cmap='magma',
        extent=(float(batch['md'][0, 0]), float(batch['md'][0, length - 1]), len(top) - 0.5, -0.5),
    )
    figure.colorbar(image, ax=axes[1], label='P(candidate | GR_h, context)')
    axes[1].set_ylabel('top candidate')
    axes[2].plot(batch['md'][0, :length], batch['true_tvt'][0, :length], color='black', lw=1.2, label='true TVT')
    axes[2].plot(batch['md'][0, :length], output['continuous_tvt'][0, :length], color='#dc2626', lw=0.9, label='continuous state')
    for candidate in top[:4]:
        axes[2].plot(batch['md'][0, :length], batch['candidate_tvt'][0, candidate, :length], lw=0.7, alpha=0.8)
    axes[2].set_ylabel('TVT (ft)')
    axes[2].legend()
    axes[2].set_xlabel('MD (ft)')
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _load_encoder_init(model: ContextualGRReader, checkpoint_path: Path) -> None:
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    source = payload.get('model', payload)
    encoder_state = {
        key.removeprefix('encoder.'): value
        for key, value in source.items() if key.startswith('encoder.')
    }
    if not encoder_state:
        raise ValueError('checkpoint does not contain encoder parameters')
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    if unexpected:
        raise ValueError(f'unexpected encoder keys: {unexpected}')
    print(json.dumps({'encoder_init_missing': missing}), flush=True)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    encoder_config = GeologicalSignalEncoderConfig()
    if args.init_ranker:
        init_payload = torch.load(args.init_ranker, map_location='cpu', weights_only=False)
        encoder_config = GeologicalSignalEncoderConfig(**init_payload['encoder_config'])
    encoder = GeologicalSignalEncoder(encoder_config)
    model = ContextualGRReader(encoder, ContextualGRReaderConfig(
        hidden_channels=args.hidden_channels,
        tcn_layers=args.tcn_layers,
        dropout=args.dropout,
    )).to(device)
    if args.init_ranker:
        _load_encoder_init(model, args.init_ranker)
    train_dataset = CachedGlobalCurveBankDataset(
        args.cache / 'manifest.json', 'train', candidate_count=args.train_candidates,
        repeats=args.train_repeats, shuffle_candidates=True, cache_wells=16,
    )
    validation_dataset = CachedGlobalCurveBankDataset(
        args.cache / 'manifest.json', 'validation', candidate_count=args.validation_candidates,
        repeats=1, shuffle_candidates=False, cache_wells=8,
    )
    loader_args = {'num_workers': max(args.workers, 0), 'pin_memory': device.type == 'cuda'}
    if args.workers > 0:
        loader_args['persistent_workers'] = True
        loader_args['prefetch_factor'] = 2
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_global_curve_banks, **loader_args)
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False, collate_fn=collate_global_curve_banks, **loader_args)
    state_parameters = list(model.state_parameters())
    state_ids = {id(parameter) for parameter in state_parameters}
    core_parameters = [parameter for parameter in model.parameters() if id(parameter) not in state_ids]
    optimizer = torch.optim.AdamW(core_parameters, lr=args.lr, weight_decay=args.weight_decay)
    state_optimizer = torch.optim.AdamW(
        state_parameters,
        lr=args.state_lr if args.state_lr is not None else args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    state_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        state_optimizer,
        T_max=max(args.epochs, 1),
        eta_min=(args.state_lr if args.state_lr is not None else args.lr) * 0.05,
    )
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    loss_config = ContextualGRReaderLossConfig(
        readout_weight=args.readout_weight,
        derivative_weight=args.derivative_weight,
        multiscale_weight=args.multiscale_weight,
        global_listwise_weight=args.global_listwise_weight,
        local_alignment_weight=args.local_alignment_weight,
        state_position_weight=args.state_position_weight,
        state_slope_weight=args.state_slope_weight,
        state_curvature_weight=args.state_curvature_weight,
        selected_projection_weight=args.selected_projection_weight,
        selected_projection_derivative_weight=args.selected_projection_derivative_weight,
        observation_readout_weight=args.observation_readout_weight,
        projection_width_weight=args.projection_width_weight,
        projection_smooth_weight=args.projection_smooth_weight,
    )
    best_readout = float('inf')
    best_selection = float('inf')
    best_state = float('inf')
    for epoch in range(1, args.epochs + 1):
        train_metrics, _ = _epoch(model, train_loader, optimizer, state_optimizer, scaler, device, loss_config)
        with torch.inference_mode():
            validation_metrics, debug = _epoch(model, validation_loader, None, None, None, device, loss_config)
        scheduler.step()
        state_scheduler.step()
        record = {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'state_lr': state_optimizer.param_groups[0]['lr'],
            'train': train_metrics,
            'validation': validation_metrics,
        }
        with (args.out_dir / 'run.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'encoder_config': model.encoder.config.__dict__,
                'model_config': model.config.__dict__,
                'loss_config': loss_config.__dict__,
                'validation': validation_metrics,
                'args': vars(args),
        }
        if validation_metrics['readout_rmse'] < best_readout:
            best_readout = validation_metrics['readout_rmse']
            torch.save(checkpoint, args.out_dir / 'best_readout.pt')
            torch.save(checkpoint, args.out_dir / 'best.pt')
        if validation_metrics['selected_rmse_ft'] < best_selection:
            best_selection = validation_metrics['selected_rmse_ft']
            torch.save(checkpoint, args.out_dir / 'best_selection.pt')
        if validation_metrics['state_tvt_rmse_ft'] < best_state:
            best_state = validation_metrics['state_tvt_rmse_ft']
            torch.save(checkpoint, args.out_dir / 'best_state.pt')
        if debug is not None and epoch % max(args.debug_every, 1) == 0:
            _save_debug(debug, args.out_dir / f'debug_epoch_{epoch:03d}.png', epoch)


if __name__ == '__main__':
    main()
