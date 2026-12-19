#!/usr/bin/env python3
'''Audit the local-to-global decoding of a contextual GR reader.'''

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.contextual_gr_reader import (  # noqa: E402
    ContextualGRReader,
    ContextualGRReaderConfig,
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
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--examples', type=int, default=6)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def _move(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _load_model(path: Path, device: torch.device) -> tuple[ContextualGRReader, dict]:
    if sys.platform == 'win32':
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    encoder = GeologicalSignalEncoder(GeologicalSignalEncoderConfig(**checkpoint['encoder_config']))
    model = ContextualGRReader(
        encoder, ContextualGRReaderConfig(**checkpoint['model_config'])
    )
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval(), checkpoint


def _masked_mean(values: Tensor, mask: Tensor, dim: int) -> Tensor:
    return (values * mask.to(values.dtype)).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1).to(values.dtype)


def _zscore(values: Tensor) -> Tensor:
    return (values - values.mean(dim=1, keepdim=True)) / values.std(dim=1, keepdim=True).clamp_min(1.0e-6)


def _decoder_scores(output: dict[str, Tensor], batch: dict[str, Tensor]) -> dict[str, Tensor]:
    probability = output['probability'].float()
    prediction = output['prediction_mask'].bool()
    candidate_mask = batch['candidate_mask'].bool() & prediction[:, None]
    log_probability = probability.clamp_min(1.0e-8).log()
    current = _masked_mean(log_probability, candidate_mask, dim=-1)
    mean_probability = _masked_mean(probability, candidate_mask, dim=-1)
    local_entropy = -(probability * log_probability).sum(dim=1)
    active = (batch['candidate_mask'].bool() & prediction[:, None]).sum(dim=1).clamp_min(2)
    local_confidence = 1.0 - local_entropy / active.to(local_entropy.dtype).log()
    confidence_weight = local_confidence.clamp_min(0.02) * prediction.to(local_entropy.dtype)
    weighted_mask = candidate_mask.to(confidence_weight.dtype) * confidence_weight[:, None]
    confidence_logprob = (log_probability * weighted_mask).sum(dim=-1) / weighted_mask.sum(dim=-1).clamp_min(1.0)

    projected = batch['candidates'][:, :, 0].float()
    readout = output['reconstructed_gr'].float()[:, None]
    observed = batch['horizontal'][:, 0].float()[:, None]
    readout_distance = -_masked_mean((projected - readout).abs(), candidate_mask, dim=-1)
    observed_distance = -_masked_mean((projected - observed).abs(), candidate_mask, dim=-1)
    hybrid = _zscore(current) + 0.50 * _zscore(readout_distance)
    return {
        'current_logprob': current,
        'mean_probability': mean_probability,
        'confidence_logprob': confidence_logprob,
        'readout_distance': readout_distance,
        'observed_distance': observed_distance,
        'hybrid': hybrid,
    }


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _quantile_indices(values: list[float], count: int) -> list[int]:
    order = np.argsort(values)
    positions = np.linspace(0, len(order) - 1, min(len(order), count)).round().astype(int)
    return [int(order[position]) for position in positions]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    model, checkpoint = _load_model(args.checkpoint, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / 'manifest.json', args.split, shuffle_candidates=False, cache_wells=4
    )
    decoder_errors: dict[str, list[float]] = {}
    rows: list[dict[str, object]] = []
    payloads: list[dict[str, object]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        batch = _move(collate_global_curve_banks([sample]), device)
        with torch.inference_mode():
            output = model(batch)
        scores = _decoder_scores(output, batch)
        error = sample['candidate_error_ft'].numpy()
        truth = sample['true_tvt'].numpy()
        candidate_tvt = sample['candidate_tvt'].numpy()
        probability = output['probability'][0].float().cpu().numpy()
        prediction = output['prediction_mask'][0].bool().cpu().numpy()
        local_choice = probability.argmax(axis=0)
        local_tvt = candidate_tvt[local_choice, np.arange(len(local_choice))]
        soft_tvt = (probability * candidate_tvt).sum(axis=0)
        continuous_tvt = output['continuous_tvt'][0].float().cpu().numpy()
        active = prediction.astype(bool)
        if active.sum() < 2:
            active = np.ones_like(active, dtype=bool)
        local_switches = int(np.count_nonzero(np.diff(local_choice[active])))
        local_error = np.abs(candidate_tvt - truth[None])
        local_correct_mass = float(
            probability[:, active][local_error[:, active] <= 2.0].sum() / max(active.sum(), 1)
        )
        record = dataset.records[index]
        well_id = str(record.get('well_id', Path(record['file']).stem))
        current_score = scores['current_logprob'][0].detach().cpu().numpy()
        oracle = int(np.argmin(error))
        current = int(np.argmax(current_score))
        oracle_rank = int(np.where(np.argsort(-current_score) == oracle)[0][0]) + 1
        row: dict[str, object] = {
            'well_id': well_id,
            'current_error_ft': float(error[current]),
            'oracle_error_ft': float(error[oracle]),
            'oracle_score_rank': oracle_rank,
            'local_switches': local_switches,
            'local_switches_per_1000ft': float(local_switches / max(batch['md'][0, active][-1].item() - batch['md'][0, active][0].item(), 1.0) * 1000.0),
            'soft_tvt_rmse_ft': _rmse(soft_tvt[active] - truth[active]),
            'hard_local_tvt_rmse_ft': _rmse(local_tvt[active] - truth[active]),
            'continuous_state_tvt_rmse_ft': _rmse(continuous_tvt[active] - truth[active]),
            'local_correct_mass_2ft': local_correct_mass,
            'oracle_mean_probability': float(probability[oracle, active].mean()),
            'selected_mean_probability': float(probability[current, active].mean()),
        }
        for name, score in scores.items():
            chosen = int(score[0].argmax().item())
            decoder_errors.setdefault(name, []).append(float(error[chosen]))
            row[f'{name}_error_ft'] = float(error[chosen])
        rows.append(row)
        payloads.append({
            'well_id': well_id,
            'md': sample['md'].numpy(),
            'truth': truth,
            'paths': candidate_tvt,
            'projected': sample['candidates'][:, 0].numpy(),
            'horizontal': sample['horizontal'][0].numpy(),
            'reconstructed': output['reconstructed_gr'][0].float().cpu().numpy(),
            'probability': probability,
            'prediction': active,
            'current_score': current_score,
            'error': error,
            'local_tvt': local_tvt,
            'soft_tvt': soft_tvt,
            'continuous_tvt': continuous_tvt,
        })
        print(json.dumps({'processed': index + 1, 'wells': len(dataset)}), flush=True)

    summary = {
        'checkpoint_epoch': checkpoint.get('epoch'),
        'wells': len(rows),
        'decoder_rmse_ft': {name: _rmse(np.asarray(values)) for name, values in decoder_errors.items()},
        'oracle_rmse_ft': _rmse(np.asarray([row['oracle_error_ft'] for row in rows])),
        'median_oracle_score_rank': float(np.median([row['oracle_score_rank'] for row in rows])),
        'oracle_top1_rate': float(np.mean([row['oracle_score_rank'] == 1 for row in rows])),
        'mean_local_switches_per_1000ft': float(np.mean([row['local_switches_per_1000ft'] for row in rows])),
        'mean_local_correct_mass_2ft': float(np.mean([row['local_correct_mass_2ft'] for row in rows])),
        'mean_soft_tvt_rmse_ft': float(np.mean([row['soft_tvt_rmse_ft'] for row in rows])),
        'mean_hard_local_tvt_rmse_ft': float(np.mean([row['hard_local_tvt_rmse_ft'] for row in rows])),
        'mean_continuous_state_tvt_rmse_ft': float(
            np.mean([row['continuous_state_tvt_rmse_ft'] for row in rows])
        ),
    }
    with (args.out_dir / 'per_well.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    selected_examples = _quantile_indices([float(row['current_error_ft']) for row in rows], args.examples)
    figure, axes = plt.subplots(len(selected_examples), 5, figsize=(27, 4.1 * len(selected_examples)))
    axes = np.asarray(axes).reshape(len(selected_examples), 5)
    for plot_row, example_index in enumerate(selected_examples):
        item = payloads[example_index]
        md = np.asarray(item['md'])
        error = np.asarray(item['error'])
        score = np.asarray(item['current_score'])
        current = int(np.argmax(score))
        oracle = int(np.argmin(error))
        local_choice = np.asarray(item['probability']).argmax(axis=0)
        confidence = 1.0 - (-(np.asarray(item['probability']) * np.log(np.maximum(np.asarray(item['probability']), 1.0e-8))).sum(axis=0) / np.log(len(error)))

        ax = axes[plot_row, 0]
        ax.plot(md, np.asarray(item['truth']), color='black', lw=1.3, label='true')
        ax.plot(md, np.asarray(item['paths'])[current], color='#dc2626', lw=0.8, label='global decode')
        ax.plot(md, np.asarray(item['paths'])[oracle], color='#16a34a', lw=0.8, label='bank oracle')
        ax.plot(md, np.asarray(item['soft_tvt']), color='#7c3aed', lw=0.7, alpha=0.85, label='soft local read')
        ax.plot(md, np.asarray(item['local_tvt']), color='#f59e0b', lw=0.55, alpha=0.65, label='hard local read')
        ax.plot(md, np.asarray(item['continuous_tvt']), color='#0f766e', lw=0.9, label='continuous state')
        ax.set_title(f"{item['well_id']} | current={error[current]:.2f} | oracle={error[oracle]:.2f}")
        ax.set_ylabel('TVT (ft)')
        ax.legend(fontsize=6.5, ncol=3)

        ax = axes[plot_row, 1]
        ax.plot(md, np.asarray(item['horizontal']), color='#2563eb', lw=0.7, label='GR_h')
        ax.plot(md, np.asarray(item['reconstructed']), color='#7c3aed', lw=0.8, label='readout')
        ax.plot(md, np.asarray(item['projected'])[current], color='#dc2626', lw=0.65, label='global projection')
        ax.plot(md, np.asarray(item['projected'])[oracle], color='#16a34a', lw=0.65, label='oracle projection')
        ax.legend(fontsize=6.5)
        ax.set_ylabel('shared normalized GR')

        ax = axes[plot_row, 2]
        ax.plot(md, local_choice, color='#f59e0b', lw=0.6, label='local argmax candidate')
        twin = ax.twinx()
        twin.plot(md, confidence, color='#7c3aed', lw=0.7, label='local confidence')
        ax.set_ylabel('candidate index')
        twin.set_ylabel('confidence')

        ax = axes[plot_row, 3]
        ax.plot(md, np.asarray(item['probability'])[current], color='#dc2626', lw=0.7, label='global decoded')
        ax.plot(md, np.asarray(item['probability'])[oracle], color='#16a34a', lw=0.7, label='oracle')
        ax.set_ylabel('local probability')
        ax.legend(fontsize=7)

        ax = axes[plot_row, 4]
        ax.scatter(error, score, s=12, alpha=0.6)
        ax.scatter([error[current]], [score[current]], color='#dc2626', s=50, label='global decode')
        ax.scatter([error[oracle]], [score[oracle]], color='#16a34a', s=50, label='oracle')
        ax.set_xlabel('candidate TVT RMSE (ft)')
        ax.set_ylabel('mean local log-probability')
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(args.out_dir / 'decoding_audit.png', dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
