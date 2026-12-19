#!/usr/bin/env python3
'''Audit signal-space clustering as a second-stage top-64 selector.'''

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    collate_global_curve_banks,
)
from models.topk_signal_cluster_selection import (  # noqa: E402
    SignalClusterConfig,
    build_signal_matching_features,
    select_signal_cluster,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--topk', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--examples', type=int, default=6)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--segment-ft', type=float, default=64.0)
    parser.add_argument('--stride-ft', type=float, default=32.0)
    return parser.parse_args()


def _method_grid() -> list[dict[str, object]]:
    methods: list[dict[str, object]] = []
    for family in ('ncc', 'ncc_rmse', 'multiscale'):
        methods.append({'name': f'signal_{family}', 'family': family, 'signal_only': True})
    for family, path_weights in (
        ('ncc', (0.0,)),
        ('ncc_rmse', (0.0,)),
        ('multiscale', (0.0, 0.10, 0.25)),
    ):
        for path_weight in path_weights:
            for knn in (4, 8, 12):
                for neural_weight in (0.0, 0.25, 0.50):
                    name = (
                        f'cluster_{family}_p{path_weight:.2f}_k{knn}'
                        f'_n{neural_weight:.2f}'
                    )
                    methods.append({
                        'name': name,
                        'family': family,
                        'path_weight': path_weight,
                        'knn': knn,
                        'neural_weight': neural_weight,
                        'signal_only': False,
                    })
    return methods


def _family_tensors(bundle: dict[str, torch.Tensor], family: str) -> tuple[torch.Tensor, torch.Tensor]:
    if family == 'ncc':
        return bundle['ncc_features'], bundle['quality_ncc']
    if family == 'ncc_rmse':
        return bundle['ncc_rmse_features'], bundle['quality_ncc_rmse']
    if family == 'multiscale':
        return bundle['multiscale_features'], bundle['quality_multiscale']
    raise ValueError(f'unknown family: {family}')


def _select_method(
    method: dict[str, object],
    bundle: dict[str, torch.Tensor],
    neural_score: torch.Tensor,
    base_config: SignalClusterConfig,
):
    features, quality = _family_tensors(bundle, str(method['family']))
    if bool(method['signal_only']):
        return int(quality.argmax().item()), None
    path_weight = float(method['path_weight'])
    if path_weight > 0.0:
        features = torch.cat(
            [features, path_weight ** 0.5 * bundle['path_features']], dim=1
        )
    config = replace(
        base_config,
        path_weight=path_weight,
        knn=int(method['knn']),
        cluster_neural_weight=float(method['neural_weight']),
        individual_neural_weight=0.5 * float(method['neural_weight']),
    )
    result = select_signal_cluster(features, quality, neural_score, config)
    return result.selected_index, result


def _rms(values: list[float] | np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array * array)))


def _split_indices(well_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort([
        hashlib.sha1(well_id.encode('utf-8')).hexdigest() for well_id in well_ids
    ])
    midpoint = len(order) // 2
    return order[:midpoint], order[midpoint:]


def _quantile_indices(values: list[float], count: int) -> list[int]:
    order = np.argsort(values)
    positions = np.linspace(0, len(order) - 1, min(count, len(order))).round().astype(int)
    return [int(order[position]) for position in positions]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model, checkpoint = _load_model(args.checkpoint, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / 'manifest.json', args.split, shuffle_candidates=False, cache_wells=8
    )
    methods = _method_grid()
    method_errors: dict[str, list[float]] = {
        str(method['name']): [] for method in methods
    }
    base_config = SignalClusterConfig(
        segment_ft=args.segment_ft,
        stride_ft=args.stride_ft,
    )
    well_ids: list[str] = []
    neural_errors: list[float] = []
    oracle_errors: list[float] = []
    payloads: list[dict[str, object]] = []

    for first in range(0, len(dataset), max(int(args.batch_size), 1)):
        samples = [dataset[index] for index in range(first, min(first + args.batch_size, len(dataset)))]
        batch = _move(collate_global_curve_banks(samples), device)
        with torch.inference_mode():
            output = model(batch)
        for row, sample in enumerate(samples):
            count = sample['candidates'].shape[0]
            length = sample['horizontal'].shape[-1]
            score = output['score'][row, :count]
            top_count = min(max(int(args.topk), 1), count)
            top_index = score.topk(top_count).indices
            error = sample['candidate_error_ft'].to(device)
            top_error = error[top_index]
            bundle = build_signal_matching_features(
                batch['horizontal'][row, 0, :length],
                batch['candidates'][row, top_index, 0, :length],
                batch['candidate_mask'][row, top_index, :length].bool()
                & batch['mask'][row, :length].bool()[None],
                batch['md'][row, :length],
                batch['candidate_tvt'][row, top_index, :length],
                base_config,
            )
            selections: dict[str, int] = {}
            for method in methods:
                local_index, _ = _select_method(
                    method, bundle, score[top_index], base_config
                )
                name = str(method['name'])
                selections[name] = local_index
                method_errors[name].append(float(top_error[local_index].item()))

            record = dataset.records[first + row]
            well_id = str(record.get('well_id', Path(record['file']).stem))
            well_ids.append(well_id)
            neural_index = int(score.argmax().item())
            neural_errors.append(float(error[neural_index].item()))
            oracle_errors.append(float(error.min().item()))
            payloads.append({
                'well_id': well_id,
                'md': sample['md'].numpy(),
                'truth': sample['true_tvt'].numpy(),
                'horizontal': sample['horizontal'][0].numpy(),
                'top_tvt': sample['candidate_tvt'][top_index.cpu()].numpy(),
                'top_projected': sample['candidates'][top_index.cpu(), 0].numpy(),
                'top_error': top_error.detach().cpu().numpy(),
                'top_score': score[top_index].detach().cpu().numpy(),
                'bundle': {key: value.detach().cpu() for key, value in bundle.items()},
                'selections': selections,
            })
        print(
            json.dumps({'processed': min(first + len(samples), len(dataset)), 'wells': len(dataset)}),
            flush=True,
        )

    calibration, holdout = _split_indices(well_ids)
    method_rows = []
    for method in methods:
        name = str(method['name'])
        errors = np.asarray(method_errors[name])
        method_rows.append({
            **method,
            'calibration_rmse_ft': _rms(errors[calibration]),
            'holdout_rmse_ft': _rms(errors[holdout]),
            'full_rmse_ft': _rms(errors),
            'beats_neural_rate': float(np.mean(errors < np.asarray(neural_errors))),
            'within_2ft_oracle_rate': float(
                np.mean(errors <= np.asarray(oracle_errors) + 2.0)
            ),
        })
    method_rows.sort(key=lambda row: float(row['calibration_rmse_ft']))
    best = method_rows[0]
    best_name = str(best['name'])

    per_well_rows = []
    for index, well_id in enumerate(well_ids):
        selected_error = method_errors[best_name][index]
        per_well_rows.append({
            'well_id': well_id,
            'split_role': 'calibration' if index in set(calibration.tolist()) else 'holdout',
            'neural_error_ft': neural_errors[index],
            'cluster_error_ft': selected_error,
            'oracle_error_ft': oracle_errors[index],
            'gain_vs_neural_ft': neural_errors[index] - selected_error,
        })

    with (args.out_dir / 'method_grid.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=method_rows[0].keys())
        writer.writeheader()
        writer.writerows(method_rows)
    with (args.out_dir / 'per_well.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=per_well_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_well_rows)

    neural_array = np.asarray(neural_errors)
    best_array = np.asarray(method_errors[best_name])
    oracle_array = np.asarray(oracle_errors)
    summary = {
        'checkpoint_epoch': checkpoint.get('epoch'),
        'wells': len(well_ids),
        'topk': int(args.topk),
        'calibration_wells': len(calibration),
        'holdout_wells': len(holdout),
        'neural_full_rmse_ft': _rms(neural_array),
        'oracle_full_rmse_ft': _rms(oracle_array),
        'best_method': best,
        'best_holdout_gain_ft': _rms(neural_array[holdout]) - _rms(best_array[holdout]),
        'best_full_gain_ft': _rms(neural_array) - _rms(best_array),
    }
    (args.out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )

    selected_examples = _quantile_indices(neural_errors, args.examples)
    figure, axes = plt.subplots(len(selected_examples), 4, figsize=(23, 4.2 * len(selected_examples)))
    axes = np.asarray(axes).reshape(len(selected_examples), 4)
    best_method = next(method for method in methods if method['name'] == best_name)
    for plot_row, example_index in enumerate(selected_examples):
        payload = payloads[example_index]
        top_score = torch.from_numpy(np.asarray(payload['top_score'])).to(device)
        bundle = {key: value.to(device) for key, value in dict(payload['bundle']).items()}
        cluster_local, result = _select_method(best_method, bundle, top_score, base_config)
        top_tvt = np.asarray(payload['top_tvt'])
        top_error = np.asarray(payload['top_error'])
        neural_local = 0
        oracle_local = int(np.argmin(top_error))
        md = np.asarray(payload['md'])
        lower, median, upper = np.quantile(top_tvt, (0.1, 0.5, 0.9), axis=0)

        ax = axes[plot_row, 0]
        ax.fill_between(md, lower, upper, color='#bfdbfe', alpha=0.35, label='top-64 q10-q90')
        ax.plot(md, median, color='#2563eb', lw=0.7, label='top-64 median')
        ax.plot(md, np.asarray(payload['truth']), color='black', lw=1.4, label='truth')
        ax.plot(md, top_tvt[neural_local], color='#dc2626', lw=0.9, label='neural')
        ax.plot(md, top_tvt[cluster_local], color='#7c3aed', lw=1.0, label='cluster')
        ax.plot(md, top_tvt[oracle_local], color='#16a34a', lw=0.8, label='top-64 oracle')
        ax.set_ylabel('TVT (ft)')
        ax.set_title(
            f"{payload['well_id']} | neural={top_error[neural_local]:.2f} | "
            f"cluster={top_error[cluster_local]:.2f} | oracle={top_error[oracle_local]:.2f}"
        )
        ax.legend(fontsize=6.5, ncol=3)

        ax = axes[plot_row, 1]
        ax.plot(md, np.asarray(payload['horizontal']), color='#2563eb', lw=0.7, label='GR_h')
        ax.plot(md, np.asarray(payload['top_projected'])[neural_local], color='#dc2626', lw=0.7, label='neural proj')
        ax.plot(md, np.asarray(payload['top_projected'])[cluster_local], color='#7c3aed', lw=0.8, label='cluster proj')
        ax.plot(md, np.asarray(payload['top_projected'])[oracle_local], color='#16a34a', lw=0.65, label='oracle proj')
        ax.set_ylabel('shared normalized GR')
        ax.legend(fontsize=6.5)

        ax = axes[plot_row, 2]
        if result is not None:
            labels = result.labels.detach().cpu().numpy()
            order = np.lexsort((np.arange(len(labels)), labels))
            distance = result.distance.detach().cpu().numpy()[order][:, order]
            ax.imshow(distance, aspect='auto', interpolation='nearest', cmap='magma')
            ax.set_title(f'{int(labels.max()) + 1} signal clusters')
        ax.set_xlabel('cluster-ordered candidate')
        ax.set_ylabel('cluster-ordered candidate')

        ax = axes[plot_row, 3]
        quality = result.quality.detach().cpu().numpy() if result is not None else np.zeros_like(top_error)
        labels = result.labels.detach().cpu().numpy() if result is not None else np.zeros_like(top_error)
        ax.scatter(top_error, quality, c=labels, cmap='tab20', s=22, alpha=0.8)
        ax.scatter([top_error[neural_local]], [quality[neural_local]], color='#dc2626', s=55, marker='x', label='neural')
        ax.scatter([top_error[cluster_local]], [quality[cluster_local]], color='#7c3aed', s=55, marker='D', label='cluster')
        ax.set_xlabel('candidate TVT RMSE (ft)')
        ax.set_ylabel('signal quality')
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(args.out_dir / 'top64_signal_cluster_audit.png', dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
