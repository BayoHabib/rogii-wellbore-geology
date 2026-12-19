#!/usr/bin/env python3
'''Audit an explicit stratigraphic energy on operational TVT curve banks.'''

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.global_pf_curve_data import CachedGlobalCurveBankDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--window-ft', type=float, default=32.0)
    parser.add_argument('--examples', type=int, default=6)
    return parser.parse_args()


def _prediction_mask(paths: np.ndarray, valid: np.ndarray) -> np.ndarray:
    usable = paths[valid]
    if len(usable) < 2:
        return np.zeros(paths.shape[1], dtype=bool)
    spread = np.max(usable, axis=0) - np.min(usable, axis=0)
    diverged = spread > 1.0e-3
    return np.cumsum(diverged) > 0


def _fit_anchor_affine(reference: np.ndarray, observed: np.ndarray, known: np.ndarray) -> tuple[float, float]:
    x, y = reference[known], observed[known]
    if len(x) < 4 or np.std(x) < 1.0e-5:
        return 1.0, float(np.median(y - x)) if len(x) else 0.0
    design = np.column_stack([x, np.ones_like(x)])
    slope, offset = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.clip(slope, 0.25, 4.0)), float(offset)


def _huber(residual: np.ndarray, delta: float = 0.35) -> np.ndarray:
    absolute = np.abs(residual)
    return np.where(absolute <= delta, 0.5 * np.square(residual), delta * (absolute - 0.5 * delta))


def _ncc(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 4:
        return 0.0
    left = left - left.mean()
    right = right - right.mean()
    denom = math.sqrt(float(left @ left) * float(right @ right))
    return float(left @ right / denom) if denom > 1.0e-8 else 0.0


def _row_ncc(reference: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """NCC of one signal with every row of a 2D array, vectorized over rows."""
    if reference.size < 4:
        return np.zeros(rows.shape[0], dtype=np.float64)
    centered_reference = reference - reference.mean()
    centered_rows = rows - rows.mean(axis=1, keepdims=True)
    denominator = np.sqrt(
        np.sum(np.square(centered_rows), axis=1) * float(centered_reference @ centered_reference)
    )
    numerator = centered_rows @ centered_reference
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1.0e-8)


def _component_energy(
    observed: np.ndarray,
    projected: np.ndarray,
    md: np.ndarray,
    prediction: np.ndarray,
    slope: float,
    offset: float,
    window_ft: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    calibrated = slope * projected + offset
    if prediction.sum() < 6:
        empty = np.full(len(projected), np.inf, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    residual = _huber(calibrated - observed[None])[:, prediction].mean(axis=1)
    grad_h = np.diff(observed)
    grad_p = np.diff(calibrated, axis=1)
    grad_mask = prediction[1:] & prediction[:-1]
    if grad_mask.sum() >= 4:
        event = _huber(grad_p[:, grad_mask] - grad_h[None, grad_mask], delta=0.15).mean(axis=1)
    else:
        event = np.zeros(len(projected), dtype=np.float64)
    motif = np.zeros(len(projected), dtype=np.float64)
    edges = np.arange(md[prediction][0], md[prediction][-1] + window_ft, window_ft)
    for start, end in zip(edges[:-1], edges[1:]):
        local = prediction & (md >= start) & (md < end)
        if local.sum() < 6:
            continue
        motif += 1.0 - _row_ncc(observed[local], calibrated[:, local])
    motif /= max(len(edges) - 1, 1)
    return residual, motif, event


def _rank(values: np.ndarray, index: int) -> int:
    return int(np.where(np.argsort(values) == index)[0][0]) + 1


def _zscore(values: np.ndarray) -> np.ndarray:
    scale = max(float(np.std(values)), 1.0e-6)
    return (values - float(np.mean(values))) / scale


def _rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Spearman correlation without a SciPy dependency."""
    if len(left) < 3 or np.std(left) < 1.0e-10 or np.std(right) < 1.0e-10:
        return float('nan')
    left_rank = np.argsort(np.argsort(left, kind='stable'), kind='stable')
    right_rank = np.argsort(np.argsort(right, kind='stable'), kind='stable')
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / 'manifest.json', args.split, shuffle_candidates=False, cache_wells=4
    )
    rows: list[dict[str, float | int | str]] = []
    examples: list[dict[str, np.ndarray | str | int]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if 'typewell_tvt' not in sample or 'typewell_gr' not in sample:
            raise RuntimeError(
                'This audit requires a raw-Typewell cache. Build or use '
                'combined_bank_cache_v3_raw_typewell first.'
            )
        paths = sample['candidate_tvt'].numpy()
        valid = sample['candidate_valid'].numpy().astype(bool)
        observed = sample['horizontal'][0].numpy()
        projected = sample['candidates'][:, 0].numpy()
        md = sample['md'].numpy()
        truth = sample['true_tvt'].numpy()
        paths = paths[valid]
        projected = projected[valid]
        error = sample['candidate_error_ft'].numpy()[valid]
        if len(paths) < 2:
            continue
        valid = np.ones(len(paths), dtype=bool)
        prediction = _prediction_mask(paths, valid)
        known = ~prediction
        if prediction.sum() < 6 or known.sum() < 4:
            continue
        truth_projected = np.interp(
            truth,
            sample['typewell_tvt'].numpy(),
            sample['typewell_gr'].numpy(),
        )
        # All operational candidates share the known prefix.  This calibrates
        # only from observable information and keeps the calibration fixed
        # across the unknown suffix.
        slope, offset = _fit_anchor_affine(projected[0], observed, known)
        residual, motif, event = _component_energy(
            observed, projected, md, prediction, slope, offset, args.window_ft
        )
        energy = _zscore(residual) + _zscore(motif) + _zscore(event)
        truth_components = _component_energy(
            observed, truth_projected[None], md, prediction, slope, offset, args.window_ft
        )
        truth_raw = sum(float(component[0]) for component in truth_components)
        component_means = np.asarray([residual.mean(), motif.mean(), event.mean()])
        component_scales = np.maximum(
            np.asarray([residual.std(), motif.std(), event.std()]), 1.0e-6
        )
        truth_energy = float(((np.asarray([part[0] for part in truth_components]) - component_means) / component_scales).sum())
        normalized_components = (
            (np.stack([residual, motif, event], axis=0) - component_means[:, None])
            / component_scales[:, None]
        )
        truth_normalized = (
            (np.asarray([part[0] for part in truth_components]) - component_means)
            / component_scales
        )
        selected = int(np.argmin(energy))
        oracle = int(np.argmin(error))
        record = dataset.records[index]
        well_id = str(record.get('well_id', Path(record['file']).stem))
        rows.append({
            'well_id': well_id,
            'selected_error_ft': float(error[selected]),
            'oracle_error_ft': float(error[oracle]),
            'selected_energy_rank': _rank(energy, selected),
            'oracle_energy_rank': _rank(energy, oracle),
            'truth_energy_rank': int(1 + np.count_nonzero(energy < truth_energy)),
            'truth_energy': truth_energy,
            'truth_energy_raw': truth_raw,
            'selected_energy': float(energy[selected]),
            'oracle_energy': float(energy[oracle]),
            'energy_error_spearman': _rank_correlation(energy, error),
            'selected_residual': float(residual[selected]),
            'selected_motif': float(motif[selected]),
            'selected_event': float(event[selected]),
            'residual_selected_error_ft': float(error[np.argmin(normalized_components[0])]),
            'motif_selected_error_ft': float(error[np.argmin(normalized_components[1])]),
            'event_selected_error_ft': float(error[np.argmin(normalized_components[2])]),
            'residual_truth_rank': int(1 + np.count_nonzero(normalized_components[0] < truth_normalized[0])),
            'motif_truth_rank': int(1 + np.count_nonzero(normalized_components[1] < truth_normalized[1])),
            'event_truth_rank': int(1 + np.count_nonzero(normalized_components[2] < truth_normalized[2])),
            'anchor_affine_slope': slope,
            'anchor_affine_offset': offset,
        })
        examples.append({
            'well_id': well_id,
            'md': md,
            'truth': truth,
            'paths': paths,
            'observed': observed,
            'projected': projected,
            'energy': energy,
            'error': error,
            'selected': selected,
            'oracle': oracle,
        })
        print(json.dumps({'processed': index + 1, 'wells': len(dataset)}), flush=True)

    if not rows:
        raise RuntimeError('No usable wells: check the cache and candidate divergence.')
    with (args.out_dir / 'per_well.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    selected_error = np.asarray([row['selected_error_ft'] for row in rows], dtype=float)
    oracle_error = np.asarray([row['oracle_error_ft'] for row in rows], dtype=float)
    summary = {
        'wells': len(rows),
        'selected_rmse_ft': _rmse(selected_error),
        'oracle_rmse_ft': _rmse(oracle_error),
        'truth_top1_rate': float(np.mean([row['truth_energy_rank'] == 1 for row in rows])),
        'median_truth_energy_rank': float(np.median([row['truth_energy_rank'] for row in rows])),
        'median_oracle_energy_rank': float(np.median([row['oracle_energy_rank'] for row in rows])),
        'mean_energy_error_spearman': float(np.nanmean([row['energy_error_spearman'] for row in rows])),
    }
    for term in ('residual', 'motif', 'event'):
        term_error = np.asarray([row[f'{term}_selected_error_ft'] for row in rows], dtype=float)
        term_rank = np.asarray([row[f'{term}_truth_rank'] for row in rows], dtype=float)
        summary[f'{term}_selected_rmse_ft'] = _rmse(term_error)
        summary[f'{term}_truth_top1_rate'] = float(np.mean(term_rank == 1))
        summary[f'{term}_median_truth_rank'] = float(np.median(term_rank))
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    order = np.argsort(selected_error)
    positions = np.linspace(0, len(order) - 1, min(args.examples, len(order))).round().astype(int)
    figure, axes = plt.subplots(len(positions), 3, figsize=(19, 4 * len(positions)))
    axes = np.asarray(axes).reshape(len(positions), 3)
    for row_index, position in enumerate(positions):
        item = examples[int(order[position])]
        selected, oracle = int(item['selected']), int(item['oracle'])
        md = np.asarray(item['md'])
        ax = axes[row_index, 0]
        ax.plot(md, np.asarray(item['truth']), color='black', lw=1.2, label='true')
        ax.plot(md, np.asarray(item['paths'])[selected], color='#dc2626', lw=0.8, label='energy selected')
        ax.plot(md, np.asarray(item['paths'])[oracle], color='#16a34a', lw=0.8, label='bank oracle')
        ax.set_title(str(item['well_id']))
        ax.set_ylabel('TVT (ft)')
        ax.legend(fontsize=7)
        ax = axes[row_index, 1]
        ax.plot(md, np.asarray(item['observed']), color='#2563eb', lw=0.7, label='GR_h')
        ax.plot(md, np.asarray(item['projected'])[selected], color='#dc2626', lw=0.7, label='selected projection')
        ax.plot(md, np.asarray(item['projected'])[oracle], color='#16a34a', lw=0.7, label='oracle projection')
        ax.legend(fontsize=7)
        ax = axes[row_index, 2]
        ax.scatter(np.asarray(item['error']), np.asarray(item['energy']), s=10, alpha=0.6)
        ax.scatter([item['error'][selected]], [item['energy'][selected]], color='#dc2626', s=50)
        ax.scatter([item['error'][oracle]], [item['energy'][oracle]], color='#16a34a', s=50)
        ax.set_xlabel('candidate TVT RMSE (ft)')
        ax.set_ylabel('explicit energy')
    figure.tight_layout()
    figure.savefig(args.out_dir / 'energy_audit.png', dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
