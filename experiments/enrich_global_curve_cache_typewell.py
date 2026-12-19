#!/usr/bin/env python3
'''Attach scaled raw Typewell supports to an existing global curve-bank cache.'''

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def _scale_parameters(observed: np.ndarray) -> tuple[float, float]:
    center = float(np.median(observed))
    mad = 1.4826 * float(np.median(np.abs(observed - center)))
    return center, max(mad, float(np.std(observed)), 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--npz-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads((args.source_cache / 'manifest.json').read_text(encoding='utf-8-sig'))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for index, record in enumerate(manifest['wells'], start=1):
        source = args.source_cache / record['file']
        destination = args.out_dir / record['file']
        if destination.exists() and not args.overwrite:
            records.append(record)
            continue
        payload = torch.load(source, map_location='cpu', weights_only=False)
        bank = payload['bank'] if 'bank' in payload else payload
        well_id = str(record['well_id'])
        case = load_pf_real_case(args.npz_root / f'{well_id}.npz')
        md = bank['md'].numpy().astype(np.float64)
        observed = np.interp(
            md,
            np.asarray(case['md'], dtype=np.float64),
            np.asarray(case['gr'], dtype=np.float64),
        )
        center, scale = _scale_parameters(observed)
        bank['typewell_tvt'] = torch.from_numpy(
            np.asarray(case['typewell_tvt'], dtype=np.float32)
        )
        bank['typewell_gr'] = torch.from_numpy(
            ((np.asarray(case['typewell_gr'], dtype=np.float64) - center) / scale).astype(np.float32)
        )
        if 'bank' in payload:
            payload['bank'] = bank
        else:
            payload = bank
        torch.save(payload, destination)
        records.append(record)
        print(json.dumps({
            'processed': index,
            'wells': len(manifest['wells']),
            'well_id': well_id,
            'typewell_samples': int(bank['typewell_tvt'].numel()),
        }), flush=True)
    enriched = dict(manifest)
    enriched['format'] = f"{manifest.get('format', 'global_curve_bank')}+raw_typewell_support_v1"
    enriched['wells'] = records
    (args.out_dir / 'manifest.json').write_text(json.dumps(enriched, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
