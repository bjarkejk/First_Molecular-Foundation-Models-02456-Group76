#!/usr/bin/env python3
"""Generate several conformers per molecule for the multiple-conformer experiments.

Reads the molecules from the splits written by prepare_data.py and writes
data/conformers_multi/<key>.npz with z [N] and pos [K, N, 3]. data/conformers/ and the splits
are left untouched. A molecule that cannot be embedded K times keeps its single conformer from
prepare_data.py (pos [1, N, 3]) and is listed in conformer_multi_report.csv."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from atom_jepa.conformers import smiles_to_samples


def generate(job):
    key, smiles, single, out, n, seed = job
    path = Path(out) / f'{key}.npz'
    if path.exists():
        return key, ''
    try:
        samples = smiles_to_samples(smiles, num_conformers=n, seed=seed, mmff_max_iters=500)
        z = samples[0]['atomic_numbers'].numpy()
        pos = np.stack([s['node_coordinates'].numpy() for s in samples])
        error = ''
    except Exception as exc:
        with np.load(Path(single) / f'{key}.npz') as d:
            z, pos = d['z'], d['pos'][None]
        error = str(exc)
    np.savez_compressed(path, z=z, pos=pos)
    return key, error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--n', type=int, default=10, help='Conformers per molecule')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, help='Smoke test: only the first N molecules')
    args = p.parse_args()
    frames = [pd.read_csv(args.data / task / f'{split}.csv')[['key', 'SMILES']]
              for task in ['regression', 'classification'] for split in ['train', 'val', 'test']]
    molecules = pd.concat(frames).drop_duplicates('key')
    if args.limit:
        molecules = molecules.head(args.limit)
    out = args.data / 'conformers_multi'
    out.mkdir(exist_ok=True)
    work = [(r.key, r.SMILES, str(args.data / 'conformers'), str(out), args.n, args.seed)
            for r in molecules.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(generate, work, chunksize=8), 1):
            results.append(result)
            if i % 100 == 0:
                print(f'Conformers {i}/{len(work)}', flush=True)
    report = pd.DataFrame(results, columns=['key', 'error'])
    report.to_csv(args.data / 'conformer_multi_report.csv', index=False)
    print(f'{len(report)} molecules, {int((report.error != "").sum())} fell back to a single conformer')


if __name__ == '__main__':
    main()
