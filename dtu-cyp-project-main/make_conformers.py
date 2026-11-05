#!/usr/bin/env python3
"""Generate several conformers per molecule: data/conformers_multi/<key>.npz with z [N] and
pos [K, N, 3]. A molecule that cannot be embedded K times keeps its single conformer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from atom_jepa.conformers import smiles_to_samples


def generate(job):
    key, smiles, data, n, seed = job
    path = data / 'conformers_multi' / f'{key}.npz'
    if path.exists():
        return 0
    try:
        samples = smiles_to_samples(smiles, num_conformers=n, seed=seed, mmff_max_iters=500)
        z = samples[0]['atomic_numbers'].numpy()
        pos = np.stack([s['node_coordinates'].numpy() for s in samples])
        failed = 0
    except Exception:
        with np.load(data / 'conformers' / f'{key}.npz') as d:
            z, pos = d['z'], d['pos'][None]
        failed = 1
    np.savez_compressed(path, z=z, pos=pos)
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--n', type=int, default=10, help='Conformers per molecule')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, help='Only the first N molecules (smoke test)')
    args = p.parse_args()
    splits = [pd.read_csv(args.data / task / f'{split}.csv')[['key', 'SMILES']]
              for task in ['regression', 'classification'] for split in ['train', 'val', 'test']]
    molecules = pd.concat(splits).drop_duplicates('key').head(args.limit)
    (args.data / 'conformers_multi').mkdir(exist_ok=True)
    work = [(r.key, r.SMILES, args.data, args.n, args.seed) for r in molecules.itertuples()]
    with ProcessPoolExecutor(args.workers) as pool:
        failed = sum(pool.map(generate, work, chunksize=8))
    print(f'{len(work)} molecules, {failed} kept a single conformer')


if __name__ == '__main__':
    main()
