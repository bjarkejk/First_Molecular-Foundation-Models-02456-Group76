#!/usr/bin/env python3
"""Tune the morgan_rdkit_mlp baseline: one setting changed at a time, several training seeds,
ranked by validation score only. Finished runs are skipped, so it can be restarted.

  python tune_baseline.py --task regression"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import subprocess
import sys

MODEL = 'morgan_rdkit_mlp'
# (name, overrides). 'default' is the reference; round 2 combines the best single settings.
GRID = [
    ('default', []),
    ('dropout0.3', ['readout.dropout=0.3']),
    ('dropout0.5', ['readout.dropout=0.5']),
    ('wd0.1', ['train.weight_decay=0.1']),
    ('wd0.3', ['train.weight_decay=0.3']),
    ('hidden128', ['readout.hidden_dim=128']),
    ('hidden256', ['readout.hidden_dim=256']),
    ('layers2', ['readout.num_layers=2']),
    ('lr3e-4', ['model.readout_lr=3e-4']),
    ('lr1e-4', ['model.readout_lr=1e-4']),
    ('batch32', ['train.batch_size=32']),
    ('batch128', ['train.batch_size=128']),
    ('d0.3+lr3e-4', ['readout.dropout=0.3', 'model.readout_lr=3e-4']),
    ('d0.5+lr3e-4', ['readout.dropout=0.5', 'model.readout_lr=3e-4']),
    ('d0.3+lr3e-4+b32', ['readout.dropout=0.3', 'model.readout_lr=3e-4', 'train.batch_size=32']),
    ('wd0.1+d0.3', ['train.weight_decay=0.1', 'readout.dropout=0.3']),
    ('wd0.1+h256', ['train.weight_decay=0.1', 'readout.hidden_dim=256']),
    ('wd0.1+d0.3+h256', ['train.weight_decay=0.1', 'readout.dropout=0.3', 'readout.hidden_dim=256']),
]
METRIC = {'regression': ('macro_ST-RAE', min), 'classification': ('macro_MCC', max)}


def run_dir(task, name, seed):
    return Path('runs') / task / MODEL / f'tune_{name}_s{seed}'


def best_validation(task, folder):
    """(score, epoch) of the best validation epoch, or None if the run has not finished."""
    if not (folder / 'validation_metrics.json').exists():
        return None
    key, pick = METRIC[task]
    rows = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
    best = pick(rows, key=lambda r: r[key])
    return best[key], best['epoch']


def run(job):
    task, name, overrides, seed = job
    folder = run_dir(task, name, seed)
    if best_validation(task, folder):
        return
    Path('outputs').mkdir(exist_ok=True)
    cmd = [sys.executable, '-u', 'finetune.py', f'model={MODEL}', f'task={task}', f'seed={seed}',
           'device=cpu', f'hydra.run.dir={folder}', *overrides]
    with open(f'outputs/tune_{task}_{name}_s{seed}.log', 'w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=['regression', 'classification'], required=True)
    parser.add_argument('--seeds', default='42,43,44')
    parser.add_argument('--jobs', type=int, default=2, help='Runs in parallel')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, [(args.task, name, overrides, seed)
                            for seed in seeds for name, overrides in GRID]))
    key, pick = METRIC[args.task]
    rows = []
    for name, _ in GRID:
        found = [best_validation(args.task, run_dir(args.task, name, seed)) for seed in seeds]
        found = [f for f in found if f]
        if found:
            scores = [f[0] for f in found]
            std = statistics.stdev(scores) if len(scores) > 1 else 0.
            rows.append((statistics.mean(scores), std, name, [f[1] for f in found]))
    rows.sort(key=lambda r: r[0], reverse=pick is max)
    print(f'\n{args.task}: validation {key}, mean over seeds, best first')
    print(f'{"config":<16} {"runs":>4} {"mean":>8} {"std":>7}  best epochs')
    for mean, std, name, epochs in rows:
        print(f'{name:<16} {len(epochs):>4} {mean:>8.4f} {std:>7.4f}  {" ".join(map(str, epochs))}')


if __name__ == '__main__':
    main()
