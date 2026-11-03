#!/usr/bin/env python3
"""Tune the chosen baseline one setting at a time and rank the runs by VALIDATION score.

Each configuration changes one thing from the defaults and is repeated for several training seeds
(the data split is fixed by prepare_data.py). Only history.jsonl (validation) is read here, never
the test metrics. Runs that already finished are skipped, so the script can be restarted.

  python tune_baseline.py --task regression --jobs 2
  python tune_baseline.py --task classification --seeds 42 --dry-run"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import subprocess
import sys

MODEL = 'morgan_rdkit_mlp'
# (name, overrides). 'default' is the reference; every other row changes one thing.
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
    # Round 2: combinations of the best single settings from round 1.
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
    """(score, epoch) of the best validation epoch, or None if the run is not finished."""
    history = folder / 'history.jsonl'
    if not history.exists() or not (folder / 'validation_metrics.json').exists():
        return None
    key, pick = METRIC[task]
    rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
    best = pick(rows, key=lambda r: r[key])
    return best[key], best['epoch']


def launch(job):
    task, name, overrides, seed, epochs, dry = job
    folder = run_dir(task, name, seed)
    if best_validation(task, folder) is not None:
        return job, 'skipped'
    cmd = [sys.executable, '-u', 'finetune.py', f'model={MODEL}', f'task={task}', f'seed={seed}',
           'device=cpu', f'hydra.run.dir={folder}', *overrides]
    if epochs:
        cmd.append(f'train.epochs={epochs}')
    if dry:
        print(' '.join(cmd))
        return job, 'dry'
    log = Path('outputs') / f'tune_{task}_{name}_s{seed}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('w') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    return job, 'ok' if code == 0 else f'FAILED (see {log})'


def summarize(task, seeds):
    key, pick = METRIC[task]
    rows = []
    for name, overrides in GRID:
        scores, epochs = [], []
        for seed in seeds:
            best = best_validation(task, run_dir(task, name, seed))
            if best:
                scores.append(best[0])
                epochs.append(best[1])
        if scores:
            rows.append({'config': name, 'overrides': ' '.join(overrides), 'runs': len(scores),
                         'val_mean': statistics.mean(scores),
                         'val_std': statistics.stdev(scores) if len(scores) > 1 else 0.,
                         'best_epochs': ' '.join(map(str, epochs))})
    rows.sort(key=lambda r: r['val_mean'], reverse=(pick is max))
    out = Path('runs') / f'tuning_{task}.csv'
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])) if rows else None
        if writer:
            writer.writeheader()
            writer.writerows(rows)
    direction = 'lower is better' if pick is min else 'higher is better'
    print(f'\n{task}: validation {key} ({direction}), mean over seeds, best first')
    print(f'{"config":<16} {"runs":>4} {"mean":>8} {"std":>7}  best epochs')
    for r in rows:
        print(f'{r["config"]:<16} {r["runs"]:>4} {r["val_mean"]:>8.4f} {r["val_std"]:>7.4f}  {r["best_epochs"]}')
    if rows:
        print(f'Saved {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=['regression', 'classification'], required=True)
    parser.add_argument('--seeds', default='42,43,44', help='Comma-separated training seeds')
    parser.add_argument('--jobs', type=int, default=2, help='Runs in parallel')
    parser.add_argument('--epochs', type=int, default=0, help='Override train.epochs (0 keeps the config default)')
    parser.add_argument('--dry-run', action='store_true', help='Print the commands without running them')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    jobs = [(args.task, name, overrides, seed, args.epochs, args.dry_run)
            for seed in seeds for name, overrides in GRID]
    with ThreadPoolExecutor(args.jobs) as pool:
        for (task, name, _, seed, _, _), status in pool.map(launch, jobs):
            if status != 'dry':
                print(f'{task} {name} seed={seed}: {status}', flush=True)
    if not args.dry_run:
        summarize(args.task, seeds)


if __name__ == '__main__':
    main()
