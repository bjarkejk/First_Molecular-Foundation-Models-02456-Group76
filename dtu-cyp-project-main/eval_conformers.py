#!/usr/bin/env python3
"""Evaluate a finished Atom-JEPA run with each conformer alone and averaged over all of them.

  python eval_conformers.py runs/regression/atom_jepa/<run> [--n 10] [--split val]"""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch

from finetune import metrics, predict
from models import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--n', type=int, default=10, help='Conformers to average over')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    args = p.parse_args()
    config = json.loads((args.run / 'config.json').read_text())
    config['model']['multi_conformers'] = True
    config['model'].setdefault('freeze_epochs', 0)  # runs made before this option existed
    cfg = OmegaConf.create(config)
    task, targets = cfg.task, config['targets']
    frame = pd.read_csv(Path(cfg.data) / task / f'{args.split}.csv')
    if args.split == 'val':
        frame = frame[frame[targets].notna().any(axis=1)].copy()
    model = MODELS[cfg.model.type](cfg.model, cfg.readout, len(targets), Path(cfg.data), cfg.device)
    saved = torch.load(args.run / 'best.pt', map_location=model.device, weights_only=True)
    model.load_state_dict(saved['model'])
    key = 'macro_ST-RAE' if task == 'regression' else 'macro_MCC'
    predictions, single = [], []
    for i in range(args.n):
        loader = model.loader(frame, targets, 32, conformer=i)
        predictions.append(predict(model, loader, task, saved['mean'], saved['std']))
        single.append(metrics(frame, predictions[-1], targets, task)[key])
        print(f'{args.split} {key} with conformer {i}: {single[-1]}', flush=True)
    average = metrics(frame, np.mean(predictions, axis=0), targets, task)
    print(f'{args.split} {key} averaged over {args.n} conformers: {average[key]}')
    (args.run / f'conformers_{args.split}.json').write_text(
        json.dumps({'n': args.n, 'average': average, 'single': single}, indent=2))


if __name__ == '__main__':
    main()
