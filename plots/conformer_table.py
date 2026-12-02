#!/usr/bin/env python3
"""Validation score of each Atom-JEPA configuration with one conformer and averaged over all of them.

Usage (from the repo root): python plots/conformer_table.py
Reads results/<task>/atom_jepa/<configuration>/conformers_val.json. 'single' holds the score
with each conformer alone; conformer 0 is the one used during fine-tuning."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / 'results'
KEYS = {'regression': 'macro_ST-RAE', 'classification': 'macro_MCC'}
CONFIGURATIONS = ['default', 'multi_conformers', 'freeze3', 'freeze6', 'freeze_encoder']


def scores(task, configuration):
    path = RESULTS / task / 'atom_jepa' / configuration / 'conformers_val.json'
    if not path.exists():
        return ['-', '-']
    result = json.loads(path.read_text())
    return [f"{result['single'][0]:.3f}", f"{result['average'][KEYS[task]]:.3f}"]


def main():
    print('| Configuration | Regression: 1 conformer | Regression: 10 averaged '
          '| Classification: 1 conformer | Classification: 10 averaged |')
    print('|---|---|---|---|---|')
    for configuration in CONFIGURATIONS:
        cells = [cell for task in KEYS for cell in scores(task, configuration)]
        print(f"| {configuration} | {' | '.join(cells)} |")


if __name__ == '__main__':
    main()
