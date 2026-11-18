#!/usr/bin/env python3
"""Final comparison table (part 5): test score of the selected run for each model and task.

Usage (from the repo root): python plots/final_table.py
A run with conformers_test.json is scored by its prediction averaged over the conformers,
otherwise by test_metrics.json. Add a model by adding a row to MODELS."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / 'results'
KEYS = {'regression': 'macro_ST-RAE', 'classification': 'macro_MCC'}
# Run folders under results/ chosen on validation.
MODELS = [
    ('Morgan + RDKit MLP (tuned)', {task: f'{task}/morgan_rdkit_mlp/tuned_s42' for task in KEYS}),
    ('Atom-JEPA', {'regression': 'regression/atom_jepa/multi_conformers',
                   'classification': 'classification/atom_jepa/freeze6'}),
]


def test_score(folder, key):
    folder = RESULTS / folder
    if (folder / 'conformers_test.json').exists():
        return json.loads((folder / 'conformers_test.json').read_text())['average'][key]
    return json.loads((folder / 'test_metrics.json').read_text())[key]


def main():
    print('| Model | Regression: MA-ST-RAE (lower is better) | Classification: mean MCC (higher is better) |')
    print('|---|---|---|')
    for name, folders in MODELS:
        cells = [f'{test_score(folders[task], key):.3f}' if task in folders else '-'
                 for task, key in KEYS.items()]
        print(f'| {name} | {cells[0]} | {cells[1]} |')


if __name__ == '__main__':
    main()
