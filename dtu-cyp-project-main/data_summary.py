#!/usr/bin/env python3
"""Count molecules and labels per split from the files written by prepare_data.py, and print
manifest.json for provenance. Only counts and fractions are printed, no SMILES or labels.

  python data_summary.py > data_summary.txt        (run where data/ is)"""
import argparse
from pathlib import Path

import pandas as pd

REG = [f'{c}_pIC50_direct_inhibition' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
CLS = ['CYP2D6_is_TDI', 'CYP3A4_is_TDI']
SPLITS = ['train', 'val', 'test']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('data'), help='Output folder of prepare_data.py')
    data = parser.parse_args().data
    for task, labels in [('regression', REG), ('classification', CLS)]:
        frames = {s: pd.read_csv(data / task / f'{s}.csv') for s in SPLITS}
        print(f'== {task} ==')
        print('molecules per split:', {s: len(f) for s, f in frames.items()},
              'total', sum(len(f) for f in frames.values()))
        for label in labels:
            line = f'{label}: labels per split {({s: int(f[label].notna().sum()) for s, f in frames.items()})}'
            if task == 'classification':
                positive = {s: round(float(f[label].dropna().mean()), 3) for s, f in frames.items()}
                line += f', positive fraction {positive}'
            print(line)
        print()
    print('== manifest.json ==')
    print((data / 'manifest.json').read_text())


if __name__ == '__main__':
    main()
