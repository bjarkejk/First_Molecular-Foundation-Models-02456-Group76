#!/usr/bin/env python3
"""Plot the validation score of each Atom-JEPA configuration with one conformer and averaged over ten.

Usage (from the repo root): python plots/conformer_plot.py
Writes figures/conformers.png. Small dots: each conformer alone; ring: conformer 0
(the one used in fine-tuning); filled dot: prediction averaged over the conformers."""
import json

import matplotlib.pyplot as plt

from plot_results import FIGURES, GREY, INK_2, METRIC, NAVY, RESULTS, tag

CONFIGURATIONS = ['default', 'multi_conformers', 'freeze3', 'freeze6', 'freeze_encoder']
NAMES = ['default', 'multi\nconformers', 'freeze3', 'freeze6', 'freeze\nencoder']


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (task, (key, title, _)) in zip(axes, METRIC.items()):
        for x, configuration in enumerate(CONFIGURATIONS):
            path = RESULTS / task / 'atom_jepa' / configuration / 'conformers_val.json'
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            single = result['single']
            ax.scatter([x - 0.12] * len(single), single, s=10, color=GREY, alpha=0.7, linewidths=0)
            ax.scatter(x - 0.12, single[0], s=42, facecolors='none', edgecolors=INK_2, linewidths=0.9)
            ax.scatter(x + 0.12, result['average'][key], s=42, color=NAVY, zorder=3)
        ax.set_xticks(range(len(CONFIGURATIONS)), NAMES)
        ax.set_xlim(-0.6, len(CONFIGURATIONS) - 0.4)
        ax.set_title(title.replace(' (', ' on validation ('))
    tag(axes[1], [('each conformer', GREY), ('conformer 0', INK_2), ('average of 10', NAVY)])
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'conformers.png', dpi=300)
    print(f"Saved {FIGURES / 'conformers.png'}")


if __name__ == '__main__':
    main()
