#!/usr/bin/env python3
"""Validation-only figures and table for the baseline section (part 2 of the report).

Usage (from the repo root): python plots/baseline_figs.py
Reads results/<task>/morgan_rdkit_mlp/sweep/<config>_s<seed>/ and
results/<task>/morgan_mlp/default_s<seed>/ (history.jsonl only) and writes
figures/baseline_sweep.png and figures/baseline_table.tex. No test files are read."""
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / 'results', ROOT / 'figures'
SEEDS = (42, 43, 44)
TASKS = {'regression': ('macro_ST-RAE', 'Regression: macro ST-RAE (lower: better)', min),
         'classification': ('macro_MCC', 'Classification: macro MCC (higher: better)', max)}
SELECTED = {'regression': 'wd0.1+d0.3', 'classification': 'wd0.1'}
TABLE_ROWS = ['default', 'dropout0.3', 'wd0.1', 'wd0.1+d0.3', 'hidden256']  # main-text table
MORGAN_ONLY = 'Morgan only (default)'

INK, INK_2, FAINT, NAVY, GREY = '#1a1a1a', '#6b6b6b', '#e8e8e8', '#1f3a5f', '#a3a3a3'
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'], 'mathtext.fontset': 'stix',
    'text.color': INK, 'axes.labelcolor': INK_2, 'xtick.color': INK_2, 'ytick.color': INK,
    'axes.edgecolor': INK_2, 'axes.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.grid': True, 'axes.grid.axis': 'x', 'grid.color': FAINT, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 8, 'axes.titlesize': 9, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
    'ytick.major.size': 0, 'xtick.major.size': 2.5, 'xtick.major.width': 0.6,
})


def best_validation(folder, task):
    """(score, epoch) of the best validation epoch in folder/history.jsonl."""
    key, _, pick = TASKS[task]
    rows = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines() if line.strip()]
    best = pick(rows, key=lambda r: r[key])
    return best[key], best['epoch']


def collect(task):
    """{label: {'scores': [...], 'epochs': [...]}} for every sweep config plus Morgan-only."""
    sweep = RESULTS / task / 'morgan_rdkit_mlp' / 'sweep'
    names = sorted({p.name.rsplit('_s', 1)[0] for p in sweep.iterdir() if p.is_dir()})
    out = {}
    for name in names:
        found = [best_validation(sweep / f'{name}_s{s}', task) for s in SEEDS]
        out[name] = {'scores': [f[0] for f in found], 'epochs': [f[1] for f in found]}
    found = [best_validation(RESULTS / task / 'morgan_mlp' / f'default_s{s}', task) for s in SEEDS]
    out[MORGAN_ONLY] = {'scores': [f[0] for f in found], 'epochs': [f[1] for f in found]}
    return out


def mean_sd(scores):
    return statistics.mean(scores), statistics.stdev(scores)


def sweep_figure(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 4.2))
    for ax, (task, (_, title, pick)) in zip(axes, TASKS.items()):
        rows = sorted(data[task].items(), key=lambda kv: mean_sd(kv[1]['scores'])[0], reverse=pick is max)
        for i, (name, d) in enumerate(rows):
            mean, sd = mean_sd(d['scores'])
            color = NAVY if name == SELECTED[task] else GREY
            if name == MORGAN_ONLY:
                color = INK_2
            y = len(rows) - 1 - i
            ax.plot(d['scores'], [y] * len(SEEDS), 'o', color=color, ms=2.2, alpha=0.55, zorder=2)
            ax.errorbar(mean, y, xerr=sd, fmt='D', color=color, ms=4, lw=1.0, capsize=2, zorder=3,
                        mfc='white' if name in ('default', MORGAN_ONLY) else color)
        labels = [('default' if n == 'default' else n) for n, _ in rows]
        ax.set_yticks(range(len(rows)), labels[::-1])
        for tick, (name, _) in zip(ax.get_yticklabels(), rows[::-1]):
            if name == SELECTED[task]:
                tick.set_color(NAVY)
                tick.set_fontweight('bold')
        ax.set_title(title)
        ax.set_xlabel('Validation score at best epoch')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fmt(scores):
    mean, sd = mean_sd(scores)
    return f'{mean:.3f} \\pm {sd:.3f}'


def table(data, path):
    names = {'default': 'Default', 'dropout0.3': 'Dropout 0.3', 'wd0.1': 'Weight decay 0.1',
             'wd0.1+d0.3': 'Weight decay 0.1 + dropout 0.3', 'hidden256': 'Hidden size 256',
             MORGAN_ONLY: 'Morgan fingerprints only (default)'}
    lines = [r'\begin{tabular}{lcc}', r'\hline',
             r'Configuration & Regression & Classification \\',
             r' & MA-ST-RAE $\downarrow$ & mean MCC $\uparrow$ \\', r'\hline']
    for name in [MORGAN_ONLY] + TABLE_ROWS:
        cells = []
        for task in TASKS:
            cell = f'${fmt(data[task][name]["scores"])}$'
            if name == SELECTED[task]:
                cell = r'\textbf{' + cell + '}'
            cells.append(cell)
        lines.append(f'{names[name]} & {cells[0]} & {cells[1]} \\\\')
    lines += [r'\hline', r'\end{tabular}']
    path.write_text('\n'.join(lines) + '\n')


def main():
    data = {task: collect(task) for task in TASKS}
    FIGURES.mkdir(exist_ok=True)
    sweep_figure(data, FIGURES / 'baseline_sweep.png')
    table(data, FIGURES / 'baseline_table.tex')
    for task in TASKS:
        mean, sd = mean_sd(data[task]['default']['scores'])
        print(task, f'default {mean:.4f} +- {sd:.4f}', '| selected', SELECTED[task],
              '{:.4f} +- {:.4f}'.format(*mean_sd(data[task][SELECTED[task]]['scores'])))
    print(f'Wrote {FIGURES / "baseline_sweep.png"} and {FIGURES / "baseline_table.tex"}')


if __name__ == '__main__':
    main()
