#!/usr/bin/env python3
"""Plot the runs saved in results/ and write PNGs to figures/.

Usage (from the repo root): python plots/plot_results.py
For each (task, model) the newest run with a complete history is used."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / 'results', ROOT / 'figures'

SURFACE, INK, INK_2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
COLORS = {'morgan_mlp': '#2a78d6', 'morgan_rdkit_mlp': '#eb6834', 'chemeleon': '#12eb33', 'atom_jepa': '#eb12eb'}
LABELS = {'morgan_mlp': 'Morgan MLP', 'morgan_rdkit_mlp': 'Morgan + RDKit MLP', 'chemeleon': "Chemeleon", 'atom_jepa': "Atom JEPA"}
METRIC = {'regression': ('macro_ST-RAE', 'Macro ST-RAE (lower is better)', min),
          'classification': ('macro_MCC', 'Macro MCC (higher is better)', max)}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'text.color': INK, 'axes.labelcolor': INK_2, 'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'legend.frameon': False,
})


def load_runs():
    """{(task, model): {'history': [...], 'val': {...}, 'test': {...}, 'baseline': {...}, 'run': name}}"""
    runs = {}
    for history in sorted(RESULTS.glob('*/*/*/history.jsonl')):
        folder = history.parent
        if folder.name.startswith('tune_'):  # tuning sweeps are summarised by tune_baseline.py
            continue
        needed = [folder / 'validation_metrics.json', folder / 'test_metrics.json']
        if not all(p.exists() for p in needed):
            continue
        task, model = folder.parts[-3], folder.parts[-2]
        runs[(task, model)] = {  # sorted() makes the newest timestamp win
            'history': [json.loads(line) for line in history.read_text().splitlines() if line.strip()],
            'val': json.loads(needed[0].read_text()), 'test': json.loads(needed[1].read_text()),
            'baseline': json.loads((folder / 'baseline_metrics.json').read_text()),
            'run': folder.name}
    return runs


def best_epoch(run, task):
    key, _, pick = METRIC[task]
    return pick(run['history'], key=lambda r: r[key])['epoch']


def curves(task, runs, path):
    key, ylabel, _ = METRIC[task]
    models = [m for (t, m) in runs if t == task]
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in models:
        run, color = runs[(task, m)], COLORS[m]
        epochs = [r['epoch'] for r in run['history']]
        ax_loss.plot(epochs, [r['train_loss'] for r in run['history']], color=color, lw=2, label=LABELS[m])
        ax_val.plot(epochs, [r[key] for r in run['history']], color=color, lw=2, label=LABELS[m])
        b = best_epoch(run, task)
        score = next(r[key] for r in run['history'] if r['epoch'] == b)
        ax_val.plot([b], [score], 'o', color=color, ms=8, mec=SURFACE, mew=2)
    if task == 'regression':
        base = next(iter(runs[(task, m)]['baseline']['macro_ST-RAE'] for m in models))
        ax_val.axhline(base, color=INK_2, lw=1.2, ls='--')
        ax_val.annotate('predict the training mean', (100, base), textcoords='offset points',
                        xytext=(0, -13), ha='right', color=INK_2, fontsize=9)
    ax_loss.set(title='Training loss', xlabel='Epoch', ylabel='Loss')
    ax_val.set(title='Validation score', xlabel='Epoch', ylabel=ylabel)
    ax_loss.legend(loc='upper right')
    marker = plt.Line2D([], [], marker='o', ls='', color=INK_2, ms=8, mec=SURFACE, mew=2)
    ax_val.legend([marker], ['Best epoch (chosen on validation)'], loc='lower right')
    fig.suptitle(f'{task.capitalize()}: baselines with default settings', x=0.01, ha='left',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def enzyme_curves(runs, path, model):
    """Per-enzyme validation MCC for the classification run."""
    run = runs[model]
    enzymes = [k for k in run['history'][0] if k.endswith('_is_TDI')]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    shades = {'CYP2D6_is_TDI': '#2a78d6', 'CYP3A4_is_TDI': '#eb6834'}
    for e in enzymes:
        ax.plot([r['epoch'] for r in run['history']], [r[e]['MCC'] for r in run['history']],
                color=shades[e], lw=1.8, label=e.replace('_is_TDI', ''))
    ax.set(title='Validation MCC per enzyme', xlabel='Epoch', ylabel='MCC (higher is better)')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summary(runs, path):
    """Validation and test score of the epoch chosen on validation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [2, 1.3]})
    for ax, task in zip(axes, ['regression', 'classification']):
        key, ylabel, _ = METRIC[task]
        models = [m for (t, m) in runs if t == task]
        width = 0.36
        for i, m in enumerate(models):
            run = runs[(task, m)]
            for j, (split, hatch) in enumerate([('val', ''), ('test', '//')]):
                x = i + (j - 0.5) * width
                value = run[split][key]
                ax.bar(x, value, width * 0.9, color=COLORS[m], hatch=hatch,
                       edgecolor=SURFACE if not hatch else 'white', linewidth=0)
                ax.annotate(f'{value:.3f}', (x, value), textcoords='offset points', xytext=(0, 3),
                            ha='center', color=INK, fontsize=9)
        ax.set_xticks(range(len(models)), [LABELS[m] for m in models])
        ax.set(title=task.capitalize(), ylabel=ylabel)
        ax.grid(axis='x', visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the legend above the bars
    handles = [plt.Rectangle((0, 0), 1, 1, fc='#8c8b86'), plt.Rectangle((0, 0), 1, 1, fc='#8c8b86', hatch='//', ec='white')]
    axes[0].legend(handles, ['Validation (best epoch)', 'Test'], loc='upper center', ncol=2)
    fig.suptitle('Selected epoch: validation and test score', x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit(f'No complete runs found in {RESULTS}')
    FIGURES.mkdir(exist_ok=True)
    for task in ('regression', 'classification'):
        if any(t == task for (t, _) in runs):
            curves(task, runs, FIGURES / f'{task}_curves.png')
    cur = ('classification', 'morgan_rdkit_mlp')
    if cur in runs:
        enzyme_curves(runs, FIGURES / 'classification_per_enzyme_mordan_rdkit.png', cur)
    cur = ('classification', 'chemeleon')
    if cur in runs:
        enzyme_curves(runs, FIGURES / 'classification_per_enzyme_chemeleon.png', cur)
    summary(runs, FIGURES / 'summary.png')
    for (task, model), run in sorted(runs.items()):
        print(task, model, run['run'], 'best epoch', best_epoch(run, task))
    print(f'Wrote figures to {FIGURES}')


if __name__ == '__main__':
    main()
