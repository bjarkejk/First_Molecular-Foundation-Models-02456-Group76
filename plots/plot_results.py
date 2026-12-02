#!/usr/bin/env python3
"""Plot the runs saved in results/ and write PNGs to figures/.

Usage (from the repo root): python plots/plot_results.py
For each (task, model) the newest run with a complete history is used."""
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / 'results', ROOT / 'figures'

INK, INK_2, FAINT = '#1a1a1a', '#6b6b6b', '#e8e8e8'
NAVY, GREY = '#1f3a5f', '#a3a3a3'
# Baseline colours from the baseline figures; Chemeleon and Atom-JEPA colours from origin/main.
COLORS = {'morgan_mlp': GREY, 'morgan_rdkit_mlp': NAVY, 'chemeleon': '#12eb33', 'atom_jepa': '#eb12eb'}
LABELS = {'morgan_mlp': 'Morgan MLP', 'morgan_rdkit_mlp': 'Morgan + RDKit MLP',
          'chemeleon': 'Chemeleon', 'atom_jepa': 'Atom JEPA'}
METRIC = {'regression': ('macro_ST-RAE', 'Macro ST-RAE (lower: better)', min),
          'classification': ('macro_MCC', 'Macro MCC (higher: better)', max)}
# Atom-JEPA enters the summary with its prediction averaged over K conformers (eval_conformers.py),
# read from conformers_{val,test}.json in the run chosen on validation for each task.
K = 10
ATOM_JEPA = {'regression': 'regression/atom_jepa/multi_conformers',
             'classification': 'classification/atom_jepa/freeze6'}

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'], 'mathtext.fontset': 'stix',
    'text.color': INK, 'axes.labelcolor': INK_2, 'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.edgecolor': INK_2, 'axes.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': FAINT, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'xtick.major.size': 2.5, 'xtick.major.width': 0.6, 'ytick.major.size': 0,
    'font.size': 10, 'axes.titlesize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'axes.titlepad': 8,
    'lines.linewidth': 1.3, 'lines.solid_capstyle': 'round',
})


def tag(ax, items, x=0.98, y=0.96, step=0.11):
    """Colour-coded text labels in a corner instead of a legend box."""
    for i, (text, color) in enumerate(items):
        ax.text(x, y - i * step, text, color=color, transform=ax.transAxes, ha='right', va='top')


def load_runs():
    """{(task, model): {'history': [...], 'val': {...}, 'test': {...}, 'baseline': {...}, 'run': name}}"""
    runs = {}
    for history in sorted(RESULTS.glob('*/*/*/history.jsonl')):
        folder = history.parent
        if folder.name.startswith('tune_'):  # tuning sweeps are summarised by tune_baseline.py
            continue
        if folder.name.endswith(('_s43', '_s44')):  # extra seeds only enter the seed comparison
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


def load_atom_jepa():
    """{(task, 'atom_jepa'): (validation score, test score)}, both averaged over K conformers."""
    scores = {}
    for task, folder in ATOM_JEPA.items():
        key = METRIC[task][0]
        pair = []
        for split in ('val', 'test'):
            result = json.loads((RESULTS / folder / f'conformers_{split}.json').read_text())
            if result['n'] != K:
                raise SystemExit(f"{folder}/conformers_{split}.json averages {result['n']} conformers, K is {K}")
            pair.append(result['average'][key])
        scores[(task, 'atom_jepa')] = tuple(pair)
    return scores


def best_epoch(run, task):
    key, _, pick = METRIC[task]
    return pick(run['history'], key=lambda r: r[key])['epoch']


def curves(task, runs, path):
    key, ylabel, _ = METRIC[task]
    models = [m for (t, m) in runs if t == task]
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(7, 3.0))
    for m in models:
        run, color = runs[(task, m)], COLORS[m]
        epochs = [r['epoch'] for r in run['history']]
        ax_loss.plot(epochs, [r['train_loss'] for r in run['history']], color=color)
        ax_val.plot(epochs, [r[key] for r in run['history']], color=color)
        b = best_epoch(run, task)
        score = next(r[key] for r in run['history'] if r['epoch'] == b)
        ax_val.plot([b], [score], 'o', color=color, ms=4.5, mfc='white', mew=1.3, zorder=3)
    if task == 'regression':
        base = next(iter(runs[(task, m)]['baseline']['macro_ST-RAE'] for m in models))
        ax_val.axhline(base, color=INK_2, lw=0.7, ls=(0, (1, 2)))
        ax_val.annotate('training mean', (100, base), textcoords='offset points',
                        xytext=(0, -4), ha='right', va='top', color=INK_2)
    if len(models) > 1:
        tag(ax_loss, [(LABELS[m], COLORS[m]) for m in models])
    ax_loss.set(title='Training loss', xlabel='Epoch')
    ax_val.set(title=ylabel, xlabel='Epoch')
    tag(ax_val, [('\u25cb selected epoch', INK_2)], x=0.98, y=0.06, step=0)
    ax_val.texts[-1].set_va('bottom')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def enzyme_curves(runs, path, model):
    """Per-enzyme validation MCC for the classification run."""
    run = runs[model]
    enzymes = [k for k in run['history'][0] if k.endswith('_is_TDI')]
    fig, ax = plt.subplots(figsize=(3.39, 2.6))
    shades = {'CYP2D6_is_TDI': GREY, 'CYP3A4_is_TDI': NAVY}
    for e in enzymes:
        ax.plot([r['epoch'] for r in run['history']], [r[e]['MCC'] for r in run['history']], color=shades[e], lw=1.1)
    tag(ax, [(e.replace('_is_TDI', ''), shades[e]) for e in enzymes], y=0.30, step=0.11)
    ax.set(title='Validation MCC per enzyme', xlabel='Epoch')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def summary(runs, path, extra):
    """Validation (open) and test (filled) score of the epoch chosen on validation.
    extra: {(task, model): (val, test)} for models scored outside load_runs (Atom-JEPA)."""
    scores = {(t, m): (r['val'][METRIC[t][0]], r['test'][METRIC[t][0]]) for (t, m), r in runs.items()}
    scores.update(extra)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0), gridspec_kw={'width_ratios': [1, 1]})
    for ax, task in zip(axes, ['regression', 'classification']):
        key, ylabel, _ = METRIC[task]
        models = [m for (t, m) in scores if t == task]
        for i, m in enumerate(models):
            val, test = scores[(task, m)]
            ax.plot([i, i], [val, test], color=COLORS[m], lw=1.3, zorder=1)
            ax.plot([i], [val], 'o', color=COLORS[m], mfc='white', mew=1.3, ms=6, zorder=2)
            ax.plot([i], [test], 'o', color=COLORS[m], ms=6, zorder=2)
            ax.annotate(f'{val:.3f}', (i, val), textcoords='offset points', xytext=(-8, 0), ha='right', va='center')
            ax.annotate(f'{test:.3f}', (i, test), textcoords='offset points', xytext=(8, 0), ha='left', va='center')
        ax.set_xticks(range(len(models)), [textwrap.fill(LABELS[m], 9) for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.margins(y=0.3)
        ax.set(title=ylabel)
        ax.grid(axis='x', visible=False)
    tag(axes[0], [('\u25cb validation   \u25cf test', INK_2)], x=0.98, y=0.96, step=0)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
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
    atom_jepa = load_atom_jepa()
    summary(runs, FIGURES / 'summary.png', atom_jepa)
    for (task, model), (val, test) in atom_jepa.items():
        print(task, model, ATOM_JEPA[task], f'averaged over K={K} conformers: val {val:.3f}, test {test:.3f}')
    for (task, model), run in sorted(runs.items()):
        print(task, model, run['run'], 'best epoch', best_epoch(run, task))
    print(f'Wrote figures to {FIGURES}')


if __name__ == '__main__':
    main()
