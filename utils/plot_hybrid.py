"""Summarize and plot five-seed hybrid sweeps."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from utils.hybrid import WEIGHTS
from utils.hybrid_plot_paths import figure_paths, save_figure, update_index
from utils.paired_test import digest, save


def export(work, method):
    import pandas as pd
    import numpy as np
    from scipy.stats import t

    manifest = json.loads((work / 'manifest.json').read_text())
    modality = manifest['modality']
    cutoff = manifest['recall_cutoff'] if 'recall_cutoff' in manifest else (5 if modality == 'text' else 20)
    signature = digest(work / 'manifest.json')
    output = work / method
    rows = []
    for spec in manifest['models']:
        saved = json.loads((output / f"{spec['key']}.json").read_text())
        if saved['manifest_sha256'] != signature or saved['spec'] != spec or saved['method'] != method:
            raise ValueError('Stale hybrid output')
        if [r['w'] for r in saved['metrics']] != list(WEIGHTS):
            raise ValueError('Incomplete weight sweep')
        for row in saved['metrics']:
            rows.append(dict(alpha=spec['alpha'], V=spec['V'], seed=spec['seed'], **row))
    frame = pd.DataFrame(rows)
    summaries = []
    for (alpha, value, weight), cell in frame.groupby(['alpha', 'V', 'w']):
        if len(cell) != len(manifest['seeds']) or set(cell['seed']) != set(manifest['seeds']):
            raise ValueError('Missing or duplicate hybrid seeds')
        row = dict(alpha=alpha, V=value, w=weight, seeds=len(cell))
        for metric in ('winrate', 'recall'):
            mean, std = float(cell[metric].mean()), float(cell[metric].std(ddof=1))
            half = float(t.ppf(.975, len(cell) - 1) * std / np.sqrt(len(cell)))
            row.update({metric: mean, metric + '_std': std,
                        metric + '_lower': mean - half, metric + '_upper': mean + half})
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    reference_path = (Path(manifest['reference_results']) if 'reference_results' in manifest
                      else Path(manifest['source']) / f'{modality}_results.csv')
    references = pd.read_csv(reference_path)
    references = references[references['alpha'] == 0]
    if len(references) != 10:
        raise ValueError('Expected two five-seed reference conditions')
    controls = references.groupby('negs')[['winrate', 'recall']].mean()
    style_path = output / 'plot_style.json'
    style = dict(lower_percentile=10, upper_policy='maximum plus 2% padding', reference_w_range=[0, 1],
                 magnitudes=sorted(summary['V'].abs().unique()),
                 y_limits=metric_limits(summary, controls))
    save(style_path, style)
    existing = list(output.glob(f'{modality}_hybrid*.png')) + list(output.glob(f'{modality}_hybrid*.pdf'))
    existing += [p for p in (output / 'results.csv', output / 'summary.csv', output / 'complete.json') if p.exists()]
    if existing:
        archive = output / 'old' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        archive.mkdir(parents=True)
        for path in existing:
            shutil.move(str(path), archive / path.name)
    frame.to_csv(output / 'results.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    plot(summary, controls, method, output, modality, manifest['anchor'], style, cutoff)
    from utils.plot_hybrid_tradeoff import plot_tradeoff
    plot_tradeoff(summary, controls, method, output, modality, manifest['anchor'], cutoff)
    update_index(output)
    save(output / 'complete.json', dict(method=method, settings=120, seeds=5, weights=31,
         evaluated_hybrids=len(frame), split='test', corpus=manifest['corpus'],
         recall_cutoff=cutoff, manifest_sha256=signature, figures=figure_paths(output)))


def metric_limits(summary, controls):
    import numpy as np

    points = summary[summary['w'].between(0, 1) & (summary['alpha'] != 8)]
    if points.empty:
        raise ValueError('Missing points in the displayed weight range')
    limits = {}
    metrics = ('triple_complete', 'winrate', 'recall') if 'triple_complete' in summary else ('winrate', 'recall')
    for metric in metrics:
        transform = (lambda x: 100 * np.asarray(x)) if metric != 'recall' else (
            lambda x: -np.log10(1 - np.asarray(x)))
        values = transform(points[metric])
        references = transform(controls[metric])
        lower = min(float(np.quantile(values, .1)), float(references.min()))
        upper = max(float(values.max()), float(references.max()))
        padding = .02 * (upper - lower)
        limits[metric] = [lower - padding, upper + padding]
    return limits


def plot(summary, controls, method, output, modality, anchor, style, cutoff):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    summary = summary[summary['w'].between(0, 1) & (summary['alpha'] != 8)]
    alphas = sorted(summary['alpha'].unique())
    magnitudes = sorted(summary['V'].abs().unique())
    colors = plt.get_cmap('viridis')(np.linspace(.02, .95, len(magnitudes)))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    metrics = ('triple_complete', 'winrate', 'recall') if 'triple_complete' in summary else ('winrate', 'recall')
    fig, axes = plt.subplots(len(metrics), len(alphas), figsize=(5 * len(alphas), 5 * len(metrics) + 1))
    for column, alpha in enumerate(alphas):
        for row, metric in enumerate(metrics):
            ax = axes[row, column]
            transform = (lambda x: 100 * np.asarray(x)) if metric != 'recall' else (
                lambda x: -np.log10(1 - np.asarray(x)))
            for magnitude, color in zip(magnitudes, colors):
                for sign in (-1, 1):
                    value = magnitude * sign
                    points = summary[(summary['alpha'] == alpha) & (summary['V'] == value)].sort_values('w')
                    ax.plot(points['w'], transform(points[metric]), color=color,
                            linestyle='-' if sign > 0 else '--', linewidth=1.2,
                            marker='o', markersize=2, label=f'V={value:g}')
                    ax.fill_between(points['w'], transform(points[metric + '_lower']),
                                    transform(points[metric + '_upper']), color=color, alpha=.035, linewidth=0)
            baseline_negs = 'baseline-bm25' if modality == 'text' else 'baseline'
            ax.axhline(float(transform(controls.loc[baseline_negs, metric])), color='red',
                       linestyle=':', linewidth=2, zorder=100, label='Baseline InfoNCE, 2B')
            ax.axhline(float(transform(controls.loc['labeled', metric])), color='red',
                       linestyle='-.', linewidth=1.6, zorder=100, label='GOLD mining, no reweighting')
            ax.axvline(0, color='0.75', linewidth=.7)
            ax.set_xlim(0, 1)
            ax.set_xticks(np.arange(0, 1.01, .2))
            ax.set_xlabel('w (weight on reweighted GOLD)')
            ax.set_title(f'α={alpha:g}')
            ax.grid(axis='y', alpha=.15)
            ax.set_ylim(style['y_limits'][metric])
            if metric != 'recall':
                labels = dict(winrate='Pairwise Precision@1, 50/50 average (%)',
                              triple_complete='Triple complete-order accuracy (%)',
                              triple_adjacent='Triple adjacent win rate (%)')
                ax.set_ylabel(labels[metric])
            else:
                ax.set_ylabel(f'Recall@{cutoff} (%)\n−log₁₀(1−recall) scale')
                low, high = ax.get_ylim()
                percentages = 100 * (1 - 10 ** -np.array([low, high]))
                ticks = MaxNLocator(nbins=10, min_n_ticks=8).tick_values(*percentages)
                ticks = ticks[(ticks >= 0) & (ticks < 100)]
                positions = -np.log10(1 - ticks / 100)
                selected = (positions >= low) & (positions <= high)
                ax.set_yticks(positions[selected], [f'{x:g}' for x in ticks[selected]])
                ax.set_ylim(low, high)
    title = 'Score averaging' if method == 'score_averaging' else 'Parameter averaging'
    name = 'Text' if modality == 'text' else 'Images'
    fig.suptitle(f'{name} hybrid — {title} · existing paper 50/50 test corpus · mean of five seeds', y=.995, fontsize=17)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .965), ncol=11, frameon=False)
    anchor_label = 'matched baseline' if anchor == 'baseline' else 'unweighted GOLD mining'
    ordering_note = ('\nTriples: positive > hard > random easy; hard sources averaged 50/50. '
                     'Random easy assumed less relevant; ties lose.' if 'triple_complete' in metrics else '')
    fig.text(.5, .025, f'Hybrid = w × reweighted GOLD + (1−w) × {anchor_label}. '
             'Shading: 95% t confidence intervals across five matched seeds. '
             f'w ranges from 0 to 1. No additional training.{ordering_note}', ha='center', fontsize=11)
    fig.tight_layout(rect=(0, .05, 1, .875))
    for suffix in ('png', 'pdf'):
        path = save_figure(fig, output, f'{modality}_hybrid', 'metrics_vs_w', suffix)
        print(path, flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('logs/hybrid/mined_vs_reweighted/text'))
    parser.add_argument('--method', choices=('score_averaging', 'parameter_averaging'), required=True)
    args = parser.parse_args()
    export(args.work.resolve(), args.method)


if __name__ == '__main__':
    main()
