"""Plot hybrid win rate against recall, connecting points by mixing weight."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from utils.paired_test import digest, save
from utils.hybrid_plot_paths import save_figure


def point_window(coordinates, references):
    import numpy as np

    lower = np.minimum(np.quantile(coordinates, .1, axis=0), references.min(axis=0))
    upper = np.maximum(coordinates.max(axis=0), references.max(axis=0))
    padding = .02 * (upper - lower)
    bounds = np.stack((lower - padding, upper + padding))
    visible = ((coordinates >= bounds[0]) & (coordinates <= bounds[1])).all(axis=1)
    return bounds, float(visible.mean())


def plot_tradeoff(summary, controls, method, output, modality, anchor, cutoff):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    existing = [path for suffix in ('png', 'pdf')
                if (path := output / f'{modality}_winrate_recall.{suffix}').exists()]
    zoom_path = output / f'{modality}_winrate_recall_zoom.json'
    if zoom_path.exists():
        existing.append(zoom_path)
    if existing:
        archive = output / 'old' / datetime.now(timezone.utc).strftime('tradeoff_%Y%m%dT%H%M%SZ')
        archive.mkdir(parents=True)
        for path in existing:
            shutil.move(str(path), archive / path.name)
    frame = summary[summary['w'].between(0, 1)]
    alphas = sorted(frame['alpha'].unique())
    magnitudes = sorted(frame['V'].abs().unique())
    displayed_magnitudes = magnitudes[::2]
    colors = plt.get_cmap('viridis')(np.linspace(.02, .95, len(magnitudes)))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    transform = lambda values: -np.log10(1 - np.asarray(values))
    baseline_negs = 'baseline-bm25' if modality == 'text' else 'baseline'
    displayed = frame[frame['V'].abs().isin(displayed_magnitudes)]
    coordinates = np.column_stack((100 * displayed['winrate'], transform(displayed['recall'])))
    references = np.column_stack((100 * controls['winrate'], transform(controls['recall'])))
    bounds, visible_fraction = point_window(coordinates, references)
    save(zoom_path, dict(lower_percentile=10, upper_policy='maximum plus 2% padding',
                        visible_fraction=visible_fraction, points=len(displayed), w_range=[0, 1],
                        winrate_limits=bounds[:, 0].tolist(), recall_transformed_limits=bounds[:, 1].tolist()))
    for ax, alpha in zip(axes.flat, alphas):
        for magnitude, color in zip(magnitudes, colors):
            if magnitude not in displayed_magnitudes:
                continue
            for sign in (-1, 1):
                value = magnitude * sign
                points = frame[(frame['alpha'] == alpha) & (frame['V'] == value)].sort_values('w')
                if set(points['w']) != {step / 10 for step in range(11)} or len(points) != 11:
                    raise ValueError('Expected 11 weights from 0 to 1 for every trajectory')
                ax.plot(100 * points['winrate'], transform(points['recall']), color=color,
                        linestyle='-' if sign > 0 else '--', linewidth=1.3,
                        marker='o', markersize=2.5, alpha=.3, label=f'V={value:g}')
                for weight, marker in ((1, 's'),):
                    point = points[points['w'] == weight].iloc[0]
                    ax.plot(100 * point['winrate'], float(transform(point['recall'])),
                            marker=marker, markersize=5, color=color, linestyle='none', alpha=.3, zorder=5)
        for negs, marker, label in ((baseline_negs, 'X', 'Baseline InfoNCE, 2B'),
                                    ('labeled', '*', 'GOLD mining, no reweighting (w=0)')):
            control = controls.loc[negs]
            ax.scatter(100 * control['winrate'], float(transform(control['recall'])),
                       color='red', marker=marker, s=150 if marker == '*' else 90,
                       edgecolors='white', linewidths=.7, zorder=100, label=label)
        ax.set_xlim(bounds[:, 0])
        ax.set_ylim(bounds[:, 1])
        low, high = ax.get_ylim()
        percentages = 100 * (1 - 10 ** -np.array([low, high]))
        ticks = MaxNLocator(nbins=9, min_n_ticks=7).tick_values(*percentages)
        ticks = ticks[(ticks >= 0) & (ticks < 100)]
        positions = -np.log10(1 - ticks / 100)
        selected = (positions >= low) & (positions <= high)
        ax.set_yticks(positions[selected], [f'{value:g}' for value in ticks[selected]])
        ax.set_ylim(low, high)
        ax.set_xlabel('Paired win rate, 50/50 average (%)')
        ax.set_ylabel(f'Recall@{cutoff} (%)\n−log₁₀(1−recall) scale')
        ax.set_title(f'α={alpha:g}')
        ax.grid(alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color='0.3', marker='s', linestyle='none', markersize=5)]
    labels += ['w=1']
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .96), ncol=8, frameon=False)
    name = 'Text' if modality == 'text' else 'Images'
    method_label = 'score averaging' if method == 'score_averaging' else 'parameter averaging'
    fig.suptitle(f'{name} hybrid — win rate vs recall · {method_label} · mean of five seeds',
                 y=.995, fontsize=17)
    anchor_label = 'baseline' if anchor == 'baseline' else 'unweighted GOLD mining'
    fig.text(.5, .035, f'Connected points follow increasing w from 0 to 1 in steps of 0.1. '
             f'Hybrid = w × reweighted GOLD + (1−w) × {anchor_label}.', ha='center', fontsize=10)
    fig.text(.5, .016, 'Existing paper 50/50 test corpus. Shared axes: 10th percentile to maximum, including both references. '
             'Red references are drawn above the trajectories.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .84))
    for suffix in ('png', 'pdf'):
        path = save_figure(fig, output, f'{modality}_winrate_recall', 'winrate_vs_recall', suffix)
        print(path, flush=True)
    plt.close(fig)


def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--method', choices=('score_averaging', 'parameter_averaging'), required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    manifest = json.loads((work / 'manifest.json').read_text())
    output = work / args.method
    completed = json.loads((output / 'complete.json').read_text())
    if completed['manifest_sha256'] != digest(work / 'manifest.json'):
        raise ValueError('Stale hybrid summary')
    modality = manifest['modality']
    summary = pd.read_csv(output / 'summary.csv')
    if len(summary) != 120 * 31 or not (summary['seeds'] == 5).all():
        raise ValueError('Incomplete five-seed hybrid summary')
    reference_path = (Path(manifest['reference_results']) if 'reference_results' in manifest
                      else Path(manifest['source']) / f'{modality}_results.csv')
    reference = pd.read_csv(reference_path)
    controls = reference[reference['alpha'] == 0].groupby('negs')[['winrate', 'recall']].mean()
    cutoff = manifest['recall_cutoff'] if 'recall_cutoff' in manifest else (5 if modality == 'text' else 20)
    plot_tradeoff(summary, controls, args.method, output, modality, manifest['anchor'], cutoff)


if __name__ == '__main__':
    main()
