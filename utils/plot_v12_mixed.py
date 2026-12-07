"""Plot completed v12 evaluations on the paper's frozen 50/50 test corpus."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time


def summarize(frame, seeds=(42, 43, 44, 45, 46)):
    import numpy as np
    import pandas as pd
    from scipy.stats import t

    expected = set(seeds)
    if set(frame['seed']) != expected:
        raise ValueError('Evaluation does not contain exactly the requested seeds')
    records = []
    for key, cell in frame.groupby(['style', 'negs', 'alpha', 'V']):
        if len(cell) != len(seeds) or set(cell['seed']) != expected:
            raise ValueError('Missing or duplicate seed within an experiment setting')
        record = dict(zip(('style', 'negs', 'alpha', 'V'), key))
        record['seeds'] = len(seeds)
        for metric in ('winrate', 'recall'):
            mean = float(cell[metric].mean())
            std = float(cell[metric].std(ddof=1)) if len(seeds) > 1 else 0.0
            half = float(t.ppf(.975, len(seeds) - 1) * std / np.sqrt(len(seeds))) if len(seeds) > 1 else 0.0
            record.update({metric: mean, metric + '_std': std,
                           metric + '_lower': mean - half, metric + '_upper': mean + half})
        records.append(record)
    return pd.DataFrame(records)


def plot(work, seeds=(42, 43, 44, 45, 46), overlay_work=None, overlay_seeds=(42,)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    import pandas as pd

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    if overlay_work is not None:
        base_manifest = json.loads((work / 'manifest.json').read_text())
        overlay_manifest = json.loads((overlay_work / 'manifest.json').read_text())
        if base_manifest['input_hashes'] != overlay_manifest['input_hashes']:
            raise ValueError('Overlay and base plot use different evaluation data')
    existing = list(work.glob('*_inverse_V.png')) + list(work.glob('*_inverse_V.pdf'))
    if existing:
        archive = work / 'old' / datetime.now(timezone.utc).strftime('display_%Y%m%dT%H%M%SZ')
        archive.mkdir(parents=True)
        for path in existing:
            shutil.move(str(path), archive / path.name)
    for modality in ('text', 'multimodal'):
        frame = pd.read_csv(work / f'{modality}_results.csv')
        if set(frame['split']) != {'test'} or set(frame['corpus']) != {'paper_50_50_mixed'}:
            raise ValueError('Plot requires the frozen paper mixed test evaluation')
        if len(frame) == 0 or len(frame) % len(seeds):
            raise ValueError('Expected complete experiment settings across the requested seeds')
        frame = summarize(frame, seeds)
        frame.to_csv(work / f'{modality}_summary.csv', index=False)
        extension = frame.iloc[0:0].copy()
        extension_seeds = seeds
        if overlay_work is not None:
            if ((frame['alpha'] > 0) & (frame['V'].abs() > 40)).any():
                raise ValueError('Extension results already exist in the base evaluation')
            overlay = pd.read_csv(overlay_work / f'{modality}_results.csv')
            if set(overlay['split']) != {'test'} or set(overlay['corpus']) != {'paper_50_50_mixed'}:
                raise ValueError('Overlay requires the paper mixed test evaluation')
            overlay = overlay[(overlay['alpha'] > 0) & (overlay['V'].abs() > 40)]
            extension = summarize(overlay, overlay_seeds)
            extension_seeds = overlay_seeds
        baseline = frame[frame['negs'] != 'labeled']
        gold = frame[(frame['negs'] == 'labeled') & (frame['alpha'] == 0)]
        if len(baseline) != 1 or len(gold) != 1:
            raise ValueError('Expected one complete grid and its matched baseline')
        alphas = sorted(frame.loc[frame['alpha'] > 0, 'alpha'].unique())
        colors = plt.get_cmap('viridis')(np.linspace(.08, .92, len(alphas)))
        ranges = [(4.2, 'Full range'), (.22, 'Zoom near zero')]
        fig, axes = plt.subplots(2, len(ranges), figsize=(7.5 * len(ranges), 10))
        for column, (limit, title) in enumerate(ranges):
            for row, metric in enumerate(('winrate', 'recall')):
                ax = axes[row, column]
                transform = (lambda x: 100 * np.asarray(x)) if metric == 'winrate' else (
                    lambda x: -np.log10(1 - np.asarray(x)))
                for alpha, color in zip(alphas, colors):
                    cells = frame[frame['alpha'] == alpha].copy()
                    cells['inverse_V'] = 1 / cells['V']
                    for sign in (-1, 1):
                        selected = cells[(cells['inverse_V'] * sign > 0) & (abs(cells['inverse_V']) <= limit)]
                        selected = selected.sort_values('inverse_V')
                        ax.plot(selected['inverse_V'], transform(selected[metric]), color=color,
                                marker='o', markersize=4, linewidth=1.5,
                                label=f'α={alpha:g}' if sign > 0 else None)
                        if len(seeds) > 1:
                            ax.fill_between(selected['inverse_V'], transform(selected[metric + '_lower']),
                                            transform(selected[metric + '_upper']), color=color, alpha=.12,
                                            linewidth=0)
                ax.axhline(float(transform(baseline[metric].iloc[0])), color='black', linestyle=':',
                           linewidth=1.8, label='Paper baseline negatives, 2B')
                ax.axhline(float(transform(gold[metric].iloc[0])), color='0.4', linestyle='--',
                           linewidth=1.2, label='GOLD mining, no reweighting')
                if len(seeds) > 1:
                    ax.axhspan(float(transform(baseline[metric + '_lower'].iloc[0])),
                               float(transform(baseline[metric + '_upper'].iloc[0])),
                               color='black', alpha=.045, linewidth=0)
                    ax.axhspan(float(transform(gold[metric + '_lower'].iloc[0])),
                               float(transform(gold[metric + '_upper'].iloc[0])),
                               color='0.4', alpha=.045, linewidth=0)
                ax.axvline(0, color='0.65', linewidth=.8)
                ax.set_xlim(-limit, limit)
                ticks = ([-4, -2, -1, 0, 1, 2, 4] if column == 0 else
                         [-.2, -.1, 0, .1, .2] if column == 1 else [-.025, -.0125, 0, .0125, .025])
                ax.set_xticks(ticks)
                ax.set_xlabel('1/V')
                ax.set_title(title)
                if metric == 'winrate':
                    ax.set_ylabel('Paired win rate, 50/50 average (%)')
                    ax.grid(axis='y', alpha=.15)
                else:
                    ax.set_ylabel(('Recall@5' if modality == 'text' else 'Recall@20')
                                  + ' (%)\n−log₁₀(1−recall) scale')
                    low, high = ax.get_ylim()
                    percentages = 100 * (1 - 10 ** -np.array([low, high]))
                    ticks = MaxNLocator(nbins=10, min_n_ticks=8).tick_values(*percentages)
                    ticks = ticks[(ticks >= 0) & (ticks < 100)]
                    positions = -np.log10(1 - ticks / 100)
                    selected = (positions >= low) & (positions <= high)
                    ax.set_yticks(positions[selected], [f'{x:g}' for x in ticks[selected]])
                    ax.set_ylim(low, high)
                limits = ax.get_ylim()
                for alpha, color in zip(alphas, colors):
                    points = extension[extension['alpha'] == alpha].copy()
                    points['inverse_V'] = 1 / points['V']
                    points = points[abs(points['inverse_V']) <= limit]
                    ax.plot(points['inverse_V'], transform(points[metric]), linestyle='none', marker='o',
                            markerfacecolor='none', markeredgecolor=color, markeredgewidth=1.2,
                            markersize=6, zorder=4)
                    if len(extension_seeds) > 1 and not points.empty:
                        values = transform(points[metric])
                        errors = np.vstack((values - transform(points[metric + '_lower']),
                                            transform(points[metric + '_upper']) - values))
                        ax.errorbar(points['inverse_V'], values, yerr=errors, fmt='none',
                                    ecolor=color, alpha=.45, linewidth=.8, capsize=2)
                ax.set_ylim(limits)
        title = 'Text' if modality == 'text' else 'Images'
        seed_label = f'mean of {len(seeds)} seeds' if len(seeds) > 1 else f'seed {seeds[0]}'
        if overlay_work is not None:
            seed_label += f'; empty circles: seed {overlay_seeds[0]}'
        fig.suptitle(f'{title} — paper 50/50 test corpus · s=20 · bf16 · {seed_label}', y=.985, fontsize=15)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .95), ncol=4, frameon=False)
        fig.text(.5, .047, 'Recall uses the unchanged paper mixed corpus and relevance labels. '
                 'Win rate averages GOLD and baseline pairs on the common strictly negative subset.',
                 ha='center', fontsize=9)
        uncertainty = ('Shading: 95% t confidence intervals across seeds.' if len(seeds) > 1 else
                       'One seed; no across-seed confidence interval.')
        circle_label = (' Empty circles: new near-zero points, '
                        + (f'mean of {len(extension_seeds)} seeds.' if len(extension_seeds) > 1 else
                           f'seed {extension_seeds[0]}.')) if not extension.empty else ''
        fig.text(.5, .025, uncertainty + circle_label, ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .075, 1, .86))
        for extension in ('png', 'pdf'):
            fig.savefig(work / f'{modality}_inverse_V.{extension}', dpi=180)
        plt.close(fig)
        print(f'Plotted {modality}: {work / (modality + "_inverse_V.png")}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('logs/retrain/v12-s20-bf16/paper_mixed_eval'))
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument('--overlay-work', type=Path)
    parser.add_argument('--overlay-seeds', nargs='+', type=int, default=[42])
    args = parser.parse_args()
    while args.wait and not (args.work / 'complete.json').is_file():
        state = args.work / 'status.json'
        if state.is_file() and json.loads(state.read_text())['phase'] == 'failed':
            raise ValueError('Mixed-corpus evaluation failed; inspect worker logs')
        time.sleep(30)
    plot(args.work, tuple(args.seeds), args.overlay_work, tuple(args.overlay_seeds))


if __name__ == '__main__':
    main()
