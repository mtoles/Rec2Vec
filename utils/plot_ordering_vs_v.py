"""Plot the original trained-model metrics against grading scale, without hybrids."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from utils.evaluate_hybrid_ordering import candidate_scores, ordering_metrics
from utils.paired_test import digest, save


METRICS = ('triple_complete', 'winrate', 'recall')
LABELS = dict(triple_complete='Triple complete-order accuracy (%)',
              winrate='Pairwise Precision@1 (%)', recall='Recall@25 (%)')


def collect(work):
    frozen_path = work / 'ordering/manifest.json'
    frozen = json.loads(frozen_path.read_text())
    manifest = json.loads((work / 'manifest.json').read_text())
    if frozen['parent_manifest_sha256'] != digest(work / 'manifest.json'):
        raise ValueError('Ordering evaluation refers to a different experiment')
    parent = work / 'recall_at_25'
    endpoint_path = parent / 'score_averaging/summary.csv'
    ordering_path = work / 'ordering/score_averaging/summary.csv'
    endpoint = pd.read_csv(endpoint_path)
    ordering = pd.read_csv(ordering_path)
    endpoint = endpoint[(endpoint['w'] == 1) & (endpoint['alpha'] != 8)]
    ordering = ordering[(ordering['w'] == 1) & (ordering['alpha'] != 8)]
    keys = ['alpha', 'V']
    columns = ['triple_complete', 'triple_complete_lower', 'triple_complete_upper']
    summary = endpoint.merge(ordering[keys + columns], on=keys, validate='one_to_one')
    if len(summary) != 100 or not (summary['seeds'] == 5).all():
        raise ValueError('Expected 100 trained settings, each with five seeds')
    summary = summary.drop(columns='w')
    references = pd.read_csv(parent / 'reference_results.csv')
    source = json.loads((Path(manifest['source']) / 'manifest.json').read_text())
    ids, strict = np.array(frozen['candidate_ids']), np.array(frozen['strict'])
    rows = []
    for spec in source['models']:
        if spec['modality'] != manifest['modality'] or spec['alpha'] != 0:
            continue
        path = work / 'control_full_scores' / f"{spec['key']}.npy"
        metadata = json.loads(path.with_suffix('.json').read_text())
        if metadata != dict(parent_manifest_sha256=digest(work / 'manifest.json'), spec=spec):
            raise ValueError('Stale reference score cache')
        values = ordering_metrics(candidate_scores(path, ids), strict)
        rows.append(dict(negs=spec['negs'], seed=spec['seed'], triple_complete=values['triple_complete']))
    references = references.merge(pd.DataFrame(rows), on=['negs', 'seed'], validate='one_to_one')
    if len(references) != 10:
        raise ValueError('Expected two controls with five seeds each')
    controls = references.groupby('negs')[list(METRICS)].mean()
    return summary, controls, dict(endpoint_summary_sha256=digest(endpoint_path),
        ordering_summary_sha256=digest(ordering_path), ordering_manifest_sha256=digest(frozen_path),
        reference_results_sha256=digest(parent / 'reference_results.csv'))


def plot(work, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    summary, controls, provenance = collect(work)
    modality = json.loads((work / 'manifest.json').read_text())['modality']
    name = 'Text' if modality == 'text' else 'Images'
    baseline = 'baseline-bm25' if modality == 'text' else 'baseline'
    alphas = sorted(summary['alpha'].unique())
    magnitudes = sorted(summary['V'].abs().unique())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, len(alphas), figsize=(4.5 * len(alphas), 11), sharey='row')
    for row, metric in enumerate(METRICS):
        low = min(summary[metric + '_lower'].min(), controls[metric].min()) * 100
        high = max(summary[metric + '_upper'].max(), controls[metric].max()) * 100
        padding = max(.02, .04 * (high - low))
        for column, alpha in enumerate(alphas):
            ax = axes[row, column]
            for sign, color, style, label in ((1, '#64429a', '-', 'Positive V'),
                                               (-1, '#248b9a', '--', 'Negative V')):
                points = summary[(summary['alpha'] == alpha) & (np.sign(summary['V']) == sign)].copy()
                points['magnitude'] = points['V'].abs()
                points = points.sort_values('magnitude')
                ax.plot(points['magnitude'], 100 * points[metric], color=color, linestyle=style,
                        marker='o', markersize=3, linewidth=1.7, label=label)
                ax.fill_between(points['magnitude'], 100 * points[metric + '_lower'],
                                100 * points[metric + '_upper'], color=color, alpha=.12, linewidth=0)
            for control, style, label in ((baseline, ':', 'Baseline InfoNCE, 2B'),
                                          ('labeled', '-.', 'GOLD mining, no reweighting')):
                ax.axhline(100 * controls.loc[control, metric], color='red', linestyle=style,
                           linewidth=1.5, label=label)
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(FixedLocator(magnitudes))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
            ax.minorticks_off()
            ax.tick_params(axis='x', labelsize=8, rotation=45)
            ax.set_title(f'α={alpha:g}')
            ax.set_ylim(max(0, low - padding), min(100, high + padding))
            ax.set_xlabel('|V| (log scale)')
            if column == 0:
                ax.set_ylabel(LABELS[metric])
            ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f'{name} — original trained models · mean of five seeds', fontsize=16, y=.995)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .965), ncol=4, frameon=False)
    fig.text(.5, .012, 'Bands: 95% t confidence intervals across five seeds. '
             'Triples: positive > hard > original random easy; GOLD/baseline hard sources averaged 50/50.\n'
             'Random easy assumed less relevant; ties lose. Existing paper test corpus; α=8 omitted.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, .91))
    destination.mkdir(parents=True, exist_ok=True)
    stem = 'text' if modality == 'text' else 'image'
    for suffix in ('png', 'pdf', 'csv', 'json'):
        path = destination / f'{stem}_metrics_vs_V.{suffix}'
        if path.exists():
            archive = destination / 'old' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive.mkdir(parents=True)
            shutil.move(str(path), archive / path.name)
    summary.to_csv(destination / f'{stem}_metrics_vs_V.csv', index=False)
    save(destination / f'{stem}_metrics_vs_V.json', dict(**provenance, weights='Original trained endpoints only',
        alphas=alphas, metrics=list(METRICS), implementation_sha256=digest(Path(__file__))))
    for suffix in ('png', 'pdf'):
        path = destination / f'{stem}_metrics_vs_V.{suffix}'
        fig.savefig(path, dpi=180)
        print(path.resolve(), flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/hybrid/mined_vs_reweighted'))
    parser.add_argument('--output', type=Path, default=Path('logs/retrain/v12-s20-bf16/paper_mixed_eval/figures/recall_at_25'))
    args = parser.parse_args()
    for modality in ('text', 'multimodal'):
        plot(args.root / modality, args.output)


if __name__ == '__main__':
    main()
