"""Plot alpha and grading scale against changes from baseline InfoNCE."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import shutil

import numpy as np

from utils.paired_test import digest, save
from utils.plot_ordering_vs_v import METRICS, collect


TITLES = dict(triple_complete='Triple complete-order accuracy',
              winrate='Pairwise Precision@1', recall='Recall@25')


def log_edges(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.any(values <= 0) or np.any(np.diff(values) <= 0):
        raise ValueError('Expected strictly increasing positive grid values')
    centers = np.log(values)
    middle = (centers[:-1] + centers[1:]) / 2
    return np.exp(np.concatenate(([2 * centers[0] - middle[0]], middle,
                                  [2 * centers[-1] - middle[-1]])))


def plot(work, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FixedLocator, FuncFormatter

    summary, controls, provenance = collect(work)
    modality = json.loads((work / 'manifest.json').read_text())['modality']
    name = 'Text' if modality == 'text' else 'Images'
    baseline = 'baseline-bm25' if modality == 'text' else 'baseline'
    alphas = sorted(summary['alpha'].unique())
    magnitudes = sorted(summary['V'].abs().unique())
    summary['magnitude'] = summary['V'].abs()
    summary['sign'] = np.sign(summary['V']).astype(int)
    summary['inverse_V'] = 1 / summary['V']
    for metric in METRICS:
        summary[metric + '_delta_pp'] = 100 * (summary[metric] - controls.loc[baseline, metric])
    inverse_magnitudes = np.sort(1 / np.asarray(magnitudes))
    x_edges, y_edges = log_edges(inverse_magnitudes), log_edges(alphas)
    x_edges[0] = 0
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), layout='constrained')
    for row, metric in enumerate(METRICS):
        ax = axes[row]
        column_name = metric + '_delta_pp'
        limit = max(float(summary[column_name].abs().quantile(.9)), .01)
        norm = Normalize(vmin=-limit, vmax=limit, clip=True)
        for sign in (-1, 1):
            centers = np.sort(sign * inverse_magnitudes)
            edges = x_edges if sign > 0 else -x_edges[::-1]
            points = summary[summary['sign'] == sign]
            grid = points.pivot(index='alpha', columns='inverse_V', values=column_name).reindex(index=alphas, columns=centers)
            if grid.isna().any().any():
                raise ValueError('Incomplete heatmap grid')
            values = grid.to_numpy()
            mesh = ax.pcolormesh(edges, y_edges, values, cmap='RdBu', norm=norm,
                                 edgecolors='white', linewidth=.7, shading='flat')
            for i, alpha in enumerate(alphas):
                for j, inverse_value in enumerate(centers):
                    value = values[i, j]
                    text = '+0.00' if abs(value) < .005 else f'{value:+.2f}'
                    ax.text(inverse_value, alpha, text, ha='center', va='center', fontsize=8,
                            color='white' if abs(value) > .6 * limit else '#222222')
        ax.axvline(0, color='#222222', linewidth=2.5)
        ax.set_xscale('symlog', linthresh=float(inverse_magnitudes[0]), linscale=.12)
        ax.set_yscale('log', base=2)
        ticks = np.concatenate((-inverse_magnitudes[::-1], inverse_magnitudes))
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda value, position: str(Fraction(float(value)).limit_denominator(320))))
        ax.yaxis.set_major_locator(FixedLocator(alphas))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
        ax.minorticks_off()
        ax.tick_params(axis='x', labelsize=9, rotation=45)
        ax.set_xlim(-x_edges[-1], x_edges[-1])
        ax.set_xlabel('1/V (symmetric log scale)')
        ax.set_ylabel('α (log₂ scale)')
        ax.set_title(TITLES[metric])
        ax.text(.24, 1.02, 'Negative V', transform=ax.transAxes, ha='center', fontsize=9)
        ax.text(.76, 1.02, 'Positive V', transform=ax.transAxes, ha='center', fontsize=9)
        colorbar = fig.colorbar(mesh, ax=ax, fraction=.025, pad=.02, extend='both')
        colorbar.set_label('Change from baseline InfoNCE (percentage points)')
    fig.suptitle(f'{name} — α × 1/V · original trained models · mean of five seeds', fontsize=16)
    fig.supxlabel('Blue: improvement; red: regression. Colors saturate at the 90th percentile of absolute changes per metric. '
                  'Cell labels retain full mean changes.\n'
                  'The center divider marks 1/V=0; zero itself was not evaluated. '
                  'Triples assume random easy is less relevant; ties lose. α=8 omitted.', fontsize=10)
    destination.mkdir(parents=True, exist_ok=True)
    stem = 'text' if modality == 'text' else 'image'
    stem += '_metrics_alpha_V_heatmap'
    for suffix in ('png', 'pdf', 'csv', 'json'):
        path = destination / f'{stem}.{suffix}'
        if path.exists():
            archive = destination / 'old' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive.mkdir(parents=True)
            shutil.move(str(path), archive / path.name)
    summary.to_csv(destination / f'{stem}.csv', index=False)
    save(destination / f'{stem}.json', dict(**provenance, controls=controls.to_dict(orient='index'),
        alphas=alphas, metrics=list(METRICS), reference=baseline, x_axis='1/V', x_scale='symlog', color_clip_absolute_percentile=90, color='Mean percentage-point change from baseline InfoNCE',
        implementation_sha256=digest(Path(__file__))))
    for suffix in ('png', 'pdf'):
        path = destination / f'{stem}.{suffix}'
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
