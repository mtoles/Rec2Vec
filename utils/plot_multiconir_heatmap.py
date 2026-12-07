"""Plot MultiConIR validation changes from vanilla InfoNCE on the alpha/1-V grid."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

METRICS = {
    'complete_ordering': 'Complete ordering (all 11 documents)',
    'precision_at_1': 'Precision@1',
    'recall_at_5': 'Recall@5',
    'adjacent_win_rate': 'Relevance monotonicity (adjacent-pair win rate)',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_edges(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.any(values <= 0) or np.any(np.diff(values) <= 0):
        raise ValueError('Expected strictly increasing positive grid values')
    centers = np.log(values)
    middle = (centers[:-1] + centers[1:]) / 2
    return np.exp(np.concatenate(([2 * centers[0] - middle[0]], middle,
                                  [2 * centers[-1] - middle[-1]])))


def collect(work, reference_work=None):
    plan = json.loads((work / 'plan.json').read_text())
    filenames = list(plan['configs'])
    expected_seeds = {42}
    if reference_work is not None:
        reference = json.loads((reference_work / 'plan.json').read_text())
        if (plan['reference_plan_sha256'] != digest(reference_work / 'plan.json')
                or plan['dataset_sha256'] != reference['dataset_sha256']):
            raise ValueError('Repeat and reference datasets or provenance differ')
        filenames.extend(reference['configs'])
        expected_seeds.update(plan['seeds'])
    records, hashes = [], {}
    for filename in filenames:
        config_path = Path(filename)
        config = json.loads(config_path.read_text())
        output = Path(config['output'])
        saved_config = output / 'config.json'
        result_path = output / 'complete.json'
        result = json.loads(result_path.read_text())
        if (json.loads(saved_config.read_text()) != config
                or digest(saved_config) != result['config_sha256']):
            raise ValueError(f'Configuration mismatch: {output}')
        records.append({'alpha': config['alpha'], 'V': config['V'], 'seed': config['seed'],
                        'model': config['model_name'], 'epochs': config['epochs'],
                        'run': output.name, **result['validation']})
        hashes[str(result_path)] = digest(result_path)
    frame = pd.DataFrame(records)
    if (len(frame) != 85 * len(expected_seeds) or set(frame['seed']) != expected_seeds
            or set(frame['epochs']) != {1} or frame.duplicated(['alpha', 'V', 'seed']).any()):
        raise ValueError('Expected a complete one-epoch grid for every requested seed')
    if set(frame['model']) != {'Alibaba-NLP/gte-base-en-v1.5'}:
        raise ValueError('Unexpected encoder in the sweep')
    baseline = frame[frame['alpha'] == 0]
    graded = frame[frame['alpha'] > 0].copy()
    if len(baseline) != len(expected_seeds) or baseline['seed'].duplicated().any():
        raise ValueError('Expected one baseline per seed')
    for _, cell in frame.groupby(['alpha', 'V']):
        if set(cell['seed']) != expected_seeds:
            raise ValueError('Missing seed for a heatmap setting')
    if not np.isfinite(frame[list(METRICS)].to_numpy()).all():
        raise ValueError('Non-finite heatmap metric')
    baselines = baseline.set_index('seed')
    graded['inverse_V'] = 1 / graded['V']
    for metric in METRICS:
        graded[metric + '_delta_pp'] = 100 * (
            graded[metric].to_numpy() - baselines.loc[graded['seed'], metric].to_numpy())
    if len(expected_seeds) == 1:
        baseline = baseline.iloc[0]
    else:
        columns = [*METRICS, *[metric + '_delta_pp' for metric in METRICS]]
        groups = graded.groupby(['alpha', 'V'], sort=True)
        means = groups[columns].mean()
        deviations = groups[columns].std(ddof=1).rename(columns={
            **{metric: metric + '_std' for metric in METRICS},
            **{metric + '_delta_pp': metric + '_delta_std_pp' for metric in METRICS}})
        graded = means.join(deviations).reset_index()
        graded['inverse_V'] = 1 / graded['V']
        graded['seeds'] = len(expected_seeds)
        baseline = baselines[list(METRICS)].mean()
    graded.attrs['seeds'] = sorted(expected_seeds)
    graded.attrs['baseline_std'] = {metric: float(baselines[metric].std(ddof=1))
                                     if len(expected_seeds) > 1 else 0.0 for metric in METRICS}
    return graded, baseline, hashes


def plot(work, output, reference_work=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FixedLocator, FuncFormatter

    frame, baseline, hashes = collect(work, reference_work)
    seeds = frame.attrs['seeds']
    alphas = sorted(frame['alpha'].unique())
    inverse_magnitudes = np.sort(1 / frame['V'].abs().unique())
    x_edges, y_edges = log_edges(inverse_magnitudes), log_edges(alphas)
    x_edges[0] = 0
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(16, 14), layout='constrained')
    limits = {}
    for ax, (metric, title) in zip(axes, METRICS.items()):
        column = metric + '_delta_pp'
        limit = max(float(frame[column].abs().quantile(.9)), .01)
        limits[metric] = limit
        norm = Normalize(vmin=-limit, vmax=limit, clip=True)
        for sign in (-1, 1):
            centers = np.sort(sign * inverse_magnitudes)
            edges = x_edges if sign > 0 else -x_edges[::-1]
            selected = frame[np.sign(frame['V']) == sign]
            grid = selected.pivot(index='alpha', columns='inverse_V', values=column).reindex(index=alphas, columns=centers)
            if grid.isna().any().any():
                raise ValueError(f'Incomplete heatmap grid: {metric}')
            values = grid.to_numpy()
            mesh = ax.pcolormesh(edges, y_edges, values, cmap='RdBu', norm=norm,
                                 edgecolors='white', linewidth=.7, shading='flat')
            for i, alpha in enumerate(alphas):
                for j, inverse_value in enumerate(centers):
                    value = values[i, j]
                    label = '+0.00' if abs(value) < .005 else f'{value:+.2f}'
                    ax.text(inverse_value, alpha, label, ha='center', va='center', fontsize=8,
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
        ax.set_title(f'{title} · baseline {100 * baseline[metric]:.2f}%')
        ax.text(.24, 1.02, 'Negative V', transform=ax.transAxes, ha='center', fontsize=9)
        ax.text(.76, 1.02, 'Positive V', transform=ax.transAxes, ha='center', fontsize=9)
        colorbar = fig.colorbar(mesh, ax=ax, fraction=.025, pad=.02, extend='both')
        colorbar.set_label('Change vs InfoNCE (pp)')
    seed_label = f'seed {seeds[0]}' if len(seeds) == 1 else f'mean of {len(seeds)} seeds'
    fig.suptitle(f'MultiConIR — α × 1/V · GTE-base · one epoch · validation · {seed_label}', fontsize=16)
    uncertainty = ('One seed; no uncertainty estimate.' if len(seeds) == 1 else
                   'Seeds ' + ', '.join(map(str, seeds)) + '; sample standard deviations are in the CSV.')
    fig.supxlabel('Blue: improvement; red: regression. Colors saturate at the 90th percentile of absolute changes per metric; labels show full changes.\n'
                  'All 84 reweighted configurations shown, including α=8. The center divider is 1/V=0, which was not evaluated. ' + uncertainty, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = [output.with_suffix(suffix) for suffix in ('.png', '.pdf', '.csv', '.json')
                if output.with_suffix(suffix).exists()]
    if existing:
        archive = output.parent / 'old' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive.mkdir(parents=True)
        for path in existing:
            shutil.move(str(path), archive / path.name)
    frame.to_csv(output.with_suffix('.csv'), index=False)
    provenance = {'work': str(work.resolve()), 'plan_sha256': digest(work / 'plan.json'),
                  'result_sha256': hashes, 'implementation_sha256': digest(__file__),
                  'baseline': {metric: float(baseline[metric]) for metric in METRICS},
                  'baseline_std': frame.attrs['baseline_std'],
                  'metrics': METRICS, 'alphas': alphas, 'V_values': sorted(frame['V'].unique()),
                  'color_clip_percentile': 90, 'color_limits_pp': limits,
                  'split': 'validation', 'seeds': seeds, 'epochs': 1}
    if reference_work is not None:
        provenance['reference_plan_sha256'] = digest(reference_work / 'plan.json')
    output.with_suffix('.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for suffix in ('.png', '.pdf'):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=180)
        print(path.resolve(), flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('logs/retrain/multiconir-gte-base-1epoch-20261201'))
    parser.add_argument('--output', type=Path, default=Path('tmp/multiconir_metrics_alpha_V_heatmap'))
    parser.add_argument('--reference-work', type=Path)
    args = parser.parse_args()
    plot(args.work, args.output, args.reference_work)


if __name__ == '__main__':
    main()
