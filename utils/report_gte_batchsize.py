"""Validate and render completed matched ESCI batch-size experiments."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from utils.train_multiconir import digest, write_json

LABELS = {'paired_win_rate': 'Hard-negative win rate', 'precision_at_1': 'P@1',
          'recall_at_5': 'Recall@5', 'recall_at_25': 'Recall@25',
          'triple_complete': 'Complete triple ordering',
          'relevance_monotonicity': 'Legacy adjacency (includes easy)',
          'ndcg_binary': 'Binary NDCG@all', 'ndcg_graded': 'Graded NDCG@all'}


def read(path):
    return json.loads(Path(path).read_text())


def publish(work):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plan = read(work / 'plan.json')
    audit = []
    diagnostics = []
    for path in plan['jobs']:
        config = read(path)
        output = Path(config['output'])
        complete = read(output / 'complete.json')
        if digest(output / 'config.json') != complete['config_sha256'] or read(output / 'config.json') != config:
            raise ValueError('Completed model configuration differs')
        history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        if ([r['train/step'] for r in history] != list(range(1, 274)) or
                sum(r['train/queries'] for r in history) != 34890 or
                sum(r['train/measured_hard_rows'] for r in history) != 17445):
            raise ValueError('Training budget or measured-negative exposure differs')
        for record in history:
            if not all(np.isfinite(v) for v in record.values()):
                raise ValueError('Nonfinite training record')
            if config['alpha'] == 0 and abs(record['train/loss'] - record['train/infonce_loss']) > 1e-7:
                raise ValueError('Baseline loss is not vanilla InfoNCE')
            if config['alpha'] > 0 and record['train/loss'] < record['train/infonce_loss'] - 1e-6:
                raise ValueError('Positive-V correction has wrong sign')
        for interval, values in [('first_10', history[:10]), ('last_10', history[-10:])]:
            measured = sum(r['train/measured_hard_rows'] for r in values)
            diagnostics.append({'batch_size': config['microbatch'], 'condition': config['condition'],
                'seed': config['seed'], 'interval': interval,
                'ordinary_hard_probability': sum(r['train/ordinary_hard_probability'] * r['train/measured_hard_rows'] for r in values) / measured,
                'reweighted_hard_probability': sum(r['train/reweighted_hard_probability'] * r['train/measured_hard_rows'] for r in values) / measured,
                'mean_loss': float(np.mean([r['train/loss'] for r in values]))})
        audit.append({'name': config['name'], 'steps': len(history), 'queries': 34890,
                      'hard_rows': 17445, 'config_sha256': complete['config_sha256'],
                      'peak_reserved_gib': complete['training']['peak_reserved_gib']})
    pd.DataFrame(diagnostics).to_csv(work / 'hard_negative_probability.csv', index=False)
    write_json(work / 'training_audit.json', audit)
    comparisons = pd.DataFrame(read(work / 'comparison.json'))
    comparisons.to_csv(work / 'comparison.csv', index=False)
    wide = comparisons.pivot(index='batch_size', columns='metric', values='delta_pp').sort_index(ascending=False)
    wide = wide.rename(columns={metric: 'Δ ' + label + ' (pp)' for metric, label in LABELS.items()})
    wide.to_csv(work / 'all_metric_deltas.csv')
    primary = comparisons[comparisons['metric'] == 'paired_win_rate'].sort_values('batch_size')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for column, label in [('baseline_test', 'Vanilla InfoNCE on GOLD mining'),
                          ('reweighted_test', 'GOLD reweighting: α=4, V=5')]:
        axes[0].plot(primary['batch_size'], 100 * primary[column], marker='o', label=label)
    deltas = primary['delta_pp'].to_numpy()
    intervals = np.array(primary['paired_seed_ci95_pp'].tolist())
    axes[1].errorbar(primary['batch_size'], deltas, yerr=np.array([deltas - intervals[:, 0], intervals[:, 1] - deltas]),
                     marker='o', capsize=4)
    axes[1].axhline(0, color='black', linewidth=1)
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ['1', '2', '4', '8', '16', '32'])
        ax.set_xlabel('Queries per microbatch')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Test hard-negative win rate (%)')
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Reweighted − baseline (percentage points)')
    axes[1].set_title('Mean paired delta; 95% interval across 3 seeds')
    fig.suptitle('ESCI: one epoch; matched update groups; effective batch 128')
    for suffix in ['png', 'pdf']:
        fig.savefig(work / ('win_rate_vs_batchsize.' + suffix), dpi=180)
    plt.close(fig)
    table = primary[['batch_size', 'baseline_test', 'reweighted_test', 'delta_pp', 'seeds_improved',
                     'p_one_sided', 'p_primary_holm']].copy()
    table[['baseline_test', 'reweighted_test']] *= 100
    table = table.sort_values('batch_size', ascending=False).rename(columns={
        'batch_size': 'Microbatch', 'baseline_test': 'Vanilla test (%)', 'reweighted_test': 'Reweighted test (%)',
        'delta_pp': 'Δ win rate (pp)', 'seeds_improved': 'Seeds improved',
        'p_one_sided': 'One-sided p', 'p_primary_holm': 'Primary Holm-adjusted p'})
    formatted = table.style.hide(axis='index').format(precision=4)
    formatted = formatted.format({'Microbatch': '{:.0f}', 'Δ win rate (pp)': '{:+.3f}', 'Seeds improved': '{:.0f}/3'})
    formatted = formatted.set_properties(subset=['Δ win rate (pp)'], **{'font-weight': 'bold'})
    html = '<html><head><meta charset="utf-8"><title>ESCI batch size experiment</title></head><body>'
    html += '<h1>ESCI batch-size ablation</h1><p>Fixed α=4, V=5; three seeds; one epoch; effective batch 128. '
    html += 'Positive deltas favor reweighting. Size-32 checkpoints and test metrics are reused. '
    html += 'Paired t-tests assume independent normal seed differences; three seeds cannot validate that assumption. '
    html += 'Primary p-values use Holm correction across all six batch sizes. Secondary metrics are exploratory.</p>'
    html += formatted.to_html() + '<h2>Secondary test deltas (pp)</h2>' + wide.round(3).to_html()
    html += '<img src="win_rate_vs_batchsize.png" style="max-width:100%"></body></html>'
    (work / 'results.html').write_text(html)
    write_json(work / 'report_complete.json', {'new_runs_checked': len(audit), 'seeds': plan['seeds'],
               'primary': 'paired_win_rate', 'reference_results_unchanged': True,
               'report': str(work / 'results.html')})
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    while not (work / 'complete.json').exists():
        if (work / 'failures.json').exists():
            raise RuntimeError('Training failed; inspect failures.json')
        time.sleep(15)
    publish(work)


if __name__ == '__main__':
    main()
