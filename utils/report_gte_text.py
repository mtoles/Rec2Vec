"""Report held-out GTE comparisons and the validation sweep."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import t

from utils.run_gte_text import aggregate, run_queue
from utils.train_multiconir import digest, write_json


def common_test(work, execution):
    selected = json.loads((work / 'selected.json').read_text())
    existing = json.loads((work / 'test_selection_frozen.json').read_text())['configs']
    baseline = next(row for row in json.loads((work / 'validation_summary.json').read_text())
                    if row['condition'] == 'gold')
    candidates = selected['common_improvements']
    if not candidates:
        return existing
    def key(row):
        deltas = [row[metric] - baseline[metric] for metric in ('precision_at_1', 'triple_complete')]
        return min(deltas), sum(deltas), -row['alpha'], abs(row['V']), -row['V']
    winner = max(candidates, key=key)
    rows = json.loads((work / 'validation_results.json').read_text())
    extra = [row['config'] for row in rows if row['condition'] == 'gold_reweighted' and
             (row['alpha'], row['V']) == (winner['alpha'], winner['V']) and row['config'] not in existing]
    write_json(work / 'common_test_selection_frozen.json', {'winner': winner, 'configs': extra,
               'policy_sha256': digest(work / 'common_selection_policy.json'),
               'selection_sha256': digest(work / 'selected.json'), 'test_sha256': digest(execution['test'])})
    run_queue(extra, list(range(8)), work, execution, ('--test-plan', execution['test']))
    return existing + extra


def export_csv(path, rows):
    with path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def untrained_test(work, execution):
    from sentence_transformers import SentenceTransformer
    import torch
    from utils.gte_text import evaluate
    path = work / 'untrained_test.json'
    if path.exists():
        return
    config = json.loads(Path(execution['configs'][0]).read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SentenceTransformer(config['model']['model'], revision=config['model']['revision'],
                                local_files_only=True, device='cuda:0',
                                model_kwargs={'attn_implementation': 'sdpa'})
    result = evaluate(model, execution['test'], config)
    result['model'] = config['model']
    result['plan_sha256'] = digest(execution['test'])
    write_json(path, result)
    del model
    torch.cuda.empty_cache()


def audit_training(work, execution):
    outputs = Path(json.loads(Path(execution['configs'][0]).read_text())['output']).parent
    records_count = 0
    runs = []
    for marker in sorted(outputs.glob('*/complete.json')):
        output = marker.parent
        config = json.loads((output / 'config.json').read_text())
        complete = json.loads(marker.read_text())
        if complete['config_sha256'] != digest(output / 'config.json'):
            raise ValueError('Saved configuration hash differs')
        rows = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        if [row['train/step'] for row in rows] != list(range(1, 274)):
            raise ValueError(f'Incomplete training history: {output}')
        if sum(row['train/queries'] for row in rows) != 34890 or rows[-1]['train/epoch'] != 1:
            raise ValueError(f'Training exposure differs: {output}')
        for row in rows:
            loss, ordinary = row['train/loss'], row['train/infonce_loss']
            if not all(math.isfinite(row[key]) for key in row):
                raise ValueError('Nonfinite training diagnostic')
            if config['alpha'] == 0 and not math.isclose(loss, ordinary, abs_tol=1e-7):
                raise ValueError('Vanilla loss differs from ordinary InfoNCE')
            if config['alpha'] > 0 and ((config['V'] > 0 and loss < ordinary - 1e-6) or
                                        (config['V'] < 0 and loss > ordinary + 1e-6)):
                raise ValueError('Signed loss has the wrong monotonicity')
        records_count += len(rows)
        runs.append(output.name)
    write_json(work / 'training_audit.json', {'runs': len(runs), 'optimizer_step_records': records_count,
               'all_finite': True, 'all_rows_used_once': True, 'signed_loss_monotonicity': True,
               'vanilla_equals_infonce': True})


def comparisons(records, selected):
    indexed = {(row['condition'], row['alpha'], row['V'], row['seed']): row for row in records}
    definitions = [('mining_precision', ('gold', 0, 1), ('bm25', 0, 1), 'precision_at_1'),
                   ('mining_ordering', ('gold', 0, 1), ('bm25', 0, 1), 'triple_complete')]
    for metric in ('precision_at_1', 'triple_complete'):
        winner = selected['gold'][metric]
        definitions.append(('reweighting_' + metric,
                            ('gold_reweighted', winner['alpha'], winner['V']), ('gold', 0, 1), metric))
        nv = selected['nv'][metric]['condition']
        definitions.extend([
            ('mining_vs_nv_' + metric, ('gold', 0, 1), (nv, 0, 1), metric),
            ('reweighting_vs_nv_' + metric, ('gold_reweighted', winner['alpha'], winner['V']),
             (nv, 0, 1), metric),
            ('reweighting_vs_bm25_' + metric, ('gold_reweighted', winner['alpha'], winner['V']),
             ('bm25', 0, 1), metric)])
    reports = []
    for name, method, baseline, metric in definitions:
        deltas = np.array([indexed[(*method, seed)][metric] - indexed[(*baseline, seed)][metric]
                           for seed in (42, 43, 44)])
        mean, std = deltas.mean(), deltas.std(ddof=1)
        half = t.ppf(.975, 2) * std / np.sqrt(3)
        reports.append({'claim': name, 'metric': metric, 'method': list(method), 'baseline': list(baseline),
                        'paired_delta_pp': float(mean * 100), 'paired_std_pp': float(std * 100),
                        'paired_95pct_t_interval_pp': [float((mean - half) * 100), float((mean + half) * 100)],
                        'seeds_improving': int(np.sum(deltas > 0)), 'seed_deltas_pp': list(deltas * 100)})
    return reports


def heatmap(work, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    graded = [row for row in summary if row['condition'] == 'gold_reweighted']
    baseline = next(row for row in summary if row['condition'] == 'gold')
    alphas = sorted({row['alpha'] for row in graded})
    values = sorted({row['V'] for row in graded}, key=lambda value: 1 / value)
    panels = [('precision_at_1', 'Full-corpus precision@1'), ('triple_complete', 'Complete triple ordering'),
              ('recall_at_5', 'Recall@5'), ('relevance_monotonicity', 'Relevance monotonicity')]
    fig, axes = plt.subplots(2, 2, figsize=(20, 10), constrained_layout=True)
    lookup = {(row['alpha'], row['V']): row for row in graded}
    for ax, (metric, title) in zip(axes.flat, panels):
        matrix = np.array([[100 * (lookup[(alpha, value)][metric] - baseline[metric])
                            for value in values] for alpha in alphas])
        limit = max(float(np.percentile(np.abs(matrix), 90)), .1)
        plotted = ax.imshow(matrix, cmap='RdBu', norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                            aspect='auto')
        for row, alpha in enumerate(alphas):
            for col, value in enumerate(values):
                ax.text(col, row, f'{matrix[row, col]:+.2f}', ha='center', va='center', fontsize=8,
                        color='white' if abs(matrix[row, col]) > .65 * limit else 'black')
        ax.set_xticks(range(len(values)), [f'{1 / value:g}' for value in values])
        ax.set_yticks(range(len(alphas)), [f'{alpha:g}' for alpha in alphas])
        ax.set_xlabel('1/V')
        ax.set_ylabel('α')
        ax.set_title(f'{title}; GOLD vanilla = {100 * baseline[metric]:.2f}%')
        fig.colorbar(plotted, ax=ax, label='Change (percentage points)', extend='both')
    fig.suptitle('GTE-base ESCI validation: mean of seeds 42, 43, 44\n'
                 'Blue = improvement; red = regression; colors clipped at 90th percentile; labels show full values')
    figures = work / 'figures'
    figures.mkdir(exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(figures / f'alpha_V_heatmap_3seeds.{suffix}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    complete = json.loads((work / 'complete.json').read_text())
    execution = json.loads((work / 'execution.json').read_text())
    audit_training(work, execution)
    selected = common_test(work, execution)
    untrained_test(work, execution)
    archive = work / 'old' / 'before-common-test-coverage'
    if not archive.exists():
        archive.mkdir(parents=True)
        for name in ('test_results.json', 'test_summary.json'):
            shutil.copy2(work / name, archive / name)
    records, summary = aggregate(selected, work, 'test')
    validation = json.loads((work / 'validation_summary.json').read_text())
    export_csv(work / 'test_results.csv', records)
    export_csv(work / 'test_summary.csv', summary)
    export_csv(work / 'validation_summary.csv', validation)
    claims = comparisons(records, json.loads((work / 'selected.json').read_text()))
    write_json(work / 'claims_test.json', {'claims': claims, 'selection_split': 'validation',
               'interval_policy': '95% t intervals for paired differences across three training seeds; '
                                  'does not account for hyperparameter selection or query sampling'})
    heatmap(work, validation)
    write_json(work / 'complete.json', {**complete, 'tested': len(selected), 'report_complete': True})
    write_json(work / 'status.json', {'status': 'complete', 'trained': complete['trained'],
                                     'tested': len(selected), 'report_complete': True})
    print(json.dumps({'test_summary': summary, 'claims': claims}), flush=True)


if __name__ == '__main__':
    main()
