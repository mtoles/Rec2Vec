"""Append validation-selected standard-loss baselines to the full benchmark report."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'cosent': 'CoSENT (binary)', 'mse-mined': 'MSE (binary, R@5-selected margin)',
         'siglip-mined': 'SigLIP (binary)', 'cosent-graded': 'CoSENT (graded)',
         'ours-mse-batched': 'MSE (graded, R@5-selected)', 'siglip-v3': 'SigLIP (graded, R@5-selected)'}
METRICS = ('precision_at_1', 'recall_at_5', 'recall_at_10', 'adjacent_win_rate', 'complete_ordering', 'ndcg_at_11')


def read(path):
    return json.loads(Path(path).read_text())


def report(work):
    plan = read(work / 'plan.json')
    selected = read(work / 'selection_before_test.json')
    for path, expected in plan['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen standard-loss experiment changed: {path}')
    audits = []
    for path in plan['initial_configs'] + [p for row in selected.values() for p in row['configs'][1:]]:
        config = read(path)
        output = Path(config['output'])
        complete = read(output / 'complete.json')
        if complete['config_sha256'] != digest(output / 'config.json') or read(output / 'config.json') != config:
            raise ValueError('Model provenance mismatch')
        history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        if [r['train/step'] for r in history] != list(range(1, 347)):
            raise ValueError('Incomplete optimizer-step history')
        if not all(math.isfinite(v) for r in history for v in r.values()):
            raise ValueError('Nonfinite standard-loss training diagnostic')
        baseline = Path(config['baseline_reference'])
        previous = json.loads((baseline / 'training.jsonl').read_text().splitlines()[0])
        if history[0]['train/infonce_loss'] != previous['train/infonce_loss']:
            raise ValueError('Initial forward differs from matched baseline')
        initial = read(output / 'untrained_validation.json')['metrics']
        if any(initial[key] != value for key, value in read(baseline / 'untrained_validation.json')['metrics'].items()):
            raise ValueError('Initial validation model differs from baseline')
        state = read(output / 'loss_state.json')
        extra = state['optimized_parameters'] - state['encoder_parameters']
        if extra != (2 if config['loss_style'].startswith('siglip') else 0):
            raise ValueError('Loss parameters missing from the optimizer')
        if config['loss_style'].startswith('siglip') and (
                state['train/siglip_scale'] == history[0]['train/siglip_scale']
                or state['train/siglip_bias'] == history[0]['train/siglip_bias']):
            raise ValueError('SigLIP head did not update')
        audits.append({'name': config['name'], 'steps': len(history), 'initial_forward_matches': True,
                       'first_10_loss': float(np.mean([r['train/loss'] for r in history[:10]])),
                       'last_10_loss': float(np.mean([r['train/loss'] for r in history[-10:]])),
                       'extra_optimized_parameters': extra})
    rows = read(plan['reference_comparison'])
    records = []
    for style, choice in selected.items():
        tests = []
        for path in choice['configs']:
            config = read(path)
            output = Path(config['output'])
            test = read(output / 'test.json')
            if (test['config_sha256'] != digest(path)
                    or test['checkpoint_sha256'] != digest(output / 'final/model.safetensors')):
                raise ValueError('Test checkpoint provenance mismatch')
            tests.append(test['metrics'])
            records.append({'style': style, 'seed': config['seed'], 'loss_V': config['loss_V'],
                            'easy_distance': config['easy_distance'], **test['metrics']})
        if len(tests) != 3:
            raise ValueError('Incomplete selected three-seed baseline')
        rows.append({'benchmark': 'multiconir', 'method': NAMES[style],
                     **{metric: 100 * float(np.mean([row[metric] for row in tests])) for metric in METRICS}})
    write_json(work / 'training_audit.json', audits)
    write_json(work / 'test_results.json', records)
    write_json(work / 'all_methods.json', rows)
    metrics_by_dataset = {'multiconir': METRICS, 'esci': ('precision_at_1', 'recall_at_5', 'recall_at_10',
                          'paired_win_rate', 'triple_complete', 'ndcg_binary', 'ndcg_graded')}
    for benchmark, metrics in metrics_by_dataset.items():
        selected_rows = [{key: row[key] for key in ('benchmark', 'method', *metrics)} for row in rows if row['benchmark'] == benchmark]
        with (work / f'{benchmark}_all_methods.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=['benchmark', 'method', *metrics])
            writer.writeheader()
            writer.writerows(selected_rows)
    coverage = read(plan['reference_coverage'])
    coverage.extend({'comparison': NAMES[style] + ' on the graded training pool',
                     'ESCI': 'S: outside this MultiConIR-only request', 'MultiConIR': 'Done'} for style in plan['styles'])
    write_json(work / 'coverage.json', coverage)
    write_json(work / 'report_provenance.json', {'reference_sha256': digest(plan['reference_comparison']),
        'plan_sha256': digest(work / 'plan.json'), 'report_sha256': digest(__file__),
        'selection': 'Existing strategy: seed-42 validation R@5, first declared grid cell on ties; repeat only the selected setting with seeds 43 and 44',
        'equivalent_cells': 'Identical clipped targets reuse the same run; all declared grid cells remain in validation_sweep.json',
        'warning': 'Review the new baseline results before retaining the existing outline claims.'})
    print(json.dumps([r for r in rows if r['method'] in NAMES.values()], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/multiconir-standard-losses-20261222')
    args = parser.parse_args()
    report(args.work.resolve())


if __name__ == '__main__':
    main()
