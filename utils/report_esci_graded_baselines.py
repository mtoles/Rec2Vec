"""Report both benchmark suites and explicit reasons for skipped combinations."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from utils.report_critical_baselines import ESCI_METRICS, MULTI_METRICS
from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def coverage():
    done = 'Done'
    scope = 'S: omitted from the agreed minimal comparison; technically possible'
    labels = 'L: mined training negatives lack measured condition grades; graded variant skipped'
    return [
        {'comparison': 'InfoNCE + random negatives', 'ESCI': done, 'MultiConIR': scope},
        {'comparison': 'InfoNCE + BM25', 'ESCI': done, 'MultiConIR': 'Done: select seven of ten supplied negatives'},
        {'comparison': 'InfoNCE + NV-Retriever', 'ESCI': done, 'MultiConIR': scope},
        *[{'comparison': loss + ' on the native graded pool', 'ESCI': done, 'MultiConIR': done}
          for loss in ('InfoNCE', 'ListNet', 'LambdaLoss2++', 'Gienapp distributed', 'GOLD reweighting')],
        {'comparison': 'BM25 + ListNet', 'ESCI': labels, 'MultiConIR': scope},
        {'comparison': 'BM25 + LambdaLoss2++', 'ESCI': labels, 'MultiConIR': scope},
        {'comparison': 'BM25 + Gienapp', 'ESCI': scope, 'MultiConIR': scope},
        {'comparison': 'NV-Retriever + graded ListNet/LambdaLoss', 'ESCI': labels, 'MultiConIR': scope},
        {'comparison': 'NV-Retriever + Gienapp', 'ESCI': scope, 'MultiConIR': scope},
        {'comparison': 'RankNet on the native graded pool', 'ESCI': scope, 'MultiConIR': scope},
    ]


def report(work):
    plan = read(work / 'plan.json')
    for path, expected in plan['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen graded baseline changed: {path}')
    rows = read(plan['reference_comparison'])
    records, audits = [], []
    for job in plan['jobs']:
        config = read(job['config'])
        output = Path(config['output'])
        test, complete = read(output / 'test.json'), read(output / 'complete.json')
        if (test['config_sha256'] != digest(output / 'config.json')
                or complete['config_sha256'] != digest(output / 'config.json')
                or test['checkpoint_sha256'] != digest(output / 'final/model.safetensors')):
            raise ValueError(f'Checkpoint or configuration mismatch: {job["name"]}')
        original = read(Path(config['baseline_reference']) / 'config.json')
        keys = ('model', 'seed', 'alpha', 'V', 'batches', 'epochs', 'learning_rate', 'weight_decay', 'effective_batch')
        if any(config[k] != original[k] for k in keys):
            raise ValueError('Baseline training settings changed')
        for path, expected in config['input_hashes'].items():
            if digest(path) != expected:
                raise ValueError('Training or evaluation input changed')
        history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        if [r['train/step'] for r in history] != list(range(1, 274)):
            raise ValueError('Training budget changed')
        if not all(math.isfinite(v) for r in history for v in r.values()):
            raise ValueError('Nonfinite training diagnostic')
        first = json.loads((Path(config['baseline_reference']) / 'training.jsonl').read_text().splitlines()[0])
        if history[0]['train/infonce_loss'] != first['train/infonce_loss']:
            raise ValueError('Initial forward differs from baseline')
        audits.append({'name': job['name'], 'matched_settings': True, 'initial_forward_matches': True,
                       'finite_steps': 273, 'first_10_loss': float(np.mean([r['train/loss'] for r in history[:10]])),
                       'last_10_loss': float(np.mean([r['train/loss'] for r in history[-10:]]))})
        records.append({'method': job['method'], 'seed': config['seed'], **test['metrics']})
    for method, name in (('lambdaloss2pp', 'GOLD mining + LambdaLoss2++'), ('gienapp', 'GOLD mining + Gienapp distributed')):
        selected = [r for r in records if r['method'] == method]
        if len(selected) != 3 or {r['seed'] for r in selected} != {42, 43, 44}:
            raise ValueError('Incomplete seed set')
        rows.append({'benchmark': 'esci', 'method': name,
                     **{m: 100 * float(np.mean([r[m] for r in selected])) for m in ESCI_METRICS}})
    write_json(work / 'training_audit.json', audits)
    write_json(work / 'test_results.json', records)
    write_json(work / 'all_methods.json', rows)
    for benchmark, metrics in (('esci', ESCI_METRICS), ('multiconir', MULTI_METRICS)):
        selected = [r for r in rows if r['benchmark'] == benchmark]
        with (work / f'{benchmark}_all_methods.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=['benchmark', 'method', *metrics])
            writer.writeheader()
            writer.writerows(selected)
    skipped = coverage()
    write_json(work / 'coverage.json', skipped)
    with (work / 'coverage.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['comparison', 'ESCI', 'MultiConIR'])
        writer.writeheader()
        writer.writerows(skipped)
    write_json(work / 'report_provenance.json', {
        'reference_comparison': plan['reference_comparison'],
        'reference_comparison_sha256': digest(plan['reference_comparison']),
        'plan_sha256': digest(work / 'plan.json'), 'report_code_sha256': digest(__file__),
        'native_graded_pool': {'esci': 'GOLD-mined training negatives plus existing random-negative rows',
                               'multiconir': 'Supplied source-family positives and graded hard negatives'},
        'skipped_labels': 'Binary-label ListNet/LambdaLoss on ungraded negatives is possible but is outside the graded comparison',
        'selection': 'GOLD alpha/V selected per metric on prior validation; other losses use fixed settings',
        'warning': 'The existing paper outline overstates ESCI retrieval and ordering gains; these tables determine which claims are supported.'})
    print(json.dumps([r for r in rows if 'LambdaLoss' in r['method'] or 'Gienapp' in r['method']], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/esci-graded-baselines-20261222')
    args = parser.parse_args()
    report(args.work.resolve())


if __name__ == '__main__':
    main()
