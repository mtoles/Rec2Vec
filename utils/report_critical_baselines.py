"""Combine fixed-control test results with the existing benchmark results."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
ESCI_METRICS = ('precision_at_1', 'recall_at_5', 'recall_at_25', 'paired_win_rate',
                'triple_complete', 'ndcg_binary', 'ndcg_graded')
MULTI_METRICS = ('precision_at_1', 'recall_at_5', 'adjacent_win_rate', 'complete_ordering', 'ndcg_at_11')


def read(path):
    return json.loads(Path(path).read_text())


def summarize(benchmark, method, records, metrics):
    if len(records) != 3:
        raise ValueError('Need three test seeds per condition')
    return {'benchmark': benchmark, 'method': method,
            **{metric: 100 * float(np.mean([r[metric] for r in records])) for metric in metrics}}


def report(work):
    plan = read(work / 'plan.json')
    if read(work / 'status.json')['status'] != 'complete':
        raise ValueError('Critical baselines are not complete')
    for path, expected in plan['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen experiment changed: {path}')
    audits = []
    for job in plan['jobs']:
        config = read(job['config'])
        output = Path(config['output'])
        baseline = Path(config['baseline_reference'])
        original = read(baseline / 'config.json')
        keys = ('model', 'seed', 'alpha', 'V', 'batches', 'epochs', 'learning_rate', 'weight_decay', 'effective_batch') if job['benchmark'] == 'esci' else (
            'model_name', 'model_revision', 'seed', 'alpha', 'V', 'batch_seed', 'epochs',
            'optimizer_steps', 'learning_rate', 'score_scale', 'hard_negatives_per_query')
        if any(config[key] != original[key] for key in keys):
            raise ValueError(f'Baseline training settings changed: {job["name"]}')
        history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        expected = 273 if job['benchmark'] == 'esci' else 346
        if [r['train/step'] for r in history] != list(range(1, expected + 1)):
            raise ValueError('Training budget mismatch')
        if not all(math.isfinite(value) for row in history for value in row.values()):
            raise ValueError('Nonfinite training diagnostic')
        if job['method'] == 'listnet':
            first = json.loads((baseline / 'training.jsonl').read_text().splitlines()[0])
            if history[0]['train/infonce_loss'] != first['train/infonce_loss']:
                raise ValueError('ListNet initial forward differs from baseline')
        if job['benchmark'] == 'multiconir':
            if read(output / 'untrained_validation.json')['metrics'] != read(baseline / 'untrained_validation.json')['metrics']:
                raise ValueError('MultiConIR initialization differs from baseline')
        if job['method'] in ('random_infonce', 'bm25') and any(r['train/loss'] != r['train/infonce_loss'] for r in history):
            raise ValueError('An InfoNCE control applied reweighting')
        audits.append({'name': job['name'], 'matched_training_settings': True, 'finite_optimizer_steps': expected,
                       'first_10_loss': float(np.mean([r['train/loss'] for r in history[:10]])),
                       'last_10_loss': float(np.mean([r['train/loss'] for r in history[-10:]]))})
    write_json(work / 'training_audit.json', audits)
    rows = []
    reference_paths = []
    esci = ROOT / 'logs/retrain/gte-text-outline-20261201'
    notebook = ROOT / 'safety/core_results_runs/20261202T225420506973Z/esci_test'
    for method, condition in (('BM25 mining + InfoNCE', 'bm25'), ('GOLD mining + InfoNCE', 'gold'),
                              ('NV-Retriever mining + InfoNCE', 'nv_k10_none')):
        paths = [notebook / f'{condition}_seed{seed}_a0_v1.json' for seed in (42, 43, 44)]
        saved = [read(path) for path in paths]
        if [r['seed'] for r in saved] != [42, 43, 44] or any(r['split'] != 'test' for r in saved):
            raise ValueError('Reference seeds or split mismatch')
        records = [r['result']['metrics'] for r in saved]
        rows.append(summarize('esci', method, records, ESCI_METRICS))
        reference_paths.extend(paths)
    comparison = esci / 'ndcg_untruncated/combined_comparison.json'
    selected = {r['metric']: r['reweighted_test'] for r in read(comparison)}
    rows.append({'benchmark': 'esci', 'method': 'GOLD mining + reweighting (selected per metric)',
                 **{metric: 100 * selected[metric] for metric in ESCI_METRICS}})
    reference_paths.append(comparison)
    multi = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-test/comparison.json'
    comparison = read(multi)
    for method, field in (('InfoNCE + supplied negatives', 'baseline_test'),
                          ('GOLD reweighting (selected per metric)', 'reweighted_test')):
        rows.append({'benchmark': 'multiconir', 'method': method,
                     **{r['metric']: 100 * r[field] for r in comparison}})
    reference_paths.append(multi)
    for method, directory, field in (
            ('ListNet', 'multiconir-gte-listnet-20261208', 'listnet_test'),
            ('Gienapp distributed', 'multiconir-gte-gienapp-distributed-20261207', 'gienapp_test'),
            ('LambdaLoss2++', 'multiconir-gte-lambdaloss2pp-20261208', 'lambdaloss_test')):
        path = ROOT / 'logs/retrain' / directory / 'comparison.json'
        rows.append({'benchmark': 'multiconir', 'method': method,
                     **{r['metric']: 100 * r[field] for r in read(path)}})
        reference_paths.append(path)
    new_names = {'random_infonce': 'Random negatives + InfoNCE', 'listnet': 'GOLD mining + ListNet',
                 'bm25': 'InfoNCE + BM25 selection (own ten-negative pool)'}
    for record in read(work / 'test_summary.json'):
        metrics = ESCI_METRICS if record['benchmark'] == 'esci' else MULTI_METRICS
        rows.append({'benchmark': record['benchmark'], 'method': new_names[record['method']],
                     **{metric: 100 * record[metric] for metric in metrics}})
    deltas = []
    for benchmark, metrics, ours_name in (
            ('esci', ESCI_METRICS, 'GOLD mining + reweighting (selected per metric)'),
            ('multiconir', MULTI_METRICS, 'GOLD reweighting (selected per metric)')):
        selected_rows = [row for row in rows if row['benchmark'] == benchmark]
        ours = next(row for row in selected_rows if row['method'] == ours_name)
        with (work / f'{benchmark}_all_methods.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=['benchmark', 'method', *metrics])
            writer.writeheader()
            writer.writerows(selected_rows)
        for metric in metrics:
            candidates = [r for r in selected_rows if r['method'] != ours_name]
            best = max(candidates, key=lambda r: r[metric])
            deltas.append({'benchmark': benchmark, 'metric': metric, 'ours': ours[metric],
                           'best_baseline': best['method'], 'best_baseline_score': best[metric],
                           'ours_minus_best_baseline_pp': ours[metric] - best[metric]})
    write_json(work / 'all_methods.json', rows)
    write_json(work / 'deltas_vs_best_baseline.json', deltas)
    write_json(work / 'report_provenance.json', {'reference_hashes': {str(p): digest(p) for p in reference_paths},
        'critical_plan_sha256': digest(work / 'plan.json'), 'report_code_sha256': digest(__file__),
        'scope': 'Fixed GTE recipe; three seeds; GOLD reweighting selected per metric on prior validation',
        'warning': 'The current paper outline claims ESCI P@1 and ordering gains not established by the existing test results; assess the tables before retaining those claims.'})
    print(json.dumps(deltas, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/critical-baselines-20261221')
    args = parser.parse_args()
    report(args.work.resolve())


if __name__ == '__main__':
    main()
