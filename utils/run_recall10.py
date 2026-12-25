"""Add full-corpus R@10 and validation-select existing GOLD checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
ESCI = ROOT / 'logs/retrain/gte-text-outline-20261201'
MULTI = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201'
REPEAT = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-seeds43-44'
CRITICAL = ROOT / 'logs/retrain/critical-baselines-20261221'
GRADED = ROOT / 'logs/retrain/esci-graded-baselines-20261222'
SOURCES = ('utils/run_recall10.py', 'utils/recall_at_k.py', 'utils/test_recall_at_k.py',
           'utils/train_multiconir.py', 'utils/multiconir.py', 'utils/multiconir_training.py',
           'utils/gte_text.py', 'utils/signed_v12.py')


def read(path):
    return json.loads(Path(path).read_text())


def job(config_path, benchmark, method, split, evaluation):
    config = read(config_path)
    record = {'id': benchmark + '__' + config['name'], 'config': str(config_path),
              'benchmark': benchmark, 'method': method, 'split': split, 'evaluation': evaluation,
              'config_sha256': digest(config_path), 'cache': None, 'layout': 'full', 'cache_metadata': None}
    if benchmark == 'esci':
        cached = Path(config['output']) / f'{split}_scores.npy'
        compact = ESCI / f'ndcg_untruncated/{split}/{config["name"]}.npy'
        if cached.exists():
            record.update(cache=str(cached), cache_sha256=digest(cached))
        elif compact.exists():
            metadata = compact.with_suffix('.json')
            previous = read(metadata)
            signature = previous['signature']
            if (signature['config_sha256'] != digest(config_path)
                    or signature['plan_sha256'] != digest(evaluation)
                    or signature['checkpoint_mtime_ns'] != (Path(config['output']) / 'final/model.safetensors').stat().st_mtime_ns
                    or previous['score_sha256'] != digest(compact)):
                raise ValueError('Existing ESCI score cache does not match its model and evaluation plan')
            record.update(cache=str(compact), layout='corpus', cache_sha256=digest(compact),
                          cache_metadata=str(metadata), cache_metadata_sha256=digest(metadata))
    return record


def prepare(work):
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen R@10 experiment changed: {path}')
        return plan
    work.mkdir(parents=True)
    for directory in ('source/utils', 'jobs', 'results/validation', 'results/test'):
        (work / directory).mkdir(parents=True)
    for relative in SOURCES:
        shutil.copy2(ROOT / relative, work / 'source' / relative)
    (work / 'source/utils/__init__.py').touch()
    (work / 'python-packages').symlink_to((ESCI / 'python-packages').resolve(), target_is_directory=True)
    extra = ROOT / 'logs/retrain/multiconir-gte-gienapp-distributed-20261207/extra-packages'
    (work / 'extra-packages').symlink_to(extra.resolve(), target_is_directory=True)
    execution = read(ESCI / 'execution.json')
    validation = []
    for path in execution['configs']:
        config = read(path)
        if config['condition'] in ('gold', 'gold_reweighted'):
            validation.append(job(path, 'esci', 'GOLD grid', 'validation', execution['validation']))
    for path in [*read(MULTI / 'plan.json')['configs'], *read(REPEAT / 'plan.json')['configs']]:
        validation.append(job(path, 'multiconir', 'GOLD grid', 'validation', None))
    for benchmark in ('esci', 'multiconir'):
        selected = [j for j in validation if j['benchmark'] == benchmark]
        if len(selected) != 255:
            raise ValueError('Expected the existing 85-setting, three-seed validation sweep')
    fixed = []
    for condition, method in (('bm25', 'BM25 mining + InfoNCE'), ('gold', 'GOLD mining + InfoNCE'),
                              ('nv_k10_none', 'NV-Retriever mining + InfoNCE')):
        for seed in (42, 43, 44):
            path = ESCI / f'configs/{condition}_seed{seed}_a0_v1.json'
            fixed.append(job(path, 'esci', method, 'test', execution['test']))
    for item in [*read(CRITICAL / 'plan.json')['jobs'], *read(GRADED / 'plan.json')['jobs']]:
        config = read(item['config'])
        if item['method'] == 'random_infonce':
            method, benchmark = 'Random negatives + InfoNCE', 'esci'
        elif item['method'] == 'listnet':
            method, benchmark = 'GOLD mining + ListNet', 'esci'
        elif item['method'] == 'lambdaloss2pp':
            method, benchmark = 'GOLD mining + LambdaLoss2++', 'esci'
        elif item['method'] == 'gienapp':
            method, benchmark = 'GOLD mining + Gienapp distributed', 'esci'
        elif item['method'] == 'bm25':
            method, benchmark = 'InfoNCE + BM25 selection (own ten-negative pool)', 'multiconir'
        else:
            raise ValueError('Unknown fixed baseline method')
        fixed.append(job(item['config'], benchmark, method, 'test', execution['test'] if benchmark == 'esci' else None))
    for name, method in (('listnet', 'ListNet'), ('lambdaloss2pp', 'LambdaLoss2++'),
                         ('gienapp-distributed', 'Gienapp distributed')):
        date = '20261207' if name == 'gienapp-distributed' else '20261208'
        reference = ROOT / 'logs/retrain' / f'multiconir-gte-{name}-{date}'
        for path in read(reference / 'plan.json')['configs']:
            fixed.append(job(path, 'multiconir', method, 'test', None))
    for item in validation:
        config = read(item['config'])
        if item['benchmark'] == 'multiconir' and config['alpha'] == 0:
            fixed.append(job(item['config'], 'multiconir', 'InfoNCE + supplied negatives', 'test', None))
    reference = GRADED / 'all_methods.json'
    frozen = [reference, GRADED / 'coverage.json', *[work / 'source' / relative for relative in SOURCES]]
    frozen.extend(Path(j['config']) for j in [*validation, *fixed])
    frozen.extend(Path(j['evaluation']) for j in [*validation, *fixed] if j['evaluation'] is not None)
    plan = {'validation_jobs': validation, 'fixed_test_jobs': fixed, 'reference_comparison': str(reference),
            'reference_coverage': str(GRADED / 'coverage.json'), 'source': str(work / 'source'),
            'seeds': [42, 43, 44], 'new_training_runs': 0, 'validation_settings_per_dataset': 84,
            'selection': 'Highest three-seed mean validation R@10; ties: smaller alpha, larger abs(V), smaller V',
            'nv_policy': 'Keep the previously selected NV-Retriever control; no change to its original P@1-based selection policy',
            'frozen_hashes': {str(p): digest(p) for p in frozen}}
    write_json(work / 'plan.json', plan)
    return plan


def reference_metrics(config, split, benchmark, root):
    output = Path(config['output'])
    path = output / (split + '.json')
    if path.exists():
        return read(path)['metrics']
    if split == 'validation':
        return read(output / 'complete.json')['validation']
    if benchmark == 'multiconir':
        path = root / 'logs/retrain/multiconir-gte-base-1epoch-test' / (config['name'] + '.json')
        if path.exists():
            return read(path)['test']['metrics']
    return None


def worker(work, jobs_path, shard, shards):
    from datasets import load_from_disk
    from sentence_transformers import SentenceTransformer
    import torch
    from utils.gte_text import encode
    from utils.multiconir import validate_families
    from utils.recall_at_k import esci_recall, multiconir_recall
    from utils.train_multiconir import embed
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    families_cache = {}
    for item in read(jobs_path)[shard::shards]:
        config = read(item['config'])
        output = Path(config['output'])
        marker = work / 'results' / item['split'] / (item['id'] + '.json')
        checkpoint = output / 'final/model.safetensors'
        checkpoint_sha = digest(checkpoint)
        if marker.exists():
            previous = read(marker)
            if previous['config_sha256'] != digest(item['config']) or previous['checkpoint_sha256'] != checkpoint_sha:
                raise ValueError('R@10 result is stale')
            continue
        if (read(output / 'config.json') != config
                or read(output / 'complete.json')['config_sha256'] != digest(item['config'])
                or item['config_sha256'] != digest(item['config'])):
            raise ValueError('Checkpoint configuration provenance mismatch')
        previous = reference_metrics(config, item['split'], item['benchmark'], work.parents[2])
        if item['cache'] is not None:
            if digest(item['cache']) != item['cache_sha256']:
                raise ValueError('Cached scores changed')
            if item['cache_metadata'] is not None:
                metadata = read(item['cache_metadata'])
                if (digest(item['cache_metadata']) != item['cache_metadata_sha256']
                        or metadata['signature']['checkpoint_mtime_ns'] != checkpoint.stat().st_mtime_ns):
                    raise ValueError('Cached score provenance changed')
            scores = np.load(item['cache'])
            cache_reused = True
        else:
            model = SentenceTransformer(str(output / 'final'), device='cuda:0', local_files_only=True,
                                        model_kwargs={'attn_implementation': 'sdpa'})
            model.max_seq_length = 8192
            if item['benchmark'] == 'esci':
                evaluation = read(item['evaluation'])
                q = encode(model, [r['query'] for r in evaluation['queries']], config)
                d = encode(model, evaluation['documents'], config)
            else:
                if config['dataset'] not in families_cache:
                    for relative, expected in config['dataset_sha256'].items():
                        if digest(Path(config['dataset']) / relative) != expected:
                            raise ValueError('MultiConIR dataset changed')
                    data = load_from_disk(str(Path(config['dataset']) / 'families')).to_list()
                    validate_families(data)
                    families_cache[config['dataset']] = data
                families = [f for f in families_cache[config['dataset']] if f['split'] == item['split']]
                q = embed(model, [f['rephrased_query'] for f in families], config)
                d = embed(model, [text for f in families for text in [f['positive_example'], *f['hard_negatives']]], config)
            scores = (q @ d.T).numpy()
            np.save(marker.with_suffix('.npy'), scores)
            del model, q, d
            torch.cuda.empty_cache()
            cache_reused = False
        if item['benchmark'] == 'esci':
            evaluation = read(item['evaluation'])
            r5 = esci_recall(scores, evaluation, 5, item['layout'])
            r10 = esci_recall(scores, evaluation, 10, item['layout'])
        else:
            r5 = multiconir_recall(scores, families, 5)
            r10 = multiconir_recall(scores, families, 10)
        if previous is not None and abs(float(r5.mean()) - previous['recall_at_5']) > 1e-8:
            raise ValueError(f'R@5 does not reproduce the existing evaluation: {item["id"]}')
        if np.any(r10 < r5):
            raise ValueError('R@10 is below R@5')
        result = {'benchmark': item['benchmark'], 'method': item['method'], 'split': item['split'],
                  'name': config['name'], 'seed': config['seed'], 'alpha': config['alpha'], 'V': config['V'],
                  'recall_at_10': float(r10.mean()), 'recall_at_5': float(r5.mean()), 'per_query_r10': r10.tolist(),
                  'config': item['config'], 'config_sha256': digest(item['config']), 'checkpoint_sha256': checkpoint_sha,
                  'cache_reused': cache_reused, 'r5_reference_reproduced': previous is not None}
        write_json(marker, result)
        print(json.dumps({key: result[key] for key in ('name', 'split', 'recall_at_10', 'cache_reused')}), flush=True)


def run_jobs(work, plan, items, label, slots):
    write_json(work / 'status.json', {'status': 'running', 'phase': label, 'models': len(items)})
    path = work / (label + '_jobs.json')
    if path.exists() and read(path) != items:
        raise ValueError('Frozen R@10 job list changed')
    write_json(path, items)
    def launch(shard):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard % 8), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            PYTHONPATH=os.pathsep.join((plan['source'], str(work / 'extra-packages'), str(work / 'python-packages'))))
        command = [sys.executable, '-B', '-u', '-m', 'utils.run_recall10', '--work', str(work), '--jobs', str(path),
                   '--shard', str(shard), '--shards', str(slots)]
        with (work / 'jobs' / f'{label}_{shard}.log').open('w') as handle:
            result = subprocess.run(command, cwd=plan['source'], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'R@10 worker failed: {label}_{shard}; inspect {work}/jobs')
    with ThreadPoolExecutor(max_workers=slots) as pool:
        tasks = [pool.submit(launch, i) for i in range(slots)]
        for task in as_completed(tasks):
            task.result()


def select(work, plan):
    selected, tables = {}, []
    for benchmark in ('esci', 'multiconir'):
        records = [read(work / 'results/validation' / (j['id'] + '.json')) for j in plan['validation_jobs'] if j['benchmark'] == benchmark]
        settings = sorted({(r['alpha'], r['V']) for r in records if r['alpha'] > 0})
        table = []
        for alpha, value in settings:
            group = [r for r in records if (r['alpha'], r['V']) == (alpha, value)]
            if len(group) != 3 or {r['seed'] for r in group} != {42, 43, 44}:
                raise ValueError('Incomplete three-seed R@10 grid setting')
            table.append({'benchmark': benchmark, 'alpha': alpha, 'V': value,
                          'validation_recall_at_10': float(np.mean([r['recall_at_10'] for r in group])),
                          'std': float(np.std([r['recall_at_10'] for r in group], ddof=1)),
                          'configs': [r['config'] for r in sorted(group, key=lambda r: r['seed'])]})
        if len(table) != 84:
            raise ValueError('R@10 validation grid is incomplete')
        winner = min(table, key=lambda r: (-r['validation_recall_at_10'], r['alpha'], -abs(r['V']), r['V']))
        selected[benchmark] = winner
        tables.extend(table)
    selection = {'metric': 'recall_at_10', 'selection_split': 'validation', 'mean_over_seeds': [42, 43, 44],
                 'new_training_runs': 0, 'winners': selected}
    write_json(work / 'validation_sweep.json', tables)
    write_json(work / 'selection_before_test.json', selection)
    return selected


def report(work, plan, tests, winners):
    rows = read(plan['reference_comparison'])
    records = [read(work / 'results/test' / (j['id'] + '.json')) for j in tests]
    for row in rows:
        selected = [r for r in records if r['benchmark'] == row['benchmark'] and r['method'] == row['method']]
        if len(selected) != 3 or {r['seed'] for r in selected} != {42, 43, 44}:
            raise ValueError(f'Missing R@10 test baseline: {row["method"]}')
        row['recall_at_10'] = 100 * float(np.mean([r['recall_at_10'] for r in selected]))
    write_json(work / 'all_methods.json', rows)
    for benchmark in ('esci', 'multiconir'):
        selected = [row for row in rows if row['benchmark'] == benchmark]
        metrics = [key for key in selected[0] if key not in ('benchmark', 'method', 'recall_at_10')]
        metrics.insert(metrics.index('recall_at_5') + 1, 'recall_at_10')
        with (work / f'{benchmark}_all_methods.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=['benchmark', 'method', *metrics])
            writer.writeheader()
            writer.writerows(selected)
    shutil.copy2(plan['reference_coverage'], work / 'coverage.json')
    write_json(work / 'recall10_comparison.json', [dict(row, **{key: winners[row['benchmark']][key] for key in ('alpha', 'V')})
               for row in rows if 'reweighting' in row['method']])
    write_json(work / 'complete.json', {'metric': 'recall_at_10', 'validation_models': 510,
               'test_models': len(tests), 'new_training_runs': 0, 'selection': 'Validation-only, three-seed mean'})
    write_json(work / 'status.json', {'status': 'complete', 'validation_models': 510, 'test_models': len(tests)})
    print(json.dumps(winners, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/recall10-20261222')
    parser.add_argument('--jobs', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--shards', type=int, default=24)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.shard is not None:
        worker(work, args.jobs, args.shard, args.shards)
        return
    plan = prepare(work)
    run_jobs(work, plan, plan['validation_jobs'], 'validation', args.shards)
    winners = select(work, plan)
    tests = list(plan['fixed_test_jobs'])
    execution = read(ESCI / 'execution.json')
    for benchmark, winner in winners.items():
        method = 'GOLD mining + reweighting (selected per metric)' if benchmark == 'esci' else 'GOLD reweighting (selected per metric)'
        for path in winner['configs']:
            tests.append(job(path, benchmark, method, 'test', execution['test'] if benchmark == 'esci' else None))
    run_jobs(work, plan, tests, 'test', min(args.shards, len(tests)))
    report(work, plan, tests, winners)


if __name__ == '__main__':
    main()
