"""Prepare and run the validation-first GTE text experiment."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time

from datasets import Dataset, load_from_disk
import numpy as np
from sentence_transformers.base.sampler import NoDuplicatesBatchSampler
import torch
from transformers import AutoTokenizer

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('utils/run_gte_text.py', 'utils/gte_text.py', 'utils/train_gte_text.py',
           'utils/multiconir.py', 'utils/multiconir_training.py', 'utils/train_multiconir.py',
           'utils/signed_v12.py')
METRICS = ('precision_at_1', 'triple_complete', 'paired_win_rate', 'recall_at_5',
           'recall_at_25', 'relevance_monotonicity')


def jsonl(path, rows):
    with Path(path).open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def evaluation_plan(rows, pairs_path, labels_path, reference=None):
    pairs = json.loads(pairs_path.read_text())
    labels = {row['query_id']: row for row in map(json.loads, labels_path.read_text().splitlines())}
    if len(labels) != len(pairs):
        raise ValueError('Incomplete relevance labels')
    easy = {row['rephrased_query']: row['negative_example'] for row in rows
            if row['negative_example_source'] == 'random'}
    positives = {}
    for row in rows:
        positives.setdefault(row['rephrased_query'], set()).add(row['positive_example'])
    if reference is None:
        qids = sorted(row['query_id'] for row in pairs)
        gold_ids = set(random.Random(42).sample(qids, len(qids) // 2))
        docs = list(dict.fromkeys([row['positive'] for row in pairs] +
                    [easy[row['query']] for row in pairs] +
                    [row[key] for row in pairs for key in ('gold', 'baseline')]))
        index = {text: i for i, text in enumerate(docs)}
        corpus = list(dict.fromkeys([index[row['positive']] for row in pairs] +
                    [index[easy[row['query']]] for row in pairs] +
                    [index[row['gold' if row['query_id'] in gold_ids else 'baseline']] for row in pairs]))
    else:
        ref = json.loads(reference.read_text())
        docs, corpus = ref['documents'], ref['corpora']['mixed']
        gold_ids = {row['query_id'] for row in ref['queries'] if row['mixed_source'] == 'gold'}
        index = {text: i for i, text in enumerate(docs)}
    queries = []
    for row in pairs:
        label = labels[row['query_id']]
        if label['has'] is None or label['pairs_sha256'] != digest(pairs_path):
            raise ValueError('Invalid relevance label provenance')
        relevant = set(positives[row['query']])
        if label['d_baseline'] == 0:
            relevant.add(row['baseline'])
        ids = [index[row[key]] for key in ('positive', 'gold', 'baseline')] + [index[easy[row['query']]]]
        if ids[3] in ids[:3]:
            raise ValueError('Easy negative duplicates a paired candidate')
        queries.append({'query_id': row['query_id'], 'query': row['query'],
                        'relevant': sorted(index[text] for text in relevant), 'ordering_ids': ids,
                        'strict': label['d_baseline'] > 0,
                        'mixed_source': 'gold' if row['query_id'] in gold_ids else 'baseline'})
    return {'documents': docs, 'corpus': corpus, 'queries': queries,
            'mixture': dict(Counter(row['mixed_source'] for row in queries)),
            'input_hashes': {str(path.resolve()): digest(path) for path in
                             (pairs_path, labels_path, *([] if reference is None else [reference]))},
            'policy': 'Frozen mixed corpus; original positives plus judged zero-violation alternatives. '
                      'Paired and ordering metrics average GOLD/BM25 on baseline distance >0; ties lose. '
                      'Retrieval gives average credit over exact score ties. Easy negatives assumed less relevant.'}


def prepare(work):
    marker = work / 'execution.json'
    if marker.exists():
        execution = json.loads(marker.read_text())
        for path, expected in execution['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen experiment changed: {path}')
        return execution
    plan = json.loads((work / 'plan.json').read_text())
    audit = json.loads((work / 'token_audit.json').read_text())
    if not audit['no_truncation'] or audit['plan_sha256'] != digest(work / 'plan.json'):
        raise ValueError('Missing matching context audit')
    for record in audit['datasets']:
        for relative, expected in record['sha256'].items():
            if digest(Path(record['dataset']) / relative) != expected:
                raise ValueError('Source dataset changed since audit')
    inputs, guard = work / 'inputs', {}
    inputs.mkdir()
    gold_job = next(row for row in plan['jobs'] if row['condition'] == 'gold')
    gold_dataset = load_from_disk(gold_job['dataset']).to_list()
    gold_train = [row for row in gold_dataset if row['split'] == 'train']
    def identity(row):
        return row['group_id'], row['negative_example_source'] == 'random'
    order = [identity(row) for row in gold_train]
    if len(set(order)) != len(order):
        raise ValueError('Repeated query/source training identity')
    datasets = sorted(set(row['dataset'] for row in plan['jobs']))
    tokenizer = AutoTokenizer.from_pretrained(plan['model']['snapshot'], local_files_only=True)
    tokenizer.model_max_length = 10**9
    lengths, row_paths = {}, {}
    for number, dataset in enumerate(datasets):
        data = load_from_disk(dataset).to_list()
        by_id = {identity(row): row for row in data if row['split'] == 'train'}
        if set(by_id) != set(order):
            raise ValueError(f'Training populations differ: {dataset}')
        texts = sorted({row[key] for row in by_id.values() for key in
                        ('rephrased_query', 'positive_example', 'negative_example')} - set(lengths))
        for start in range(0, len(texts), 256):
            selected = texts[start:start + 256]
            tokens = tokenizer(selected, truncation=False, return_attention_mask=False,
                               return_token_type_ids=False)['input_ids']
            lengths.update(zip(selected, map(len, tokens)))
        packed = []
        for index, key in enumerate(order):
            row, reference_row = by_id[key], gold_train[index]
            if (row['rephrased_query'], row['positive_example']) != (
                    reference_row['rephrased_query'], reference_row['positive_example']):
                raise ValueError('Query/positive differs across mining controls')
            if key[1] and row['negative_example'] != reference_row['negative_example']:
                raise ValueError('Easy negative differs across mining controls')
            text = [row[column] for column in ('rephrased_query', 'positive_example', 'negative_example')]
            distance = row['query_distance'] if dataset == gold_job['dataset'] else None
            packed.append(dict(query=text[0], positive=text[1], negative=text[2], distance=distance,
                               lengths=[lengths[item] for item in text]))
        path = inputs / f'rows_{number:02d}.jsonl'
        jsonl(path, packed)
        row_paths[dataset] = str(path)
        guard[f'negative_{number}'] = [row['negative'] for row in packed]
        print(json.dumps({'event': 'dataset_prepared', 'dataset': dataset, 'rows': len(packed)}), flush=True)
    guard.update(query=[row['rephrased_query'] for row in gold_train],
                 positive=[row['positive_example'] for row in gold_train])
    guard_dataset = Dataset.from_dict(guard)
    for seed in plan['seeds']:
        sampler = NoDuplicatesBatchSampler(guard_dataset, 32, False,
                    generator=torch.Generator(), seed=seed, precompute_hashes=True)
        batches = list(sampler)
        if sorted(index for batch in batches for index in batch) != list(range(len(order))):
            raise ValueError('Batch plan omits or repeats training rows')
        write_json(inputs / f'batches_seed{seed}.json', batches)
        print(json.dumps({'event': 'batches_prepared', 'seed': seed, 'microbatches': len(batches),
                          'optimizer_steps': math.ceil(len(batches) / 4)}), flush=True)
    for side, directory in (('validation', 'analysis/v12_validation'), ('test', 'analysis/paired_test')):
        selected = [row for row in gold_dataset if row['split'] == side]
        source = ROOT / directory
        ref = source / 'text_recall_plan.json' if side == 'test' else None
        evaluation = evaluation_plan(selected, source / 'text_pairs.json', source / 'text_labels.jsonl', ref)
        write_json(inputs / f'{side}.json', evaluation)
    source = work / 'source'
    for relative in SOURCES:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (source / 'utils/__init__.py').touch()
    source_hashes = {relative: digest(source / relative) for relative in SOURCES}
    (work / 'configs').mkdir()
    (work / 'jobs').mkdir()
    dependencies = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201/python-packages'
    (work / 'python-packages').symlink_to(dependencies.resolve(), target_is_directory=True)
    configs = []
    validation = str(inputs / 'validation.json')
    for job in plan['jobs']:
        rows = row_paths[job['dataset']]
        batches = str(inputs / f'batches_seed{job["seed"]}.json')
        config = {**job, 'model': plan['model'], 'group': work.name,
                  'rows': rows, 'batches': batches, 'validation': validation,
                  'input_hashes': {path: digest(path) for path in (rows, batches, validation)},
                  'source_hashes': source_hashes,
                  'epochs': 1, 'score_and_loss_dtype': 'float32', 'encoder_dtype': 'bfloat16',
                  'effective_batch': 128, 'learning_rate': 2e-5, 'weight_decay': 0,
                  'primary_selection': 'precision_at_1 and triple_complete; separate optima and shared improvements'}
        path = work / 'configs' / f'{job["name"]}.json'
        write_json(path, config)
        configs.append(str(path))
    execution = {'configs': configs, 'source': str(source), 'row_paths': row_paths,
                 'source_hashes': source_hashes, 'validation': validation,
                 'test': str(inputs / 'test.json'), 'created': time.time(),
                 'frozen_hashes': {str(path): digest(path) for path in [
                     work / 'plan.json', *inputs.iterdir(), *[source / item for item in SOURCES],
                     *[Path(path) for path in configs]]}}
    write_json(marker, execution)
    return execution


def launch(config_path, gpu, work, execution, extra=()):
    config = json.loads(Path(config_path).read_text())
    output = Path(config['output'])
    marker = output / ('test.json' if extra and extra[0] == '--test-plan' else
                       'profile.json' if '--profile' in extra else 'complete.json')
    if marker.exists():
        saved = json.loads((output / 'config.json').read_text())
        if saved != config:
            raise ValueError(f'Completed configuration changed: {output}')
        return
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
        PYTHONPATH=os.pathsep.join((execution['source'], str(work / 'python-packages'))),
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', WANDB_CONSOLE='off')
    suffix = '_test' if extra and extra[0] == '--test-plan' else ''
    log = work / 'jobs' / f'{config["name"]}{suffix}.log'
    print(json.dumps({'event': 'start', 'name': config['name'], 'gpu': gpu, 'extra': extra}), flush=True)
    with log.open('w') as handle:
        result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.train_gte_text',
                '--config', str(config_path), *extra], cwd=execution['source'], env=environment,
                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        write_json(work / 'failure.json', {'config': str(config_path), 'returncode': result.returncode,
                                          'log': str(log)})
        raise RuntimeError(f'Job failed: {log}')
    print(json.dumps({'event': 'completed', 'name': config['name'], 'gpu': gpu}), flush=True)


def run_queue(configs, slots, work, execution, extra=()):
    pending = list(configs)
    lock, stop = threading.Lock(), threading.Event()
    started = time.time()
    def worker(gpu):
        while not stop.is_set():
            with lock:
                if not pending:
                    return
                path = pending.pop(0)
            launch(path, gpu, work, execution, extra)
            with lock:
                completed = sum((Path(json.loads(Path(p).read_text())['output']) /
                                 ('test.json' if extra else 'complete.json')).exists() for p in configs)
                write_json(work / 'status.json', {'status': 'test' if extra else 'training',
                    'completed': completed, 'total': len(configs), 'remaining_to_launch': len(pending),
                    'max_concurrent_jobs': len(slots), 'updated': time.time(), 'stage_started': started})
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        tasks = [pool.submit(worker, gpu) for gpu in slots]
        for task in as_completed(tasks):
            if task.exception() is not None:
                stop.set()
            task.result()


def aggregate(configs, work, split='validation'):
    records = []
    for path in configs:
        config = json.loads(Path(path).read_text())
        complete = json.loads((Path(config['output']) / f'{split}.json').read_text())
        records.append({key: config[key] for key in ('name', 'condition', 'seed', 'alpha', 'V')} |
                       {'config': str(path), **complete['metrics']})
    write_json(work / f'{split}_results.json', records)
    groups = {}
    for row in records:
        key = row['condition'], row['alpha'], row['V']
        groups.setdefault(key, []).append(row)
    summary = []
    for (condition, alpha, value), rows in groups.items():
        result = {'condition': condition, 'alpha': alpha, 'V': value, 'seeds': [row['seed'] for row in rows]}
        for metric in METRICS:
            result[metric] = float(np.mean([row[metric] for row in rows]))
            result[metric + '_std'] = float(np.std([row[metric] for row in rows], ddof=1)) if len(rows) > 1 else None
        summary.append(result)
    write_json(work / f'{split}_summary.json', summary)
    return records, summary


def selected_configs(configs, work):
    records, summary = aggregate(configs, work)
    graded = [row for row in summary if row['condition'] == 'gold_reweighted']
    winners = {metric: max(graded, key=lambda row: (row[metric], -row['alpha'], abs(row['V']), -row['V']))
               for metric in ('precision_at_1', 'triple_complete')}
    baseline = next(row for row in summary if row['condition'] == 'gold')
    common = [row for row in graded if all(row[metric] > baseline[metric] for metric in winners)]
    nv = [row for row in records if row['condition'].startswith('nv_') and row['seed'] == 42]
    nv_winners = {metric: max(nv, key=lambda row: (row[metric], row['condition'])) for metric in winners}
    write_json(work / 'selected.json', {'gold': winners, 'nv': nv_winners,
               'common_improvements': common, 'selection_split': 'validation',
               'gold_selection_seeds': [42, 43, 44], 'nv_selection_seed': 42})
    conditions = {row['condition'] for row in nv_winners.values()}
    repeats = []
    for row in nv_winners.values():
        original = json.loads(Path(row['config']).read_text())
        for seed in (43, 44):
            name = original['name'].replace('seed42', f'seed{seed}')
            path = work / 'configs' / f'{name}.json'
            batch_path = str(work / 'inputs' / f'batches_seed{seed}.json')
            config = {**original, 'name': name, 'seed': seed, 'batches': batch_path,
                      'output': str(Path(original['output']).parent / name),
                      'input_hashes': {**original['input_hashes'], batch_path: digest(batch_path)}}
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError('NV repeat configuration differs')
            write_json(path, config)
            if str(path) not in repeats:
                repeats.append(str(path))
    selected = [row['config'] for row in records if row['condition'] in ('bm25', 'gold') or
                (row['condition'] in conditions) or (row['condition'] == 'gold_reweighted' and any(
                 (row['alpha'], row['V']) == (winner['alpha'], winner['V']) for winner in winners.values()))]
    return repeats, selected + repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
    parser.add_argument('--gpus', nargs='+', type=int, default=list(range(8)))
    args = parser.parse_args()
    work = args.work.resolve()
    execution = prepare(work)
    if args.prepare_only:
        return
    configs = execution['configs']
    ordered = sorted(configs, key=lambda path: (json.loads(Path(path).read_text())['alpha'] > 0,
                                               json.loads(Path(path).read_text())['seed'], path))
    slots = [gpu for gpu in args.gpus for _ in range(args.jobs_per_gpu)]
    run_queue(ordered, slots, work, execution)
    repeats, selected = selected_configs(configs, work)
    run_queue(repeats, slots, work, execution)
    write_json(work / 'test_selection_frozen.json', {'configs': selected,
               'selection_sha256': digest(work / 'selected.json'), 'test_sha256': digest(execution['test'])})
    run_queue(selected, slots, work, execution, ('--test-plan', execution['test']))
    aggregate(configs + repeats, work)
    aggregate(selected, work, 'test')
    write_json(work / 'complete.json', {'trained': len(configs + repeats), 'tested': len(selected),
               'epochs': 1, 'seeds': [42, 43, 44], 'wandb_sync_pending': True})
    write_json(work / 'status.json', {'status': 'complete', 'trained': len(configs + repeats),
                                     'tested': len(selected)})


if __name__ == '__main__':
    main()
