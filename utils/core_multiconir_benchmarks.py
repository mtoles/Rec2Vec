"""Live MultiConIR inference, validation selection, and full benchmark tables."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time
from tempfile import mkdtemp

import pandas as pd

from utils.train_multiconir import digest
from utils.core_results_table import (
    METRICS, NAMES, ROW_ORDER, LABELS, formatted_table, ordered_table, best_metric_cells,
)


def read(path):
    return json.loads(Path(path).read_text())


WORKER = r'''
import json
import sys
from pathlib import Path
import importlib.metadata
import numpy as np
import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
from utils.multiconir import validate_families
from utils.multiconir_training import retrieval_metrics
from utils.train_multiconir import embed, digest
from utils.recall_at_k import multiconir_recall

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
data = {}
for job in json.loads(Path(sys.argv[1]).read_text()):
    config = json.loads(Path(job['config']).read_text())
    output = Path(config['output'])
    assert json.loads((output / 'config.json').read_text()) == config
    assert json.loads((output / 'complete.json').read_text())['config_sha256'] == digest(job['config'])
    for package, version in config['package_versions'].items():
        assert importlib.metadata.version(package) == version, package
    if config['dataset'] not in data:
        for relative, expected in config['dataset_sha256'].items():
            assert digest(Path(config['dataset']) / relative) == expected, relative
        rows = load_from_disk(str(Path(config['dataset']) / 'families')).to_list()
        validate_families(rows)
        splits = [{r['family_id'] for r in rows if r['split'] == split}
                  for split in ('train', 'validation', 'test')]
        assert all(not splits[i] & splits[j] for i in range(3) for j in range(i))
        data[config['dataset']] = rows
    families = [r for r in data[config['dataset']] if r['split'] == job['split']]
    model = SentenceTransformer(str(output / 'final'), device='cuda:0', local_files_only=True,
                                model_kwargs={'attn_implementation': 'sdpa'})
    model.max_seq_length = config['max_length']
    q = embed(model, [r['rephrased_query'] for r in families], config)
    d = embed(model, [text for r in families for text in [r['positive_example'], *r['hard_negatives']]], config)
    scores = (q @ d.T).numpy()
    result = retrieval_metrics(scores, families)
    result['metrics']['recall_at_10'] = float(multiconir_recall(scores, families).mean())
    record = dict(name=config['name'], seed=config['seed'], alpha=config['alpha'], V=config['V'],
                  config=job['config'], split=job['split'], config_sha256=digest(job['config']),
                  checkpoint_sha256=digest(output / 'final/model.safetensors'), metrics=result['metrics'])
    Path(job['output']).write_text(json.dumps(record, allow_nan=False))
    print(json.dumps(dict(name=config['name'], split=job['split'], **result['metrics'])), flush=True)
    del model, q, d, scores
    torch.cuda.empty_cache()
'''


def infer(root, run, paths, split, gpus, workers_per_gpu=3):
    directory = Path(mkdtemp(prefix='multiconir_' + split + '_', dir=run))
    worker = directory / 'worker.py'
    worker.write_text(WORKER)
    paths = list(dict.fromkeys(str(p) for p in paths))
    jobs = [dict(config=p, split=split, output=str(directory / (read(p)['name'] + '.json'))) for p in paths]
    if len({job['output'] for job in jobs}) != len(jobs):
        raise ValueError('Repeated checkpoint names')
    devices = list(gpus) * workers_per_gpu
    if not devices:
        raise ValueError('CUDA inference devices are required')
    packages = root / 'logs/retrain/gte-text-outline-20261201/python-packages'
    extra = root / 'logs/retrain/multiconir-gte-gienapp-distributed-20261207/extra-packages'

    def launch(slot, gpu):
        assigned = jobs[slot::len(devices)]
        if not assigned:
            return
        job_file = directory / f'jobs_{slot}.json'
        job_file.write_text(json.dumps(assigned))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   PYTHONPATH=os.pathsep.join(map(str, (packages, extra, root))))
        log_file = directory / f'worker_{slot}_gpu{gpu}.log'
        with log_file.open('w') as log:
            result = subprocess.run([str(root / '.venv/bin/python'), '-B', '-u', str(worker), str(job_file)],
                                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Live inference failed; inspect {log_file}')

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        tasks = [pool.submit(launch, i, gpu) for i, gpu in enumerate(devices)]
        while not all(task.done() for task in tasks):
            complete = sum(Path(job['output']).exists() for job in jobs)
            print(f'MultiConIR {split}: {complete}/{len(jobs)}; {(time.monotonic()-started)/60:.1f} min', flush=True)
            time.sleep(10)
        for task in tasks:
            task.result()
    records = [read(job['output']) for job in jobs]
    frame = pd.DataFrame([{k: row[k] for k in ('name', 'seed', 'alpha', 'V', 'config', 'split')}
                          | row['metrics'] for row in records])
    frame.to_csv(directory / 'live_metrics.csv', index=False)
    return frame


def load_plans(root):
    work = root / 'logs/retrain'
    plans = [read(work / name / 'plan.json') for name in
             ('multiconir-binary-metric-selection-20261222', 'multiconir-gold-metric-selection-20261222')]
    for plan in plans:
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen experiment changed: {path}')
        if 'selection_mode' in plan:
            if plan['selection_mode'] != 'per_metric_three_seed_mean':
                raise ValueError('Unexpected GOLD selection protocol')
        elif plan['selection_seed'] != 42 or plan['selection_metric'] != 'recall_at_5':
            raise ValueError('Unexpected standard-loss selection protocol')
    return plans


def select_metric_cells(plan, validation):
    choices, declarations = {}, []
    for style in plan['styles']:
        cells = []
        for cell in plan['cells']:
            if cell['style'] != style:
                continue
            group = validation[validation['config'].isin(cell['configs'])]
            if len(group) != 3 or set(group['seed']) != {42, 43, 44}:
                raise ValueError('Selection requires every setting across all three seeds')
            row = dict(cell, validation_mean={metric: float(group[metric].mean()) for metric in METRICS})
            cells.append(row)
            declarations.append(row)
        choices[style] = {metric: max(cells, key=lambda row: row['validation_mean'][metric]) for metric in METRICS}
    return choices, declarations


def run_benchmarks(root, run, gpus, reference_validation=None):
    root, run = Path(root), Path(run)
    run.mkdir(parents=True, exist_ok=True)
    work = root / 'logs/retrain'
    plans = load_plans(root)
    core_paths = [p for name in ('multiconir-gte-base-1epoch-20261201', 'multiconir-gte-base-1epoch-seeds43-44')
                  for p in read(work / name / 'plan.json')['configs']]
    if reference_validation is None or not set(METRICS) <= set(reference_validation.columns):
        validation = infer(root, run, core_paths, 'validation', gpus)
    else:
        validation = reference_validation.copy()
        if set(validation['config']) != set(core_paths):
            raise ValueError('Validation frame does not match the complete frozen grid')
    means = validation[validation['alpha'] > 0].groupby(['alpha', 'V'])[list(METRICS)].mean().reset_index()
    means['abs_V'] = means['V'].abs()
    gold = {metric: means.sort_values([metric, 'alpha', 'abs_V', 'V'], ascending=[False, True, False, True]).iloc[0]
            for metric in METRICS}
    sweep_paths = [p for plan in plans for p in
                   (plan['all_configs'] if 'selection_mode' in plan else plan['initial_configs'])]
    sweep = infer(root, run, sweep_paths, 'validation', gpus)
    choices, declarations = select_metric_cells(plans[0], sweep)
    gold_losses, gold_declarations = select_metric_cells(plans[1], sweep)
    declarations.extend(gold_declarations)
    (run / 'standard_loss_validation_sweep.json').write_text(json.dumps(declarations, indent=2))
    selection = {'standard_losses': choices,
                 'gold': {metric: dict(alpha=float(row['alpha']), V=float(row['V']),
                                       mean_validation_score=float(row[metric])) for metric, row in gold.items()},
                 'gold_losses': gold_losses}
    (run / 'benchmark_selection_before_test.json').write_text(json.dumps(selection, indent=2))
    fixed = read(work / 'recall10-20261222/plan.json')['fixed_test_jobs']
    methods = {job['config']: job['method'] for job in fixed if job['benchmark'] == 'multiconir'
               and 'BM25' not in job['method']}
    methods = {path: 'InfoNCE' if name == 'InfoNCE + supplied negatives' else name
               for path, name in methods.items()}
    settings = {(float(row['alpha']), float(row['V'])) for row in gold.values()}
    gold_paths = [p for p in core_paths if (read(p)['alpha'], read(p)['V']) in settings]
    selected_losses = {**choices, **gold_losses}
    loss_paths = [path for group in selected_losses.values() for cell in group.values() for path in cell['configs']]
    tests = infer(root, run, [*methods, *gold_paths, *loss_paths], 'test', gpus)
    rows = []
    for method in dict.fromkeys(methods.values()):
        group = tests[tests['config'].isin([p for p, label in methods.items() if label == method])]
        if len(group) != 3 or set(group['seed']) != {42, 43, 44}:
            raise ValueError(f'Incomplete three-seed comparison: {method}')
        rows.append(dict(method=method, **{metric: 100 * float(group[metric].mean()) for metric in METRICS}))
    row = {'method': 'InfoNCE-GOLD'}
    for metric, setting in gold.items():
        group = tests[(tests['alpha'] == setting['alpha']) & (tests['V'] == setting['V'])]
        if len(group) != 3 or set(group['seed']) != {42, 43, 44}:
            raise ValueError('Incomplete GOLD setting')
        row[metric] = 100 * float(group[metric].mean())
    rows.append(row)
    for style, selected in selected_losses.items():
        row = {'method': NAMES[style]}
        for metric, cell in selected.items():
            group = tests[tests['config'].isin(cell['configs'])]
            if len(group) != 3 or set(group['seed']) != {42, 43, 44}:
                raise ValueError('Incomplete selected GOLD loss setting')
            row[metric] = 100 * float(group[metric].mean())
        rows.append(row)
    table = ordered_table(pd.DataFrame(rows).set_index('method')[list(METRICS)])
    baseline = table.loc['InfoNCE']
    deltas = table.subtract(baseline)
    table.to_csv(run / 'multiconir_full_benchmark.csv')
    deltas.to_csv(run / 'multiconir_full_benchmark_deltas.csv')
    return table, deltas, selection, sweep, tests
