"""Run the released Gienapp loss through the frozen MultiConIR trainer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import difflib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import numpy as np

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201'
REPEAT = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-seeds43-44'
REFERENCE_TEST = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-test'
REVISION = '76fc0d9e1928795903c348986b98a17509242e70'
METRICS = ('precision_at_1', 'recall_at_5', 'adjacent_win_rate', 'complete_ordering', 'ndcg_at_11')


def read(path):
    return json.loads(Path(path).read_text())


def prepare(work):
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen experiment changed: {path}')
        return plan
    reference = read(REFERENCE / 'plan.json')
    repeat = read(REPEAT / 'plan.json')
    for relative, expected in reference['source_sha256'].items():
        if digest(Path(reference['source']) / relative) != expected:
            raise ValueError(f'Reference training source changed: {relative}')
    work.mkdir(parents=True, exist_ok=True)
    for directory in ('source', 'configs', 'jobs'):
        (work / directory).mkdir()
    source = work / 'source'
    for relative in reference['source_sha256']:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(reference['source']) / relative, destination)
    for relative in ('utils/gienapp_multiconir.py', 'utils/run_gienapp_multiconir.py',
                     'utils/sync_gte_wandb.py', 'third_party/gienapp/loss.py',
                     'third_party/gienapp/LICENSE', 'third_party/gienapp/UPSTREAM.md'):
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (source / 'utils/__init__.py').touch()
    trainer = source / 'utils/train_multiconir.py'
    original = trainer.read_text()
    old = "            loss, ordinary = multiconir_objective(scores, distances, config['alpha'], config['V'], config['score_scale'])"
    new = '            loss, ordinary = gienapp_objective(embeddings, scores, distances, config)'
    if original.count(old) != 1:
        raise ValueError('Reference loss call is not the expected one')
    modified = original.replace(old, new).replace(
        'from utils.multiconir import batch_plan, materialize_batch, validate_families',
        'from utils.gienapp_multiconir import gienapp_objective\nfrom utils.multiconir import batch_plan, materialize_batch, validate_families')
    trainer.write_text(modified)
    (work / 'trainer.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), modified.splitlines(keepends=True),
        fromfile='original/utils/train_multiconir.py', tofile='gienapp/utils/train_multiconir.py')))
    (work / 'python-packages').symlink_to((REFERENCE / 'python-packages').resolve(), target_is_directory=True)
    hashes = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    original_configs = [read(p) for p in [*reference['configs'], *repeat['configs']]]
    baselines = {c['seed']: c for c in original_configs if c['alpha'] == 0}
    if set(baselines) != {42, 43, 44}:
        raise ValueError('Missing matched baseline configuration')
    baseline_keys = ('dataset', 'model_name', 'model_revision', 'max_length', 'epochs', 'batch_seed',
                     'optimizer_steps', 'queries_per_batch', 'documents_per_batch',
                     'hard_negatives_per_query', 'gradient_accumulation_steps', 'learning_rate',
                     'weight_decay', 'warmup_steps', 'max_grad_norm', 'bf16_encoder', 'score_scale')
    configs = []
    for seed, baseline in sorted(baselines.items()):
        name = f'gienapp_distributed_seed{seed}'
        config = dict(baseline, name=name, output=str(ROOT / 'models' / work.name / name),
                      source_sha256=hashes, wandb_group=work.name, wandb_mode='offline', wandb_entity='mattslab',
                      loss={'method': 'Gienapp released distributed', 'upstream_revision': REVISION,
                            'target': 'distributed', 'in_batch': False, 'error_fn': 'l2',
                            'physical_queries': 4, 'physical_documents': 32, 'triplets': 28,
                            'target_gradients': True, 'broadcasting': 'unchanged from released implementation',
                            'alpha_and_V': 'Inherited baseline fields unused by Gienapp loss'},
                      baseline_reference=baseline['output'])
        config['package_versions'] = dict(baseline['package_versions'], **{
            'torchmetrics': '1.3.0', 'lightning-utilities': '0.10.0', 'setuptools': '69.5.1'})
        if any(config[key] != baseline[key] for key in baseline_keys):
            raise ValueError('Matched training setting changed')
        path = work / 'configs' / f'{name}.json'
        write_json(path, config)
        configs.append(str(path))
    val_summary = read(REPEAT / 'summary.json')
    references = []
    for metric in METRICS:
        winner = val_summary['best_by_mean'][metric]
        for seed in (42, 43, 44):
            for strategy in ('infonce', 'gold'):
                matches = [c for c in original_configs if c['seed'] == seed and (
                    c['alpha'] == 0 if strategy == 'infonce' else
                    (c['alpha'], c['V']) == (winner['alpha'], winner['V']))]
                if len(matches) != 1:
                    raise ValueError('Ambiguous reference checkpoint')
                config = matches[0]
                path = REFERENCE_TEST / f'{config["name"]}.json'
                result = read(path)
                if (result['seed'], result['alpha'], result['V']) != (seed, config['alpha'], config['V']):
                    raise ValueError('Reference test result does not match selected model')
                references.append({'metric': metric, 'strategy': strategy, 'seed': seed,
                    'alpha': config['alpha'], 'V': config['V'], 'result_path': str(path),
                    'result_sha256': digest(path), 'score': result['test']['metrics'][metric]})
    plan = {'configs': configs, 'source': str(source), 'upstream_revision': REVISION,
            'reference_plan_sha256': digest(REFERENCE / 'plan.json'), 'seeds': [42, 43, 44],
            'objective': 'Released distributed/l2/in_batch=False, unchanged',
            'adaptation': 'Reuse the unchanged 4-query/32-document forward pass; repeat each query and positive for its seven existing negatives to form 28 triplets',
            'comparison': 'Same data, model, learning rate, optimizer, schedule, batch plan, epoch budget and final checkpoint as InfoNCE; no tuning',
            'references': references, 'source_hashes': hashes,
            'frozen_hashes': {str(p): digest(p) for p in [work / 'trainer.patch',
                *[Path(p) for p in configs], *[source / relative for relative in hashes]]}}
    write_json(work / 'plan.json', plan)
    return plan


def environment(work, plan, gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        TOKENIZERS_PARALLELISM='false', WANDB_CONSOLE='off', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        PYTHONPATH=os.pathsep.join((plan['source'], str(work / 'extra-packages'), str(work / 'python-packages'))))


def evaluate_test(config):
    import torch
    from datasets import load_from_disk
    from sentence_transformers import SentenceTransformer
    from utils.multiconir import validate_families
    from utils.train_multiconir import evaluate
    for package, expected in config['package_versions'].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f'Experiment dependency changed: {package}')
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(config['output'])
    families = load_from_disk(str(Path(config['dataset']) / 'families')).to_list()
    validate_families(families)
    test = [r for r in families if r['split'] == 'test']
    model = SentenceTransformer(str(output / 'final'), device=config['device'], local_files_only=True,
                                model_kwargs={'attn_implementation': 'sdpa'})
    model.max_seq_length = config['max_length']
    result = evaluate(model, test, config)
    result['checkpoint_sha256'] = digest(output / 'final/model.safetensors')
    result['config_sha256'] = digest(output / 'config.json')
    write_json(output / 'test.json', result)
    print(json.dumps({'event': 'test_complete', 'name': config['name'], **result['metrics']}), flush=True)


def report(work, plan):
    from scipy.stats import ttest_1samp
    rows = []
    for metric in METRICS:
        gienapp = {}
        for path in plan['configs']:
            config = read(path)
            output = Path(config['output'])
            complete = read(output / 'complete.json')
            history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
            if (complete['config_sha256'] != digest(output / 'config.json') or
                    len(history) != 346 or [r['train/step'] for r in history] != list(range(1, 347))):
                raise ValueError('Incomplete or mismatched trained model')
            gienapp[config['seed']] = read(output / 'test.json')['metrics'][metric]
        refs = [r for r in plan['references'] if r['metric'] == metric]
        for reference in refs:
            if digest(reference['result_path']) != reference['result_sha256']:
                raise ValueError('Reference result changed')
        base = {r['seed']: r['score'] for r in refs if r['strategy'] == 'infonce'}
        gold = {r['seed']: r['score'] for r in refs if r['strategy'] == 'gold'}
        difference = np.array([100 * (gold[seed] - gienapp[seed]) for seed in (42, 43, 44)])
        row = {'metric': metric, 'infonce_test': float(np.mean(list(base.values()))),
               'gienapp_test': float(np.mean(list(gienapp.values()))), 'gold_test': float(np.mean(list(gold.values()))),
               'gold_alpha': next(r['alpha'] for r in refs if r['strategy'] == 'gold'),
               'gold_V': next(r['V'] for r in refs if r['strategy'] == 'gold'),
               'gienapp_minus_infonce_pp': float(100 * np.mean([gienapp[s] - base[s] for s in base])),
               'gold_minus_gienapp_pp': float(difference.mean()), 'gold_minus_gienapp_seed_deltas_pp': difference.tolist()}
        if np.max(np.abs(difference)) <= 1e-12:
            row['p_gold_gt_gienapp_one_sided'] = 1.
        elif np.ptp(difference) <= 1e-12:
            row['p_gold_gt_gienapp_one_sided'] = None
        else:
            row['p_gold_gt_gienapp_one_sided'] = float(ttest_1samp(difference, 0, alternative='greater').pvalue)
        rows.append(row)
    write_json(work / 'comparison.json', rows)
    with (work / 'comparison.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


def run(work, plan):
    lock = threading.Lock()
    completed = []
    def launch(index, path):
        config = read(path)
        output = Path(config['output'])
        for stage in ('train', 'test'):
            marker = output / ('complete.json' if stage == 'train' else 'test.json')
            if marker.exists():
                if read(output / 'config.json') != config:
                    raise ValueError('Completed model configuration changed')
                continue
            command = [sys.executable, '-B', '-u', '-m',
                       'utils.train_multiconir' if stage == 'train' else 'utils.run_gienapp_multiconir',
                       '--config' if stage == 'train' else '--evaluate-config', str(path)]
            with (work / 'jobs' / f'{config["name"]}_{stage}.log').open('w') as handle:
                result = subprocess.run(command, cwd=plan['source'], env=environment(work, plan, index),
                                        stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{stage} failed: {config["name"]}; inspect jobs/')
        with lock:
            completed.append(config['name'])
            write_json(work / 'status.json', {'status': 'running', 'complete': len(completed), 'total': 3})
    write_json(work / 'status.json', {'status': 'running', 'complete': 0, 'total': 3})
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(launch, i, path) for i, path in enumerate(plan['configs'])]
        for task in tasks:
            task.result()
    report(work, plan)
    write_json(work / 'complete.json', {'new_runs': 3, 'epochs': 1, 'seeds': [42, 43, 44],
               'method': 'Gienapp released distributed', 'reference_test_results_reused': True})
    write_json(work / 'status.json', {'status': 'complete', 'complete': 3, 'total': 3})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/multiconir-gte-gienapp-distributed-20261207')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--evaluate-config', type=Path)
    args = parser.parse_args()
    if args.evaluate_config is not None:
        evaluate_test(read(args.evaluate_config))
        return
    work = args.work.resolve()
    plan = prepare(work)
    if not args.prepare_only:
        run(work, plan)


if __name__ == '__main__':
    main()
