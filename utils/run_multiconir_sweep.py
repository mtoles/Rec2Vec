"""Run the one-epoch seed-42 MultiConIR sweep with frozen sources and W&B checks."""

import argparse
import difflib
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from datasets import load_from_disk
import wandb

from utils.alpha_infonce import ALPHAS
from utils.multiconir import batch_plan, validate_families
from utils.signed_v12 import SIGNED_V_VALUES
from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('utils/multiconir.py', 'utils/multiconir_training.py', 'utils/train_multiconir.py',
           'utils/run_multiconir_sweep.py', 'utils/alpha_infonce.py', 'utils/signed_v12.py')


def grid():
    return [(0.0, 1.0), *[(alpha, value) for alpha in ALPHAS if alpha > 0 for value in SIGNED_V_VALUES]]


def number(value):
    return f'{value:g}'.replace('-', 'neg').replace('.', 'p')


def verify_wandb(output):
    metadata = json.loads((output / 'wandb.json').read_text())
    local = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
    keys = ['train/step', 'train/loss', 'train/infonce_loss']
    remote = []
    for attempt in range(12):
        remote = wandb.Api(timeout=30).run(metadata['path']).history(keys=keys, samples=1000, pandas=False)
        if len(remote) == len(local):
            break
        if attempt < 11:
            time.sleep(5)
    if len(remote) != len(local):
        raise ValueError(f'W&B history length differs: local={len(local)}, remote={len(remote)}: {metadata["url"]}')
    for expected, actual in zip(local, sorted(remote, key=lambda row: row['train/step'])):
        for key in keys:
            if not math.isclose(expected[key], actual[key], rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f'W&B mismatch at step {expected["train/step"]}: {key}')
    report = {'url': metadata['url'], 'verified_steps': len(local), 'keys': keys,
              'local_and_remote_match': True,
              'first_10_mean_loss': sum(row['train/loss'] for row in local[:10]) / len(local[:10]),
              'last_10_mean_loss': sum(row['train/loss'] for row in local[-10:]) / len(local[-10:])}
    write_json(output / 'verified_logging.json', report)
    print(json.dumps({'event': 'wandb_verified', 'run': output.name, **report}), flush=True)


def prepare(args):
    work = args.work_root.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'plan.json').exists():
        if not args.resume:
            raise FileExistsError('A sweep plan already exists; pass --resume to use its frozen configs')
        plan = json.loads((work / 'plan.json').read_text())
        source = Path(plan['source'])
        for relative, expected in plan['source_sha256'].items():
            if digest(source / relative) != expected:
                raise ValueError(f'Frozen source changed: {relative}')
        for relative, expected in plan['dataset_sha256'].items():
            if digest(args.dataset / relative) != expected:
                raise ValueError(f'Dataset changed: {relative}')
        configs = [Path(path) for path in plan['configs']]
        return work, source, configs
    info = json.loads(args.model_info.read_text())
    if any(record['documents_over_limit'] or record['queries_over_limit'] for record in info['token_audit'].values()):
        raise ValueError('The selected model would truncate source text')
    families = load_from_disk(str(args.dataset / 'families')).to_list()
    validate_families(families)
    steps = len(batch_plan([row for row in families if row['split'] == 'train'], seed=42))
    source = work / 'source'
    source.mkdir()
    for relative in SOURCES:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (source / 'utils/__init__.py').touch()
    source_hashes = {relative: digest(source / relative) for relative in SOURCES}
    dataset_files = ['report.json', 'split_manifest.json',
                     *[str(path.relative_to(args.dataset)) for path in sorted((args.dataset / 'families').iterdir()) if path.is_file()],
                     *[f'batches/{side}.jsonl' for side in ('train', 'validation', 'test')]]
    dataset_hashes = {relative: digest(args.dataset / relative) for relative in dataset_files}
    package_versions = {name: importlib.metadata.version(name) for name in (
        'torch', 'transformers', 'sentence-transformers', 'huggingface-hub', 'tokenizers', 'wandb', 'numpy')}
    models_root = ROOT / 'models' / work.name
    configs = []
    (work / 'configs').mkdir()
    (work / 'jobs').mkdir()
    for alpha, value in grid():
        name = 'baseline_seed42' if alpha == 0 else f'gold_a{number(alpha)}_v{number(value)}_seed42'
        config = {'name': name, 'dataset': str(args.dataset.resolve()), 'output': str(models_root / name),
                  'model_name': info['model'], 'model_revision': info['revision'], 'trust_remote_code': False,
                  'transformers_version': '5.18.0',
                  'package_versions': package_versions,
                  'max_length': info['max_length'], 'long_document_policy': 'No truncation; reject overlength inputs',
                  'alpha': alpha, 'V': value, 'score_scale': 20.0, 'epochs': 1, 'seed': 42, 'batch_seed': 42,
                  'optimizer_steps': steps, 'queries_per_batch': 4, 'documents_per_batch': 32,
                  'hard_negatives_per_query': 7, 'gradient_accumulation_steps': 1,
                  'learning_rate': 2e-5, 'weight_decay': 0.0, 'warmup_steps': math.ceil(0.1 * steps),
                  'max_grad_norm': 1.0, 'bf16_encoder': True, 'score_and_loss_dtype': 'float32',
                  'device': 'cuda:0', 'cpu_threads': 4, 'wandb_project': 'Rec2Vec', 'wandb_group': work.name,
                  'dataset_sha256': dataset_hashes, 'source_sha256': source_hashes,
                  'selection': 'Validation only; keep best nDCG@11, P@1, and Recall@5 configurations and shared baseline.',
                  'evaluation': 'All ten own hard negatives; full validation corpus for P@1 and Recall@5; no padding repeats.',
                  'checkpoint': 'Final checkpoint after one epoch; no checkpoint selection'}
        path = work / 'configs' / f'{name}.json'
        write_json(path, config)
        configs.append(path)
    write_json(work / 'plan.json', {'configs': list(map(str, configs)), 'runs': len(configs),
                                   'gpus': args.gpus, 'source': str(source),
                                   'dataset_sha256': dataset_hashes, 'source_sha256': source_hashes,
                                   'model_info': info, 'epochs': 1, 'seed': 42, 'optimizer_steps': steps})
    return work, source, configs


def offline_sources(work, source, configs):
    pending = [path for path in configs if not (Path(json.loads(path.read_text())['output']) / 'complete.json').exists()]
    if not pending or all('wandb_mode' in json.loads(path.read_text())
                          and json.loads(path.read_text())['wandb_mode'] == 'offline' for path in pending):
        return source
    for relative in ('utils/multiconir.py', 'utils/multiconir_training.py'):
        if digest(ROOT / relative) != digest(source / relative):
            raise ValueError(f'Scientific source changed before resuming: {relative}')
    previous = work / 'old' / f'before-parallel-{time.time_ns()}'
    previous.mkdir(parents=True)
    shutil.copy2(work / 'plan.json', previous / 'plan.json')
    replacement = work / f'source-parallel-{time.time_ns()}'
    replacement.mkdir()
    for relative in SOURCES:
        destination = replacement / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (replacement / 'utils/__init__.py').touch()
    hashes = {relative: digest(replacement / relative) for relative in SOURCES}
    for path in pending:
        config = json.loads(path.read_text())
        if Path(config['output']).exists():
            raise FileExistsError(f'Incomplete run needs review before resuming: {config["output"]}')
        shutil.copy2(path, previous / path.name)
        config.update(wandb_mode='offline', wandb_entity='mattslab', source_sha256=hashes)
        write_json(path, config)
    plan = json.loads((work / 'plan.json').read_text())
    plan.update(source=str(replacement), source_sha256=hashes, wandb_mode='offline',
                previous_plan=str(previous / 'plan.json'))
    write_json(work / 'plan.json', plan)
    difference = difflib.unified_diff((source / 'utils/train_multiconir.py').read_text().splitlines(True),
                                      (replacement / 'utils/train_multiconir.py').read_text().splitlines(True),
                                      fromfile=str(source / 'utils/train_multiconir.py'),
                                      tofile=str(replacement / 'utils/train_multiconir.py'))
    (work / 'offline-logging-change.diff').write_text(''.join(difference))
    return replacement


def run_job(config_path, gpu, work, source, verify_logging):
    config = json.loads(config_path.read_text())
    output = Path(config['output'])
    if (output / 'complete.json').exists():
        complete = json.loads((output / 'complete.json').read_text())
        if (json.loads((output / 'config.json').read_text()) != config
                or complete['config_sha256'] != digest(output / 'config.json')):
            raise ValueError(f'Completed run config changed: {output}')
        if verify_logging:
            verify_wandb(output)
        print(json.dumps({'event': 'reused', 'run': config['name']}), flush=True)
        return
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       TOKENIZERS_PARALLELISM='false', PYTHONPATH=os.pathsep.join((str(source), str(work / 'python-packages'))),
                       WANDB_CONSOLE='off')
    log = work / 'jobs' / f'{config["name"]}.log'
    print(json.dumps({'event': 'start', 'run': config['name'], 'gpu': gpu, 'log': str(log)}), flush=True)
    with log.open('w') as handle:
        result = subprocess.run([sys.executable, '-u', '-m', 'utils.train_multiconir', '--config', str(config_path)],
                                cwd=source, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        write_json(work / 'failure.json', {'run': config['name'], 'returncode': result.returncode, 'log': str(log)})
        raise RuntimeError(f'Training failed: {config["name"]}; see {log}')
    if verify_logging:
        verify_wandb(output)
    print(json.dumps({'event': 'completed', 'run': config['name'], 'gpu': gpu}), flush=True)


def select(configs, work):
    records = []
    for path in configs:
        config = json.loads(path.read_text())
        complete = json.loads((Path(config['output']) / 'complete.json').read_text())
        records.append({'config': str(path), 'alpha': config['alpha'], 'V': config['V'],
                        'output': config['output'], 'metrics': complete['validation']})
    graded = [row for row in records if row['alpha'] > 0]
    selected = {metric: max(graded, key=lambda row: row['metrics'][metric])
                for metric in ('ndcg_at_11', 'precision_at_1', 'recall_at_5')}
    selected['baseline'] = records[0]
    write_json(work / 'validation_results.json', records)
    write_json(work / 'selected.json', selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset/processed/multiconir-60-20-20')
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--model-info', type=Path, required=True)
    parser.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3', '4', '5', '6', '7'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--verify-wandb', action='store_true')
    args = parser.parse_args()
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or args.jobs_per_gpu < 1:
        raise ValueError('Supply distinct GPU indices')
    if args.offline and args.verify_wandb:
        raise ValueError('Sync offline runs before requesting W&B history verification')
    work, source, configs = prepare(args)
    if args.offline:
        source = offline_sources(work, source, configs)
    write_json(work / 'controller.json', {'source_sha256': digest(__file__), 'path': str(Path(__file__).resolve()),
                                         'jobs_per_gpu': args.jobs_per_gpu, 'gpus': args.gpus,
                                         'cuda_allocator': os.environ['PYTORCH_CUDA_ALLOC_CONF'] if 'PYTORCH_CUDA_ALLOC_CONF' in os.environ else 'default',
                                         'wandb_mode': 'offline' if args.offline else 'online',
                                         'verify_wandb': args.verify_wandb})
    write_json(work / 'status.json', {'status': 'running', 'jobs_per_gpu': args.jobs_per_gpu,
                                     'max_concurrent_jobs': len(args.gpus) * args.jobs_per_gpu,
                                     'wandb_mode': 'offline' if args.offline else 'online', 'planned_runs': len(configs)})
    stop = threading.Event()
    lock = threading.Lock()
    pending = list(configs)

    def worker(gpu):
        while not stop.is_set():
            with lock:
                if not pending:
                    return
                config = pending.pop(0)
            run_job(config, gpu, work, source, args.verify_wandb)
    slots = [gpu for gpu in args.gpus for _ in range(args.jobs_per_gpu)]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        tasks = [pool.submit(worker, gpu) for gpu in slots]
        for task in as_completed(tasks):
            if task.exception() is not None:
                stop.set()
            task.result()
    select(configs, work)
    write_json(work / 'complete.json', {'runs': len(configs), 'epochs': 1, 'seed': 42, 'validation_only': True,
                                       'wandb_verification_pending': not args.verify_wandb})
    write_json(work / 'status.json', {'status': 'complete', 'runs': len(configs),
                                     'wandb_verification_pending': not args.verify_wandb})


if __name__ == '__main__':
    main()
