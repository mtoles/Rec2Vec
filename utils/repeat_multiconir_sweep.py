"""Repeat the frozen MultiConIR grid with new training seeds and summarize all seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading

import numpy as np
import pandas as pd

from utils.run_multiconir_sweep import run_job
from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('precision_at_1', 'recall_at_5', 'adjacent_win_rate', 'complete_ordering', 'ndcg_at_11')


def repeat_config(original, seed, models_root, source_hashes):
    if original['seed'] != 42 or seed <= 42:
        raise ValueError('Repeat the seed-42 reference using a new training seed')
    name = original['name'].rsplit('_seed', 1)[0] + f'_seed{seed}'
    return dict(original, seed=seed, name=name, output=str(models_root / name),
                source_sha256=source_hashes, wandb_mode='offline', wandb_entity='mattslab')


def validate_reference(reference):
    plan = json.loads((reference / 'plan.json').read_text())
    complete = json.loads((reference / 'complete.json').read_text())
    if complete['runs'] != 85 or not complete['validation_only']:
        raise ValueError('Expected the completed 85-run validation reference')
    source = Path(plan['source'])
    for relative, expected in plan['source_sha256'].items():
        if digest(source / relative) != expected:
            raise ValueError(f'Frozen training source changed: {relative}')
    configs = [Path(path) for path in plan['configs']]
    if len(configs) != 85:
        raise ValueError('Expected 85 reference configurations')
    original = [json.loads(path.read_text()) for path in configs]
    if len({(row['alpha'], row['V']) for row in original}) != 85:
        raise ValueError('Duplicate reference settings')
    dataset = Path(original[0]['dataset'])
    for relative, expected in plan['dataset_sha256'].items():
        if digest(dataset / relative) != expected:
            raise ValueError(f'Dataset changed: {relative}')
    for config in original:
        output = Path(config['output'])
        result = json.loads((output / 'complete.json').read_text())
        if (json.loads((output / 'config.json').read_text()) != config
                or result['config_sha256'] != digest(output / 'config.json')):
            raise ValueError(f'Reference run configuration changed: {output}')
        if config['seed'] != 42 or config['batch_seed'] != 42 or config['epochs'] != 1:
            raise ValueError('Unexpected reference seed, batches, or epoch budget')
    return plan, configs, original


def prepare(reference, work, seeds, resume=False):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed <= 42 for seed in seeds):
        raise ValueError('Supply distinct new training seeds greater than 42')
    base, reference_configs, originals = validate_reference(reference)
    if (work / 'plan.json').exists():
        if not resume:
            raise FileExistsError('Use --resume for an existing repeat plan')
        plan = json.loads((work / 'plan.json').read_text())
        if (plan['reference_plan_sha256'] != digest(reference / 'plan.json')
                or plan['seeds'] != seeds or plan['source_sha256'] != base['source_sha256']):
            raise ValueError('Repeat plan does not match the frozen reference and requested seeds')
        return plan, [Path(path) for path in plan['configs']]
    if work.exists():
        raise FileExistsError(f'Use a new repeat directory: {work}')
    work.mkdir(parents=True)
    (work / 'configs').mkdir()
    (work / 'jobs').mkdir()
    dependencies = (reference / 'python-packages').resolve()
    (work / 'python-packages').symlink_to(dependencies, target_is_directory=True)
    models_root = ROOT / 'models' / work.name
    configs = []
    for original in originals:
        for seed in seeds:
            config = repeat_config(original, seed, models_root, base['source_sha256'])
            path = work / 'configs' / f'{config["name"]}.json'
            write_json(path, config)
            configs.append(path)
    plan = {'configs': list(map(str, configs)), 'runs': len(configs), 'seeds': seeds,
            'reference_work': str(reference), 'reference_configs': list(map(str, reference_configs)),
            'reference_plan_sha256': digest(reference / 'plan.json'),
            'reference_config_sha256': {str(path): digest(path) for path in reference_configs},
            'source': base['source'], 'source_sha256': base['source_sha256'],
            'dataset_sha256': base['dataset_sha256'], 'dependencies': str(dependencies),
            'epochs': 1, 'batch_seed': 42, 'validation_only': True, 'wandb_mode': 'offline',
            'implementation_sha256': digest(__file__)}
    write_json(work / 'plan.json', plan)
    return plan, configs


def summarize(reference_configs, repeat_configs, seeds, work):
    records = []
    hashes = {}
    for path in [*reference_configs, *repeat_configs]:
        config = json.loads(Path(path).read_text())
        output = Path(config['output'])
        result = json.loads((output / 'complete.json').read_text())
        if (json.loads((output / 'config.json').read_text()) != config
                or result['config_sha256'] != digest(output / 'config.json')):
            raise ValueError(f'Result configuration mismatch: {output}')
        if result['training']['optimizer_steps'] != 346:
            raise ValueError(f'Incomplete training budget: {output}')
        records.append({'alpha': config['alpha'], 'V': config['V'], 'seed': config['seed'],
                        'output': str(output), **result['validation']})
        hashes[str(output / 'complete.json')] = digest(output / 'complete.json')
    frame = pd.DataFrame(records)
    expected_seeds = {42, *seeds}
    if (len(frame) != 85 * len(expected_seeds) or set(frame['seed']) != expected_seeds
            or frame.duplicated(['alpha', 'V', 'seed']).any()
            or not np.isfinite(frame[list(METRICS)].to_numpy()).all()):
        raise ValueError('Missing, duplicate, or non-finite seed results')
    baseline = frame[frame['alpha'] == 0].set_index('seed')
    if len(baseline) != len(expected_seeds):
        raise ValueError('Expected one baseline per seed')
    summary = []
    for (alpha, value), cell in frame.groupby(['alpha', 'V'], sort=True):
        if set(cell['seed']) != expected_seeds:
            raise ValueError(f'Missing seed in alpha={alpha}, V={value}')
        record = {'alpha': float(alpha), 'V': float(value), 'seeds': len(expected_seeds)}
        for metric in METRICS:
            paired = [row[metric] - baseline.loc[row['seed'], metric] for row in cell.to_dict('records')]
            record.update({metric: float(cell[metric].mean()), metric + '_std': float(cell[metric].std(ddof=1)),
                           metric + '_delta_pp': float(100 * np.mean(paired)),
                           metric + '_delta_std_pp': float(100 * np.std(paired, ddof=1))})
        summary.append(record)
    result = pd.DataFrame(summary)
    frame.to_csv(work / 'seed_results.csv', index=False)
    result.to_csv(work / 'summary.csv', index=False)
    graded = [row for row in summary if row['alpha'] > 0]
    report = {'seeds': sorted(expected_seeds), 'runs': len(frame), 'epochs': 1, 'batch_seed': 42,
              'validation_only': True, 'baseline': next(row for row in summary if row['alpha'] == 0),
              'best_by_mean': {metric: max(graded, key=lambda row: row[metric]) for metric in METRICS},
              'result_sha256': hashes,
              'statistics': 'Mean and sample standard deviation across seeds; differences pair each setting with its same-seed baseline.'}
    write_json(work / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201')
    parser.add_argument('--work-root', type=Path, default=ROOT / 'logs/retrain/multiconir-gte-base-1epoch-seeds43-44')
    parser.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    parser.add_argument('--gpus', nargs='+', default=list(map(str, range(8))))
    parser.add_argument('--jobs-per-gpu', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or args.jobs_per_gpu < 1:
        raise ValueError('Supply distinct GPU indices and positive jobs per GPU')
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    work = args.work_root.resolve()
    plan, configs = prepare(args.reference.resolve(), work, args.seeds, args.resume)
    source = Path(plan['source'])
    write_json(work / 'controller.json', {'implementation_sha256': digest(__file__),
                                         'job_runner_sha256': digest(ROOT / 'utils/run_multiconir_sweep.py'),
                                         'jobs_per_gpu': args.jobs_per_gpu, 'gpus': args.gpus,
                                         'allocator': 'expandable_segments:True', 'wandb_mode': 'offline'})
    write_json(work / 'status.json', {'status': 'running', 'planned_runs': len(configs), 'seeds': args.seeds,
                                     'max_concurrent_jobs': len(args.gpus) * args.jobs_per_gpu})
    stop, lock = threading.Event(), threading.Lock()
    pending = list(configs)

    def worker(gpu):
        while not stop.is_set():
            with lock:
                if not pending:
                    return
                config = pending.pop(0)
            run_job(config, gpu, work, source, verify_logging=False)
    slots = [gpu for gpu in args.gpus for _ in range(args.jobs_per_gpu)]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        tasks = [pool.submit(worker, gpu) for gpu in slots]
        for task in as_completed(tasks):
            if task.exception() is not None:
                stop.set()
            task.result()
    summarize([Path(path) for path in plan['reference_configs']], configs, args.seeds, work)
    write_json(work / 'complete.json', {'new_runs': len(configs), 'total_runs': len(configs) + 85,
                                       'seeds': [42, *args.seeds], 'validation_only': True,
                                       'wandb_verification_pending': True})
    write_json(work / 'status.json', {'status': 'complete', 'new_runs': len(configs), 'seeds': args.seeds})


if __name__ == '__main__':
    main()
