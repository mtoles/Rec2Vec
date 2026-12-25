"""Run the frozen synthetic sweep, validation selection, and linear probes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from utils.synthetic_attribute_protocol import ROOT, SEEDS, digest, prepare, read, write


def environment():
    packages = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201/python-packages'
    return dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(packages))),
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                TOKENIZERS_PARALLELISM='false', WANDB_CONSOLE='off',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HF_HUB_OFFLINE='1')


def run_training_phase(work, paths, mode, per_gpu):
    def launch(path, gpu):
        config = read(path)
        output = Path(config['output'])
        marker = output / ('complete.json' if mode == 'train' else 'selected_complete.json')
        if marker.exists():
            if read(marker)['config_sha256'] != digest(path) or read(output / 'config.json') != config:
                raise ValueError('Completed job uses another configuration')
            return
        env = dict(environment(), CUDA_VISIBLE_DEVICES=str(gpu))
        command = [sys.executable, '-B', '-u', '-m', 'utils.synthetic_attribute_training',
                   '--config', path, '--mode', mode]
        with (work / 'jobs' / f'{config["name"]}_{mode}.log').open('w') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{mode} failed for {config["name"]}; inspect {work}/jobs')
        print(json.dumps({'phase': mode, 'complete': config['name']}), flush=True)

    def gpu_jobs(gpu):
        with ThreadPoolExecutor(max_workers=per_gpu) as executor:
            tasks = [executor.submit(launch, path, gpu) for path in paths[gpu::8]]
            for task in tasks:
                task.result()

    write(work / 'status.json', {'phase': mode, 'jobs': len(paths), 'status': 'running'})
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(gpu_jobs, range(8)))


def select(work, plan):
    table, selections = [], {}
    initial_hashes = set()
    initial_scores = {}
    for recipe in plan['recipes']:
        paths = [path for path in plan['configs'] if read(path)['cell'] == recipe['cell']]
        if [read(path)['seed'] for path in paths] != list(SEEDS):
            raise ValueError('Missing ordered seed results')
        values = []
        for path in paths:
            config = read(path)
            output = Path(config['output'])
            complete = read(output / 'complete.json')
            if complete['config_sha256'] != digest(path) or complete['steps'] != config['optimizer_steps']:
                raise ValueError('Training run does not match its configuration')
            history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
            if [record['train/step'] for record in history] != list(range(1, config['optimizer_steps'] + 1)):
                raise ValueError('Incomplete training history')
            if not all(math.isfinite(value) for record in history for value in record.values()):
                raise ValueError('Nonfinite training diagnostics')
            initial_hashes.add(complete['initial_encoder_sha256'])
            first_scores = [history[0][key] for key in ('train/positive_cosine', 'train/designated_negative_cosine')]
            if config['seed'] in initial_scores:
                np.testing.assert_allclose(first_scores, initial_scores[config['seed']], rtol=0, atol=1e-6)
            else:
                initial_scores[config['seed']] = first_scores
            values.append(complete['validation_ndcg'])
        table.append(dict(recipe, configs=paths, validation_ndcg=float(np.mean(values)), seed_ndcg=values))
    if len(initial_hashes) != 1:
        raise ValueError('Encoders did not start from identical pretrained weights')
    write(work / 'training_audit.json', {'initial_encoder_sha256': next(iter(initial_hashes)),
                                       'matched_first_forward_by_seed': initial_scores,
                                       'all_histories_complete_and_finite': True})
    for method in ('MSE', 'MSE-GOLD'):
        selections[method] = max((cell for cell in table if cell['method'] == method), key=lambda cell: cell['validation_ndcg'])
    write(work / 'validation_grid.json', table)
    selection_file = work / 'selection_before_test.json'
    if selection_file.exists() and read(selection_file) != selections:
        raise ValueError('Frozen selection changed after test evaluation')
    write(selection_file, selections)
    print(json.dumps({'selection_before_test': selections}), flush=True)
    return selections


def run_probes(work, outputs, dataset):
    def launch(output):
        env = dict(environment(), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   CUDA_VISIBLE_DEVICES='')
        command = [sys.executable, '-B', '-u', '-m', 'utils.synthetic_attribute_probes',
                   '--output', str(output), '--dataset', str(dataset)]
        with (work / 'jobs' / f'{output.name}_probes.log').open('w') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Probe fit failed for {output}; inspect {work}/jobs')
        print(json.dumps({'probes_complete': output.name}), flush=True)
    write(work / 'status.json', {'phase': 'linear_probes', 'jobs': len(outputs), 'status': 'running'})
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(launch, outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/synthetic-attributes-mse-20261223')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset/processed/synthetic-attributes-20-10000-v1')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--per-gpu', type=int, default=3)
    args = parser.parse_args()
    work, dataset = args.work.resolve(), args.dataset.resolve()
    plan = prepare(work, dataset)
    if args.prepare_only:
        print(json.dumps({'configs': len(plan['configs']), 'plan': str(work / 'plan.json')}), flush=True)
        return
    run_training_phase(work, plan['configs'], 'train', args.per_gpu)
    selection = select(work, plan)
    selected = [path for cell in selection.values() for path in cell['configs']]
    run_training_phase(work, selected, 'selected', args.per_gpu)
    reference = selected[0]
    command = [sys.executable, '-B', '-u', '-m', 'utils.synthetic_attribute_training',
               '--config', reference, '--mode', 'untrained']
    with (work / 'jobs/untrained.log').open('w') as handle:
        subprocess.run(command, cwd=ROOT, env=dict(environment(), CUDA_VISIBLE_DEVICES='0'),
                       stdout=handle, stderr=subprocess.STDOUT, check=True)
    outputs = [Path(read(path)['output']) for path in selected] + [work / 'untrained']
    run_probes(work, outputs, dataset)
    from utils.synthetic_attribute_probes import report
    report(work)
    write(work / 'complete.json', {'trained_models': len(plan['configs']), 'selected_models': len(selected),
                                  'seeds': list(SEEDS), 'selection_sha256': digest(work / 'selection_before_test.json')})
    write(work / 'status.json', {'status': 'complete'})


if __name__ == '__main__':
    main()
