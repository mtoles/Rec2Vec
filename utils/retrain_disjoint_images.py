"""Schedule disjoint image mining, training, and evaluation across available GPUs."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

from utils.build_disjoint_images import NEW_BASE, OLD_BASE, WORK
from utils.image_split import verify_image_splits

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT / '.venv/bin/python')
DATASET = str(NEW_BASE) + '_rephrased-in-context'
LOGS = Path('logs/image_disjoint')


def commands_for_condition(fields):
    modality, style, kind, v, extras = fields
    tokens = {} if extras == '-' else dict(t.split('=', 1) for t in extras.split(','))
    assert modality == 'multimodal' and kind == 'rephrased' and tokens['rephrase'] == 'in-context'
    negs = tokens['negs'] if 'negs' in tokens else 'labeled'
    variant = tokens['mining'] if 'mining' in tokens else ''
    suffix = {'labeled': '', 'random': '_random-rephrased', 'mined': '_mined-rephrased',
              'mixed': '_mixed-rephrased'}[negs]
    if variant: suffix += '_' + variant
    dataset = DATASET + suffix
    parts = ['multimodal', 'clip-ViT-B-32', style, Path(dataset).name, kind]
    if 'easy' in tokens: parts.append('easy-' + tokens['easy'])
    if v != '-': parts.append('V-' + v)
    for key in ['transform', 'order', 'seed']:
        if key in tokens and not (key == 'seed' and tokens[key] == '42'):
            parts.append(key + '-' + tokens[key])
    parts.append('note-paper')
    name = '__'.join(parts)
    run = 'models/' + name
    train = [PYTHON, '-B', '-u', 'train.py', '--modality', modality, '--training-style', style,
             '--dataset', dataset, '--output-dir', run, '--query-kind', kind, '--note', 'paper',
             '--save-strategy', 'no', '--save-total-limit', '1', '--wandb-group', 'paper-disjoint']
    if v != '-': train += ['--V', v]
    for key, flag in [('easy', '--easy-negative-value'), ('seed', '--seed'),
                      ('transform', '--distance-transform'), ('order', '--train-order')]:
        if key in tokens: train += [flag, tokens[key]]
    if negs == 'mixed': train += ['--unmeasured-negatives', 'easy']
    return name, dataset, train


def plan():
    content = Path('paper.sh').read_text()
    block = re.search(r'^CONDITIONS="\s*$(.*?)^"\s*$', content, re.M | re.S)[1]
    rows = [line.split() for line in block.splitlines() if line.strip().startswith('multimodal ')]
    jobs = {}
    random_path = DATASET + '_random-rephrased'
    jobs['random'] = {'kind': 'dataset', 'deps': [], 'output': random_path,
                      'commands': [[PYTHON, '-B', '-u', 'random_hard_negs.py', DATASET,
                                    '--modality', 'multimodal', '--query-kinds', 'rephrased']]}
    variants = [f'm{margin}_s{skip}' for margin in ['0.025', '0.05', '0.1', '0.2'] for skip in [0, 10]]
    for i, variant in enumerate(variants):
        margin, skip = variant[1:].split('_s')
        jobs['mine-' + variant] = {
            'kind': 'dataset', 'deps': [] if i == 0 else ['mine-' + variants[0]],
            'output': DATASET + '_mined-rephrased_' + variant,
            'commands': [[PYTHON, '-B', '-u', 'mine_hard_negs.py', DATASET, '--modality', 'multimodal',
                          '--query-kinds', 'rephrased', '--relative-margin', margin,
                          '--skip-survivors', skip, '--variant', variant, '--fallback', 'weakest',
                          '--batch-size', '128', '--workers', '4', '--query-batch-size', '256']]}
    variant = 'm0.025_s10'
    jobs['mix-' + variant] = {
        'kind': 'dataset', 'deps': ['mine-' + variant], 'output': DATASET + '_mixed-rephrased_' + variant,
        'commands': [[PYTHON, '-B', '-u', 'mix_hard_negs.py', DATASET, DATASET + '_mined-rephrased_' + variant]]}
    for fields in rows:
        name, dataset, train = commands_for_condition(fields)
        if name in jobs: continue
        dependency = []
        if dataset.endswith('_random-rephrased'): dependency = ['random']
        elif '_mined-rephrased_' in dataset: dependency = ['mine-' + dataset.split('_mined-rephrased_')[1]]
        elif '_mixed-rephrased_' in dataset: dependency = ['mix-' + dataset.split('_mixed-rephrased_')[1]]
        run = 'models/' + name
        commands = [train]
        for split in ['validation', 'test']:
            commands.append([PYTHON, '-B', '-u', 'test.py', '--modality', 'multimodal',
                             '--model-path', run + '/final', '--dataset', dataset, '--query-kind', 'rephrased',
                             '--run-dir', run, '--top-k', '100', '--split', split, '--batch-size', '128'])
        commands.append([PYTHON, '-B', '-u', 'test.py', '--modality', 'multimodal',
                         '--model-path', run + '/final', '--dataset', str(NEW_BASE) + '_human-matched-in-context',
                         '--query-kind', 'human', '--run-dir', run, '--top-k', '100', '--split', 'test',
                         '--distractor-dataset', dataset, '--distractor-query-kind', 'rephrased', '--batch-size', '128'])
        jobs[name] = {'kind': 'model', 'deps': dependency, 'output': run, 'commands': commands}
    return jobs


def verify_variant(path):
    ds = load_from_disk(path)
    counts = verify_image_splits(ds)
    base = load_from_disk(DATASET)
    cols = ['split', 'nl_query', 'rephrased_query', 'positive_example', 'negative_example']
    expected = [r for r in base.select_columns(cols) if r['split'] != 'train']
    actual = [r for r in ds.select_columns(cols) if r['split'] != 'train']
    assert actual == expected, f'Validation/test changed in {path}'
    shutil.copy2(WORK / 'image_hashes.json', Path(path) / 'image_hashes.json')
    (Path(path) / 'disjoint_audit.json').write_text(json.dumps({'split_rows': counts, 'overlap': 0}, indent=2) + '\n')


def archive_previous():
    manifest = WORK / 'archive.json'
    if manifest.exists(): return
    moved = []
    for path in sorted(Path('models').iterdir()):
        if not path.is_dir() or not path.name.startswith('multimodal__') or '_disjoint' in path.name: continue
        dest = path.parent / 'old' / WORK.name / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        path.rename(dest)
        moved.append([str(path), str(dest)])
    for folder in ['paper/figs', 'analysis/figs']:
        for path in sorted(Path(folder).iterdir()):
            if not path.is_file() or path.name.startswith(('embedding_fig', 'human_vs_synthetic_text')): continue
            dest = path.parent / 'old' / WORK.name / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)
            moved.append([str(path), str(dest)])
    manifest.write_text(json.dumps(moved, indent=2) + '\n')


def run_job(key, plan_file):
    job = json.loads(Path(plan_file).read_text())[key]
    for index, command in enumerate(job['commands']):
        marker = WORK / 'completed' / (key + f'.{index}.json')
        if marker.exists():
            assert json.loads(marker.read_text()) == command
            continue
        print(json.dumps({'command': command}), flush=True)
        subprocess.run(command, check=True)
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(json.dumps(command) + '\n')
    if job['kind'] == 'dataset': verify_variant(job['output'])
    else:
        for command in job['commands'][1:]:
            subdir = 'preds_human' if command[command.index('--query-kind')+1]=='human' else ('preds_val' if command[command.index('--split')+1]=='validation' else 'preds')
            assert (Path(job['output']) / subdir / 'meta.json').exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job')
    parser.add_argument('--phase', choices=['sweeps', 'full'], default='sweeps')
    parser.add_argument('--plan-file', default=str(WORK / 'jobs.json'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.job:
        run_job(args.job, args.plan_file)
        return
    jobs = plan()
    from utils.select_disjoint_images import condition_rows, sweep_rows, tokens_of
    if args.phase == 'sweeps':
        names = {commands_for_condition(f)[0] for f in sweep_rows()}
        jobs = {k: v for k,v in jobs.items() if v['kind']=='dataset' or k in names}
        for job in jobs.values():
            if job['kind']=='model': job['commands'] = job['commands'][:2]
    else:
        assert (WORK / 'selection.json').exists(), 'Run validation selection before full trials'
        names = {commands_for_condition(f)[0] for f in condition_rows() if 'split=val' not in f[4]
                 or (f[1]=='mse' and 'negs=random' in f[4])}
        jobs = {k: v for k,v in jobs.items() if v['kind']=='dataset' or k in names}
    print(json.dumps({'jobs': len(jobs), 'by_kind': dict(Counter(j['kind'] for j in jobs.values()))}), flush=True)
    previous_plan = WORK / ('jobs_' + args.phase + '.json')
    if previous_plan.exists(): assert json.loads(previous_plan.read_text()) == jobs
    previous_plan.write_text(json.dumps(jobs, indent=2) + '\n')
    if args.dry_run: return
    while not (WORK / 'audit.json').exists(): time.sleep(10)
    audit = json.loads((WORK / 'audit.json').read_text())
    assert audit['phase'] == 'complete'
    for path in [str(NEW_BASE), DATASET]:
        verify_image_splits(load_from_disk(path))
        shutil.copy2(WORK / 'image_hashes.json', Path(path) / 'image_hashes.json')
    archive_previous()
    paper = Path('paper.sh')
    text = paper.read_text()
    text = text.replace('IMG_DATASET=${IMG_DATASET:-' + str(OLD_BASE) + '}',
                        'IMG_DATASET=${IMG_DATASET:-' + str(NEW_BASE) + '}')
    paper.write_text(text)
    gpus = subprocess.check_output(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], text=True).split()
    free = gpus * args.jobs_per_gpu
    status_path = WORK / ('jobs_' + args.phase + '_status.json')
    states = json.loads(status_path.read_text()) if status_path.exists() else {}
    for key in jobs:
        markers = [WORK / 'completed' / (key + f'.{i}.json') for i in range(len(jobs[key]['commands']))]
        states[key] = 'complete' if all(p.exists() for p in markers) else 'pending'
    active = {}
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', IMAGE_DATALOADER_WORKERS='4',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline')
    while any(value in ('pending', 'running') for value in states.values()):
        for pid, (process, gpu, key, handle) in list(active.items()):
            result = process.poll()
            if result is None: continue
            handle.close()
            states[key] = 'complete' if result == 0 else 'failed'
            free.append(gpu)
            del active[pid]
            print(json.dumps({'finished': key, 'exit_code': result, 'gpu': gpu}), flush=True)
        for key, job in jobs.items():
            if states[key] != 'pending': continue
            if any(states[d] in ('failed', 'blocked') for d in job['deps']):
                states[key] = 'blocked'
                continue
            if not free or not all(states[d] == 'complete' for d in job['deps']): continue
            gpu = free.pop(0)
            handle = (LOGS / (key + '.log')).open('a')
            process = subprocess.Popen([PYTHON, '-B', '-u', '-m', 'utils.retrain_disjoint_images', '--job', key, '--plan-file', str(previous_plan)],
                                       env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=handle, stderr=subprocess.STDOUT)
            active[process.pid] = (process, gpu, key, handle)
            states[key] = 'running'
            print(json.dumps({'started': key, 'gpu': gpu, 'pid': process.pid}), flush=True)
        status_path.write_text(json.dumps(states, indent=2) + '\n')
        summary = {'phase': args.phase, 'states': dict(Counter(states.values())),
                   'models': dict(Counter(states[k] for k,j in jobs.items() if j['kind']=='model')),
                   'active': [{'gpu': gpu, 'job': key} for _,gpu,key,_ in active.values()],
                   'updated_at': time.time()}
        (WORK / 'status.json').write_text(json.dumps(summary, indent=2) + '\n')
        time.sleep(2)
    if any(s != 'complete' for s in states.values()): raise RuntimeError('Some image jobs failed; inspect jobs_status.json')
    (WORK / (args.phase + '_complete.json')).write_text(json.dumps({'models': sum(j['kind']=='model' for j in jobs.values())}) + '\n')
    print('All disjoint image models and evaluations completed.', flush=True)


if __name__ == '__main__':
    main()
