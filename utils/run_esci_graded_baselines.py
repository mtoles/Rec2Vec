"""Run matched ESCI LambdaLoss and Gienapp baselines with no sweep."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'logs/retrain/critical-baselines-20261221'
GIENAPP = ROOT / 'logs/retrain/multiconir-gte-gienapp-distributed-20261207'
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(Path(path).read_text())


def prepare(work):
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen graded baseline changed: {path}')
        return plan
    previous = read(PREVIOUS / 'plan.json')
    for path, expected in previous['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Reference critical baseline changed: {path}')
    work.mkdir(parents=True)
    source = work / 'source'
    for directory in (source, work / 'configs', work / 'jobs'):
        directory.mkdir()
    references = {seed: read(PREVIOUS / f'configs/esci_listnet_seed{seed}.json') for seed in SEEDS}
    reference_source = Path(next(job['source'] for job in previous['jobs'] if job['method'] == 'listnet'))
    for relative, expected in references[42]['source_hashes'].items():
        original = reference_source / relative
        if digest(original) != expected:
            raise ValueError(f'Reference training source changed: {relative}')
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
    additions = ('utils/esci_graded_baselines.py', 'utils/run_esci_graded_baselines.py',
                 'utils/test_esci_graded_baselines.py', 'utils/report_esci_graded_baselines.py',
                 'utils/report_critical_baselines.py', 'utils/sync_esci_graded_wandb.py',
                 'utils/report_critical_baselines.py', 'utils/sync_esci_graded_wandb.py',
                 'utils/lambdaloss_multiconir.py', 'utils/gienapp_multiconir.py',
                 'third_party/gienapp/loss.py', 'third_party/gienapp/LICENSE', 'third_party/gienapp/UPSTREAM.md')
    for relative in additions:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    release = read(GIENAPP / 'plan.json')
    for relative in ('third_party/gienapp/loss.py', 'third_party/gienapp/LICENSE'):
        if digest(source / relative) != release['source_hashes'][relative]:
            raise ValueError('Gienapp release differs from the MultiConIR baseline')
    trainer = source / 'utils/train_gte_text.py'
    original = trainer.read_text()
    old = ("                if config['loss_method'] == 'ListNet top-one':\n"
           "                    loss, ordinary = esci_listnet_objective(scores, distances, selected)\n"
           "                else:\n"
           "                    loss, ordinary = objective(scores, distances, config['alpha'], config['V'])")
    new = ("                if config['loss_method'] == 'NDCG-Loss2++':\n"
           "                    loss, ordinary = esci_lambdaloss_objective(scores, distances, selected)\n"
           "                elif config['loss_method'] == 'Gienapp distributed':\n"
           "                    loss, ordinary = esci_gienapp_objective(scores, distances, embeddings)\n"
           "                else:\n"
           "                    raise ValueError('Unexpected fixed-baseline loss')")
    if original.count(old) != 1:
        raise ValueError('Unexpected reference objective block')
    modified = original.replace(old, new).replace(
        'from utils.critical_baselines import esci_listnet_objective',
        'from utils.esci_graded_baselines import esci_lambdaloss_objective, esci_gienapp_objective, verify_runtime')
    modified = modified.replace('def train(config, profile=False):\n', 'def train(config, profile=False):\n    verify_runtime()\n')
    trainer.write_text(modified)
    (work / 'trainer.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), modified.splitlines(keepends=True),
        fromfile='critical_baselines/utils/train_gte_text.py', tofile='graded_baselines/utils/train_gte_text.py')))
    (work / 'python-packages').symlink_to((PREVIOUS / 'python-packages').resolve(), target_is_directory=True)
    (work / 'extra-packages').symlink_to((GIENAPP / 'extra-packages').resolve(), target_is_directory=True)
    hashes = {str(path.relative_to(source)): digest(path) for path in source.rglob('*') if path.is_file()}
    jobs = []
    for method, loss in (('lambdaloss2pp', 'NDCG-Loss2++'), ('gienapp', 'Gienapp distributed')):
        for seed in SEEDS:
            baseline = references[seed]
            for path, expected in baseline['input_hashes'].items():
                if digest(path) != expected:
                    raise ValueError(f'Reference training or evaluation input changed: {path}')
            name = f'esci_{method}_seed{seed}'
            details = {'mu': 5, 'sigma': 1, 'gain': '2**native_grade-1', 'log_base': 2,
                       'list': 'Own positive and own negative', 'cutoff': 2,
                       'reduction': 'Sum preferred pairs, mean queries', 'score_scale': 20,
                       'native_grades': 'Condition count; measured negative count-distance; unmeasured random grade zero',
                       'ungraded_cross_row': 'Excluded from the graded objective'} if method == 'lambdaloss2pp' else {
                       'upstream_revision': release['upstream_revision'], 'target': 'distributed',
                       'in_batch': False, 'error_fn': 'l2', 'triplets': 'One existing triplet per row',
                       'target_gradients': True, 'broadcasting': 'Unchanged released implementation',
                       'grading': 'No relevance grades used'}
            config = dict(baseline, name=name, condition=method, output=str(ROOT / 'models' / work.name / name),
                          group=work.name, source_hashes=hashes, loss_method=loss, loss_details=details)
            allowed = {'name', 'condition', 'output', 'group', 'source_hashes', 'loss_method', 'loss_details'}
            if any(config[key] != baseline[key] for key in baseline if key not in allowed):
                raise ValueError('Matched ListNet training setting changed')
            path = work / 'configs' / f'{name}.json'
            write_json(path, config)
            jobs.append({'name': name, 'method': method, 'config': str(path), 'gpu': len(jobs)})
    report_reference = PREVIOUS / 'all_methods.json'
    paths = [work / 'trainer.patch', *[Path(j['config']) for j in jobs], *[source / p for p in hashes], report_reference]
    plan = {'jobs': jobs, 'source': str(source), 'seeds': list(SEEDS), 'epochs': 1, 'learning_rate': 2e-5,
            'sweep': False, 'reference_comparison': str(report_reference), 'source_hashes': hashes,
            'reference_critical_plan_sha256': digest(PREVIOUS / 'plan.json'),
            'fixed_procedure': 'Final one-epoch checkpoint, same rows and batch plans as ESCI ListNet and InfoNCE',
            'frozen_hashes': {str(path): digest(path) for path in paths}}
    write_json(work / 'plan.json', plan)
    return plan


def launch(work, plan, job):
    config = read(job['config'])
    output = Path(config['output'])
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(job['gpu']), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        TOKENIZERS_PARALLELISM='false', WANDB_CONSOLE='off', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        PYTHONPATH=os.pathsep.join((plan['source'], str(work / 'extra-packages'), str(work / 'python-packages'))))
    for stage in ('train', 'test'):
        marker = output / ('complete.json' if stage == 'train' else 'test.json')
        if marker.exists():
            if read(output / 'config.json') != config:
                raise ValueError('Completed run configuration changed')
            continue
        command = [sys.executable, '-B', '-u', '-m', 'utils.train_gte_text', '--config', job['config']]
        if stage == 'test':
            command += ['--test-plan', config['evaluation']['test']]
        print(json.dumps({'event': stage, 'name': job['name'], 'gpu': job['gpu']}), flush=True)
        with (work / 'jobs' / f'{job["name"]}_{stage}.log').open('w') as handle:
            result = subprocess.run(command, cwd=plan['source'], env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{stage} failed: {job["name"]}; inspect {work}/jobs')
    result = read(output / 'test.json')
    result['checkpoint_sha256'] = digest(output / 'final/model.safetensors')
    write_json(output / 'test.json', result)
    return job['name']


def run(work, plan):
    write_json(work / 'status.json', {'status': 'running', 'complete': 0, 'total': 6})
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(launch, work, plan, job) for job in plan['jobs']]
        for count, task in enumerate(as_completed(tasks), 1):
            print(json.dumps({'event': 'complete', 'name': task.result()}), flush=True)
            write_json(work / 'status.json', {'status': 'running', 'complete': count, 'total': 6})
    write_json(work / 'status.json', {'status': 'complete', 'complete': 6, 'total': 6})
    from utils.report_esci_graded_baselines import report
    report(work)
    write_json(work / 'complete.json', {'models': 6, 'seeds': list(SEEDS), 'sweep': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/esci-graded-baselines-20261222')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    plan = prepare(work)
    if not args.prepare_only:
        run(work, plan)


if __name__ == '__main__':
    main()
