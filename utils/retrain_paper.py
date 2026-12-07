"""Prepare or execute every active paper model with validation-first selection.

Plan only: python -m utils.retrain_paper --run-id baseline-v2
Execute/resume: python -m utils.retrain_paper --run-id baseline-v2 --run

A fresh model root prevents old checkpoints from being reused. Within this run, completed
sweep models are reused. No held-out test inference runs until all searches have resolved.
paper.sh calls this runner by default and schedules each resolved phase on the GPUs. The final resolved plan is also the notebook's condition source.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from utils.training_plan import (Condition, MODALITIES, NV_VARIANTS, default_bases,
                                 dependent_sweeps, final_conditions, initial_sweeps,
                                 mining_arguments, mining_settings, read_conditions,
                                 select_winners, write_conditions)

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def dataset_jobs(bases, python, gpus="0"):
    jobs = []
    for mod in MODALITIES:
        base = str(bases[mod]) + '_rephrased-in-context'
        jobs.append((base + '_baseline-rephrased', 'baseline_report.json',
                     [python, '-B', '-u', 'baseline_hard_negs.py', base,
                      '--modality', mod, '--query-kinds', 'rephrased']))
        if mod == 'text':
            jobs.append((base + '_baseline-v3-rephrased', 'baseline_report.json',
                         [python, '-B', '-u', 'baseline_hard_negs.py', base,
                          '--modality', mod, '--query-kinds', 'rephrased', '--version', 'v3']))
        for variant in NV_VARIANTS:
            jobs.append((base + '_mined-rephrased_' + variant, 'mining_report.json',
                         [python, '-B', '-u', 'mine_hard_negs.py', base, '--modality', mod,
                          '--query-kinds', 'rephrased'] + mining_arguments(variant)
                         + ['--skip-survivors', '0', '--variant', variant, '--fallback', 'weakest',
                          '--batch-size', '128' if mod == 'multimodal' else '32', '--workers', '4']
                         + (['--encode-devices'] + [f'cuda:{i}' for i, _ in enumerate(gpus.split())]
                            if mod == 'text' and len(gpus.split()) > 1 else [])))
    return jobs


def verify_dataset(path, report_name, base):
    """Do not reuse partial outputs or siblings with different evaluation/easy rows."""
    from datasets import load_from_disk
    import pyarrow.compute as pc
    path = Path(path)
    if not (path / report_name).is_file():
        raise ValueError(f'Incomplete dataset output {path}: missing {report_name}')
    original, variant = load_from_disk(str(base)), load_from_disk(str(path))
    if len(original) != len(variant) or original.column_names != variant.column_names:
        raise ValueError(f'Dataset schema/row alignment changed: {path}')
    before, after = original.data.table, variant.data.table
    shared = pc.or_(pc.not_equal(before['split'], 'train'),
                    pc.equal(before['negative_example_source'], 'random'))
    if not before.filter(shared).equals(after.filter(shared)):
        raise ValueError(f'Validation/test or shared easy negatives changed in {path}')
    keys = ['split', 'nl_query', 'rephrased_query', 'positive_example']
    if not before.select(keys).equals(after.select(keys)):
        raise ValueError(f'Queries/positives/splits changed in {path}')
    report = json.loads((path / report_name).read_text())
    source = report['input']
    if Path(source).resolve() != Path(base).resolve():
        raise ValueError(f'Dataset report names a different base: {path}')
    if '_baseline-v3-' in path.name:
        hard = pc.and_(pc.equal(before['split'], 'train'),
                       pc.not_equal(before['negative_example_source'], 'random'))
        same = pc.or_(pc.equal(before['negative_id'], after['negative_id']),
                      pc.equal(before['negative_example'], after['negative_example']))
        if (report['version'] != 'v3' or report['original_negative_eligible']
                or report['n_selected_original'] or pc.any(pc.and_(hard, same)).as_py()):
            raise ValueError(f'Baseline v3 retains a construction negative: {path}')
    if report_name == 'mining_report.json':
        settings = mining_settings(path.name.split('_mined-rephrased_', 1)[1])
        if (report['fallback'] != 'weakest' or report['n_dropped_no_survivor']
                or report['skip_survivors'] != 0
                or any(report[key] != value for key, value in settings.items())):
            raise ValueError(f'Mining report does not match the planned configuration: {path}')
    if 'positive_product_id' in variant.column_names:
        from utils.image_split import verify_image_splits
        verify_image_splits(variant)
    return len(variant)


def build_datasets(jobs, work, env):
    jobs = sorted(jobs, key=lambda job: not Path(job[0]).exists())
    completed = []
    for index, (output, report, command) in enumerate(jobs, 1):
        print(f'Dataset {index}/{len(jobs)}: {output}', flush=True)
        path = Path(output)
        if not path.exists():
            log = work / ('dataset-' + path.name + '.log')
            print(f'Building {path.name}; log: {log}', flush=True)
            with log.open('w') as handle:
                subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                               stderr=subprocess.STDOUT, check=True)
        base = command[4]
        verify_dataset(path, report, base)
        # Preserve the source corpus's image-content identities for no-duplicate batches.
        hashes = Path(base) / 'image_hashes.json'
        if hashes.is_file():
            shutil.copy2(hashes, path / 'image_hashes.json')
        completed.append(str(path))
        save_json(work / 'datasets_progress.json', {'verified': len(completed), 'total': len(jobs),
                                                   'completed': completed})
        print(f'Datasets verified: {len(completed)}/{len(jobs)}', flush=True)


def run_phase(name, rows, config, work):
    conditions = work / (name + '.tsv')
    write_conditions(conditions, rows)
    log = work / (name + '.log')
    env = dict(os.environ, PAPER_CONDITIONS_FILE=str(conditions), PY=config['python'],
               PAPER_ROOT=str(ROOT), NOTE=config['note'], MODELS_ROOT=config['models_root'], GPUS=config['gpus'],
               TEXT_DATASET=config['bases']['text'], IMG_DATASET=config['bases']['multimodal'],
               LOG_DIR=str(work / 'jobs'), JOBS_PER_GPU=str(config['jobs_per_gpu']), EVAL_HUMAN='0', DRY_RUN='0', ONLY='',
               FORCE_TRAIN='0', FORCE_TEST='0', SMOKE='0')
    # Do not inherit an enclosing paper.sh's immutable-script implementation details.
    env.pop('PAPER_SNAPSHOT', None)
    print(f'Running {name}: {len(rows)} condition rows; log: {log}', flush=True)
    with log.open('a') as handle:
        result = subprocess.run(['bash', str(work / 'paper.sh')], cwd=ROOT, env=env,
                                stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        status(work, 'failed', failed_phase=name, exitcode=result.returncode, log=str(log))
        result.check_returncode()


def status(work, phase, **details):
    payload = {'phase': phase, 'updated_at': datetime.now(timezone.utc).isoformat(), **details}
    save_json(work / 'status.json', payload)
    print(json.dumps(payload), flush=True)


def verify_human_holdout(bases):
    from datasets import load_from_disk
    from utils.text_holdout import HUMAN_SOURCE, verify_text_holdout
    verify_text_holdout(load_from_disk(bases['text'] + '_rephrased-in-context'),
                        load_from_disk(str(ROOT / HUMAN_SOURCE)))


def prepare_datasets(config, work, env):
    verify_human_holdout(config['bases'])
    status(work, 'building_baseline_and_mining_datasets')
    build_datasets(dataset_jobs(config['bases'], config['python'], config['gpus']), work, env)
    status(work, 'datasets_ready')


def execute(config, work, declared):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(config['gpus'].split()),
               OMP_NUM_THREADS=os.environ['OMP_NUM_THREADS'] if 'OMP_NUM_THREADS' in os.environ else '12',
               MKL_NUM_THREADS=os.environ['MKL_NUM_THREADS'] if 'MKL_NUM_THREADS' in os.environ else '12')
    prepare_datasets(config, work, env)
    first = initial_sweeps()
    status(work, 'initial_validation_sweeps')
    run_phase('initial_sweeps', first, config, work)
    winners = select_winners(first, config['models_root'], config['bases'], config['note'])
    save_json(work / 'initial_selection.json', winners)
    second = dependent_sweeps(winners)
    status(work, 'dependent_validation_sweeps')
    run_phase('dependent_sweeps', second, config, work)
    winners.update(select_winners(second, config['models_root'], config['bases'], config['note']))
    save_json(work / 'selection.json', winners)
    main = final_conditions(declared, winners)
    write_conditions(work / 'resolved_conditions.tsv', first + second + main)
    # Publish a profile for both the notebook and its subprocesses. Main rows already
    # carry the winners; unresolved historical settings cannot enter this profile.
    profile = {key: config[key] for key in ('models_root', 'note', 'bases')}
    profile.update(conditions=str(work / 'resolved_conditions.tsv'),
                   selection=str(work / 'selection.json'))
    save_json(work / 'analysis_profile.json', profile)
    status(work, 'main_training_and_evaluation', analysis_profile=str(work / 'analysis_profile.json'))
    run_phase('main', main, config, work)
    # Make completed results the notebook default only when every final run succeeds.
    save_json(ROOT / 'analysis/active_training.json', profile)
    status(work, 'complete', models_root=config['models_root'],
           analysis_profile=str(work / 'analysis_profile.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True, help='New ID creates a fresh model root; reuse it to resume')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='Execute; by default only write and print the plan')
    mode.add_argument('--datasets-only', action='store_true', help='Build and verify datasets without training models')
    parser.add_argument('--gpus', default=os.environ['GPUS'] if 'GPUS' in os.environ else '0 1 2 3 4 5 6 7')
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--jobs-per-gpu', type=int, default=int(os.environ['JOBS_PER_GPU']) if 'JOBS_PER_GPU' in os.environ else 2)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id) or not args.gpus.split() or args.jobs_per_gpu < 1:
        parser.error('Provide a simple run ID and at least one GPU')
    os.chdir(ROOT)
    work = ROOT / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bases = {m: str((ROOT / p).resolve()) for m, p in default_bases(ROOT / 'paper.sh').items()}
        declared = read_conditions(ROOT / 'paper.sh')
        sources = ['paper.sh', 'config.yaml', 'train.py', 'test.py', 'mine_hard_negs.py',
                   'baseline_hard_negs.py', 'utils/graded_losses.py',
                   'utils/distance_labels.py', 'utils/distance_transform.py', 'utils/test_inference.py',
                   'utils/image_split.py', 'utils/esci_candidates.py', 'utils/training_plan.py',
                   'utils/retrain_paper.py', 'utils/run_naming.py', 'utils/training_profile.py',
                   'utils/text_holdout.py']
        hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
        dataset_states = {}
        for base in bases.values():
            names = ['state.json', 'dataset_info.json']
            if base == bases['text']:
                names.append('human_holdout_report.json')
            if base == bases['multimodal']:
                names.append('image_hashes.json')
            for name in names:
                path = Path(base + '_rephrased-in-context') / name
                if not path.is_file():
                    raise FileNotFoundError(f'Build the GOLD base dataset first: {path}')
                dataset_states[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        config = {'run_id': args.run_id, 'bases': bases, 'python': os.path.abspath(args.python),
                  'models_root': str(ROOT / 'models' / args.run_id), 'note': 'paper',
                  'gpus': args.gpus, 'jobs_per_gpu': args.jobs_per_gpu,
                  'source_hashes': hashes, 'dataset_states': dataset_states}
        manifest = work / 'config.json'
        if manifest.exists() and {k: v for k, v in json.loads(manifest.read_text()).items() if k not in ('gpus', 'jobs_per_gpu')} != {k: v for k, v in config.items() if k not in ('gpus', 'jobs_per_gpu')}:
            raise ValueError(f'{args.run_id} was planned with different code/config/data. Use a new --run-id.')
        if not manifest.exists():
            if Path(config['models_root']).exists():
                raise FileExistsError('New run ID must have a fresh model root')
            save_json(manifest, config)
            (work / 'paper.sh').write_text((ROOT / 'paper.sh').read_text())
        first = initial_sweeps()
        write_conditions(work / 'initial_sweeps.tsv', first)
        # Placeholders are used only to count the later stages; never written as winners.
        placeholder = {c.group: {'condition': asdict(c)} for c in reversed(first)}
        second = dependent_sweeps(placeholder)
        placeholder.update({c.group: {'condition': asdict(c)} for c in reversed(second)})
        final = final_conditions(declared, placeholder)
        unique = {c.run_name(bases) for c in first + second + final}
        summary = {'run_id': args.run_id, 'plan_only': not (args.run or args.datasets_only),
                   'datasets_only': args.datasets_only, 'jobs_per_gpu': args.jobs_per_gpu,
                   'initial_sweep_models': len(first), 'dependent_sweep_models': len(second),
                   'main_models': len({c.run_name(bases) for c in final}),
                   'total_unique_models': len(unique), 'main_seeds': [42, 43, 44],
                   'estimated_model_and_prediction_gib': round(len(unique) * 0.6 + 10),
                   'free_disk_gib': round(shutil.disk_usage(ROOT / 'models').free / 2**30),
                   'selection_metrics': {'text': 'recall@5', 'multimodal': 'recall@20'},
                   'margin_mse_grid': {'easy': [10, 20, 40], 'V': [20, 40, 80],
                                       'negative_sources': ['baseline', 'baseline-v3 (text)', 'labeled', 'mined']},
                   'models_root': config['models_root'], 'work_dir': str(work),
                   'missing_initial_datasets': [p for p, _, _ in dataset_jobs(bases, config['python'], config['gpus'])
                                                if not Path(p).exists()]}
        save_json(work / 'plan.json', summary)
        save_json(work / 'dataset_jobs.json', [{'output': p, 'report': r, 'command': c}
                                             for p, r, c in dataset_jobs(bases, config['python'], config['gpus'])])
        print(json.dumps(summary, indent=2), flush=True)
        if args.datasets_only:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(args.gpus.split()))
            prepare_datasets(config, work, env)
        elif args.run:
            execute(config, work, declared)


if __name__ == '__main__':
    main()
