"""Preserve trained encoders while migrating evaluation to smaller batches."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys

from utils.run_tagged_benchmark import environment
from utils.synthetic_attribute_protocol import ROOT, digest, read, write


def prepare_safe_full_plan(work):
    plan = read(work / 'plan.json')
    if 'evaluation_source' in plan:
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen recovery input changed: {path}')
        return plan
    source = work / 'source-eval8'
    if source.exists():
        raise FileExistsError(source)
    source.mkdir()
    for directory in ('utils', 'third_party/gienapp'):
        for path in (ROOT / directory).rglob('*.py'):
            target = source / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    (source / 'utils/__init__.py').touch()
    for name in ('LICENSE', 'UPSTREAM.md'):
        shutil.copy2(ROOT / 'third_party/gienapp' / name, source / 'third_party/gienapp' / name)
    archive = work / 'old/before-safe-evaluation'
    archive.mkdir(parents=True)
    shutil.copy2(work / 'plan.json', archive / 'plan.json')
    configs_dir = work / 'configs-eval8'
    configs_dir.mkdir()
    source_hashes = {str(path): digest(path) for path in source.rglob('*') if path.is_file()}
    paths, retained, changed = [], [], []
    for path in plan['configs']:
        config = read(path)
        output = Path(config['output'])
        if (output / 'final/model.safetensors').exists():
            if read(output / 'config.json') != config:
                raise ValueError('Existing checkpoint configuration changed')
            retained.append(path)
            paths.append(path)
            continue
        if output.exists():
            quarantine = output.parent / 'old' / (output.name + '-incomplete-before-safe-evaluation')
            quarantine.parent.mkdir(exist_ok=True)
            output.rename(quarantine)
        updated = dict(config, frozen_hashes={**config['frozen_hashes'], **source_hashes},
                       evaluation_batch_size=8, execution_source=str(source))
        allowed = {'frozen_hashes', 'evaluation_batch_size', 'execution_source'}
        if any(updated[key] != config[key] for key in config if key not in allowed):
            raise ValueError('A training setting changed during evaluation repair')
        destination = configs_dir / Path(path).name
        write(destination, updated)
        paths.append(str(destination))
        changed.append(str(destination))
    updated_plan = dict(plan, configs=paths, evaluation_source=str(source),
                        evaluation_policy='All validation and test embeddings use batches of eight. Previously trained weights are preserved; old validation artifacts are archived.',
                        evaluation_recovery={'retained_checkpoint_configs': retained, 'new_execution_configs': changed,
                                             'original_plan_sha256': digest(archive / 'plan.json'),
                                             'source_sha256': digest(__file__)},
                        frozen_hashes={**plan['frozen_hashes'], **source_hashes,
                                       **{path: digest(path) for path in changed},
                                       str(archive / 'plan.json'): digest(archive / 'plan.json')})
    write(work / 'plan.json', updated_plan)
    return updated_plan


def recover_validations(work, paths, source=None, workers=16):
    references = {}
    for path in paths:
        config = read(path)
        marker = Path(config['output']) / 'complete.json'
        if marker.exists() and config['seed'] not in references:
            completed = read(marker)
            if 'first_scores_origin' in completed and completed['first_scores_origin'].startswith('Replayed'):
                continue
            references[config['seed']] = path
    trained = [path for path in paths if (Path(read(path)['output']) / 'final/model.safetensors').exists()]

    def worker(slot):
        for path in trained[slot::workers]:
            config = read(path)
            marker = Path(config['output']) / 'complete.json'
            if marker.exists():
                completed = read(marker)
                if 'validation_inference' in completed and completed['validation_inference']['batch_size'] == 8:
                    continue
                validation = Path(config['output']) / 'validation.json'
                if validation.exists():
                    previous = read(validation)
                    if ('inference_batch_size' in previous and previous['inference_batch_size'] == 8
                            and completed['validation_metrics'] == previous['metrics']):
                        continue
            command = [sys.executable, '-B', '-u', '-m', 'utils.recover_tagged_validation', '--config', path]
            if config['seed'] in references:
                command.extend(['--reference-config', references[config['seed']]])
            env = environment(work, slot % 8)
            execution = ROOT if source is None else Path(source)
            env['PYTHONPATH'] = os.pathsep.join((str(execution), *env['PYTHONPATH'].split(os.pathsep)[1:]))
            with (work / 'jobs' / f'{config["name"]}_validate8.log').open('w') as handle:
                subprocess.run(command, cwd=execution, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
            print(f'Validation ready: {config["name"]}', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(worker, range(workers)))


def archive_partial_attempts(work, paths):
    archive_logs = work / 'jobs/old/hardware-retry'
    archive_logs.mkdir(parents=True, exist_ok=True)
    for path in paths:
        config = read(path)
        output = Path(config['output'])
        if (output / 'complete.json').exists():
            continue
        log = work / 'jobs' / f'{config["name"]}_train.log'
        if log.exists() and not (archive_logs / log.name).exists():
            shutil.copy2(log, archive_logs / log.name)
        if output.exists() and not (output / 'final/model.safetensors').exists():
            target = output.parent / 'old' / (output.name + '-hardware-retry')
            target.parent.mkdir(exist_ok=True)
            output.rename(target)
