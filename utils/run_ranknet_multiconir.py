"""Run equal-weight pairwise RankNet through the frozen MultiConIR trainer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from utils.run_gienapp_multiconir import (
    ROOT, REFERENCE, REPEAT, REFERENCE_TEST, METRICS, read, environment, evaluate_test,
)
from utils.train_multiconir import digest, write_json

METHOD = 'RankNet pairwise logistic'


def prepare(work):
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen experiment changed: {path}')
        return plan
    reference, repeat = read(REFERENCE / 'plan.json'), read(REPEAT / 'plan.json')
    source = work / 'source'
    for directory in (source, work / 'configs', work / 'jobs'):
        directory.mkdir(parents=True, exist_ok=True)
    for relative, expected in reference['source_sha256'].items():
        original = Path(reference['source']) / relative
        if digest(original) != expected:
            raise ValueError(f'Frozen reference changed: {relative}')
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
    for relative in ('utils/ranknet_multiconir.py', 'utils/run_ranknet_multiconir.py',
                     'utils/test_ranknet_multiconir.py', 'utils/run_gienapp_multiconir.py'):
        shutil.copy2(ROOT / relative, source / relative)
    trainer = source / 'utils/train_multiconir.py'
    original = trainer.read_text()
    old = "            loss, ordinary = multiconir_objective(scores, distances, config['alpha'], config['V'], config['score_scale'])"
    new = "            loss, ordinary = ranknet_objective(scores, distances, config)"
    if original.count(old) != 1:
        raise ValueError('Unexpected reference loss call')
    modified = original.replace(old, new).replace(
        'from utils.multiconir import batch_plan, materialize_batch, validate_families',
        'from utils.ranknet_multiconir import ranknet_objective\nfrom utils.multiconir import batch_plan, materialize_batch, validate_families')
    trainer.write_text(modified)
    (work / 'trainer.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), modified.splitlines(keepends=True),
        fromfile='reference/utils/train_multiconir.py', tofile='ranknet/utils/train_multiconir.py')))
    (work / 'python-packages').symlink_to((REFERENCE / 'python-packages').resolve(), target_is_directory=True)
    hashes = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    configs = []
    originals = [read(p) for p in [*reference['configs'], *repeat['configs']]]
    baselines = {c['seed']: c for c in originals if c['alpha'] == 0}
    if set(baselines) != {42, 43, 44}:
        raise ValueError('Missing matched baseline seeds')
    for seed, baseline in sorted(baselines.items()):
        name = f'ranknet_seed{seed}'
        config = dict(baseline, name=name, output=str(ROOT / 'models' / work.name / name),
                      source_sha256=hashes, wandb_group=work.name, wandb_mode='offline', wandb_entity='mattslab',
                      baseline_reference=baseline['output'],
                      loss={'method': METHOD, 'preference': 'lower distance wins',
                            'target': 'hard preference', 'pairs_per_query': 28,
                            'pairs_per_batch': 112, 'documents_per_query': 8,
                            'cross_family': 'excluded; unmeasured',
                            'ties': 'reject duplicate own-family grades',
                            'pair_weighting': 'uniform',
                            'reduction': 'mean pairs, mean queries',
                            'score_scale': baseline['score_scale'], 'alpha_and_V': 'unused'})
        allowed = {'name', 'output', 'source_sha256', 'wandb_group', 'wandb_mode', 'wandb_entity',
                   'baseline_reference', 'loss'}
        if any(config[key] != baseline[key] for key in baseline if key not in allowed):
            raise ValueError('Matched training setting changed')
        path = work / 'configs' / f'{name}.json'
        write_json(path, config)
        configs.append(str(path))
    winners = read(REPEAT / 'summary.json')['best_by_mean']
    references = []
    for metric in METRICS:
        for seed in (42, 43, 44):
            for strategy in ('infonce', 'gold'):
                matches = [c for c in originals if c['seed'] == seed and (
                    c['alpha'] == 0 if strategy == 'infonce' else
                    (c['alpha'], c['V']) == (winners[metric]['alpha'], winners[metric]['V']))]
                if len(matches) != 1:
                    raise ValueError('Ambiguous reference checkpoint')
                config = matches[0]
                path = REFERENCE_TEST / f'{config["name"]}.json'
                result = read(path)
                if (result['seed'], result['alpha'], result['V']) != (seed, config['alpha'], config['V']):
                    raise ValueError('Reference test configuration mismatch')
                references.append({'metric': metric, 'strategy': strategy, 'seed': seed,
                                   'alpha': config['alpha'], 'V': config['V'],
                                   'result_path': str(path), 'result_sha256': digest(path),
                                   'score': result['test']['metrics'][metric]})
    plan = {'configs': configs, 'source': str(source), 'source_hashes': hashes,
            'seeds': [42, 43, 44], 'method': METHOD, 'references': references,
            'comparison': 'Fixed loss replacement; identical baseline training settings; no tuning',
            'paper': 'https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf',
            'reference_plan_sha256': digest(REFERENCE / 'plan.json'),
            'frozen_hashes': {str(p): digest(p) for p in [work / 'trainer.patch',
                *[Path(p) for p in configs], *[source / relative for relative in hashes]]}}
    write_json(work / 'plan.json', plan)
    return plan


def report(work, plan):
    rows = []
    for metric in METRICS:
        values = []
        for path in plan['configs']:
            config = read(path)
            output = Path(config['output'])
            complete, test = read(output / 'complete.json'), read(output / 'test.json')
            if (complete['config_sha256'] != digest(output / 'config.json')
                    or test['config_sha256'] != digest(output / 'config.json')
                    or test['checkpoint_sha256'] != digest(output / 'final/model.safetensors')
                    or complete['training']['optimizer_steps'] != config['optimizer_steps']):
                raise ValueError('Incomplete or mismatched trained model')
            values.append(test['metrics'][metric])
        row = {'metric': metric, 'ranknet_test': float(np.mean(values)), 'seed_scores': values}
        for strategy in ('infonce', 'gold'):
            refs = [r for r in plan['references'] if r['metric'] == metric and r['strategy'] == strategy]
            for ref in refs:
                if digest(ref['result_path']) != ref['result_sha256']:
                    raise ValueError('Reference result changed')
            row[f'{strategy}_test'] = float(np.mean([r['score'] for r in refs]))
        row['ranknet_minus_infonce_pp'] = 100 * (row['ranknet_test'] - row['infonce_test'])
        row['ranknet_minus_gold_pp'] = 100 * (row['ranknet_test'] - row['gold_test'])
        rows.append(row)
    write_json(work / 'comparison.json', rows)
    print(json.dumps(rows, indent=2), flush=True)


def run(work, plan):
    def launch(index, path):
        config = read(path)
        output = Path(config['output'])
        for stage in ('train', 'test'):
            marker = output / ('complete.json' if stage == 'train' else 'test.json')
            if marker.exists():
                if read(output / 'config.json') != config:
                    raise ValueError('Completed configuration changed')
                continue
            command = [sys.executable, '-B', '-u', '-m',
                       'utils.train_multiconir' if stage == 'train' else 'utils.run_ranknet_multiconir',
                       '--config' if stage == 'train' else '--evaluate-config', str(path)]
            with (work / 'jobs' / f'{config["name"]}_{stage}.log').open('w') as handle:
                result = subprocess.run(command, cwd=plan['source'], env=environment(work, plan, index),
                                        stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{stage} failed: {config["name"]}; inspect {work}/jobs')
        return config['name']
    write_json(work / 'status.json', {'status': 'running', 'complete': 0, 'total': 3})
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(launch, i, path) for i, path in enumerate(plan['configs'])]
        for count, task in enumerate(tasks, 1):
            print(json.dumps({'completed': task.result()}), flush=True)
            write_json(work / 'status.json', {'status': 'running', 'complete': count, 'total': 3})
    report(work, plan)
    write_json(work / 'complete.json', {'method': METHOD, 'new_runs': 3, 'seeds': [42, 43, 44], 'epochs': 1})
    write_json(work / 'status.json', {'status': 'complete', 'complete': 3, 'total': 3})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/multiconir-gte-ranknet-20261209')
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
