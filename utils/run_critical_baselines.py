"""Run nine fixed-setting controls without changing existing experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
ESCI = ROOT / 'logs/retrain/gte-text-outline-20261201'
MULTI = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201'
REPEAT = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-seeds43-44'
COMMON = ('utils/critical_baselines.py', 'utils/run_critical_baselines.py',
          'utils/test_critical_baselines.py', 'utils/run_gienapp_multiconir.py',
          'utils/gte_batchsize.py', 'utils/evaluate_gte_ndcg.py',
          'utils/cache_gte_graded_scores.py', 'utils/sync_gte_wandb.py')
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(Path(path).read_text())


def write_rows(path, rows):
    Path(path).write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))


def freeze_source(work, benchmark, reference_source, hashes):
    source = work / 'source' / benchmark
    for relative, expected in hashes.items():
        original = Path(reference_source) / relative
        if digest(original) != expected:
            raise ValueError(f'Reference source changed: {relative}')
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
    for relative in COMMON:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    if not (source / 'utils/gte_text.py').exists():
        shutil.copy2(Path(read(ESCI / 'execution.json')['source']) / 'utils/gte_text.py', source / 'utils/gte_text.py')
    (source / 'utils/__init__.py').touch()
    return source


def patch_trainer(work, source, relative, old, new, imports):
    path = source / relative
    original = path.read_text()
    if original.count(old) != 1:
        raise ValueError(f'Unexpected trainer statement: {relative}')
    modified = original.replace(old, new)
    marker = 'from utils.multiconir'
    start = modified.index(marker)
    modified = modified[:start] + imports + '\n' + modified[start:]
    path.write_text(modified)
    (work / f'{source.name}_trainer.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), modified.splitlines(keepends=True),
        fromfile='reference/' + relative, tofile='critical/' + relative)))


def source_hashes(source):
    return {str(path.relative_to(source)): digest(path) for path in source.rglob('*') if path.is_file()}


def prepare(work):
    from datasets import load_from_disk
    from utils.condition_counts import original_condition_counts
    from utils.critical_baselines import bm25_selection, random_training_rows
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen baseline experiment changed: {path}')
        return plan
    work.mkdir(parents=True)
    for directory in ('inputs', 'configs', 'jobs'):
        (work / directory).mkdir()
    execution = read(ESCI / 'execution.json')
    references = [read(path) for path in execution['configs']]
    esci_baselines = {c['seed']: c for c in references if c['condition'] == 'gold' and c['alpha'] == 0}
    if set(esci_baselines) != set(SEEDS):
        raise ValueError('Incomplete ESCI reference seeds')
    source = freeze_source(work, 'esci', execution['source'], esci_baselines[42]['source_hashes'])
    old = "                loss, ordinary = objective(scores, distances, config['alpha'], config['V'])"
    new = ("                if config['loss_method'] == 'ListNet top-one':\n"
           "                    loss, ordinary = esci_listnet_objective(scores, distances, selected)\n"
           "                else:\n    " + old)
    patch_trainer(work, source, 'utils/train_gte_text.py', old, new,
                  'from utils.critical_baselines import esci_listnet_objective\n'
                  'from utils.run_critical_baselines import evaluate_esci as evaluate')
    hashes = source_hashes(source)
    baseline_rows = [json.loads(line) for line in Path(esci_baselines[42]['rows']).read_text().splitlines()]
    if len(baseline_rows) != 34890:
        raise ValueError('ESCI training population changed')
    for c in esci_baselines.values():
        if digest(c['rows']) != digest(esci_baselines[42]['rows']):
            raise ValueError('ESCI seeds use different source rows')
        for path, expected in c['input_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'ESCI input changed: {path}')
    batches = [read(esci_baselines[seed]['batches']) for seed in SEEDS]
    print(json.dumps({'event': 'preparing_random_negatives', 'rows': len(baseline_rows)}), flush=True)
    random_rows = random_training_rows(baseline_rows, batches)
    lengths = {row[key]: row['lengths'][column] for row in baseline_rows
               for column, key in enumerate(('query', 'positive', 'negative'))}
    for row in random_rows:
        row['lengths'] = [lengths[row[key]] for key in ('query', 'positive', 'negative')]
    print(json.dumps({'event': 'recovering_native_condition_counts'}), flush=True)
    counts = original_condition_counts(esci_baselines[42]['dataset'], {r['query'] for r in baseline_rows})
    listnet_rows = [dict(row, conditions=sum(counts[row['query']])) for row in baseline_rows]
    if any(row['distance'] is not None and row['distance'] > row['conditions'] for row in listnet_rows):
        raise ValueError('Condition counts and measured distances disagree')
    evaluations = {'validation': execution['validation'], 'test': execution['test'],
                   **{split + '_grades': str(ESCI / f'ndcg_untruncated/{split}/manifest.json')
                      for split in ('validation', 'test')}}
    jobs = []
    for method, rows in (('random_infonce', random_rows), ('listnet', listnet_rows)):
        rows_path = work / 'inputs' / f'esci_{method}.jsonl'
        write_rows(rows_path, rows)
        for seed in SEEDS:
            baseline = esci_baselines[seed]
            name = f'esci_{method}_seed{seed}'
            config = dict(baseline, name=name, condition=method, rows=str(rows_path),
                output=str(ROOT / 'models' / work.name / name), group=work.name,
                loss_method='ListNet top-one' if method == 'listnet' else 'InfoNCE',
                evaluation=evaluations, source_hashes=hashes,
                baseline_reference=baseline['output'], primary_selection='Fixed recipe; no sweep or checkpoint selection',
                input_hashes={str(p): digest(p) for p in [rows_path, Path(baseline['batches']),
                              *map(Path, evaluations.values())]},
                loss_details={'score_scale': 20, 'label_temperature': 1,
                    'listnet_list': 'Own positive and negative only; cross-row candidates ungraded',
                    'native_grades': 'positive: stated condition count; measured negative: count-distance',
                    'random_grade': '0, nonrelevance assumption; no measured violation count assigned'} if method == 'listnet' else
                    {'random_pool': 'Training positives and original training random negatives only',
                     'preserved': 'Original easy rows, queries, positives, batch plans and update groups',
                     'sampling_seed': 42, 'collision_filter': 'Known positives and duplicate texts in all three seed batch plans'})
            path = work / 'configs' / f'{name}.json'
            write_json(path, config)
            jobs.append({'benchmark': 'esci', 'method': method, 'config': str(path), 'source': str(source),
                         'gpu': len(jobs), 'name': name})
    reference, repeat = read(MULTI / 'plan.json'), read(REPEAT / 'plan.json')
    multi_baselines = {c['seed']: c for c in [read(p) for p in [*reference['configs'], *repeat['configs']]] if c['alpha'] == 0}
    if set(multi_baselines) != set(SEEDS):
        raise ValueError('Incomplete MultiConIR reference seeds')
    source = freeze_source(work, 'multiconir', reference['source'], reference['source_sha256'])
    patch_trainer(work, source, 'utils/train_multiconir.py',
                  "    plans = batch_plan(train_families, seed=config['batch_seed'])",
                  '    plans = bm25_batch_plan(train_families, config)',
                  'from utils.critical_baselines import bm25_batch_plan')
    hashes = source_hashes(source)
    families = load_from_disk(str(Path(multi_baselines[42]['dataset']) / 'families')).to_list()
    selected = bm25_selection([f for f in families if f['split'] == 'train'])
    selection_path = work / 'inputs/multiconir_bm25_selection.json'
    write_json(selection_path, selected)
    for seed in SEEDS:
        baseline = multi_baselines[seed]
        name = f'multiconir_bm25_seed{seed}'
        config = dict(baseline, name=name, output=str(ROOT / 'models' / work.name / name),
            source_sha256=hashes, wandb_group=work.name, wandb_mode='offline', wandb_entity='mattslab',
            hard_selection=str(selection_path), hard_selection_sha256=digest(selection_path),
            baseline_reference=baseline['output'],
            mining={'method': 'BM25', 'k1': 1.5, 'b': .75,
                    'idf_corpus': 'Training documents only', 'selection': 'Top seven of ten own supplied hard negatives',
                    'tie_break': 'Original negative index ascending', 'held_out_data': 'Unchanged'})
        path = work / 'configs' / f'{name}.json'
        write_json(path, config)
        jobs.append({'benchmark': 'multiconir', 'method': 'bm25', 'config': str(path), 'source': str(source),
                     'gpu': 6, 'name': name})
    (work / 'python-packages').symlink_to((ESCI / 'python-packages').resolve(), target_is_directory=True)
    esci_documents = {content for row in random_rows for content in (row['positive'], row['negative'])}
    held_out = {text for split in ('validation', 'test') for text in read(evaluations[split])['documents']}
    if esci_documents & held_out:
        raise ValueError('New ESCI training documents overlap the held-out corpus')
    audit = {'esci_rows': len(random_rows), 'random_replaced': sum(r['distance'] is not None for r in baseline_rows),
             'esci_updates_per_seed': [len(b) // 4 + bool(len(b) % 4) for b in batches],
             'random_negatives_training_only': True, 'held_out_document_overlap': 0,
             'multiconir_training_families': len(selected), 'negative_count': 7,
             'listnet_original_condition_counts': sorted(set(row['conditions'] for row in listnet_rows))}
    write_json(work / 'preparation_audit.json', audit)
    paths = [*list((work / 'inputs').iterdir()), *list((work / 'configs').iterdir()),
             *[p for p in (work / 'source').rglob('*') if p.is_file()], *list(work.glob('*.patch'))]
    plan = {'jobs': jobs, 'seeds': list(SEEDS), 'epochs': 1, 'learning_rate': 2e-5, 'sweep': False,
            'source': str(work / 'source'), 'selection': 'Final one-epoch checkpoint; all outcomes reported',
            'reference_esci_execution_sha256': digest(ESCI / 'execution.json'),
            'reference_multiconir_plan_sha256': digest(MULTI / 'plan.json'),
            'preparation_code_sha256': {str(ROOT / p): digest(ROOT / p) for p in
                ('utils/bm25_candidates.py', 'utils/condition_counts.py')},
            'frozen_hashes': {str(p): digest(p) for p in paths}}
    write_json(work / 'plan.json', plan)
    print(json.dumps({'event': 'prepared', 'models': len(jobs), **audit}), flush=True)
    return plan


def evaluate_esci(model, plan_path, config):
    from utils.gte_batchsize import evaluate_all
    matches = [split for split in ('validation', 'test') if config['evaluation'][split] == str(plan_path)]
    if len(matches) != 1:
        raise ValueError('Evaluation plan is not the frozen validation or test plan')
    return evaluate_all(model, config, matches[0])


def environment(work, job):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(job['gpu']), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                TOKENIZERS_PARALLELISM='false', WANDB_CONSOLE='off', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                PYTHONPATH=os.pathsep.join((job['source'], str(work / 'python-packages'))))


def launch(work, job):
    config = read(job['config'])
    output = Path(config['output'])
    for stage in ('train', 'test'):
        marker = output / ('complete.json' if stage == 'train' else 'test.json')
        if marker.exists():
            if read(output / 'config.json') != config:
                raise ValueError(f'Completed configuration changed: {job["name"]}')
            continue
        if job['benchmark'] == 'esci':
            command = [sys.executable, '-B', '-u', '-m', 'utils.train_gte_text', '--config', job['config']]
            if stage == 'test':
                command += ['--test-plan', config['evaluation']['test']]
        elif stage == 'train':
            command = [sys.executable, '-B', '-u', '-m', 'utils.train_multiconir', '--config', job['config']]
        else:
            command = [sys.executable, '-B', '-u', '-m', 'utils.run_critical_baselines', '--evaluate-multiconir', job['config']]
        print(json.dumps({'event': stage, 'name': job['name'], 'gpu': job['gpu']}), flush=True)
        with (work / 'jobs' / f'{job["name"]}_{stage}.log').open('w') as handle:
            result = subprocess.run(command, cwd=job['source'], env=environment(work, job), stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{stage} failed: {job["name"]}; inspect {work}/jobs')
    result = read(output / 'test.json')
    result['checkpoint_sha256'] = digest(output / 'final/model.safetensors')
    write_json(output / 'test.json', result)
    return job['name']


def report(work, plan):
    records = []
    for job in plan['jobs']:
        config = read(job['config'])
        output = Path(config['output'])
        complete, test = read(output / 'complete.json'), read(output / 'test.json')
        if (complete['config_sha256'] != digest(output / 'config.json')
                or test['config_sha256'] != digest(output / 'config.json')
                or test['checkpoint_sha256'] != digest(output / 'final/model.safetensors')):
            raise ValueError(f'Configuration or checkpoint mismatch: {job["name"]}')
        history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        expected = 273 if job['benchmark'] == 'esci' else 346
        if [r['train/step'] for r in history] != list(range(1, expected + 1)):
            raise ValueError('Optimizer-step budget changed')
        records.append({'benchmark': job['benchmark'], 'method': job['method'], 'seed': config['seed'],
                        **test['metrics']})
    summary = []
    for benchmark, method in sorted({(r['benchmark'], r['method']) for r in records}):
        rows = [r for r in records if (r['benchmark'], r['method']) == (benchmark, method)]
        if {r['seed'] for r in rows} != set(SEEDS):
            raise ValueError('Incomplete benchmark seeds')
        summary.append({'benchmark': benchmark, 'method': method, 'seeds': list(SEEDS),
                        **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]
                           if key not in ('benchmark', 'method', 'seed')}})
    write_json(work / 'test_results.json', records)
    write_json(work / 'test_summary.json', summary)
    for benchmark in ('esci', 'multiconir'):
        rows = [r for r in records if r['benchmark'] == benchmark]
        with (work / f'{benchmark}_test_results.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


def run(work, plan):
    write_json(work / 'status.json', {'status': 'running', 'complete': 0, 'total': len(plan['jobs'])})
    with ThreadPoolExecutor(max_workers=9) as pool:
        tasks = [pool.submit(launch, work, job) for job in plan['jobs']]
        for count, task in enumerate(as_completed(tasks), 1):
            name = task.result()
            write_json(work / 'status.json', {'status': 'running', 'complete': count, 'total': len(tasks)})
            print(json.dumps({'event': 'complete', 'name': name}), flush=True)
    report(work, plan)
    write_json(work / 'complete.json', {'models': len(plan['jobs']), 'seeds': list(SEEDS), 'sweep': False})
    write_json(work / 'status.json', {'status': 'complete', 'complete': len(plan['jobs']), 'total': len(plan['jobs'])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/critical-baselines-20261221')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--evaluate-multiconir', type=Path)
    args = parser.parse_args()
    if args.evaluate_multiconir is not None:
        from utils.run_gienapp_multiconir import evaluate_test
        evaluate_test(read(args.evaluate_multiconir))
        return
    work = args.work.resolve()
    plan = prepare(work)
    if not args.prepare_only:
        run(work, plan)


if __name__ == '__main__':
    main()
