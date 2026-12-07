"""Run v19 and fresh fp32 InfoNCE controls on both modalities and three seeds.

The count term has weight one. Shared ordered thresholds start at unit spacing,
the offset starts at -10, and all parameters use the existing encoder learning rate.
This experiment uses validation only and does not change the active paper profile.
"""

import argparse
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from utils.count_infonce import COUNT_STYLE
from utils.condition_counts import FEATURE_KEYS
from utils.retrain_infonce_variants import (
    dataset_states, digest, reference_data, validation_record, verify_evaluation_identities,
)
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.training_plan import Condition, MAIN_SEEDS, MODALITIES, read_conditions, write_conditions


def conditions():
    return [Condition(modality, style, seed=seed)
            for style in (COUNT_STYLE, 'infonce-fp32')
            for modality in MODALITIES for seed in MAIN_SEEDS]


def source_files():
    return sorted([*ROOT.glob('*.py'), *(ROOT / 'utils').glob('*.py'),
                   ROOT / 'paper.sh', ROOT / 'config.yaml'])


def freeze_source(work):
    source = work / 'source'
    if source.exists():
        raise FileExistsError(f'Use the existing frozen runner or a new run ID: {source}')
    source.mkdir(parents=True)
    for path in source_files():
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for name in ('.venv', 'dataset', 'logs', 'models', 'human_study'):
        (source / name).symlink_to(ROOT / name, target_is_directory=True)
    save_json(source / 'source_manifest.json', {
        'project_root': str(ROOT),
        'source_hashes': {str(p.relative_to(ROOT)): digest(p) for p in source_files()},
    })
    return source


def count_source_states(bases):
    states = dataset_states(bases)
    for base in bases.values():
        dataset = Path(base + '_rephrased-in-context')
        info = json.loads((dataset / 'dataset_info.json').read_text())
        if not all(key in info['features'] for key in FEATURE_KEYS):
            report_path = dataset / 'bm25_report.json'
            report = json.loads(report_path.read_text())
            journal = ROOT / Path(report['candidate_manifest']).parent / 'generated.jsonl'
            for path in (report_path, journal):
                states[str(path.resolve())] = digest(path)
            if states[str(journal.resolve())] != report['generated_sha256']:
                raise ValueError('Query condition annotation checksum mismatch')
    return states


def comparison_references():
    bases, references, hashes = reference_data()
    previous = ROOT / 'logs/retrain/infonce-v11-v18'
    config_path = previous / 'config.json'
    config = json.loads(config_path.read_text())
    rows = [c for c in read_conditions(previous / 'seed_repeats.tsv')
            if c.style == 'infonce-ours-v18']
    if len(rows) != 6:
        raise ValueError('Expected six historical v18 validation references')
    references += [validation_record(row, config) for row in rows]
    for record in references:
        path = Path(record['run_dir']) / 'preds_val/meta.json'
        hashes[str(path.resolve())] = digest(path)
    hashes[str(config_path.resolve())] = digest(config_path)
    return {m: str(Path(p).resolve()) for m, p in bases.items()}, references, hashes


def summarize(rows, config, work, references):
    import pandas as pd

    records = [validation_record(row, config) for row in rows]
    verify_evaluation_identities(records + references)
    pd.DataFrame(records).to_csv(work / 'validation_results.csv', index=False)
    summary = pd.DataFrame(records).groupby(['modality', 'style', 'metric'], as_index=False).agg(
        mean=('score', 'mean'), std=('score', 'std'), seeds=('seed', 'nunique'))
    controls = {row['modality']: row['mean'] for row in summary.to_dict('records')
                if row['style'] == 'infonce-fp32'}
    summary['delta_vs_fp32_pp'] = [100 * (row['mean'] - controls[row['modality']])
                                 for row in summary.to_dict('records')]
    summary.to_csv(work / 'validation_summary.csv', index=False)
    pd.DataFrame(references).to_csv(work / 'historical_references.csv', index=False)
    parameters = []
    for record in records:
        if record['style'] == COUNT_STYLE:
            run = Path(record['run_dir'])
            initial = json.loads((run / 'count_model_initial.json').read_text())
            final = json.loads((run / 'final/count_model.json').read_text())
            parameters.append(dict(modality=record['modality'], seed=record['seed'],
                                   initial=initial, final=final))
    save_json(work / 'count_parameters.json', parameters)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='infonce-v19')
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Use a simple run ID')
    if args.jobs_per_gpu < 1 or not args.gpus.split():
        parser.error('Supply GPUs and a positive jobs-per-gpu')
    work = (ROOT / 'logs/retrain' / args.run_id).resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows = conditions()
    write_conditions(work / 'validation.tsv', rows)
    if not args.run:
        print('\n'.join(row.line() for row in rows))
        return
    if not (ROOT / 'source_manifest.json').is_file():
        source = freeze_source(work)
        result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.retrain_count_infonce',
                                 *sys.argv[1:]], cwd=source, check=False)
        sys.exit(result.returncode)

    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bases, references, hashes = comparison_references()
        source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in source_files()}
        if source_hashes != json.loads((ROOT / 'source_manifest.json').read_text())['source_hashes']:
            raise ValueError('Frozen experiment sources changed')
        config = dict(run_id=args.run_id, models_root=str((ROOT / 'models' / args.run_id).resolve()),
                      bases=bases, note='infonce-count', python=str(ROOT / '.venv/bin/python'),
                      gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                      source_root=str(ROOT), source_hashes=source_hashes,
                      dataset_states=count_source_states(bases), reference_hashes=hashes,
                      versions={name: version(name) for name in
                                ('torch', 'transformers', 'sentence-transformers', 'datasets')})
        manifest = work / 'config.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError('Experiment configuration changed; use a new run ID')
        else:
            if Path(config['models_root']).exists():
                raise FileExistsError('New experiment requires a fresh model root')
            save_json(manifest, config)
            shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
            save_json(work / 'references.json', references)
        save_json(work / 'plan.json', dict(models=len(rows), seeds=list(MAIN_SEEDS),
                                         modalities=list(MODALITIES), validation_only=True,
                                         count_weight=1, initial_offset=-10,
                                         initial_threshold_spacing=1,
                                         all_parameter_learning_rate=2e-5))
        status(work, 'validation_training', models=len(rows))
        run_phase('validation', rows, config, work)
        summarize(rows, config, work, references)
        status(work, 'complete', models=len(rows), validation_only=True,
               results=str(work / 'validation_summary.csv'))


if __name__ == '__main__':
    main()
