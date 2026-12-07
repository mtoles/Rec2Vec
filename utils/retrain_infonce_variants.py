"""Screen InfoNCE v4-v10 on validation, then repeat each selected setting with three seeds."""

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from utils.infonce_variants import BINARY_CONTROL, DCL_CONTROL, V3_CONTROL, VARIANT_STYLES
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.training_plan import Condition, V_LEVELS, final_conditions, read_conditions, select_winners, write_conditions

REFERENCE_RUNS = {'text': 'bm25-top5-paired', 'multimodal': 'image-paired'}
SOURCES = ('paper.sh', 'config.yaml', 'train.py', 'test.py', 'utils/infonce_variants.py',
           'utils/graded_losses.py', 'utils/distance_labels.py', 'utils/distance_transform.py',
           'utils/test_inference.py', 'utils/run_naming.py', 'utils/training_plan.py',
           'utils/retrain_paper.py', 'utils/retrain_baseline_v3.py', 'utils/retrain_infonce_variants.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def screening_conditions():
    rows = [Condition(modality, control) for control in (BINARY_CONTROL, DCL_CONTROL)
            for modality in REFERENCE_RUNS]
    rows += [Condition(modality, style, V=value)
             for style in (*VARIANT_STYLES, V3_CONTROL) for value in V_LEVELS for modality in REFERENCE_RUNS]
    return rows


def validation_record(condition, config):
    if condition.split != 'val':
        raise ValueError('InfoNCE experiments use validation only')
    run = Path(config['models_root']) / condition.run_name(config['bases'], config['note'])
    marker, path = run / 'final/modules.json', run / 'preds_val/meta.json'
    if not marker.is_file() or not path.is_file() or path.stat().st_mtime_ns < marker.stat().st_mtime_ns:
        raise ValueError(f'Missing or stale validation output: {path}')
    meta = json.loads(path.read_text())
    args = meta['args']
    if (meta['split'] != 'validation' or args['split_seed'] != 42 or args['query_kind'] != 'rephrased'
            or Path(args['dataset']).resolve() != Path(condition.dataset(config['bases'])).resolve()
            or Path(args['model_path']).resolve() != (run / 'final').resolve()):
        raise ValueError(f'Validation provenance mismatch: {path}')
    metric = 'recall@5' if condition.modality == 'text' else 'recall@20'
    score = float(meta['metrics'][metric])
    if not math.isfinite(score) or not 0 <= score <= 1 or min(meta['n_queries'], meta['n_corpus']) <= 0:
        raise ValueError(f'Invalid validation metrics: {path}')
    return dict(modality=condition.modality, style=condition.style, V=condition.V,
                seed=condition.seed, metric=metric, score=score,
                n_queries=meta['n_queries'], n_corpus=meta['n_corpus'], run_dir=str(run),
                **meta['metrics'])


def reference_data():
    bases, records, hashes = {}, [], {}
    for modality, run_id in REFERENCE_RUNS.items():
        work = ROOT / 'logs/retrain' / run_id
        profile = json.loads((work / 'analysis_profile.json').read_text())
        selected = json.loads(Path(profile['selection']).read_text())
        winner = selected[f'{modality}|infonce-ours-v3|labeled|']['condition']
        bases[modality] = profile['bases'][modality]
        for style, v in (('infonce-mined', None), ('infonce-ours-v3', winner['V'])):
            for seed in (42, 43, 44):
                condition = Condition(modality, style, V=v, seed=seed)
                record = validation_record(condition, profile)
                records.append(record)
                path = Path(record['run_dir']) / 'preds_val/meta.json'
                hashes[str(path)] = digest(path)
        for path in (work / 'analysis_profile.json', Path(profile['selection'])):
            hashes[str(path)] = digest(path)
    return bases, records, hashes


def dataset_states(bases):
    paths = []
    for base in bases.values():
        path = Path(base + '_rephrased-in-context')
        state = json.loads((path / 'state.json').read_text())
        paths += [path / 'state.json', path / 'dataset_info.json']
        paths += [path / item['filename'] for item in state['_data_files']]
        if (path / 'image_hashes.json').exists():
            paths.append(path / 'image_hashes.json')
    return {str(path): digest(path) for path in paths}


def verify_evaluation_identities(records):
    from utils.retrain_baseline_v3 import evaluation_identity
    identities = {}
    for record in records:
        modality = record['modality']
        identity, _ = evaluation_identity(Path(record['run_dir']) / 'preds_val')
        if modality in identities and identities[modality] != identity:
            raise ValueError(f'Validation queries, corpus, or pairs differ for {modality}')
        identities[modality] = identity


def summarize(config, work, first, repeated, references):
    import pandas as pd
    rows = [validation_record(c, config) for c in dict.fromkeys(first + repeated)]
    all_rows = rows + [dict(record, reference=True) for record in references]
    verify_evaluation_identities(all_rows)
    frame = pd.DataFrame(all_rows)
    for modality in REFERENCE_RUNS:
        sizes = {(r['n_queries'], r['n_corpus']) for r in all_rows if r['modality'] == modality}
        if len(sizes) != 1:
            raise ValueError(f'Validation query/corpus sizes differ for {modality}')
    frame.to_csv(work / 'validation_results.csv', index=False)
    selected = pd.DataFrame([validation_record(c, config) for c in repeated] + references)
    summary = selected.groupby(['modality', 'style', 'metric'], as_index=False).agg(
        mean=('score', 'mean'), std=('score', 'std'), seeds=('seed', 'nunique'))
    baseline = {modality: float(summary.loc[(summary.modality == modality)
                 & (summary['style'] == 'infonce-mined'), 'mean'].iloc[0]) for modality in REFERENCE_RUNS}
    matched = {modality: float(summary.loc[(summary.modality == modality)
               & (summary['style'] == BINARY_CONTROL), 'mean'].iloc[0]) for modality in REFERENCE_RUNS}
    summary['delta_vs_fp32_ungraded_pp'] = [100 * (row['mean'] - matched[row['modality']])
                                           for row in summary.to_dict('records')]
    summary['delta_vs_ungraded_pp'] = [100 * (row['mean'] - baseline[row['modality']])
                                      for row in summary.to_dict('records')]
    summary.to_csv(work / 'validation_summary.csv', index=False)
    return summary.sort_values(['modality', 'mean'], ascending=[True, False]).to_dict('records')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='infonce-v4-v10')
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Use a simple run ID')
    if args.jobs_per_gpu < 1 or not args.gpus.split():
        parser.error('Supply GPUs and a positive jobs-per-gpu')
    bases, references, reference_hashes = reference_data()
    first = screening_conditions()
    work = ROOT / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    config = dict(run_id=args.run_id, models_root=str(ROOT / 'models' / args.run_id),
                  bases=bases, note='infonce-ablation', python=str(ROOT / '.venv/bin/python'),
                  gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                  source_hashes={name: digest(ROOT / name) for name in SOURCES},
                  dataset_states=dataset_states(bases), reference_hashes=reference_hashes)
    plan = dict(screening_models=len(first), additional_seed_models=40, total_new_models=108,
                variants=list(VARIANT_STYLES), controls=[BINARY_CONTROL, V3_CONTROL, DCL_CONTROL], V=list(V_LEVELS),
                seeds=[42, 43, 44], validation_only=True, reference_models=len(references),
                gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu)
    print(json.dumps(plan, indent=2), flush=True)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = work / 'config.json'
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError('Experiment code/data/config changed; use a new run ID')
        save_json(work / 'plan.json', plan)
        write_conditions(work / 'screening.tsv', first)
        if not args.run:
            return
        if not manifest.exists():
            if Path(config['models_root']).exists():
                raise FileExistsError('New experiment requires a fresh model root')
            save_json(manifest, config)
            shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
            save_json(work / 'references.json', references)
        status(work, 'validation_screening', models=len(first))
        run_phase('screening', first, config, work)
        winners = select_winners(first, config['models_root'], config['bases'], config['note'])
        save_json(work / 'selection.json', winners)
        repeated = final_conditions(first, winners)
        if len(repeated) != 60 or any(c.split != 'val' for c in repeated):
            raise ValueError('Expected ten loss families x two modalities x three validation seeds')
        status(work, 'validation_seed_repeats', additional_models=40)
        run_phase('seed_repeats', repeated, config, work)
        ranking = summarize(config, work, first, repeated, references)
        save_json(work / 'validation_ranking.json', ranking)
        status(work, 'complete', validation_only=True, models=108,
               results=str(work / 'validation_summary.csv'))


if __name__ == '__main__':
    main()
