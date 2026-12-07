"""Validation-first distance ablations against the active paper models."""

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from utils.distance_ablation import FLAG_BASES, GRADED_COSENT
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.retrain_infonce_variants import dataset_states
from utils.training_plan import (
    Condition, EASY_LEVELS, MAIN_SEEDS, MSE_V_LEVELS, V_LEVELS,
    final_conditions, read_conditions, select_winners, write_conditions,
)

PROFILES = {
    'text': 'logs/retrain/bm25-top5-paired/analysis_profile.json',
    'multimodal': 'logs/retrain/image-paired/analysis_profile.json',
}
INFONCE_PROFILE = 'logs/retrain/infonce-v18-paper/analysis_profile.json'
BASELINES = {'ours-cosent': 'cosent', 'infonce-ours-v18': 'infonce-mined',
             'ours-mse-batched': 'mse-mined', 'siglip-v3': 'siglip-mined'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def screening_conditions():
    rows = []
    for modality in PROFILES:
        rows.append(Condition(modality, GRADED_COSENT))
        for style in FLAG_BASES:
            grid = ((easy, value) for easy in EASY_LEVELS for value in MSE_V_LEVELS) if style == 'mse-flag' else (
                (None, value) for value in V_LEVELS)
            rows.extend(Condition(modality, style, V=value, easy=easy) for easy, value in grid)
    return rows


def reference_inputs(project):
    bases, references, matched, hashes = {}, [], [], {}
    infonce = json.loads((project / INFONCE_PROFILE).read_text())
    for modality, filename in PROFILES.items():
        profile = json.loads((project / filename).read_text())
        bases[modality] = profile['bases'][modality]
        for graded, baseline in BASELINES.items():
            source = infonce if graded == 'infonce-ours-v18' else profile
            if Path(source['bases'][modality]).resolve() != Path(bases[modality]).resolve():
                raise ValueError('Reference datasets differ')
            rows = read_conditions(source['conditions'])
            selected = [c for c in rows if c.modality == modality and c.style == graded
                        and c.negs == 'labeled' and c.seed == 42 and c.split == 'test']
            if len(selected) != 1:
                raise ValueError(f'Expected one selected reference: {modality}, {graded}')
            original = selected[0]
            control = GRADED_COSENT if graded == 'ours-cosent' else next(
                style for style, base in FLAG_BASES.items() if base == graded)
            matched.extend(replace(original, style=control, seed=seed, split=split)
                           for seed in MAIN_SEEDS for split in ('val', 'test'))
            for style in (graded, baseline):
                reference_profile = source if style == graded else profile
                reference_rows = read_conditions(reference_profile['conditions'])
                templates = [c for c in reference_rows if c.modality == modality and c.style == style
                             and c.negs == 'labeled' and c.seed == 42 and c.split == 'test']
                if len(templates) != 1:
                    raise ValueError(f'Expected one selected reference: {modality}, {style}')
                template = templates[0]
                chosen = [replace(template, seed=seed, split=split)
                          for seed in MAIN_SEEDS for split in ('val', 'test')]
                if {(c.seed, c.split) for c in chosen} != {
                        (seed, split) for seed in MAIN_SEEDS for split in ('val', 'test')} or len(chosen) != 6:
                    raise ValueError(f'Incomplete reference seeds/splits: {modality}, {style}')
                for condition in chosen:
                    record = score_record(condition, reference_profile)
                    references.append(record)
                    for path in (Path(record['meta']), Path(record['run_dir']) / 'train_config.json'):
                        if path.is_file():
                            hashes[str(path)] = digest(path)
                for path in (project / filename, Path(reference_profile['conditions']), Path(reference_profile['selection'])):
                    hashes[str(path)] = digest(path)
    hashes[str(project / INFONCE_PROFILE)] = digest(project / INFONCE_PROFILE)
    return bases, references, matched, hashes


def score_record(condition, config):
    from utils.retrain_baseline_v3 import evaluation_identity
    run = Path(config['models_root']) / condition.run_name(config['bases'], config['note'])
    folder = run / ('preds_val' if condition.split == 'val' else 'preds')
    path, marker = folder / 'meta.json', run / 'final/modules.json'
    if not marker.is_file() or not path.is_file() or path.stat().st_mtime_ns < marker.stat().st_mtime_ns:
        raise ValueError(f'Missing or stale reference/evaluation: {path}')
    meta = json.loads(path.read_text())
    args = meta['args']
    if (meta['split'] != ('validation' if condition.split == 'val' else 'test')
            or args['query_kind'] != 'rephrased' or args['split_seed'] != 42
            or Path(args['dataset']).resolve() != Path(condition.dataset(config['bases'])).resolve()
            or Path(args['model_path']).resolve() != (run / 'final').resolve()):
        raise ValueError(f'Evaluation provenance mismatch: {path}')
    identity, winrate = evaluation_identity(folder)
    identity = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    identity = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    metric = 'recall@5' if condition.modality == 'text' else 'recall@20'
    score = float(meta['metrics'][metric])
    if not 0 <= score <= 1:
        raise ValueError(f'Invalid score: {path}')
    return dict(modality=condition.modality, style=condition.style, V=condition.V,
                easy=condition.easy, seed=condition.seed, split=condition.split,
                metric=metric, score=score, winrate=winrate, identity=identity, run_dir=str(run), meta=str(path))


def summarize(config, work, selected, matched, references):
    import pandas as pd
    rows = [dict(score_record(c, config), comparison='selected') for c in selected]
    rows += [dict(score_record(c, config), comparison='matched') for c in matched]
    rows += [dict(record, comparison='reference') for record in references]
    identities = {}
    for record in rows:
        key = record['modality'], record['split']
        if key in identities and identities[key] != record['identity']:
            raise ValueError(f'Evaluation queries/corpus/pairs differ: {key}')
        identities[key] = record['identity']
    frame = pd.DataFrame(rows).drop(columns='identity')
    frame.to_csv(work / 'results.csv', index=False)
    summary = frame.groupby(['modality', 'style', 'split', 'comparison', 'metric'], as_index=False).agg(
        mean=('score', 'mean'), std=('score', 'std'), winrate_mean=('winrate', 'mean'),
        winrate_std=('winrate', 'std'), seeds=('seed', 'nunique'))
    if not (summary['seeds'] == 3).all():
        raise ValueError('Every comparison requires three seeds')
    summary.to_csv(work / 'summary.csv', index=False)
    deltas = []
    for condition in dict.fromkeys(replace(c, seed=42, split='test') for c in selected + matched):
        base = 'ours-cosent' if condition.style == GRADED_COSENT else FLAG_BASES[condition.style]
        for comparison, conditions in (('selected', selected), ('matched', matched)):
            target = [c for c in conditions if c.modality == condition.modality
                      and c.style == condition.style and c.split == 'test' and c.V == condition.V and c.easy == condition.easy]
            if len(target) != 3:
                continue
            for reference_style in (base, BASELINES[base]):
                for c in target:
                    reference = next(r for r in references if r['modality'] == c.modality
                                     and r['style'] == reference_style and r['seed'] == c.seed and r['split'] == 'test')
                    result = score_record(c, config)
                    deltas.append(dict(modality=c.modality, style=c.style, comparison=comparison,
                                       reference=reference_style, seed=c.seed, delta=result['score'] - reference['score'],
                                       winrate_delta=result['winrate'] - reference['winrate']))
    pd.DataFrame(deltas).to_csv(work / 'test_seed_deltas.csv', index=False)


def freeze(project, work):
    source = work / 'source'
    source.mkdir()
    files = list(project.glob('*.py')) + list((project / 'utils').glob('*.py'))
    files += [project / 'paper.sh', project / 'config.yaml']
    hashes = {}
    for path in files:
        relative = path.relative_to(project)
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = digest(target)
    for name in ('.venv', 'dataset', 'logs', 'models', 'human_study'):
        (source / name).symlink_to(project / name, target_is_directory=True)
    save_json(source / 'source_manifest.json', dict(project_root=str(project), hashes=hashes))
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='distance-ablation')
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Use a simple run ID')
    if args.jobs_per_gpu < 1 or not args.gpus.split():
        parser.error('Supply GPUs and a positive jobs-per-gpu')
    frozen = ROOT / 'source_manifest.json'
    project = Path(json.loads(frozen.read_text())['project_root']) if frozen.is_file() else ROOT
    work = project / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    if args.run and not frozen.is_file():
        source = work / 'source' if (work / 'source/source_manifest.json').is_file() else freeze(project, work)
        os.chdir(source)
        os.execv(str(project / '.venv/bin/python'), [str(project / '.venv/bin/python'), '-B', '-u',
                   '-m', 'utils.retrain_distance_ablation', '--run-id', args.run_id, '--gpus', args.gpus,
                   '--jobs-per-gpu', str(args.jobs_per_gpu), '--run'])
    first = screening_conditions()
    write_conditions(work / 'screening.tsv', first)
    print(json.dumps(dict(screening_models=len(first), seeds=list(MAIN_SEEDS), fixed_hard_distance=1,
                          cosent_ranks='positive=11, hard=11-d, easy=0', test_after_validation=True)), flush=True)
    if not args.run:
        return
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status(work, 'checking_references')
        bases, references, matched, reference_hashes = reference_inputs(project)
        config = dict(run_id=args.run_id, models_root=str(project / 'models' / args.run_id),
                      bases=bases, note='distance-ablation', python=str(project / '.venv/bin/python'),
                      gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                      source_manifest=json.loads(frozen.read_text()),
                      dataset_states=dataset_states(bases), reference_hashes=reference_hashes)
        manifest = work / 'config.json'
        if manifest.is_file() and json.loads(manifest.read_text()) != config:
            raise ValueError('Experiment inputs changed; use a new run ID')
        save_json(manifest, config)
        save_json(work / 'references.json', references)
        shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
        status(work, 'validation_screening', models=len(first))
        run_phase('screening', first, config, work)
        winners = select_winners(first, config['models_root'], bases, config['note'])
        save_json(work / 'selection.json', winners)
        selected = final_conditions(first, winners)
        selected = [replace(c, split=split) for c in selected for split in ('val', 'test')]
        final = list(dict.fromkeys(selected + matched))
        write_conditions(work / 'resolved_conditions.tsv', final)
        status(work, 'seed_repeats_and_test', models=len({replace(c, split='val') for c in final}))
        run_phase('final', final, config, work)
        summarize(config, work, selected, matched, references)
        status(work, 'complete', results=str(work / 'summary.csv'))


if __name__ == '__main__':
    main()
