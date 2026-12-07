"""Screen InfoNCE v11-v18 on validation after the v4-v10 experiment completes."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import time

from utils.clean_infonce_variants import CLEAN_VARIANT_STYLES as VARIANT_STYLES, PAIRWISE_CONTROL
from utils.retrain_infonce_variants import (
    dataset_states, digest, reference_data, summarize, validation_record,
)
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.training_plan import (
    Condition, MAIN_SEEDS, MODALITIES, V_LEVELS, final_conditions,
    read_conditions, select_winners, write_conditions,
)

PREVIOUS_RUN = 'infonce-v4-v10'
PREVIOUS_STYLES = tuple(f'infonce-ours-v{version}' for version in range(4, 11)) + (
    'infonce-fp32', 'infonce-v3-fp32', 'infonce-dcl',
)


def screening_conditions():
    rows = [Condition(modality, PAIRWISE_CONTROL) for modality in MODALITIES]
    rows += [Condition(modality, style, V=value)
             for style in VARIANT_STYLES for value in V_LEVELS for modality in MODALITIES]
    return rows


def source_hashes():
    paths = set(ROOT.glob('*.py')) | set((ROOT / 'utils').glob('*.py'))
    paths.update((ROOT / 'config.yaml', ROOT / 'paper.sh'))
    if (ROOT / 'source_manifest.json').is_file():
        paths.add(ROOT / 'source_manifest.json')
    return {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}


def resolved_hashes(hashes):
    return {str(Path(path).resolve()): value for path, value in hashes.items()}


def resolved_records(records):
    return [dict(record, run_dir=str(Path(record['run_dir']).resolve())) for record in records]


def wait_for_previous(previous, work, wait):
    last_phase = None
    while True:
        previous_status = previous / 'status.json'
        phase = json.loads(previous_status.read_text())['phase'] if previous_status.is_file() else 'not_started'
        exit_path = previous / 'exitcode'
        exitcode = int(exit_path.read_text().strip()) if exit_path.is_file() else None
        if phase == 'failed' or (exitcode is not None and exitcode != 0):
            status(work, 'failed', failed_phase='waiting_for_previous',
                   previous_run=str(previous), previous_phase=phase, previous_exitcode=exitcode)
            raise ValueError(f'Previous experiment failed: {previous}, phase={phase}, exitcode={exitcode}')
        if phase == 'complete' and exitcode == 0:
            return
        if not wait:
            raise ValueError(f'Previous experiment needs complete status and exitcode 0: {previous}; '
                             'use --wait-for-previous to queue this run')
        if phase != last_phase:
            status(work, 'waiting_for_previous', previous_run=str(previous), previous_phase=phase)
            last_phase = phase
        time.sleep(15)


def previous_references(previous, bases, original, original_hashes, states):
    config_path = previous / 'config.json'
    previous_config = json.loads(config_path.read_text())
    previous_bases = {modality: str(Path(base).resolve())
                      for modality, base in previous_config['bases'].items()}
    if previous_bases != bases or resolved_hashes(previous_config['dataset_states']) != states:
        raise ValueError('Previous and new experiments must use identical GOLD dataset paths and payloads')
    if resolved_hashes(previous_config['reference_hashes']) != original_hashes:
        raise ValueError('Original reference metadata changed since the previous experiment')
    original_path = previous / 'references.json'
    if resolved_records(json.loads(original_path.read_text())) != original or len(original) != 12:
        raise ValueError('Expected the previous experiment\'s unchanged twelve original references')

    selection_path = previous / 'selection.json'
    screening_path = previous / 'screening.tsv'
    repeats_path = previous / 'seed_repeats.tsv'
    winners = json.loads(selection_path.read_text())
    rows = read_conditions(repeats_path)
    expected = {(modality, style, seed) for modality in MODALITIES
                for style in PREVIOUS_STYLES for seed in MAIN_SEEDS}
    if (len(rows) != 60 or {(c.modality, c.style, c.seed) for c in rows} != expected
            or any(c.split != 'val' or c.negs != 'labeled' or c.order for c in rows)
            or set(rows) != set(final_conditions(read_conditions(screening_path), winners))):
        raise ValueError('Previous selected conditions must be sixty matched validation runs')
    records = resolved_records([validation_record(c, previous_config) for c in rows]) + original
    hashes = dict(original_hashes)
    for record in records:
        path = Path(record['run_dir']) / 'preds_val/meta.json'
        hashes[str(path.resolve())] = digest(path)
    for path in (config_path, selection_path, screening_path, repeats_path, original_path):
        hashes[str(path.resolve())] = digest(path)
    source_manifest = previous / 'source_manifest.json'
    if source_manifest.is_file():
        hashes[str(source_manifest.resolve())] = digest(source_manifest)
    return records, hashes, previous_config['source_hashes']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='infonce-v11-v18')
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--wait-for-previous', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id) or args.run_id == PREVIOUS_RUN:
        parser.error('Use a simple run ID distinct from the previous experiment')
    if args.jobs_per_gpu < 1 or not args.gpus.split():
        parser.error('Supply GPUs and a positive jobs-per-gpu')
    if args.wait_for_previous and not args.run:
        parser.error('--wait-for-previous requires --run')
    if args.run and not (ROOT / 'source_manifest.json').is_file():
        parser.error('Execute --run from a frozen source bundle with source_manifest.json')

    first = screening_conditions()
    work = (ROOT / 'logs/retrain' / args.run_id).resolve()
    previous = (ROOT / 'logs/retrain' / PREVIOUS_RUN).resolve()
    models_root = (ROOT / 'models' / args.run_id).resolve()
    initial_sources = source_hashes()
    plan = dict(screening_models=len(first), additional_seed_models=36, total_new_models=102,
                variants=list(VARIANT_STYLES), controls=[PAIRWISE_CONTROL], V=list(V_LEVELS),
                seeds=list(MAIN_SEEDS), validation_only=True, reference_models=72,
                previous_run=str(previous), gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu)
    execution = dict(run_id=args.run_id, models_root=str(models_root), note='infonce-clean',
                     python=str((ROOT / '.venv').resolve() / 'bin/python'),
                     gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                     source_root=str(ROOT.resolve()), source_hashes=initial_sources)
    work.mkdir(parents=True, exist_ok=True)
    print(json.dumps(plan, indent=2), flush=True)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = work / 'config.json'
        if manifest.is_file():
            recorded = json.loads(manifest.read_text())
            if any(recorded[key] != value for key, value in execution.items()):
                raise ValueError('Experiment code/config changed; use a new run ID')
        save_json(work / 'plan.json', plan)
        write_conditions(work / 'screening.tsv', first)
        if not args.run:
            return

        wait_for_previous(previous, work, args.wait_for_previous)
        if source_hashes() != initial_sources:
            raise ValueError('Experiment source changed while queued; use an unchanged source bundle')
        bases, original, original_hashes = reference_data()
        bases = {modality: str(Path(base).resolve()) for modality, base in bases.items()}
        original = resolved_records(original)
        original_hashes = resolved_hashes(original_hashes)
        states = resolved_hashes(dataset_states(bases))
        references, reference_hashes, previous_sources = previous_references(
            previous, bases, original, original_hashes, states)
        config = dict(execution, bases=bases, dataset_states=states,
                      reference_hashes=reference_hashes, previous_source_hashes=previous_sources,
                      previous_run=str(previous))
        if source_hashes() != initial_sources:
            raise ValueError('Experiment source changed before execution')
        if manifest.is_file() and json.loads(manifest.read_text()) != config:
            raise ValueError('Experiment code/data/references/config changed; use a new run ID')
        if not manifest.exists():
            if models_root.exists():
                raise FileExistsError('New experiment requires a fresh model root')
            save_json(manifest, config)
            shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
            save_json(work / 'references.json', references)

        status(work, 'validation_screening', models=len(first))
        run_phase('screening', first, config, work)
        winners = select_winners(first, config['models_root'], config['bases'], config['note'])
        save_json(work / 'selection.json', winners)
        repeated = final_conditions(first, winners)
        if (len(repeated) != 54 or len(set(first + repeated)) != 102
                or any(c.split != 'val' for c in repeated)):
            raise ValueError('Expected nine loss families x two modalities x three validation seeds')
        status(work, 'validation_seed_repeats', additional_models=36)
        run_phase('seed_repeats', repeated, config, work)
        ranking = summarize(config, work, first, repeated, references)
        save_json(work / 'validation_ranking.json', ranking)
        status(work, 'complete', validation_only=True, models=102,
               results=str(work / 'validation_summary.csv'))


if __name__ == '__main__':
    main()
