"""Evaluate and plot one extension seed before training the remaining seeds."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def update_status(work, phase, **details):
    payload = dict(phase=phase, updated_at=datetime.now(timezone.utc).isoformat(), **details)
    temporary = work / 'status.tmp'
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(work / 'status.json')
    print(json.dumps(payload), flush=True)


def training_stage(work, name):
    source = work / 'source'
    sys.path.insert(0, str(source))
    from dataclasses import asdict
    from utils.retrain_signed_v12 import verify_sources
    from utils.retrain_v12_bf16 import verify_models
    from utils.retrain_paper import run_phase, save_json, status
    from utils.training_plan import read_conditions

    verify_sources(source)
    config = json.loads((work / 'config.json').read_text())
    rows = read_conditions(work / f'{name}.tsv')
    marker = work / name / 'complete.json'
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if marker.exists():
            verify_models(rows, config)
            return
        seeds = sorted({c.seed for c in rows})
        status(work, name, modality=rows[0].modality, seeds=seeds, models=len(rows))
        run_phase(name, rows, config, work)
        verify_models(rows, config)
        save_json(marker, dict(stage=name, models=len(rows), seeds=seeds,
                               conditions=[asdict(c) for c in rows]))
        status(work, 'chunk_complete', stage=name, models=len(rows))


def pipeline(args):
    work = args.work.resolve()
    first = ROOT / 'logs/retrain/v12-s20-bf16/paper_mixed_eval_near_zero_seed42'
    full = ROOT / 'logs/retrain/v12-s20-bf16/paper_mixed_eval'
    config = json.loads((work / 'config.json').read_text())
    python = config['python']
    script = str(Path(__file__).resolve())

    def stage(name):
        subprocess.run([python, '-B', '-u', script, 'stage', '--work', str(work), '--name', name],
                       cwd=work / 'source', check=True)

    def evaluate(destination, all_seeds, source):
        command = [python, '-B', '-u', '-m', 'utils.evaluate_v12_mixed', 'run',
                   '--work', str(destination), '--extra-training-run', str(work),
                   '--gpus', '0 1 2 3 4 5 6 7', '--reuse-evaluation', str(source)]
        if all_seeds:
            command.append('--all-seeds')
        subprocess.run(command, cwd=ROOT, check=True)
        seeds = ['42', '43', '44', '45', '46'] if all_seeds else ['42']
        subprocess.run([python, '-B', '-u', '-m', 'utils.plot_v12_mixed', '--work', str(destination),
                        '--seeds', *seeds], cwd=ROOT, check=True)

    with (work / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage('text_trial1')
        stage('multimodal_trial1')
        update_status(work, 'first_seed_mixed_evaluation', new_models=72)
        evaluate(first, False, full)
        receipt = work / 'first_seed_graphs.json'
        if not receipt.exists():
            payload = dict(evaluation=str(first), plots=[str(first / f'{m}_inverse_V.png')
                                                       for m in ('text', 'multimodal')])
            if args.thread:
                message = ('Requested first-seed near-zero extension evaluation and graphs are complete. '
                           'Verify ' + str(first) + '/complete.json (244 models, seed 42 only) and the two PNGs, '
                           'then show their actual paths. Old and new V points both use seed 42. '
                           'The remaining four-seed trials are now starting; do not restart them.')
                subprocess.run(['codex', 'queue', '--thread', args.thread, '--message', message, '--resume'], check=True)
            receipt.write_text(json.dumps(payload, indent=2) + '\n')
        stage('text_four_more')
        stage('multimodal_four_more')
        update_status(work, 'five_seed_mixed_evaluation', new_models=360)
        evaluate(full, True, first)
        update_status(work, 'complete', models=360, combined_evaluated_models=1220)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'run'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--name', choices=('text_trial1', 'multimodal_trial1', 'text_four_more', 'multimodal_four_more'))
    parser.add_argument('--thread')
    args = parser.parse_args()
    if args.action == 'stage':
        if args.name is None:
            parser.error('A training stage name is required')
        training_stage(args.work.resolve(), args.name)
    else:
        pipeline(args)


if __name__ == '__main__':
    main()
