"""Matched in-batch-only references for the signed-v12 plots."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil

from utils.inbatch_control import INBATCH_STYLE
from utils.retrain_distance_ablation import digest, freeze, score_record
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.retrain_infonce_variants import dataset_states
from utils.training_plan import Condition, write_conditions


STAGES = (('text_trial1', 'text', (42,)), ('multimodal_trial1', 'multimodal', (42,)),
          ('text_more', 'text', (43, 44, 45, 46)), ('multimodal_more', 'multimodal', (43, 44, 45, 46)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='v12-inbatch-reference')
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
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
        os.execv(args.python, [args.python, '-B', '-u', '-m', 'utils.retrain_inbatch_reference',
                              '--run-id', args.run_id, '--python', args.python, '--gpus', args.gpus,
                              '--jobs-per-gpu', str(args.jobs_per_gpu), '--run'])
    plan = dict(models=10, seeds=[42, 43, 44, 45, 46], loss='B x B FP32 InfoNCE on anchor/positive embeddings only',
                candidates='Only other rows positives; supplied negative tower is not evaluated by the loss',
                batching='Retain the same triplet rows and no-duplicate batch criteria as the signed-v12 sweep',
                datasets='Identical queries, positives, splits, and evaluation corpus to signed-v12', validation_only=True)
    save_json(work / 'plan.json', plan)
    if not args.run:
        print(json.dumps(plan), flush=True)
        return
    manifest_source = json.loads(frozen.read_text())
    if any(digest(ROOT / path) != sha for path, sha in manifest_source['hashes'].items()):
        raise ValueError('Frozen reference source changed')
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference = project / 'logs/retrain/v12-signed/config.json'
        main_config = json.loads(reference.read_text())
        states = dataset_states(main_config['bases'])
        if states != main_config['dataset_states']:
            raise ValueError('Signed-v12 datasets changed before reference training')
        config = dict(models_root=str(project / 'models' / args.run_id), note='inbatch',
                      bases=main_config['bases'], python=str(Path(args.python).absolute()),
                      gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu, sources=manifest_source,
                      signed_config_hash=digest(reference), dataset_states=states)
        manifest = work / 'config.json'
        if manifest.is_file() and json.loads(manifest.read_text()) != config:
            raise ValueError('Reference inputs changed; use a new run ID')
        if not manifest.is_file() and Path(config['models_root']).exists():
            raise FileExistsError('New reference experiment requires a fresh model root')
        save_json(manifest, config)
        shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
        all_rows = []
        for name, modality, seeds in STAGES:
            rows = [Condition(modality, INBATCH_STYLE, seed=seed) for seed in seeds]
            status(work, name, models=len(rows))
            run_phase(name, rows, config, work)
            for condition in rows:
                item = score_record(condition, config)
                baseline = Condition(modality, 'infonce-v12-signed', V=1, alpha=0.0, seed=42)
                matched = score_record(baseline, main_config)
                if item['identity'] != matched['identity']:
                    raise ValueError('Reference and signed-v12 evaluation queries/corpus/pairs differ')
                all_rows.append(item)
            save_json(work / 'references.json', all_rows)
        status(work, 'complete', models=10, results=str(work / 'references.json'))


if __name__ == '__main__':
    main()
