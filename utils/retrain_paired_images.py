"""Validate paired same-category image datasets, mine from baseline, and retrain image models."""

import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import re

from utils.build_paired_images import DEFAULT_BASE, PROTOCOL, SOURCE, build_datasets as build_pairs, verify_pairs
from utils.retrain_baseline_v3 import digest, evaluation_identity, prediction_meta
from utils.retrain_paper import ROOT, build_datasets, dataset_jobs, run_phase, save_json, status, verify_dataset
from utils.training_plan import (Condition, EASY_LEVELS, MSE_V_LEVELS, default_bases, final_conditions,
                                 initial_sweeps, read_conditions, select_winners, write_conditions)


def image_plan():
    declared = [c for c in read_conditions(ROOT / 'paper.sh') if c.modality == 'multimodal']
    first = [c for c in initial_sweeps() if c.modality == 'multimodal']
    return declared, first


def image_mse_sweep(winners):
    mining = winners['multimodal|infonce-mined|mined|']['condition']['mining']
    return [Condition('multimodal', 'mse-mined', v, easy, 'mined', mining)
            for easy in EASY_LEVELS for v in MSE_V_LEVELS]


def image_mining_jobs(config):
    jobs = []
    for output, report, command in dataset_jobs(config['bases'], config['python'], config['gpus']):
        if report != 'mining_report.json' or command[command.index('--modality') + 1] != 'multimodal':
            continue
        command[4] += '_baseline-rephrased'
        jobs.append((output, report, command + ['--output-dir', output]))
    return jobs


def summarize(profile, work):
    import pandas as pd
    rows = [c for c in read_conditions(profile['conditions']) if c.split == 'test']
    if len(rows) != 48:
        raise ValueError('Expected four image strategies x four losses x three seeds')
    records, identity = [], None
    for c in rows:
        preds, meta = prediction_meta(c, profile)
        current, wins = evaluation_identity(preds)
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError('Image models were evaluated on different queries, corpus, or pairs')
        records.append(dict(style=c.style, negs=c.negs, seed=c.seed, mining=c.mining,
                            V=c.V, easy=c.easy, run_dir=str(preds.parent),
                            hard_pair_win=wins, **meta['metrics']))
    frame = pd.DataFrame(records)
    frame.to_csv(work / 'results.csv', index=False)
    metrics = ['recall@1', 'recall@5', 'recall@10', 'recall@20', 'hard_pair_win']
    (frame.groupby(['style', 'negs'])[metrics].agg(['mean', 'std']) * 100).to_csv(work / 'summary.csv')


def execute(config, work, declared, first, datasets_only):
    from datasets import load_from_disk
    gold_path = Path(config['bases']['multimodal'] + '_rephrased-in-context')
    baseline_path = Path(str(gold_path) + '_baseline-rephrased')
    if not gold_path.exists() and not baseline_path.exists():
        status(work, 'building_paired_image_datasets')
        build_pairs(config['source'], config['bases']['multimodal'])
    report = json.loads((gold_path / 'paired_image_report.json').read_text())
    control_report = json.loads((baseline_path / 'baseline_report.json').read_text())
    if (report['protocol'] != PROTOCOL or control_report['protocol'] != PROTOCOL
            or control_report['original_negative_eligible'] or control_report['n_selected_original']):
        raise ValueError('Image data must use distinct paired same-category negatives')
    gold, baseline = load_from_disk(str(gold_path)), load_from_disk(str(baseline_path))
    hashes = json.loads((gold_path / 'image_hashes.json').read_text())
    verify_pairs(gold, baseline, hashes)
    verify_dataset(baseline_path, 'baseline_report.json', gold_path)
    paths = [p / name for p in (gold_path, baseline_path)
             for name in ('state.json', 'dataset_info.json', 'image_hashes.json', 'paired_image_report.json')]
    paths.append(baseline_path / 'baseline_report.json')
    states = {str(p): digest(p) for p in paths}
    frozen = work / 'dataset_states.json'
    if frozen.exists() and json.loads(frozen.read_text()) != states:
        raise ValueError('Paired image datasets changed within this run ID')
    save_json(frozen, states)
    status(work, 'mining_from_image_baseline')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(config['gpus'].split()),
               OMP_NUM_THREADS='12', MKL_NUM_THREADS='12')
    jobs = image_mining_jobs(config)
    build_datasets(jobs, work, env)
    mined_states = {str(Path(path) / name): digest(Path(path) / name)
                    for path, report_name, _ in jobs
                    for name in ('state.json', 'dataset_info.json', report_name)}
    frozen_mining = work / 'mining_dataset_states.json'
    if frozen_mining.exists() and json.loads(frozen_mining.read_text()) != mined_states:
        raise ValueError('Mined image datasets changed within this run ID')
    save_json(frozen_mining, mined_states)
    status(work, 'datasets_ready')
    if datasets_only:
        return
    status(work, 'initial_validation_sweeps')
    run_phase('initial_sweeps', first, config, work)
    winners = select_winners(first, config['models_root'], config['bases'], config['note'])
    save_json(work / 'initial_selection.json', winners)
    second = image_mse_sweep(winners)
    status(work, 'dependent_validation_sweeps')
    run_phase('dependent_sweeps', second, config, work)
    winners.update(select_winners(second, config['models_root'], config['bases'], config['note']))
    save_json(work / 'selection.json', winners)
    main = final_conditions(declared, winners)
    write_conditions(work / 'resolved_conditions.tsv', first + second + main)
    profile = {k: config[k] for k in ('models_root', 'note', 'bases')}
    profile.update(conditions=str(work / 'resolved_conditions.tsv'), selection=str(work / 'selection.json'),
                   experiment='image-paired', protocol=PROTOCOL)
    save_json(work / 'analysis_profile.json', profile)
    status(work, 'main_training_and_evaluation')
    run_phase('main', main, config, work)
    summarize(profile, work)
    status(work, 'complete', analysis_profile=str(work / 'analysis_profile.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='image-paired')
    parser.add_argument('--dataset-base', default=DEFAULT_BASE)
    parser.add_argument('--source', default=SOURCE)
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--datasets-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id) or not args.gpus.split() or args.jobs_per_gpu < 1:
        parser.error('Use a simple run ID, at least one GPU, and positive jobs-per-gpu')
    os.chdir(ROOT)
    bases = default_bases(ROOT / 'paper.sh')
    bases['multimodal'] = args.dataset_base
    bases = {m: str((ROOT / p).resolve()) for m, p in bases.items()}
    sources = ['paper.sh', 'config.yaml', 'train.py', 'test.py', 'mine_hard_negs.py', 'baseline_hard_negs.py',
               'utils/graded_losses.py', 'utils/distance_labels.py', 'utils/distance_transform.py',
               'utils/test_inference.py', 'utils/run_naming.py', 'utils/training_plan.py', 'utils/retrain_paper.py',
               'utils/retrain_baseline_v3.py', 'utils/build_paired_images.py', 'utils/retrain_paired_images.py',
               'utils/image_split.py']
    config = dict(run_id=args.run_id, bases=bases, source=str((ROOT / args.source).resolve()), note='paper',
                  models_root=str(ROOT / 'models' / args.run_id), python=os.path.abspath(args.python),
                  gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                  source_hashes={p: digest(ROOT / p) for p in sources})
    work = ROOT / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    if (args.run or args.datasets_only) and (work / 'nv_disabled.json').exists():
        parser.error(f'NV datasets are disabled for this run; see {work / "nv_disabled.json"}')
    declared, first = image_plan()
    placeholders = {c.group: {'condition': asdict(c)} for c in reversed(first)}
    second = image_mse_sweep(placeholders)
    placeholders.update({c.group: {'condition': asdict(c)} for c in reversed(second)})
    main_rows = final_conditions(declared, placeholders)
    plan = dict(run_id=args.run_id, dataset_base=bases['multimodal'], models_root=config['models_root'],
                validation_sweep_models=len(first + second), main_models=len({c.run_name(bases) for c in main_rows}),
                total_unique_trained_models=len({c.run_name(bases) for c in first + second + main_rows}),
                seeds=[42, 43, 44], selection_metric='recall@20',
                nv_teacher='sentence-transformers/clip-ViT-L-14', student='sentence-transformers/clip-ViT-B-32',
                mining_source=bases['multimodal'] + '_rephrased-in-context_baseline-rephrased',
                analysis_profile=str(work / 'analysis_profile.json'))
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(work / 'plan.json', plan)
        write_conditions(work / 'initial_sweeps.tsv', first)
        print(json.dumps(plan, indent=2), flush=True)
        if args.run or args.datasets_only:
            manifest = work / 'config.json'
            fixed = lambda c: {k: v for k, v in c.items() if k not in ('gpus', 'jobs_per_gpu')}
            if manifest.exists() and fixed(json.loads(manifest.read_text())) != fixed(config):
                raise ValueError('Run code/config changed; choose a new --run-id')
            if not manifest.exists():
                if Path(config['models_root']).exists():
                    raise FileExistsError('New run ID must have a fresh model root')
                save_json(manifest, config)
                (work / 'paper.sh').write_text((ROOT / 'paper.sh').read_text())
            execute(config, work, declared, first, args.datasets_only)


if __name__ == '__main__':
    main()
