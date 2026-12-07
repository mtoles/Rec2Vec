"""Validation-first, text-only BM25 comparison, independent of the original paper run."""

import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess

from utils.bm25_candidates import DEFAULT_BASE, PROTOCOL, digest
from utils.retrain_paper import (ROOT, build_datasets, dataset_jobs, run_phase, save_json,
                                 status, verify_dataset, verify_human_holdout)
from utils.training_plan import (Condition, EASY_LEVELS, MSE_V_LEVELS, NV_VARIANTS, V_LEVELS,
                                 default_bases, final_conditions, read_conditions,
                                 select_winners, write_conditions)

UNGRADED = ('infonce-mined', 'siglip-mined', 'mse-mined', 'cosent')
GRADED = ('infonce-ours-v3', 'siglip-v3', 'ours-mse-batched', 'ours-cosent')


def bm25_plan(nv_only=False):
    if nv_only:
        declared = [c for c in read_conditions(ROOT / 'paper.sh')
                    if c.modality == 'text' and c.negs == 'mined']
        if {c.style for c in declared} != set(UNGRADED):
            raise ValueError('Expected the four text NV-Retriever loss families in paper.sh')
        return declared, [Condition('text', 'infonce-mined', negs='mined', mining=v)
                          for v in NV_VARIANTS]
    declared, sweeps = bm25_plan(nv_only=True)
    for negs in ('labeled', 'baseline-bm25'):
        declared.extend(Condition('text', style, negs=negs, split='test') for style in UNGRADED)
        sweeps.extend(Condition('text', 'mse-mined', v, easy, negs)
                      for easy in EASY_LEVELS for v in MSE_V_LEVELS)
    declared.extend(Condition('text', style, split='test') for style in GRADED)
    for style in GRADED[:3]:
        grid = ((e, v) for e in EASY_LEVELS for v in MSE_V_LEVELS) if style == 'ours-mse-batched' else (
            (None, v) for v in V_LEVELS)
        sweeps.extend(Condition('text', style, v, easy) for easy, v in grid)
    # Every selected checkpoint is evaluated on both validation and test.
    from dataclasses import replace
    declared += [replace(c, split='val') for c in declared]
    return declared, sweeps


def nv_mse_sweep(winners):
    mining = winners['text|infonce-mined|mined|']['condition']['mining']
    return [Condition('text', 'mse-mined', v, easy, 'mined', mining)
            for easy in EASY_LEVELS for v in MSE_V_LEVELS]


def nv_dataset_jobs(config):
    jobs = []
    for output, report, command in dataset_jobs(config['bases'], config['python'], config['gpus']):
        if report != 'mining_report.json' or command[command.index('--modality') + 1] != 'text':
            continue
        command[4] += '_baseline-bm25-rephrased'
        jobs.append((output, report, command + ['--output-dir', output]))
    return jobs


def summarize_nv(profile, work):
    from utils.retrain_baseline_v3 import evaluation_identity, prediction_meta, test_rows
    import pandas as pd

    records, identity = [], None
    for c in test_rows(read_conditions(profile['conditions']), 'mined'):
        preds, meta = prediction_meta(c, profile)
        current, wins = evaluation_identity(preds)
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError('NV-Retriever models were evaluated on different BM25 queries/corpus')
        records.append(dict(style=c.style, seed=c.seed, mining=c.mining, V=c.V, easy=c.easy,
                            run_dir=str(preds.parent), n_queries=meta['n_queries'],
                            n_corpus=meta['n_corpus'], hard_pair_win=wins, **meta['metrics']))
    frame = pd.DataFrame(records)
    frame.to_csv(work / 'results.csv', index=False)
    metrics = ['recall@1', 'recall@5', 'recall@10', 'recall@20', 'hard_pair_win']
    (frame.groupby('style')[metrics].agg(['mean', 'std']) * 100).to_csv(work / 'summary.csv')


def verify_evaluation_isolation(table):
    split_values = table['split'].to_pylist()
    for columns, label in ((('nl_query', 'rephrased_query'), 'generated query'),
                           (('positive_id', 'negative_id'), 'product ID'),
                           (('positive_example', 'negative_example'), 'document text')):
        sides = {side: set() for side in ('train', 'validation', 'test')}
        for column in columns:
            for side, value in zip(split_values, table[column].to_pylist()):
                sides[side].add(value.strip().casefold() if label == 'generated query' else value)
        for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
            if sides[a] & sides[b]:
                raise ValueError(f'BM25 {label} overlap between {a} and {b}')


def verify_bm25_protocol(table, report):
    from collections import Counter
    if 'protocol' not in report or report['protocol'] != PROTOCOL:
        raise ValueError('Rebuild BM25 data: one sampled GOLD pair per positive is required')
    if report['hard_negatives_per_positive'] != 1:
        raise ValueError('Expected one sampled GOLD pair per positive')
    hard, easy = Counter(), Counter()
    for group, source in zip(table['group_id'].to_pylist(), table['negative_example_source'].to_pylist()):
        (easy if source == 'random' else hard)[group] += 1
    if (not hard or hard != easy or set(hard.values()) != {1}
            or len(hard) != report['retained_groups'] or len(table) != report['rows']):
        raise ValueError('BM25 rows must have exactly one hard and one easy negative per retained positive')


def execute(config, work, declared, sweeps, datasets_only):
    base = config['bases']['text'] + '_rephrased-in-context'
    if not (Path(base) / 'bm25_report.json').is_file():
        raise FileNotFoundError('Generate/finalize BM25 datasets first: python -m utils.build_bm25_text --generate')
    verify_human_holdout(config['bases'])
    sibling = base + '_baseline-bm25-rephrased'
    verify_dataset(sibling, 'baseline_report.json', base)
    from datasets import load_from_disk
    import pyarrow.compute as pc
    before, after = load_from_disk(base).data.table, load_from_disk(sibling).data.table
    verify_bm25_protocol(before, json.loads((Path(base) / 'bm25_report.json').read_text()))
    verify_bm25_protocol(after, json.loads((Path(sibling) / 'bm25_report.json').read_text()))
    verify_evaluation_isolation(before)
    verify_evaluation_isolation(after)
    hard = pc.and_(pc.equal(before['split'], 'train'), pc.not_equal(before['negative_example_source'], 'random'))
    same = pc.or_(pc.equal(before['negative_id'], after['negative_id']),
                  pc.equal(before['negative_example'], after['negative_example']))
    if pc.any(pc.and_(hard, same)).as_py():
        raise ValueError('BM25 baseline contains its construction negative')
    paths = [Path(p) / name for p in (base, sibling)
             for name in ('state.json', 'dataset_info.json', 'bm25_report.json', 'human_holdout_report.json')]
    states = {str(p): digest(p) for p in paths}
    frozen = work / 'dataset_states.json'
    if frozen.exists() and json.loads(frozen.read_text()) != states:
        raise ValueError('Training datasets changed within this run ID')
    save_json(frozen, states)
    status(work, 'datasets_ready')
    subprocess.run([config['python'], '-c',
                    'import sentence_transformers, datasets, torch; '
                    'assert torch.cuda.is_available(), "CUDA unavailable in training environment"'],
                   check=True)
    status(work, 'bm25_nv_mining_datasets')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(config['gpus'].split()),
               OMP_NUM_THREADS=os.environ['OMP_NUM_THREADS'] if 'OMP_NUM_THREADS' in os.environ else '12',
               MKL_NUM_THREADS=os.environ['MKL_NUM_THREADS'] if 'MKL_NUM_THREADS' in os.environ else '12')
    jobs = nv_dataset_jobs(config)
    build_datasets(jobs, work, env)
    mined_states = {str(Path(path) / name): digest(Path(path) / name)
                    for path, report, _ in jobs
                    for name in ('state.json', 'dataset_info.json', report)}
    frozen_mining = work / 'mining_dataset_states.json'
    if frozen_mining.exists() and json.loads(frozen_mining.read_text()) != mined_states:
        raise ValueError('Mined BM25 datasets changed within this run ID')
    save_json(frozen_mining, mined_states)
    status(work, 'datasets_ready')
    if datasets_only:
        return
    train_and_evaluate(config, work, declared, sweeps)


def train_and_evaluate(config, work, declared, sweeps):
    status(work, 'bm25_validation_sweeps')
    run_phase('initial_sweeps', sweeps, config, work)
    winners = select_winners(sweeps, config['models_root'], config['bases'], config['note'])
    save_json(work / 'initial_selection.json', winners)
    second = nv_mse_sweep(winners)
    status(work, 'bm25_nv_margin_mse_validation_sweep')
    run_phase('dependent_sweeps', second, config, work)
    winners.update(select_winners(second, config['models_root'], config['bases'], config['note']))
    sweeps = sweeps + second
    save_json(work / 'selection.json', winners)
    main = final_conditions(declared, winners)
    if not config['nv_only']:
        main.extend(Condition('text', 'untrained', split=split) for split in ('val', 'test'))
    write_conditions(work / 'resolved_conditions.tsv', sweeps + main)
    profile = {key: config[key] for key in ('models_root', 'note', 'bases')}
    profile.update(conditions=str(work / 'resolved_conditions.tsv'), selection=str(work / 'selection.json'),
                   experiment='bm25-top5-paired-nv' if config['nv_only'] else 'bm25-top5-paired',
                   protocol=PROTOCOL,
                   evaluation='New BM25-conditioned queries and split-local corpus')
    save_json(work / 'analysis_profile.json', profile)
    status(work, 'bm25_main_training_and_evaluation')
    run_phase('main', main, config, work)
    if config['nv_only']:
        summarize_nv(profile, work)
    else:
        from utils.bm25_analysis import summarize
        summarize(work / 'analysis_profile.json', work / 'analysis')
    status(work, 'complete', analysis_profile=str(work / 'analysis_profile.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id')
    parser.add_argument('--nv-only', action='store_true',
                        help='Mine BM25 negatives and retrain only the four NV-Retriever loss families')
    parser.add_argument('--dataset-base', default=DEFAULT_BASE)
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--datasets-only', action='store_true')
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = 'bm25-top5-paired-nv' if args.nv_only else 'bm25-top5-paired'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id) or not args.gpus.split() or args.jobs_per_gpu < 1:
        parser.error('Use a simple run ID, at least one GPU, and positive jobs-per-gpu')
    os.chdir(ROOT)
    bases = default_bases(ROOT / 'paper.sh')
    bases['text'] = args.dataset_base
    bases = {m: str((ROOT / p).resolve()) for m, p in bases.items()}
    sources = ['paper.sh', 'config.yaml', 'train.py', 'test.py', 'utils/graded_losses.py',
               'utils/distance_labels.py', 'utils/distance_transform.py', 'utils/test_inference.py',
               'utils/run_naming.py', 'utils/training_plan.py', 'utils/retrain_paper.py',
               'utils/retrain_bm25.py', 'utils/bm25_analysis.py', 'mine_hard_negs.py',
               'utils/retrain_baseline_v3.py', 'utils/text_holdout.py',
               'utils/build_bm25_text.py', 'utils/bm25_candidates.py']
    config = {'run_id': args.run_id, 'bases': bases, 'note': 'bm25',
              'models_root': str(ROOT / 'models' / args.run_id), 'python': os.path.abspath(args.python),
              'gpus': args.gpus, 'jobs_per_gpu': args.jobs_per_gpu, 'nv_only': args.nv_only,
              'source_hashes': {p: digest(ROOT / p) for p in sources}}
    work = ROOT / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    if (args.run or args.datasets_only) and (work / 'nv_disabled.json').exists():
        parser.error(f'NV datasets are disabled for this run; see {work / "nv_disabled.json"}')
    declared, sweeps = bm25_plan(args.nv_only)
    placeholders = {c.group: {'condition': asdict(c)} for c in reversed(sweeps)}
    dependent = nv_mse_sweep(placeholders)
    placeholders.update({c.group: {'condition': asdict(c)} for c in reversed(dependent)})
    main = final_conditions(declared, placeholders)
    plan = {'run_id': args.run_id, 'dataset_base': bases['text'], 'models_root': config['models_root'],
            'validation_sweep_models': len(sweeps + dependent), 'main_models': len({c.run_name(bases) for c in main}),
            'total_unique_trained_models': len({c.run_name(bases) for c in sweeps + dependent + main}),
            'seeds': [42, 43, 44], 'selection_metric': 'recall@5', 'untrained_evaluation': not args.nv_only,
            'jobs_per_gpu': args.jobs_per_gpu, 'gpus': args.gpus,
            'strategies': ['NV-Retriever-BM25'] if args.nv_only else ['baseline-bm25', 'NV-Retriever-BM25', 'GOLD-BM25', 'graded GOLD-BM25'],
            'analysis_profile': str(work / 'analysis_profile.json')}
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(work / 'plan.json', plan)
        write_conditions(work / 'initial_sweeps.tsv', sweeps)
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
            execute(config, work, declared, sweeps, args.datasets_only)


if __name__ == '__main__':
    main()
