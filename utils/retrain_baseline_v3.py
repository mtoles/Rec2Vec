"""Run text Baseline v3 with its own validation sweep; compare to a completed v2 run."""

import argparse
import csv
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics

from utils.retrain_paper import (ROOT, build_datasets, dataset_jobs, run_phase, save_json,
                                 status, verify_human_holdout)
from utils.training_plan import (MAIN_SEEDS, final_conditions, initial_sweeps,
                                 read_conditions, select_winners, write_conditions)

STYLES = ('infonce-mined', 'siglip-mined', 'mse-mined', 'cosent')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def v3_plan(paper):
    declared = [c for c in read_conditions(paper) if c.negs == 'baseline-v3']
    if {(c.modality, c.style) for c in declared} != {('text', s) for s in STYLES}:
        raise ValueError('Expected the four text Baseline v3 loss families in paper.sh')
    first = [c for c in initial_sweeps() if c.negs == 'baseline-v3']
    return declared, first


def test_rows(rows, negs):
    selected = [c for c in rows if c.modality == 'text' and c.negs == negs and c.split == 'test']
    expected = {(style, seed) for style in STYLES for seed in MAIN_SEEDS}
    if len(selected) != len(expected) or {(c.style, c.seed) for c in selected} != expected:
        raise ValueError(f'Expected exactly four losses x three test seeds for {negs}')
    return selected


def prediction_meta(condition, profile):
    run = Path(profile['models_root']) / condition.run_name(profile['bases'], profile['note'])
    marker, path = run / 'final/modules.json', run / 'preds/meta.json'
    if not marker.is_file() or not path.is_file():
        raise ValueError(f'Incomplete test predictions: {run}')
    if path.stat().st_mtime_ns < marker.stat().st_mtime_ns:
        raise ValueError(f'Stale test predictions: {path}')
    meta = json.loads(path.read_text())
    args = meta['args']
    if (meta['split'] != 'test' or args['query_kind'] != 'rephrased'
            or args['split_seed'] != 42 or meta['n_queries'] <= 0
            or Path(args['dataset']).resolve() != Path(condition.dataset(profile['bases'])).resolve()
            or Path(args['model_path']).resolve() != (run / 'final').resolve()):
        raise ValueError(f'Test provenance does not match the planned run: {path}')
    for value in meta['metrics'].values():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Invalid test metric: {path}')
    return path.parent, meta


def evaluation_identity(preds):
    queries = []
    with (preds / 'queries.jsonl').open() as handle:
        for line in handle:
            r = json.loads(line)
            queries.append((r['query_id'], r['query'], tuple(r['positive_corpus_ids'])))
    pairs, wins = [], []
    with (preds / 'triplets.jsonl').open() as handle:
        for line in handle:
            r = json.loads(line)
            pairs.append(tuple(r[k] for k in ('query_id', 'positive_corpus_id', 'negative_corpus_id',
                                              'negative_example_source', 'query_distance')))
            if r['negative_example_source'] != 'random':
                wins.append(float(r['sim_pos']) > float(r['sim_neg']))
    if not wins:
        raise ValueError(f'No comparison-negative test rows: {preds}')
    return (digest(preds / 'corpus.jsonl'), queries, pairs), statistics.mean(wins)


def compare(main, profile, reference, work):
    old = {(c.style, c.seed): c for c in test_rows(read_conditions(reference['conditions']), 'baseline')}
    records = []
    for c in test_rows(main, 'baseline-v3'):
        v2 = old[c.style, c.seed]
        p2, m2 = prediction_meta(v2, reference)
        p3, m3 = prediction_meta(c, profile)
        id2, pair2 = evaluation_identity(p2)
        id3, pair3 = evaluation_identity(p3)
        if id2 != id3 or any(m2[k] != m3[k] for k in ('n_queries', 'n_corpus', 'n_test_rows')):
            raise ValueError(f'V2 and v3 evaluation differs for {c.style}, seed {c.seed}')
        row = {'style': c.style, 'seed': c.seed, 'v2_run': str(p2.parent), 'v3_run': str(p3.parent),
               'v2_easy': v2.easy, 'v2_V': v2.V, 'v3_easy': c.easy, 'v3_V': c.V,
               'n_queries': m3['n_queries'], 'n_corpus': m3['n_corpus']}
        for metric in ('recall@1', 'recall@5', 'recall@10', 'recall@20'):
            row.update({f'v2_{metric}': m2['metrics'][metric], f'v3_{metric}': m3['metrics'][metric],
                        f'delta_{metric}_pp': 100 * (m3['metrics'][metric] - m2['metrics'][metric])})
        row.update(v2_hard_pair_win=pair2, v3_hard_pair_win=pair3, delta_hard_pair_win_pp=100*(pair3-pair2))
        records.append(row)
    with (work / 'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['Baseline v3 versus v2 on the same text test queries and corpus.', '',
             'Recall@5 is mean ± sample SD across seeds 42, 43, 44. Changes are percentage points.', '',
             '| Loss | V2 R@5 (%) | V3 R@5 (%) | Change (pp) | Hard-pair change (pp) |',
             '| --- | ---: | ---: | ---: | ---: |']
    for style in STYLES:
        rows = [r for r in records if r['style'] == style]
        scores = [[100*r[f'{version}_recall@5'] for r in rows] for version in ('v2', 'v3')]
        cells = [f'{statistics.mean(s):.3f} ± {statistics.stdev(s):.3f}' for s in scores]
        lines.append(f'| {style} | {cells[0]} | {cells[1]} | '
                     f'{statistics.mean(r["delta_recall@5_pp"] for r in rows):+.3f} | '
                     f'{statistics.mean(r["delta_hard_pair_win_pp"] for r in rows):+.3f} |')
    mse = next(r for r in records if r['style'] == 'mse-mined')
    lines.extend(['', f'Margin-MSE selected independently on validation: '
                  f'v2 easy={mse["v2_easy"]}, V={mse["v2_V"]}; '
                  f'v3 easy={mse["v3_easy"]}, V={mse["v3_V"]}.'])
    (work / 'comparison.md').write_text('\n'.join(lines) + '\n')


def execute(config, work, declared, first, reference, datasets_only=False):
    verify_human_holdout(config['bases'])
    jobs = [job for job in dataset_jobs(config['bases'], config['python']) if '_baseline-v3-' in job[0]]
    status(work, 'verifying_v3_dataset')
    build_datasets(jobs, work, dict(os.environ))
    if datasets_only:
        status(work, 'datasets_ready')
        return
    status(work, 'v3_margin_mse_validation_sweep')
    run_phase('initial_sweeps', first, config, work)
    winners = select_winners(first, config['models_root'], config['bases'], config['note'])
    save_json(work / 'selection.json', winners)
    main = final_conditions(declared, winners)
    write_conditions(work / 'resolved_conditions.tsv', first + main)
    profile = {key: config[key] for key in ('models_root', 'note', 'bases')}
    profile.update(conditions=str(work / 'resolved_conditions.tsv'), selection=str(work / 'selection.json'))
    save_json(work / 'analysis_profile.json', profile)
    status(work, 'v3_main_training_and_evaluation')
    run_phase('main', main, config, work)
    status(work, 'comparing_v2_v3')
    compare(main, profile, reference, work)
    status(work, 'complete', comparison=str(work / 'comparison.md'), models_root=config['models_root'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--reference-run', default='baseline-v2')
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--gpus', default=os.environ['GPUS'] if 'GPUS' in os.environ else '0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=int(os.environ['JOBS_PER_GPU']) if 'JOBS_PER_GPU' in os.environ else 2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--datasets-only', action='store_true')
    args = parser.parse_args()
    if (any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', s) for s in (args.run_id, args.reference_run))
            or args.run_id == args.reference_run or not args.gpus.split() or args.jobs_per_gpu < 1):
        parser.error('Use distinct simple run IDs, at least one GPU, and positive jobs-per-gpu')
    os.chdir(ROOT)
    ref_dir = ROOT / 'logs/retrain' / args.reference_run
    if json.loads((ref_dir / 'status.json').read_text())['phase'] != 'complete':
        raise ValueError(f'Reference run must be complete: {ref_dir}')
    reference = json.loads((ref_dir / 'analysis_profile.json').read_text())
    declared, first = v3_plan(ROOT / 'paper.sh')
    sources = ['paper.sh', 'config.yaml', 'train.py', 'test.py', 'baseline_hard_negs.py', 'mine_hard_negs.py',
               'utils/graded_losses.py', 'utils/distance_labels.py', 'utils/distance_transform.py',
               'utils/test_inference.py', 'utils/esci_candidates.py', 'utils/training_plan.py',
               'utils/retrain_paper.py', 'utils/retrain_baseline_v3.py', 'utils/run_naming.py', 'utils/text_holdout.py']
    inputs = [ref_dir / 'analysis_profile.json', Path(reference['conditions']), Path(reference['selection'])]
    for c in test_rows(read_conditions(reference['conditions']), 'baseline'):
        preds, _ = prediction_meta(c, reference)
        inputs.append(preds / 'meta.json')
    base = Path(reference['bases']['text'] + '_rephrased-in-context')
    inputs.extend(base / name for name in ('state.json', 'dataset_info.json', 'human_holdout_report.json'))
    config = {'run_id': args.run_id, 'reference_run': args.reference_run, 'bases': reference['bases'],
              'models_root': str(ROOT / 'models' / args.run_id), 'note': reference['note'],
              'python': os.path.abspath(args.python), 'gpus': args.gpus, 'jobs_per_gpu': args.jobs_per_gpu,
              'source_hashes': {name: digest(ROOT / name) for name in sources},
              'input_hashes': {str(path): digest(path) for path in inputs}}
    work = ROOT / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = work / 'config.json'
        fixed = lambda data: {k: v for k, v in data.items() if k not in ('gpus', 'jobs_per_gpu')}
        if manifest.exists() and fixed(json.loads(manifest.read_text())) != fixed(config):
            raise ValueError(f'{args.run_id} has different code/config/data. Use a new --run-id.')
        if not manifest.exists():
            if Path(config['models_root']).exists():
                raise FileExistsError('New run ID must have a fresh model root')
            save_json(manifest, config)
            (work / 'paper.sh').write_text((ROOT / 'paper.sh').read_text())
        placeholder = {c.group: {'condition': asdict(c)} for c in reversed(first)}
        final = final_conditions(declared, placeholder)
        plan = {'run_id': args.run_id, 'reference_run': args.reference_run,
                'plan_only': not (args.run or args.datasets_only), 'jobs_per_gpu': args.jobs_per_gpu,
                'validation_sweep_models': len(first), 'main_models': len({c.run_name(config['bases']) for c in final}),
                'total_unique_new_models': len({c.run_name(config['bases']) for c in first + final}),
                'reused_v2_models_for_comparison': 12, 'seeds': list(MAIN_SEEDS), 'selection_metric': 'recall@5',
                'models_root': config['models_root'], 'comparison': str(work / 'comparison.md')}
        save_json(work / 'plan.json', plan)
        write_conditions(work / 'initial_sweeps.tsv', first)
        print(json.dumps(plan, indent=2), flush=True)
        if args.run or args.datasets_only:
            execute(config, work, declared, first, reference, args.datasets_only)


if __name__ == '__main__':
    main()
