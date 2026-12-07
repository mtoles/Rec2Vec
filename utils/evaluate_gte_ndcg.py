"""Validation-selected, full-corpus binary and graded untruncated NDCG."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from utils.cache_gte_graded_scores import prepare as prepare_judgments
from utils.train_multiconir import digest, write_json


def prepare(work, split, configs):
    source = prepare_judgments(work, split, configs)
    manifest = json.loads((source / 'manifest.json').read_text())
    output = work / 'ndcg_untruncated' / split
    output.mkdir(parents=True, exist_ok=True)
    manifest.update(implementation_sha256=digest(__file__), cutoff='all',
        candidate_set='Frozen full mixed retrieval corpus, unchanged from existing P@1/recall',
        binary_gain='1 for previously judged positives; 0 otherwise',
        graded_gain='1 for positives; 1-d/conditions for judged hard alternatives; 0 for unjudged',
        gain_transform='linear', ties='Expected DCG over tied document orders',
        original_graded_manifest_sha256=digest(source / 'manifest.json'))
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('NDCG configuration changed')
    write_json(path, manifest)
    return output


def gain_arrays(plan, manifest):
    corpus = plan['corpus']
    lookup = {doc: i for i, doc in enumerate(corpus)}
    binary = np.zeros((len(plan['queries']), len(corpus)), dtype=np.float32)
    graded = np.zeros_like(binary)
    for index, (query, grade) in enumerate(zip(plan['queries'], manifest['grades'])):
        if query['query_id'] != grade['query_id']:
            raise ValueError('Grade and query identities differ')
        for doc in query['relevant']:
            if doc in lookup:
                binary[index, lookup[doc]] = 1
                graded[index, lookup[doc]] = 1
        for doc, gain in zip(query['ordering_ids'][:3], grade['gains']):
            if doc in lookup:
                column = lookup[doc]
                if binary[index, column] == 1 and gain != 1:
                    raise ValueError('Conflicting graded relevance judgments')
                graded[index, column] = gain
    if not np.all(binary.sum(axis=1) > 0) or not np.all((graded >= 0) & (graded <= 1)):
        raise ValueError('Invalid full-corpus relevance gains')
    return binary, graded


def worker(output, shard, shards):
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import ndcg_score
    import torch
    from utils.gte_text import encode
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((output / 'manifest.json').read_text())
    if digest(__file__) != manifest['implementation_sha256']:
        raise ValueError('NDCG implementation changed')
    plan = json.loads(Path(manifest['plan']).read_text())
    binary, graded = gain_arrays(plan, manifest)
    ids = np.array([r['ordering_ids'][:3] for r in plan['queries']])
    strict = np.array([r['strict'] for r in plan['queries']])
    for job in manifest['jobs'][shard::shards]:
        marker = output / f'{job["name"]}.json'
        if marker.exists():
            if json.loads(marker.read_text())['signature'] != job['signature']:
                raise ValueError('NDCG cache is stale')
            continue
        started = time.monotonic()
        model = SentenceTransformer(job['model'], device='cuda:0',
                                    model_kwargs={'attn_implementation': 'sdpa'})
        config = json.loads(Path(job['config']).read_text())
        queries = encode(model, [r['query'] for r in plan['queries']], config)
        documents = encode(model, plan['documents'], config)
        full_scores = (queries @ documents.T).numpy()
        if not np.isfinite(full_scores).all():
            raise ValueError('Nonfinite corpus score')
        paired = full_scores[np.arange(len(ids))[:, None], ids]
        win_rate = float((paired[strict, :1] > paired[strict, 1:]).mean())
        previous = Path(config['output']) / f'{manifest["split"]}.json'
        if previous.exists() and abs(win_rate - json.loads(previous.read_text())['metrics']['paired_win_rate']) > 1e-8:
            raise ValueError('Recomputed paired win rate differs from previous evaluation')
        scores = full_scores[:, plan['corpus']]
        result = {'ndcg_binary': float(ndcg_score(binary, scores, k=None, ignore_ties=False)),
                  'ndcg_graded': float(ndcg_score(graded, scores, k=None, ignore_ties=False))}
        np.save(output / f'{job["name"]}.npy', scores)
        write_json(marker, {'signature': job['signature'], 'job': job, 'metrics': result,
                   'paired_win_rate': win_rate, 'seconds': time.monotonic() - started,
                   'score_sha256': digest(output / f'{job["name"]}.npy')})
        print(json.dumps({'event': 'scored', 'name': job['name'], **result,
                          'seconds': time.monotonic() - started}), flush=True)
        del model, queries, documents, full_scores, scores
        torch.cuda.empty_cache()


def run(work, split, configs, shards):
    output = prepare(work, split, configs)
    def launch(shard):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard % 8), OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        with (output / f'worker_{shard}.log').open('w') as handle:
            result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.evaluate_gte_ndcg',
                '--work', str(work), '--output', str(output), '--shard', str(shard),
                '--shards', str(shards)], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'NDCG worker failed: {output / f"worker_{shard}.log"}')
    with ThreadPoolExecutor(max_workers=shards) as pool:
        tasks = [pool.submit(launch, shard) for shard in range(shards)]
        for task in tasks:
            task.result()
    write_json(output / 'complete.json', {'models': len(configs), 'split': split})
    return output


def summarize(output):
    manifest = json.loads((output / 'manifest.json').read_text())
    groups = {}
    records = []
    for job in manifest['jobs']:
        result = json.loads((output / f'{job["name"]}.json').read_text())
        record = {k: job[k] for k in ('name', 'condition', 'alpha', 'V', 'seed', 'config')}
        record.update(result['metrics'])
        records.append(record)
        groups.setdefault((job['condition'], job['alpha'], job['V']), []).append(record)
    summary = []
    for (condition, alpha, value), rows in groups.items():
        if len(rows) != 3 or {row['seed'] for row in rows} != {42, 43, 44}:
            raise ValueError('Incomplete three-seed NDCG condition')
        summary.append({'condition': condition, 'alpha': alpha, 'V': value,
                        **{metric: float(np.mean([r[metric] for r in rows]))
                           for metric in ('ndcg_binary', 'ndcg_graded')}})
    write_json(output / 'summary.json', summary)
    return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--shards', type=int, default=16)
    args = parser.parse_args()
    if args.shard is not None:
        worker(args.output, args.shard, args.shards)
        return
    work = args.work.resolve()
    execution = json.loads((work / 'execution.json').read_text())
    configs = [p for p in execution['configs'] if json.loads(Path(p).read_text())['condition'] in
               ('gold', 'gold_reweighted')]
    validation = run(work, 'validation', configs, args.shards)
    records, summary = summarize(validation)
    graded = [r for r in summary if r['condition'] == 'gold_reweighted']
    winners = {metric: max(graded, key=lambda r: (r[metric], -r['alpha'], abs(r['V']), -r['V']))
               for metric in ('ndcg_binary', 'ndcg_graded')}
    selected = [r['config'] for r in records if r['condition'] == 'gold' or any(
                (r['alpha'], r['V']) == (winner['alpha'], winner['V']) for winner in winners.values())]
    write_json(work / 'ndcg_untruncated/selection.json', {'validation_only': True, 'winners': winners,
               'configs': selected, 'validation_summary_sha256': digest(validation / 'summary.json')})
    test = run(work, 'test', selected, min(args.shards, 8))
    test_records, test_summary = summarize(test)
    baseline = next(r for r in test_summary if r['condition'] == 'gold')
    results = []
    for metric, winner in winners.items():
        hit = next(r for r in test_summary if r['condition'] == 'gold_reweighted' and
                   (r['alpha'], r['V']) == (winner['alpha'], winner['V']))
        base_seeds = {r['seed']: r[metric] for r in test_records if r['condition'] == 'gold'}
        deltas = [100 * (r[metric] - base_seeds[r['seed']]) for r in test_records
                  if r['condition'] == 'gold_reweighted' and (r['alpha'], r['V']) == (winner['alpha'], winner['V'])]
        results.append({'metric': metric, 'alpha': winner['alpha'], 'V': winner['V'],
                        'baseline_test': baseline[metric], 'reweighted_test': hit[metric],
                        'delta_pp': 100 * (hit[metric] - baseline[metric]), 'seed_deltas_pp': deltas})
    write_json(work / 'ndcg_untruncated/comparison.json', results)
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
