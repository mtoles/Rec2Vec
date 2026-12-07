"""Cache scores for the three judged ESCI candidates without changing existing reports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from utils.train_multiconir import digest, write_json


def prepare(work, split, configs):
    execution = json.loads((work / 'execution.json').read_text())
    plan_path = Path(execution[split])
    plan = json.loads(plan_path.read_text())
    source = work.parents[2] / ('analysis/v12_validation' if split == 'validation' else 'analysis/paired_test')
    pairs_path, labels_path = source / 'text_pairs.json', source / 'text_labels.jsonl'
    if (digest(pairs_path) != plan['input_hashes'][str(pairs_path)] or
            digest(labels_path) != plan['input_hashes'][str(labels_path)]):
        raise ValueError('Judgments differ from the frozen evaluation plan')
    pairs = {r['query_id']: r for r in json.loads(pairs_path.read_text())}
    labels = {r['query_id']: r for r in map(json.loads, labels_path.read_text().splitlines())}
    grades = []
    for query in plan['queries']:
        pair, label = pairs[query['query_id']], labels[query['query_id']]
        if label['pairs_sha256'] != digest(pairs_path) or label['has'] is None:
            raise ValueError('Missing or stale graded judgment')
        count = pair['V_eval']
        distances = [0, pair['d_gold'], label['d_baseline']]
        if any(d != int(d) or not 0 <= d <= count for d in distances):
            raise ValueError('Invalid condition-violation count')
        grades.append({'query_id': query['query_id'], 'conditions': count, 'distances': distances,
                       'gains': [1 - d / count for d in distances]})
    output = work / 'graded_score_cache' / split
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for path in configs:
        config = json.loads(Path(path).read_text())
        model = Path(config['output']) / 'final'
        weights = model / 'model.safetensors'
        jobs.append({'name': config['name'], 'config': str(path), 'model': str(model),
                     'alpha': config['alpha'], 'V': config['V'], 'seed': config['seed'],
                     'condition': config['condition'], 'signature': {
                         'checkpoint_mtime_ns': weights.stat().st_mtime_ns,
                         'config_sha256': digest(path), 'plan_sha256': digest(plan_path)}})
    manifest = {'split': split, 'plan': str(plan_path), 'grades': grades, 'jobs': jobs,
                'judgment_hashes': {str(p): digest(p) for p in (pairs_path, labels_path)},
                'implementation_sha256': digest(__file__),
                'score_columns': ['positive', 'GOLD hard negative', 'BM25 hard negative'],
                'encoder_dtype': 'bfloat16', 'cosine_dtype': 'float32', 'random_easy': 'excluded from graded gains'}
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Graded score cache configuration changed')
    write_json(path, manifest)
    return output


def worker(output, shard, shards):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import torch
    from utils.gte_text import encode
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((output / 'manifest.json').read_text())
    if digest(__file__) != manifest['implementation_sha256']:
        raise ValueError('Graded score implementation changed')
    plan = json.loads(Path(manifest['plan']).read_text())
    ids = np.array([r['ordering_ids'][:3] for r in plan['queries']])
    for job in manifest['jobs'][shard::shards]:
        path = output / f'{job["name"]}.npz'
        marker = path.with_suffix('.json')
        if marker.exists():
            if json.loads(marker.read_text())['signature'] != job['signature']:
                raise ValueError('Stale graded score cache')
            continue
        started = time.monotonic()
        model = SentenceTransformer(job['model'], device='cuda:0',
                                    model_kwargs={'attn_implementation': 'sdpa'})
        config = json.loads(Path(job['config']).read_text())
        queries = encode(model, [r['query'] for r in plan['queries']], config)
        documents = encode(model, plan['documents'], config)
        scores = (queries @ documents.T).numpy()
        selected = scores[np.arange(len(ids))[:, None], ids]
        if not np.isfinite(selected).all():
            raise ValueError('Nonfinite judged-candidate score')
        strict = np.array([r['strict'] for r in plan['queries']])
        win_rate = float((selected[strict, :1] > selected[strict, 1:]).mean())
        previous = json.loads((Path(config['output']) / f'{manifest["split"]}.json').read_text())
        if abs(win_rate - previous['metrics']['paired_win_rate']) > 1e-8:
            raise ValueError('Recomputed hard-negative win rate differs from existing evaluation')
        np.savez_compressed(path, scores=selected)
        write_json(marker, {'signature': job['signature'], 'score_sha256': digest(path),
                           'paired_win_rate': win_rate, 'seconds': time.monotonic() - started})
        print(json.dumps({'event': 'cached', 'name': job['name'], 'seconds': time.monotonic() - started}), flush=True)
        del model, queries, documents, scores
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--configs', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--shards', type=int, default=16)
    args = parser.parse_args()
    if args.shard is not None:
        worker(args.output, args.shard, args.shards)
        return
    work = args.work.resolve()
    if args.configs is None:
        execution = json.loads((work / 'execution.json').read_text())
        configs = [p for p in execution['configs'] if json.loads(Path(p).read_text())['condition'] in
                   ('gold', 'gold_reweighted')]
    else:
        configs = json.loads(args.configs.read_text())
    output = prepare(work, args.split, configs)
    def launch(shard):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard % 8), OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        with (output / f'worker_{shard}.log').open('w') as handle:
            result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.cache_gte_graded_scores',
                '--work', str(work), '--output', str(output), '--shard', str(shard),
                '--shards', str(args.shards)], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Graded score worker failed: {output / f"worker_{shard}.log"}')
    with ThreadPoolExecutor(max_workers=args.shards) as pool:
        tasks = [pool.submit(launch, shard) for shard in range(args.shards)]
        for task in tasks:
            task.result()
    write_json(output / 'complete.json', {'models': len(configs), 'split': args.split})
    print(json.dumps({'event': 'complete', 'models': len(configs), 'split': args.split}), flush=True)


if __name__ == '__main__':
    main()
