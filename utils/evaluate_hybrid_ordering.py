"""Evaluate positive > hard > random easy on the frozen Recall@25 hybrid sweep."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from utils.hybrid import average_parameters, average_scores
from utils.paired_test import digest, read_jsonl, save

WEIGHTS = tuple(i / 10 for i in range(11))
METRICS = ('triple_complete', 'triple_adjacent')


def ordering_metrics(scores, strict):
    if scores.ndim != 2 or scores.shape[1] != 4 or not np.isfinite(scores).all():
        raise ValueError('Expected finite positive, GOLD hard, baseline hard, easy scores')
    if strict.shape != (len(scores),) or strict.dtype != np.bool_ or not strict.any():
        raise ValueError('Invalid strict-negative population')
    selected = scores[strict]
    positive_hard = selected[:, :1] > selected[:, 1:3]
    hard_easy = selected[:, 1:3] > selected[:, 3:4]
    return dict(triple_complete=float((positive_hard & hard_easy).mean()),
                triple_adjacent=float((positive_hard.mean() + hard_easy.mean()) / 2),
                winrate=float(positive_hard.mean()))


def prepare(work):
    manifest = json.loads((work / 'manifest.json').read_text())
    paper, modality = Path(manifest['paper']), manifest['modality']
    plan_path = paper / f'{modality}_recall_plan.json'
    plan = json.loads(plan_path.read_text())
    pairs = {r['query_id']: r for r in json.loads((paper / f'{modality}_pairs.json').read_text())}
    labels = {r['query_id']: r for r in read_jsonl(paper / f'{modality}_labels.jsonl')}
    specs = json.loads((paper / 'models.json').read_text())
    spec = next(s for s in specs if s['modality'] == modality and s['negs'] == 'labeled')
    prediction = Path(spec['run_dir']) / 'preds'
    triplet_path, corpus_path = prediction / 'triplets.jsonl', prediction / 'corpus.jsonl'
    field = 'text' if modality == 'text' else 'image_path'
    corpus = {r['corpus_id']: r[field] for r in read_jsonl(corpus_path)}
    randoms = [r for r in read_jsonl(triplet_path) if r['negative_example_source'] == 'random']
    easy = {r['query_id']: corpus[r['negative_corpus_id']] for r in randoms}
    if len(easy) != len(randoms):
        raise ValueError('Multiple random negatives for a query')
    index = {doc: i for i, doc in enumerate(plan['documents'])}
    ids, strict = [], []
    for query in plan['queries']:
        qid = query['query_id']
        row = [query['positive'], index[pairs[qid]['gold']], index[pairs[qid]['baseline']], index[easy[qid]]]
        if row[0] == row[3] or row[1] == row[3] or row[2] == row[3]:
            raise ValueError('Easy candidate duplicates a positive or hard candidate')
        ids.append(row)
        strict.append(labels[qid]['d_baseline'] > 0)
    target = work / 'ordering'
    target.mkdir(exist_ok=True)
    frozen = dict(parent_manifest_sha256=digest(work / 'manifest.json'), plan_sha256=digest(plan_path),
                  triplets_sha256=digest(triplet_path), corpus_sha256=digest(corpus_path),
                  labels_sha256=digest(paper / f'{modality}_labels.jsonl'),
                  pairs_sha256=digest(paper / f'{modality}_pairs.json'),
                  implementation_sha256=digest(Path(__file__)), weights=list(WEIGHTS),
                  query_ids=[q['query_id'] for q in plan['queries']], candidate_ids=ids, strict=strict,
                  policy='Positive > hard > original random easy; average GOLD/baseline hard triples 50/50; '
                         'same d_baseline > 0 population as paired precision; ties lose; '
                         'random easy assumed less relevant without new relevance judgments')
    path = target / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError('Ordering inputs changed; archive previous ordering evaluation')
    save(path, frozen)


def candidate_scores(path, ids):
    scores = np.load(path, mmap_mode='r')
    return np.asarray(scores[np.arange(len(ids))[:, None], ids])


def encode_candidates(model, plan, ids):
    import torch
    import torch.nn.functional as F
    from train import encode_documents

    documents, inverse = np.unique(ids, return_inverse=True)
    with torch.inference_mode():
        queries = F.normalize(model.encode([q['query'] for q in plan['queries']], batch_size=32,
            convert_to_tensor=True, show_progress_bar=False).float(), dim=1)
        texts = [plan['documents'][i] for i in documents]
        encoded = (model.encode(texts, batch_size=32, convert_to_tensor=True, show_progress_bar=False)
                   if plan['modality'] == 'text' else encode_documents(model, texts, plan['modality'], 32, False))
        vectors = F.normalize(encoded.float(), dim=1)
        selected = vectors[torch.as_tensor(inverse.reshape(ids.shape), device=queries.device)]
        return (queries[:, None, :] * selected).sum(-1).cpu().numpy()


def worker(work, method, shard, shards, device):
    import torch
    from sentence_transformers import SentenceTransformer
    from utils.run_hybrid import verify_model_pair

    torch.set_num_threads(2)
    manifest = json.loads((work / 'manifest.json').read_text())
    parent_hash = digest(work / 'manifest.json')
    plan = json.loads((Path(manifest['paper']) / f"{manifest['modality']}_recall_plan.json").read_text())
    frozen = json.loads((work / 'ordering/manifest.json').read_text())
    if frozen['implementation_sha256'] != digest(Path(__file__)) or frozen['parent_manifest_sha256'] != parent_hash:
        raise ValueError('Ordering evaluator or inputs changed')
    ids, strict = np.array(frozen['candidate_ids']), np.array(frozen['strict'])
    signature = digest(work / 'ordering/manifest.json')
    output = work / 'ordering' / method
    output.mkdir(exist_ok=True)
    local = [s for i, s in enumerate(manifest['models']) if i % shards == shard]
    for seed in manifest['seeds']:
        anchor = manifest['anchors'][str(seed)]
        conditions = [s for s in local if s['seed'] == seed]
        if not conditions:
            continue
        anchor_path = work / 'control_full_scores' / f"{anchor['key']}.npy"
        if json.loads(anchor_path.with_suffix('.json').read_text()) != dict(parent_manifest_sha256=parent_hash, spec=anchor):
            raise ValueError('Stale anchor score cache')
        baseline = candidate_scores(anchor_path, ids)
        model = None
        for spec in conditions:
            path = output / f"{spec['key']}.json"
            if path.exists():
                cached = json.loads(path.read_text())
                if cached['ordering_manifest_sha256'] != signature or cached['spec'] != spec:
                    raise ValueError('Stale ordering result')
                continue
            started = time.monotonic()
            gold_path = work / 'full_scores' / f"{spec['key']}.npy"
            if json.loads(gold_path.with_suffix('.json').read_text()) != dict(manifest_sha256=parent_hash, spec=spec):
                raise ValueError('Stale endpoint scores')
            gold = candidate_scores(gold_path, ids)
            if method == 'parameter_averaging':
                verify_model_pair(anchor, spec)
                for checkpoint in (anchor, spec):
                    if (Path(checkpoint['model_path']) / 'modules.json').stat().st_mtime_ns != checkpoint['model_mtime_ns']:
                        raise ValueError('Source checkpoint changed')
                if model is None:
                    torch.cuda.set_device(device)
                    model = SentenceTransformer(anchor['model_path'], device=device,
                        trust_remote_code=manifest['modality'] == 'multimodal').float().eval()
                    baseline_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                gold_model = SentenceTransformer(spec['model_path'], device=device,
                    trust_remote_code=manifest['modality'] == 'multimodal').float().eval()
                gold_state, target = gold_model.state_dict(), model.state_dict()
            old = json.loads((work / method / f"{spec['key']}.json").read_text())
            if old['manifest_sha256'] != parent_hash or old['spec'] != spec:
                raise ValueError('Stale reference hybrid result')
            rows, values = [], []
            for weight in WEIGHTS:
                if weight == 0:
                    scores = baseline
                elif weight == 1:
                    scores = gold
                elif method == 'score_averaging':
                    scores = average_scores(torch.from_numpy(baseline), torch.from_numpy(gold), weight).numpy()
                else:
                    average_parameters(target, baseline_state, gold_state, weight)
                    scores = encode_candidates(model, plan, ids)
                metrics = ordering_metrics(scores, strict)
                previous = next(r for r in old['metrics'] if r['w'] == weight)
                if abs(metrics['winrate'] - previous['winrate']) > .001:
                    raise ValueError('Recomputed pairwise precision differs by more than 0.1 percentage points')
                rows.append(dict(w=weight, **metrics))
                values.append(scores)
            np.savez_compressed(path.with_suffix('.npz'), scores=np.array(values), weights=np.array(WEIGHTS))
            save(path, dict(ordering_manifest_sha256=signature, spec=spec, method=method,
                            metrics=rows, seconds=time.monotonic() - started))
            print(json.dumps(dict(modality=manifest['modality'], method=method, key=spec['key'],
                                  seconds=round(time.monotonic() - started, 1))), flush=True)
            if method == 'parameter_averaging':
                del gold_model, gold_state, target
        if model is not None:
            del model, baseline_state
            torch.cuda.empty_cache()


def export(work, method):
    import pandas as pd
    from scipy.stats import t
    from utils.plot_hybrid import metric_limits, plot

    manifest = json.loads((work / 'manifest.json').read_text())
    frozen = json.loads((work / 'ordering/manifest.json').read_text())
    signature = digest(work / 'ordering/manifest.json')
    ids, strict = np.array(frozen['candidate_ids']), np.array(frozen['strict'])
    rows = []
    for spec in manifest['models']:
        saved = json.loads((work / 'ordering' / method / f"{spec['key']}.json").read_text())
        if saved['ordering_manifest_sha256'] != signature or saved['spec'] != spec:
            raise ValueError('Stale ordering result')
        for row in saved['metrics']:
            rows.append(dict(alpha=spec['alpha'], V=spec['V'], seed=spec['seed'], **{k: row[k] for k in ('w', *METRICS)}))
    frame = pd.DataFrame(rows)
    summaries = []
    for (alpha, value, weight), cell in frame.groupby(['alpha', 'V', 'w']):
        if set(cell['seed']) != set(manifest['seeds']) or len(cell) != len(manifest['seeds']):
            raise ValueError('Incomplete seed population')
        row = dict(alpha=alpha, V=value, w=weight)
        for metric in METRICS:
            mean = float(cell[metric].mean())
            half = float(t.ppf(.975, len(cell) - 1) * cell[metric].std(ddof=1) / np.sqrt(len(cell)))
            row.update({metric: mean, metric + '_lower': mean - half, metric + '_upper': mean + half})
        summaries.append(row)
    target = work / 'recall_at_25'
    summary = pd.read_csv(target / method / 'summary.csv').merge(pd.DataFrame(summaries), on=['alpha', 'V', 'w'], validate='one_to_one')
    if len(summary) != 120 * len(WEIGHTS):
        raise ValueError('Incomplete plotting grid')
    references = pd.read_csv(target / 'reference_results.csv')
    source = json.loads((Path(manifest['source']) / 'manifest.json').read_text())
    control_rows = []
    for spec in source['models']:
        if spec['modality'] != manifest['modality'] or spec['alpha'] != 0:
            continue
        scores = candidate_scores(work / 'control_full_scores' / f"{spec['key']}.npy", ids)
        metrics = ordering_metrics(scores, strict)
        control_rows.append(dict(negs=spec['negs'], seed=spec['seed'], **{k: metrics[k] for k in METRICS}))
    reference = references.merge(pd.DataFrame(control_rows), on=['negs', 'seed'], validate='one_to_one')
    controls = reference.groupby('negs')[['winrate', 'recall', *METRICS]].mean()
    summary.to_csv(work / 'ordering' / method / 'summary.csv', index=False)
    frame.to_csv(work / 'ordering' / method / 'results.csv', index=False)
    plot(summary, controls, method, target / method, manifest['modality'], manifest['anchor'], dict(y_limits=metric_limits(summary, controls)), 25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'prepare', 'export'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--method', choices=('score_averaging', 'parameter_averaging'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gpus', nargs='+', type=int, default=list(range(8)))
    args = parser.parse_args()
    work = args.work.resolve()
    if args.action == 'worker':
        worker(work, args.method, args.shard, args.shards, args.device)
        return
    if args.action == 'export':
        export(work, args.method)
        return
    prepare(work)
    if args.action == 'prepare':
        return
    for method in ('score_averaging', 'parameter_averaging'):
        processes, handles = [], []
        for shard, gpu in enumerate(args.gpus):
            handle = (work / 'ordering' / f'{method}-{shard}.log').open('a')
            command = [sys.executable, '-B', '-u', '-m', 'utils.evaluate_hybrid_ordering', 'worker', '--work', str(work),
                       '--method', method, '--shard', str(shard), '--shards', str(len(args.gpus)), '--device', f'cuda:{gpu}']
            handles.append(handle)
            processes.append(subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in processes]
        for handle in handles:
            handle.close()
        if any(codes):
            raise RuntimeError(f'Ordering workers failed: {codes}')
        export(work, method)
    save(work / 'ordering/complete.json', dict(methods=2, models=600, weights=11, ordering_manifest_sha256=digest(work / 'ordering/manifest.json')))


if __name__ == '__main__':
    main()
