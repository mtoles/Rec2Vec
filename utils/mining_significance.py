"""Paired significance of unweighted GOLD mining against its matched 2B control."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.evaluate_v12_mixed import verify_score
from utils.paired_test import digest, read_jsonl, save
from utils.significance import holm_adjust, sign_flip_test


def calculate(work, modality, permutations=100000):
    manifest = json.loads((work / 'manifest.json').read_text())
    manifest_hash = digest(work / 'manifest.json')
    for path, expected in manifest['input_hashes'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen evaluation inputs changed')
    paper = Path(manifest['paper'])
    plan = json.loads((paper / f'{modality}_recall_plan.json').read_text())
    labels = {r['query_id']: r for r in read_jsonl(paper / f'{modality}_labels.jsonl')}
    qids = [q['query_id'] for q in plan['queries']]
    positive_ids = np.array([q['positive'] for q in plan['queries']])
    strict = np.array([labels[qid]['d_baseline'] > 0 for qid in qids])
    data = {}
    for spec in manifest['models']:
        if spec['modality'] != modality or spec['alpha'] != 0:
            continue
        saved = json.loads((work / 'scores' / (spec['key'] + '.json')).read_text())
        verify_score(saved, spec, manifest, manifest_hash)
        if [q['query_id'] for q in saved['queries']] != qids:
            raise ValueError('Model query populations differ')
        if spec['negs'] not in ('labeled', 'baseline', 'baseline-bm25'):
            raise ValueError('Unexpected mining comparison group')
        group = 'gold' if spec['negs'] == 'labeled' else 'baseline'
        recall = np.array([q['recall'] for q in saved['queries']])
        wins = np.array([.5 * (int(q['sim_positive'] > q['sim_gold'])
                              + int(q['sim_positive'] > q['sim_baseline']))
                         for q in saved['queries']])[strict]
        if (abs(recall.mean() - saved['metrics']['recall']) > 1e-12
                or abs(wins.mean() - saved['metrics']['winrate']) > 1e-12):
            raise ValueError('Reconstructed metrics differ from saved scores')
        key = group, spec['seed']
        if key in data:
            raise ValueError('Duplicate mining control for a training seed')
        data[key] = dict(recall=recall, winrate=wins)
    seeds = [42, 43, 44, 45, 46]
    if set(data) != {(group, seed) for group in ('gold', 'baseline') for seed in seeds}:
        raise ValueError('Expected five matched seeds for GOLD and baseline')
    records = []
    for metric, population in [('recall', positive_ids), ('winrate', positive_ids[strict])]:
        gold = np.stack([data['gold', seed][metric] for seed in seeds])
        baseline = np.stack([data['baseline', seed][metric] for seed in seeds])
        clusters = pd.factorize(population)[0]
        difference = (gold - baseline).mean(axis=0)
        delta, greater, two = sign_flip_test(difference, clusters, n_perm=permutations, seed=42)
        row = dict(metric=metric, gold=float(gold.mean()), baseline=float(baseline.mean()), delta_pp=100 * delta,
                   p_one_sided_gold_better=greater, p_two_sided=two,
                   queries=len(population), positive_clusters=len(set(clusters)),
                   seed_deltas_pp=[float(100 * (a - b).mean()) for a, b in zip(gold, baseline)])
        records.append(row)
    for row, p in zip(records, holm_adjust([r['p_two_sided'] for r in records])):
        row['p_two_sided_holm_two_metrics'] = float(p)
    output = dict(comparison='Unweighted GOLD mining (alpha=0) versus matched 2B alternative-negative baseline',
                  modality=modality, split='test', corpus='existing paper 50/50 mixed', seeds=seeds,
                  test='Paired sign-flip test on per-query differences averaged over matched seeds; flips clustered by positive document',
                  permutations=permutations, random_seed=42, manifest_sha256=manifest_hash, results=records)
    save(work / f'{modality}_mining_significance.json', output)
    print(json.dumps(output), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=('text', 'multimodal'), required=True)
    parser.add_argument('--work', type=Path, default=Path('logs/retrain/v12-s20-bf16/paper_mixed_eval'))
    parser.add_argument('--permutations', type=int, default=100000)
    args = parser.parse_args()
    calculate(args.work, args.modality, args.permutations)


if __name__ == '__main__':
    main()
