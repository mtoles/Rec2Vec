"""Paired significance tests for the new recall corpora and graded pair metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.graded_ndcg import FAMILIES
from utils.paired_test import DEFAULT_OUTPUT, digest, save
from utils.significance import holm_adjust

COMPARISONS = [('mined', 'baseline'), ('reweighted', 'baseline'),
               ('reweighted', 'mined'), ('mined', 'nv'), ('reweighted', 'nv')]
LABELS = {'mined': 'GOLD mined', 'reweighted': 'GOLD reweighted', 'baseline': 'Baseline', 'nv': 'NV-Retriever'}


def sign_flip_many(differences, clusters, n_perm=10000, seed=0, chunk=2000):
    differences = np.asarray(differences, dtype=float)
    clusters = np.asarray(clusters)
    if differences.ndim != 2 or differences.shape[1] != len(clusters) or not np.isfinite(differences).all():
        raise ValueError('Need finite contrast-by-query differences and aligned clusters')
    sums = np.stack([np.bincount(clusters, weights=d) for d in differences], axis=1)
    observed = sums.sum(axis=0) / len(clusters)
    greater = np.zeros(len(differences), dtype=int)
    two_sided = np.zeros(len(differences), dtype=int)
    rng = np.random.default_rng(seed)
    for start in range(0, n_perm, chunk):
        size = min(chunk, n_perm - start)
        signs = rng.integers(0, 2, size=(size, len(sums)), dtype=np.int8) * 2 - 1
        permuted = signs @ sums / len(clusters)
        greater += (permuted >= observed - 1e-12).sum(axis=0)
        two_sided += (np.abs(permuted) >= np.abs(observed) - 1e-12).sum(axis=0)
    return observed, (greater + 1) / (n_perm + 1), (two_sided + 1) / (n_perm + 1)


def role(spec):
    if spec['style'] == 'untrained':
        return 'untrained'
    if spec['negs'] in ('baseline-bm25', 'baseline'):
        return 'baseline'
    if spec['negs'] == 'mined':
        return 'nv'
    if spec['negs'] == 'labeled':
        return 'reweighted' if spec['style'] in {b for _, _, b in FAMILIES} else 'mined'
    raise ValueError(f'Unknown paper strategy: {spec}')


def calculate(output, work_dir, n_perm=10000):
    specs = json.loads((output / 'models.json').read_text())
    ndcg = pd.read_csv(work_dir / 'paired_ndcg_pairs.csv', usecols=[
        'run_dir', 'query_id', 'gold_ndcg', 'baseline_ndcg', 'balanced_ndcg'])
    ndcg_groups = {name: group.set_index('query_id') for name, group in ndcg.groupby('run_dir')}
    records, pairings, input_files = [], [], []
    for modality in ('text', 'multimodal'):
        pairs = json.loads((output / f'{modality}_pairs.json').read_text())
        qids = [p['query_id'] for p in pairs]
        clusters = pd.factorize(np.array([p['positive_corpus_id'] for p in pairs]))[0]
        metrics = {}
        for spec in specs:
            if spec['modality'] != modality or role(spec) == 'untrained':
                continue
            path = output / 'recall_scores' / f"{spec['key']}.json"
            saved = json.loads(path.read_text())
            if saved['signature']['plan_sha256'] != digest(output / f'{modality}_recall_plan.json'):
                raise ValueError('Stale recall input')
            queries = saved['queries']
            if [r['query_id'] for r in queries] != qids:
                raise ValueError('Recall scores use a different paired query population')
            frame = ndcg_groups[spec['run_dir']]
            if set(frame.index) != set(qids) or not frame.index.is_unique:
                raise ValueError('nDCG scores use a different paired query population')
            key = spec['style'], role(spec), int(spec['seed'])
            if key in metrics:
                raise ValueError('Duplicate loss/strategy/seed')
            metrics[key] = {
                'recall': {source: np.array([q[source]['recall'] for q in queries]) for source in ('gold', 'baseline', 'mixed')},
                'ndcg': {source: frame.loc[qids, source + '_ndcg'].to_numpy() for source in ('gold', 'baseline', 'balanced')},
            }
            input_files.append({'path': str(path), 'sha256': digest(path)})
        differences, descriptions = [], []
        for metric, sources in [('recall', ('gold', 'baseline', 'mixed')), ('ndcg', ('gold', 'baseline', 'balanced'))]:
            for source in sources:
                for family, plain, graded in FAMILIES:
                    for a_role, b_role in COMPARISONS:
                        a_style = graded if a_role == 'reweighted' else plain
                        b_style = graded if b_role == 'reweighted' else plain
                        a = np.stack([metrics[a_style, a_role, seed][metric][source] for seed in (42, 43, 44)])
                        b = np.stack([metrics[b_style, b_role, seed][metric][source] for seed in (42, 43, 44)])
                        description = {'modality': modality, 'metric': metric, 'source': source, 'family': family,
                                       'a': a_role, 'b': b_role, 'n_queries': len(qids),
                                       'n_clusters': int(clusters.max()) + 1, 'n_seeds': 3,
                                       'mean_a': float(a.mean()), 'mean_b': float(b.mean())}
                        differences.append(a.mean(axis=0) - b.mean(axis=0))
                        descriptions.append({**description, 'seed': 'pooled'})
                        for i, seed in enumerate((42, 43, 44)):
                            differences.append(a[i] - b[i])
                            descriptions.append({**description, 'seed': seed, 'mean_a': float(a[i].mean()), 'mean_b': float(b[i].mean())})
        delta, greater, two_sided = sign_flip_many(np.stack(differences), clusters, n_perm)
        for desc, d, p, p2 in zip(descriptions, delta, greater, two_sided):
            row = {**desc, 'delta': float(d), 'p_greater': float(p), 'p_two_sided': float(p2)}
            if desc['seed'] == 'pooled':
                records.append(row)
            else:
                pairings.append(row)
        print(f'{modality}: {len(descriptions) // 4} contrasts, 3 seed sensitivity tests each', flush=True)
    results = pd.DataFrame(records)
    sensitivity = pd.DataFrame(pairings)
    keys = ['modality', 'metric', 'source', 'family', 'a', 'b']
    seed_ranges = sensitivity.groupby(keys).agg(
        delta_pairing_min=('delta', 'min'), delta_pairing_max=('delta', 'max'),
        p_greater_pairing_max=('p_greater', 'max'), p_two_sided_pairing_max=('p_two_sided', 'max')).reset_index()
    results = results.merge(seed_ranges, on=keys, validate='one_to_one')
    results['p_two_sided_holm'] = results.groupby(['modality', 'metric'])['p_two_sided'].transform(holm_adjust)
    results.to_csv(work_dir / 'paired_significance.csv', index=False)
    sensitivity.to_csv(work_dir / 'paired_significance_seed_pairings.csv', index=False)
    save(work_dir / 'paired_significance_audit.json', {
        'n_permutations': n_perm, 'seed': 0, 'tests': len(results),
        'presentation': 'One-sided uncorrected p_greater, matching the original paper table; A better than B',
        'cluster': 'Original positive corpus identity; all queries sharing a positive flip together',
        'seeds': 'Average 42/43/44 before differencing; matched seed sensitivity saved separately',
        'secondary': 'Two-sided and Holm-adjusted two-sided p-values retained in CSV, not used in the paper presentation',
        'input_pairs': {m: digest(output / f'{m}_pairs.json') for m in ('text', 'multimodal')},
        'ndcg_sha256': digest(work_dir / 'paired_ndcg_pairs.csv'), 'recall_inputs': input_files})
    return results


def publish(results, figure_dir):
    figure_dir = Path(figure_dir)
    def cell(row):
        p = row['p_greater']
        ptext = '$p<.001$' if p < .001 else '$p=' + f'{p:.3f}'.replace('0.', '.') + '$'
        value = f"{round(row['delta'], 3) + 0.:+.3f}".replace('0.', '.')
        if p < .05:
            value = r'\textbf{' + value + '}'
        return value + r'\,{\tiny ' + ptext + '}'
    index = results.set_index(['metric', 'modality', 'family', 'a', 'b', 'source'])
    for metric, sources in [('recall', ('gold', 'baseline', 'mixed')), ('ndcg', ('gold', 'baseline', 'balanced'))]:
        for modality in ('text', 'multimodal'):
            last = '50/50 mixed' if metric == 'recall' else '50/50 average'
            title = ('Text Recall@5' if modality == 'text' else 'Image Recall@20') if metric == 'recall' else ('Text' if modality == 'text' else 'Image') + ' nDCG@2'
            lines = [r'\begingroup', r'\color{red}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
                     r'\begin{tabular}{llrrr}', r'\toprule',
                     r'\multicolumn{5}{c}{New paired significance: ' + title + r'} \\',
                     r'Loss & $A$ vs.\ $B$ & GOLD-selected & Baseline-selected & ' + last + r' \\', r'\midrule']
            for family, _, _ in FAMILIES:
                for i, (a, b) in enumerate(COMPARISONS):
                    label = r'\begin{tabular}[c]{@{}l@{}}' + LABELS[a] + r'\\vs.\ ' + LABELS[b] + r'\end{tabular}'
                    values = [cell(index.loc[(metric, modality, family, a, b, source)]) for source in sources]
                    lines.append(' & '.join([family if i == 0 else '', label] + values) + r' \\')
                lines.append(r'\midrule')
            lines[-1] = r'\bottomrule'
            lines += [r'\end{tabular}', r'\endgroup']
            (figure_dir / f'paired_significance_{metric}_{modality}.tex').write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--work-dir', type=Path, default=Path('analysis/figs'))
    p.add_argument('--figure-dir', type=Path, default=Path('paper/figs'))
    p.add_argument('--n-perm', type=int, default=10000)
    args = p.parse_args()
    results = calculate(args.output, args.work_dir, args.n_perm)
    publish(results, args.figure_dir)


if __name__ == '__main__':
    main()
