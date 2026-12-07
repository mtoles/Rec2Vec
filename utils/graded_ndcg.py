"""Paired graded nDCG from the paper pipeline's saved synthetic predictions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from utils.condition_counts import original_condition_counts
from utils.distance_labels import EASY_NEGATIVE_SOURCE
from utils.evaluate_untrained import read_jsonl, verify_population

DISCOUNT = 1 / math.log2(3)
FAMILIES = [
    ('InfoNCE', 'infonce-mined', 'infonce-ours-v18'),
    ('SigLIP', 'siglip-mined', 'siglip-v3'),
    ('Margin-MSE', 'mse-mined', 'ours-mse-batched'),
    ('CoSENT', 'cosent', 'ours-cosent'),
]


def pair_ndcg(sim_pos, sim_neg, distance, conditions):
    values = (sim_pos, sim_neg, distance, conditions)
    if any(value is None or not math.isfinite(value) for value in values):
        raise ValueError(f'Missing or non-finite pair values: {values}')
    if conditions <= 0 or not 0 <= distance <= conditions:
        raise ValueError(f'Invalid violations/conditions: {distance}/{conditions}')
    if distance != int(distance) or conditions != int(conditions):
        raise ValueError('Violations and condition counts must be integers')
    relevance = 1 - distance / conditions
    reversed_ndcg = (relevance + DISCOUNT) / (1 + relevance * DISCOUNT)
    if sim_pos > sim_neg:
        return 1.0
    if sim_pos < sim_neg:
        return reversed_ndcg
    return (1 + reversed_ndcg) / 2


def evaluate_predictions(prediction, counts):
    queries = {row['query_id']: row['query'] for row in read_jsonl(prediction / 'queries.jsonl')}
    rows = []
    n_easy = 0
    for row in read_jsonl(prediction / 'triplets.jsonl'):
        if row['negative_example_source'] == EASY_NEGATIVE_SOURCE:
            n_easy += 1
            continue
        query = queries[row['query_id']]
        conditions = sum(counts[query])
        distance = row['query_distance']
        score = pair_ndcg(row['sim_pos'], row['sim_neg'], distance, conditions)
        rows.append({
            'query_id': row['query_id'], 'positive_corpus_id': row['positive_corpus_id'],
            'negative_corpus_id': row['negative_corpus_id'], 'd': distance,
            'V_eval': conditions, 'negative_gain': 1 - distance / conditions,
            'ndcg@2': score, 'win': int(row['sim_pos'] > row['sim_neg']),
            'tie': int(row['sim_pos'] == row['sim_neg']),
        })
    if not rows:
        raise ValueError(f'No measured hard-negative pairs: {prediction}')
    if len({(r['query_id'], r['positive_corpus_id'], r['negative_corpus_id']) for r in rows}) != len(rows):
        raise ValueError(f'Duplicate hard-negative pairs: {prediction}')
    return rows, n_easy


def publish_ndcg(models, figure_dir, work_dir, untrained_summary):
    models = models[models['query_kind'].astype(str) == 'rephrased-ic'].copy()
    if models.empty or models['run_dir'].duplicated().any():
        raise ValueError('Need nonempty, unique synthetic model rows')
    figure_dir, work_dir = Path(figure_dir), Path(work_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    canonical, counts, signatures = {}, {}, {}
    for modality in ('text', 'multimodal'):
        selected = models[(models['modality'] == modality) & (models['negs'] == 'labeled')]
        if selected.empty:
            raise ValueError(f'No labeled reference for {modality}')
        prediction = Path(selected.iloc[0]['run_dir']) / 'preds'
        canonical[modality] = prediction
        meta = json.loads((prediction / 'meta.json').read_text())
        queries = read_jsonl(prediction / 'queries.jsonl')
        counts[modality] = original_condition_counts(meta['args']['dataset'], {q['query'] for q in queries})
    specifications = models.to_dict('records')
    for row in json.loads(Path(untrained_summary).read_text()):
        if row['subdir'] == 'preds':
            specifications.append({'modality': row['modality'], 'style': 'untrained', 'negs': 'untrained',
                                   'seed': None, 'run_dir': str(Path(row['prediction_dir']).parent),
                                   'query_kind': 'rephrased-ic'})
    per_run, per_pair, inputs = [], [], []
    for model in specifications:
        modality = model['modality']
        prediction = Path(model['run_dir']) / 'preds'
        verify_population(canonical[modality], prediction)
        scores, n_easy = evaluate_predictions(prediction, counts[modality])
        signature = [(r['query_id'], r['positive_corpus_id'], r['negative_corpus_id'], r['d'], r['V_eval']) for r in scores]
        if modality in signatures and signature != signatures[modality]:
            raise ValueError(f'Graded evaluation population differs: {prediction}')
        signatures[modality] = signature
        metadata = {key: model[key] for key in ('modality', 'style', 'negs', 'seed', 'run_dir')}
        per_run.append({**metadata, 'n_pairs': len(scores), 'excluded_easy_pairs': n_easy,
                        'ndcg@2': sum(r['ndcg@2'] for r in scores) / len(scores),
                        'win_rate': sum(r['win'] for r in scores) / len(scores),
                        'n_ties': sum(r['tie'] for r in scores)})
        per_pair.extend({**metadata, **score} for score in scores)
        inputs.append({'prediction': str(prediction), 'triplets_sha256': hashlib.sha256(
            (prediction / 'triplets.jsonl').read_bytes()).hexdigest()})
    runs = pd.DataFrame(per_run)
    runs.to_csv(work_dir / 'graded_ndcg_runs.csv', index=False)
    pd.DataFrame(per_pair).to_csv(work_dir / 'graded_ndcg_pairs.csv', index=False)
    summary = runs.groupby(['modality', 'style', 'negs'], dropna=False).agg(
        mean=('ndcg@2', 'mean'), low=('ndcg@2', 'min'), high=('ndcg@2', 'max'),
        n=('ndcg@2', 'size'), win_rate=('win_rate', 'mean'), n_pairs=('n_pairs', 'first')).reset_index()
    summary.to_csv(work_dir / 'graded_ndcg_summary.csv', index=False)
    def cell(style, group, modality):
        hit = summary[(summary['modality'] == modality) & (summary['style'] == style)
                      & summary['negs'].isin(group)]
        if len(hit) != 1:
            raise ValueError(f'Expected one summary for {modality}/{style}/{group}')
        row = hit.iloc[0]
        expected = 1 if style == 'untrained' else 3
        if row['n'] != expected:
            raise ValueError(f'Expected {expected} seeds for {modality}/{style}/{group}')
        value = f"{row['mean']:.4f}"
        return value if expected == 1 else value + r'\,{\tiny[' + f"{row['low']:.4f}--{row['high']:.4f}" + ']}'
    lines = [r'\begingroup', r'\color{red}', r'\scriptsize', r'\setlength{\tabcolsep}{5pt}',
             r'\begin{tabular}{llrr}', r'\toprule',
             r'Loss & Group & Text nDCG@2 & Image nDCG@2 \\', r'\midrule',
             '-- & Untrained & ' + ' & '.join(cell('untrained', ['untrained'], m) for m in ('text', 'multimodal')) + r' \\',
             r'\midrule']
    for family, plain, graded in FAMILIES:
        groups = [('Baseline', plain, ['baseline-bm25', 'baseline']),
                  ('NV-Retriever', plain, ['mined']), ('GOLD mined', plain, ['labeled']),
                  ('GOLD reweighted (ours)', graded, ['labeled'])]
        for index, (name, style, negs) in enumerate(groups):
            values = [cell(style, negs, m) for m in ('text', 'multimodal')]
            lines.append(f"{family if index == 0 else ''} & {name} & " + ' & '.join(values) + r' \\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.extend([r'\end{tabular}', r'\endgroup'])
    (figure_dir / 'graded_ndcg_table.tex').write_text('\n'.join(lines) + '\n')
    audit = {'metric': 'paired nDCG@2', 'positive_gain': 1, 'negative_gain': '1-d/V_eval',
             'V_eval': 'number of stated required plus excluded conditions per query, identical across models',
             'gain_transform': 'linear', 'ties': 'average DCG over the two tied orderings',
             'aggregation': 'mean over measured hard-negative triples per seed, then equal-weight mean over seeds',
             'human_queries': 'excluded: no measured violation labels', 'runs': len(runs),
             'pairs_per_modality': {m: len(s) for m, s in signatures.items()}, 'inputs': inputs}
    (work_dir / 'graded_ndcg_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(summary.to_string(index=False), flush=True)
    print(f'Wrote graded nDCG for {len(runs)} saved models; no inference or training.', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default='analysis/figs/main_results_models.tsv')
    parser.add_argument('--figure-dir', default='paper/figs')
    parser.add_argument('--work-dir', default='analysis/figs')
    parser.add_argument('--untrained-summary', default='models/untrained-table2-20261106/summary.json')
    args = parser.parse_args()
    publish_ndcg(pd.read_csv(args.models, sep='\t'), args.figure_dir, args.work_dir, args.untrained_summary)


if __name__ == '__main__':
    main()
