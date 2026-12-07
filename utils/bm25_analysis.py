"""Compare the matched BM25 experiment on its own shared evaluation queries/corpus."""

import argparse
import json
from pathlib import Path

import pandas as pd

from utils.retrain_baseline_v3 import evaluation_identity, prediction_meta
from utils.training_plan import MAIN_SEEDS, read_conditions
from utils.training_profile import read_profile

FAMILIES = {'infonce-mined': 'InfoNCE', 'infonce-ours-v3': 'InfoNCE',
            'siglip-mined': 'SigLIP', 'siglip-v3': 'SigLIP',
            'mse-mined': 'Margin-MSE', 'ours-mse-batched': 'Margin-MSE',
            'cosent': 'CoSENT', 'ours-cosent': 'CoSENT'}
ROLES = ('Baseline-BM25', 'NV-Retriever-BM25', 'GOLD-BM25', 'Graded GOLD-BM25')


def load_results(profile_path):
    profile = read_profile(profile_path)
    conditions = [c for c in read_conditions(profile['conditions']) if c.split == 'test' and c.style != 'untrained']
    if len(conditions) != 48:
        raise ValueError(f'Expected 16 model groups x 3 seeds, found {len(conditions)}')
    records, identity = [], None
    for c in conditions:
        preds, meta = prediction_meta(c, profile)
        current, wins = evaluation_identity(preds)
        if identity is None:
            identity = current
        elif identity != current:
            raise ValueError('BM25 models were evaluated on different queries, corpus, or pairs')
        role = ('Baseline-BM25' if c.negs == 'baseline-bm25' else
                'NV-Retriever-BM25' if c.negs == 'mined' else
                'GOLD-BM25' if c.style in ('infonce-mined', 'siglip-mined', 'mse-mined', 'cosent') else
                'Graded GOLD-BM25')
        records.append({'family': FAMILIES[c.style], 'strategy': role, 'style': c.style,
                        'seed': c.seed, 'V': c.V, 'easy': c.easy, 'run_dir': str(preds.parent),
                        'n_queries': meta['n_queries'], 'n_corpus': meta['n_corpus'],
                        'hard_pair_win': wins, **meta['metrics']})
    frame = pd.DataFrame(records)
    for family in ('InfoNCE', 'SigLIP', 'Margin-MSE', 'CoSENT'):
        for role in ROLES:
            seeds = frame.loc[frame.family.eq(family) & frame.strategy.eq(role), 'seed'].tolist()
            if sorted(seeds) != list(MAIN_SEEDS):
                raise ValueError(f'Incomplete or duplicate BM25 seeds: {family}, {role}')
    return frame


def summarize(profile_path, output):
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = load_results(profile_path)
    frame.to_csv(output / 'results.csv', index=False)
    metrics = ['recall@1', 'recall@5', 'recall@10', 'recall@20', 'hard_pair_win']
    summary = frame.groupby(['family', 'strategy'])[metrics].agg(['mean', 'std']) * 100
    summary.to_csv(output / 'summary.csv')
    paired = frame.pivot(index=['family', 'seed'], columns='strategy', values='recall@5')
    paired['GOLD_minus_baseline_pp'] = 100 * (paired['GOLD-BM25'] - paired['Baseline-BM25'])
    paired['graded_minus_GOLD_pp'] = 100 * (paired['Graded GOLD-BM25'] - paired['GOLD-BM25'])
    paired.to_csv(output / 'paired_deltas.csv')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    families = ['InfoNCE', 'Margin-MSE', 'SigLIP', 'CoSENT']
    for i, role in enumerate(ROLES):
        block = summary.xs(role, level='strategy').reindex(families)
        ax.errorbar([n + (i-1.5)*0.18 for n in range(4)], block['recall@5']['mean'],
                    yerr=block['recall@5']['std'], fmt=('o', 'D', 's', '^')[i],
                    capsize=4, markersize=7, label=role)
    ax.set_xticks(range(4), families)
    ax.set_ylabel('Text Recall@5 (%)')
    ax.set_title('BM25-conditioned test queries: mean ± SD over three seeds')
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'bm25_recall.{extension}', dpi=180)
    lines = ['BM25 comparison on identical held-out queries, corpus, and comparison pairs.', '',
             'Mean ± sample SD across seeds 42, 43, 44; percentages.', '',
             '| Loss | Baseline-BM25 R@5 | NV-Retriever-BM25 R@5 | GOLD-BM25 R@5 | Graded GOLD-BM25 R@5 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for family in families:
        values = [summary.loc[(family, role), 'recall@5'] for role in ROLES]
        lines.append('| ' + family + ' | ' + ' | '.join(f'{v["mean"]:.3f} ± {v["std"]:.3f}' for v in values) + ' |')
    lines.extend(['', 'These synthetic queries differ from the original v2/v3 experiment; do not interpret',
                  'absolute recall differences across those datasets as a controlled method comparison.'])
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return frame, summary, fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', default='logs/retrain/bm25-top5-paired/analysis_profile.json')
    parser.add_argument('--output', default='logs/retrain/bm25-top5-paired/analysis')
    args = parser.parse_args()
    _, summary, _ = summarize(args.profile, args.output)
    print(summary.to_string())


if __name__ == '__main__':
    main()
