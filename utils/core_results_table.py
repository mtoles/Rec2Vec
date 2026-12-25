"""Shared formatting for the core-results notebook and paper tables."""

import numpy as np

METRICS = ('precision_at_1', 'recall_at_5', 'recall_at_10', 'adjacent_win_rate',
           'complete_ordering', 'ndcg_at_11')
NAMES = {'cosent': 'CoSENT', 'mse-mined': 'MSE', 'siglip-mined': 'SigLIP',
         'ours-mse-batched': 'MSE-GOLD', 'siglip-v3': 'SigLIP-GOLD'}
ROW_ORDER = ('InfoNCE', 'InfoNCE-GOLD', 'MSE', 'MSE-GOLD', 'SigLIP', 'SigLIP-GOLD',
             'CoSENT', 'Gienapp distributed', 'LambdaLoss2++', 'ListNet')
LABELS = dict(zip(METRICS, ('P@1', 'R@5', 'R@10', 'Monotonicity', 'Complete ordering', 'NDCG@11')))


def ordered_table(table):
    if (table.index.has_duplicates or set(table.index) != set(ROW_ORDER)
            or set(table.columns) != set(METRICS)):
        raise ValueError('Unexpected core-results rows or metrics')
    table = table.loc[list(ROW_ORDER), list(METRICS)]
    values = table.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 100)):
        raise ValueError('Expected finite test percentages between zero and 100')
    return table


def best_metric_cells(table):
    return table.eq(table.max(axis=0), axis=1)


def formatted_table(table, decimal_places=2):
    result = table.map(lambda value: f'{value:.{decimal_places}f}')
    for method in table.index:
        if method.endswith('-GOLD'):
            baseline = method.removesuffix('-GOLD')
            for metric in table.columns:
                delta = table.loc[method, metric] - table.loc[baseline, metric]
                result.loc[method, metric] = f'{table.loc[method, metric]:.{decimal_places}f} ({delta:+.{decimal_places}f})'
    return result.rename(columns=LABELS)


def latex_table(table):
    table = ordered_table(table)
    formatted, best = formatted_table(table, decimal_places=1), best_metric_cells(table)
    lines = [r'\begin{tabular}{@{}lllllll@{}}', r'\hline',
             r'Loss & Recall@1 & Recall@5 & Recall@10 & \shortstack[l]{Relevance\\Monotonicity} & \shortstack[l]{Complete\\Ordering} & NDCG@11 \\',
             r'\hline']
    for method in table.index:
        cells = ['ARM' if method == 'Gienapp distributed' else method]
        for metric in METRICS:
            score, separator, delta = formatted.loc[method, LABELS[metric]].partition(' ')
            if best.loc[method, metric]:
                score = r'\textbf{' + score + '}'
            cells.append(score + r' {\scriptsize ' + delta + '}'
                         if separator else score)
        lines.append(' & '.join(cells) + r' \\[2pt]')
        if method == 'SigLIP-GOLD':
            lines.append(r'\hline')
    lines.extend([r'\hline', r'\end{tabular}'])
    return '\n'.join(lines) + '\n'
