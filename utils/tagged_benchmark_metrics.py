"""Full-corpus multi-relevant recall and fixed-list graded ordering metrics."""

import numpy as np

from utils.synthetic_attribute_protocol import ndcg


METRICS = ('recall_at_1', 'recall_at_5', 'recall_at_10', 'adjacent_win_rate', 'complete_ordering', 'ndcg_at_11')


def recall_values(scores, relevant, k):
    order = np.argsort(-scores, kind='stable')
    ranked, labels = scores[order], relevant[order]
    cutoff = ranked[min(k, len(ranked)) - 1]
    above, tied = ranked > cutoff, ranked == cutoff
    remaining = min(k, len(ranked)) - above.sum()
    expected = labels[above].sum() + remaining * labels[tied].mean()
    return float(expected / relevant.sum())


def ranking_values(scores, distances):
    grades = np.unique(distances)
    wins, full = [], True
    for left, right in zip(grades[:-1], grades[1:]):
        comparisons = scores[distances == left][:, None] > scores[distances == right][None, :]
        wins.extend(comparisons.ravel())
        full = full and bool(comparisons.all())
    if not wins:
        raise ValueError('Ordering metrics require at least two relevance grades')
    return float(np.mean(wins)), float(full)


def evaluate_scores(scores, distances, conditions, family_negatives):
    scores, distances = np.asarray(scores), np.asarray(distances)
    if scores.shape != distances.shape or not np.isfinite(scores).all() or not np.all(distances.diagonal() == 0):
        raise ValueError('Invalid full-corpus scores or source relevance')
    result = {key: [] for key in METRICS}
    result['precision_at_1'] = []
    counts = []
    for index, (score, distance, negatives) in enumerate(zip(scores, distances, family_negatives)):
        relevant = distance == 0
        counts.append(int(relevant.sum()))
        for k in (1, 5, 10):
            result[f'recall_at_{k}'].append(recall_values(score, relevant, k))
        best = score == score.max()
        result['precision_at_1'].append(float(relevant[best].mean()))
        candidates = np.r_[index, negatives]
        own_scores, own_distances = score[candidates], distance[candidates]
        adjacent, complete = ranking_values(own_scores, own_distances)
        result['adjacent_win_rate'].append(adjacent)
        result['complete_ordering'].append(complete)
        result['ndcg_at_11'].append(float(ndcg(own_scores[None, :], own_distances[None, :], [conditions[index]])[0]))
    return {'metrics': {key: float(np.mean(values)) for key, values in result.items()},
            'per_query': result, 'relevant_documents_per_query': counts,
            'recall_ceiling': {str(k): float(np.mean(np.minimum(k, counts) / counts)) for k in (1, 5, 10)},
            'definition': 'Recall uses every zero-distance corpus document. NDCG@11 and ordering use fixed source + ten negatives. Equal-distance pairs are excluded from ordering; similarity ties receive strict losses in ordering and averaged retrieval credit.'}
