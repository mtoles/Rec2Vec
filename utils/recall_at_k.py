"""Expected recall over tied ranks on the frozen retrieval candidate sets."""

import numpy as np


def recall_at_k(scores, relevant, cutoff):
    scores = np.asarray(scores)
    if scores.ndim != 2 or len(relevant) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Expected finite query-by-candidate scores and matching relevance lists')
    if not isinstance(cutoff, int) or cutoff < 1:
        raise ValueError('Recall cutoff must be a positive integer')
    result = []
    for row, ids in zip(scores, relevant):
        if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= len(row) for i in ids):
            raise ValueError('Expected distinct relevant candidate indices in range')
        credit = [np.clip((cutoff - np.count_nonzero(row > row[i])) / np.count_nonzero(row == row[i]), 0, 1)
                  for i in ids]
        result.append(float(np.mean(credit)))
    return np.asarray(result)


def esci_recall(scores, plan, cutoff=10, layout='full'):
    corpus = plan['corpus']
    if len(set(corpus)) != len(corpus):
        raise ValueError('Repeated evaluation corpus documents')
    lookup = {document: column for column, document in enumerate(corpus)}
    relevant = [[lookup[doc] for doc in sorted(set(row['relevant'])) if doc in lookup] for row in plan['queries']]
    scores = np.asarray(scores)
    if layout == 'full':
        if scores.shape != (len(relevant), len(plan['documents'])):
            raise ValueError('Full score columns do not match the frozen document plan')
        scores = scores[:, corpus]
    elif layout != 'corpus':
        raise ValueError('Unknown cached-score column layout')
    if scores.shape != (len(relevant), len(corpus)):
        raise ValueError('Score columns do not match the retrieval corpus')
    return recall_at_k(scores, relevant, cutoff)


def multiconir_recall(scores, families, cutoff=10):
    if np.shape(scores) != (len(families), 11 * len(families)):
        raise ValueError('Expected eleven documents per source family in the full corpus')
    return recall_at_k(scores, [[11 * i] for i in range(len(families))], cutoff)
