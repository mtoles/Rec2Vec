"""Conjunctive queries and distance-balanced batches for annotated documents."""

import hashlib
import random
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment


SPLITS = ('train', 'validation', 'test')


def content_key(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def merge_documents(documents, conflict_policy):
    if conflict_policy not in ('union', 'exclude'):
        raise ValueError('Declare how duplicate annotation disagreements are handled')
    grouped = {}
    for row in documents:
        if not row['id'] or not row['text'].strip() or not row['attributes']:
            raise ValueError('Each document requires an ID, text and positive annotations')
        key = content_key(row['text'])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(row)
    result, conflicts, excluded = [], 0, 0
    for key, group in sorted(grouped.items()):
        labels = {tuple(sorted(set(row['attributes']))) for row in group}
        if len(labels) > 1:
            conflicts += 1
            if conflict_policy == 'exclude':
                excluded += len(group)
                continue
        members = sorted(group, key=lambda row: row['id'])
        representative = members[0]
        result.append(dict(representative, id=hashlib.sha256(key.encode()).hexdigest(),
                           source_ids=[row['id'] for row in members],
                           source_titles=sorted({row['title'] for row in members}),
                           attributes=sorted({label for row in members for label in row['attributes']})))
    return result, {'raw_documents': len(documents), 'unique_texts': len(grouped),
                    'duplicate_label_disagreements': conflicts, 'excluded_conflicting_rows': excluded,
                    'retained_documents': len(result), 'conflict_policy': conflict_policy}


def assign_splits(documents, seed):
    ordered = sorted(documents, key=lambda row: row['id'])
    rng = random.Random(seed)
    rng.shuffle(ordered)
    validation = round(.2 * len(ordered))
    test = round(.2 * len(ordered))
    boundaries = (0, len(ordered) - validation - test, len(ordered) - test, len(ordered))
    return [dict(row, split=split) for split, start, end in zip(SPLITS, boundaries, boundaries[1:])
            for row in ordered[start:end]]


def make_queries(documents, vocabulary, item_type, seed, query_vocabulary_by_split=None):
    rng = random.Random(seed)
    used = set()
    result = []
    universe = set(vocabulary)
    if len(universe) != len(vocabulary):
        raise ValueError('Duplicate attribute names')
    for document in documents:
        present = sorted(set(document['attributes']))
        available = universe if query_vocabulary_by_split is None else set(query_vocabulary_by_split[document['split']])
        if not set(present) <= available:
            raise ValueError('Query vocabulary excludes a source attribute')
        absent = sorted(available - set(present))
        if not set(present) <= universe:
            raise ValueError('Unknown document attribute')
        for attempt in range(10000):
            positives = rng.sample(present, rng.randint(1, min(5, len(present))))
            negatives = rng.sample(absent, rng.randint(0, min(5, len(absent))))
            identity = (tuple(sorted(positives)), tuple(sorted(negatives)))
            if identity not in used:
                break
        else:
            raise ValueError('Insufficient distinct conjunctive queries for these annotations')
        used.add(identity)
        query = f'I am looking for a {item_type} that is ' + ', '.join(positives)
        if negatives:
            query += ' and is not ' + ', '.join(negatives)
        result.append(dict(document, query=query + '.', query_positive_attributes=sorted(positives),
                           query_negative_attributes=sorted(negatives), conditions=len(positives) + len(negatives)))
    return result


def distance_matrix(queries, documents, vocabulary):
    index = {label: position for position, label in enumerate(vocabulary)}
    document_values = np.zeros((len(documents), len(vocabulary)), dtype=np.int16)
    positive = np.zeros((len(queries), len(vocabulary)), dtype=np.int16)
    negative = np.zeros_like(positive)
    for row, document in enumerate(documents):
        document_values[row, [index[label] for label in document['attributes']]] = 1
    for row, query in enumerate(queries):
        positive[row, [index[label] for label in query['query_positive_attributes']]] = 1
        negative[row, [index[label] for label in query['query_negative_attributes']]] = 1
    return positive.sum(axis=1, dtype=np.int16)[:, None] - positive @ document_values.T + negative @ document_values.T


def ideal_negative_assignment(distances, excluded, targets, rng):
    """Minimum total absolute distance error with distinct documents across queries."""
    values = np.asarray(distances)
    targets = np.asarray(targets)
    if (values.ndim != 2 or targets.ndim != 1 or not len(targets)
            or not np.all(values >= 0) or not np.all(values == values.astype(int))
            or not np.all(targets > 0) or not np.all(targets == targets.astype(int))):
        raise ValueError('Expected integer nonnegative distances and positive target distances')
    candidates = rng.permutation(values.shape[1])
    candidates = candidates[~np.isin(candidates, list(excluded))]
    if len(candidates) < values.shape[0] * len(targets):
        raise ValueError('Too few distinct candidate documents')
    actual = np.repeat(values[:, candidates], len(targets), axis=0)
    ideal = np.tile(targets, len(values))[:, None]
    cost = np.abs(actual - ideal).astype(float)
    cost[actual == 0] = np.inf
    slots, columns = linear_sum_assignment(cost)
    if len(slots) != len(values) * len(targets) or not np.isfinite(cost[slots, columns]).all():
        raise ValueError('Cannot assign distinct nonmatching documents to every negative slot')
    assigned = candidates[columns].reshape(len(values), len(targets))
    return assigned, int(cost[slots, columns].sum())


def make_training_batches(rows, vocabulary, seed):
    values = distance_matrix(rows, rows, vocabulary)
    if not np.all(values.diagonal() == 0) or len(rows) < 32:
        raise ValueError('Source documents must satisfy their queries; need at least 32 documents')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    padding = (-len(order)) % 4
    if padding:
        order = np.r_[order, rng.choice(order[:len(order) - len(order) % 4], padding, replace=False)]
    sources = order.reshape(-1, 4)
    negatives, errors, actual, full = [], [], [], []
    for source in sources:
        selected, error = ideal_negative_assignment(values[source], source, np.arange(1, 8), rng)
        if len(set(np.r_[source, selected.ravel()])) != 32:
            raise ValueError('Repeated document within a training batch')
        negatives.append(selected)
        errors.append(error)
        actual.append(values[source[:, None], selected])
        candidates = np.concatenate((source[:, None], selected), axis=1).ravel()
        full.append(values[source[:, None], candidates[None, :]])
    return {'sources': sources, 'negatives': np.array(negatives), 'assignment_error': np.array(errors),
            'negative_distances': np.array(actual), 'distances': np.array(full),
            'padding_queries': np.array(padding)}


def make_evaluation_families(rows, vocabulary, seed):
    values = distance_matrix(rows, rows, vocabulary)
    rng = np.random.default_rng(seed)
    negatives, errors = [], []
    for source in range(len(rows)):
        selected, error = ideal_negative_assignment(values[source:source + 1], [source], np.arange(1, 11), rng)
        negatives.append(selected[0])
        errors.append(error)
    return {'negatives': np.array(negatives), 'assignment_error': np.array(errors),
            'negative_distances': np.take_along_axis(values, np.array(negatives), axis=1)}
