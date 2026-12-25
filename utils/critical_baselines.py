"""Fixed controls for the ESCI and MultiConIR retrieval experiments."""

from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from utils.multiconir import batch_plan, content_key


def esci_listnet_objective(scores, distances, selected):
    from utils.gte_text import objective
    _, ordinary = objective(scores, distances, 0, 1)
    if len(selected) != len(scores) or not torch.isfinite(scores).all():
        raise ValueError('Invalid ListNet batch')
    counts = torch.tensor([row['conditions'] for row in selected], device=scores.device, dtype=torch.float32)
    measured = torch.isfinite(distances)
    if not torch.all((counts > 0) & (counts == counts.round())):
        raise ValueError('Invalid original condition counts')
    if torch.any(measured & (distances > counts)):
        raise ValueError('Violation count exceeds original conditions')
    negative_grade = torch.where(measured, counts - distances, 0)
    grades = torch.stack((counts, negative_grade), dim=1)
    indices = torch.arange(len(scores), device=scores.device)
    logits = torch.stack((scores[indices, indices], scores[indices, len(scores) + indices]), dim=1).float() * 20
    loss = -(grades.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1).mean()
    return loss, ordinary


def random_training_rows(rows, batches_by_seed, seed=42):
    pool = sorted({row['positive'] for row in rows} |
                  {row['negative'] for row in rows if row['distance'] is None})
    keyed = {text: content_key(text) for text in pool}
    positives = defaultdict(set)
    for row in rows:
        positives[row['query']].add(content_key(row['positive']))
    memberships = defaultdict(list)
    used = []
    for batches in batches_by_seed:
        if sorted(i for batch in batches for i in batch) != list(range(len(rows))):
            raise ValueError('Batch plan changes training exposure')
        for batch in batches:
            group = len(used)
            forbidden = {content_key(rows[i][key]) for i in batch for key in ('query', 'positive', 'negative')}
            used.append(forbidden)
            for i in batch:
                memberships[i].append(group)
    rng = random.Random(seed)
    result = []
    for index, row in enumerate(rows):
        updated = dict(row)
        if row['distance'] is not None:
            forbidden = positives[row['query']].union(*(used[group] for group in memberships[index]))
            if all(keyed[text] in forbidden for text in pool):
                raise ValueError('No eligible training-only random negative')
            candidate = pool[rng.randrange(len(pool))]
            while keyed[candidate] in forbidden:
                candidate = pool[rng.randrange(len(pool))]
            updated.update(negative=candidate, distance=None)
            for group in memberships[index]:
                used[group].add(keyed[candidate])
        result.append(updated)
    for batches in batches_by_seed:
        for batch in batches:
            texts = [content_key(result[i][key]) for i in batch for key in ('query', 'positive', 'negative')]
            if len(texts) != len(set(texts)):
                raise ValueError('Random baseline introduces an in-batch duplicate')
    return result


def bm25_selection(families):
    from utils.bm25_candidates import BM25
    if any(family['split'] != 'train' for family in families):
        raise ValueError('BM25 index must contain training families only')
    corpus = [text for family in families for text in [family['positive_example'], *family['hard_negatives']]]
    index = BM25(corpus)
    selected = {}
    for number, family in enumerate(families):
        scores = index.scores(family['rephrased_query'])[11 * number + 1:11 * (number + 1)]
        ranked = np.lexsort((np.arange(10), -scores))
        selected[family['family_id']] = [int(i) for i in ranked[:7]]
    return selected


def bm25_batch_plan(families, config):
    from utils.train_multiconir import digest
    path = Path(config['hard_selection'])
    if digest(path) != config['hard_selection_sha256']:
        raise ValueError('BM25 negative selection changed')
    selected = json.loads(path.read_text())
    if set(selected) != {family['family_id'] for family in families}:
        raise ValueError('BM25 selection changes the training population')
    plans = batch_plan(families, seed=config['batch_seed'])
    for plan in plans:
        plan['hard_negative_indices'] = [selected[identity] for identity in plan['family_ids']]
    return plans
