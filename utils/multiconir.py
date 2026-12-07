"""Source-disjoint MultiConIR splits and four-query, 32-document batches.

Each batch has two source families from each of two domains. Each family
contributes its positive and seven measured hard negatives. Other families'
documents are in-batch negatives with unmeasured query-relative distances.
"""

from collections import Counter, defaultdict
import hashlib
import heapq
import random
import unicodedata

DOMAINS = ('Books', 'Legal Document', 'Medical Case', 'Movies', 'People')
SPLITS = ('train', 'validation', 'test')
HARD_NEGATIVES = 7
QUERY_COLUMNS = {'natural': 'rephrased_query', 'numbered': 'nl_query'}
INVALID_TEXT = frozenset(('', 'error', 'none', 'null', 'nan', 'n/a'))


def content_key(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def seeded_random(seed, *parts):
    identity = ':'.join(str(part) for part in (seed, *parts))
    return random.Random(int.from_bytes(hashlib.sha256(identity.encode()).digest(), 'big'))


def family_texts(family):
    return ([family['nl_query'], family['rephrased_query']],
            [family['positive_example'], *family['hard_negatives']])


def validate_families(families, require_splits=True):
    if not families:
        raise ValueError('No MultiConIR source families')
    owners = {'family': {}, 'query': {}, 'document': {}}
    for family in families:
        identity = family['family_id']
        if family['domain'] not in DOMAINS:
            raise ValueError(f'Unknown MultiConIR domain: {family["domain"]}')
        side = family['split'] if require_splits else 'unsplit'
        if require_splits and side not in SPLITS:
            raise ValueError(f'Invalid split: {side}')
        if identity in owners['family']:
            raise ValueError(f'Duplicate source family: {identity}')
        owners['family'][identity] = side
        if len(family['hard_negatives']) != 10 or family['hard_distances'] != list(range(1, 11)):
            raise ValueError(f'Expected ten ordered hard negatives: {identity}')
        queries, documents = family_texts(family)
        if any(content_key(text) in INVALID_TEXT for text in queries + documents):
            raise ValueError(f'Invalid source text: {identity}')
        if len({content_key(text) for text in documents}) != 11:
            raise ValueError(f'Duplicate documents within source family: {identity}')
        for kind, texts in (('query', queries), ('document', documents)):
            for text in texts:
                previous = owners[kind].setdefault(content_key(text), (identity, side))
                if previous[1] != side:
                    raise ValueError(f'Cross-split {kind} overlap: {previous[0]}/{identity}')
                if previous[0] != identity:
                    raise ValueError(f'Shared {kind} across source families: {previous[0]}/{identity}')
    return {side: sum(family['split'] == side for family in families) for side in SPLITS} if require_splits else {}


def allocate_domains(capacities, target, weights):
    total = sum(weights.values())
    allocation = {domain: min(capacities[domain], target * weights[domain] // total)
                  for domain in sorted(capacities)}
    while sum(allocation.values()) < target:
        eligible = [domain for domain in allocation if allocation[domain] < capacities[domain]]
        domain = max(eligible, key=lambda item: (target * weights[item] / total - allocation[item], item))
        allocation[domain] += 1
    return allocation


def split_families(families, seed=42):
    validate_families(families, require_splits=False)
    by_domain = defaultdict(list)
    for family in families:
        by_domain[family['domain']].append(dict(family))
    weights = {domain: len(rows) for domain, rows in by_domain.items()}
    capacity = dict(weights)
    held_out = round(len(families) * 0.2)
    allocation = {}
    for side in ('validation', 'test'):
        allocation[side] = allocate_domains(capacity, held_out, weights)
        capacity = {domain: capacity[domain] - allocation[side][domain] for domain in capacity}
    allocation['train'] = capacity
    result = []
    for domain, rows in sorted(by_domain.items()):
        rows.sort(key=lambda row: row['family_id'])
        seeded_random(seed, 'split', domain).shuffle(rows)
        start = 0
        for side in SPLITS:
            end = start + allocation[side][domain]
            result.extend(dict(row, split=side) for row in rows[start:end])
            start = end
    validate_families(result)
    return sorted(result, key=lambda row: row['family_id'])


def hard_indices(family_id, seed, epoch):
    if epoch < 0:
        raise ValueError('Epoch must be nonnegative')
    indices = list(range(10))
    seeded_random(seed, 'hard-negatives', family_id).shuffle(indices)
    return [indices[(HARD_NEGATIVES * epoch + offset) % 10] for offset in range(HARD_NEGATIVES)]


def batch_plan(families, seed=42, epoch=0):
    validate_families(families)
    if len({row['split'] for row in families}) != 1:
        raise ValueError('Build a batch plan for one split at a time')
    if epoch < 0:
        raise ValueError('Epoch must be nonnegative')
    rng = seeded_random(seed, 'batches', families[0]['split'], epoch)
    by_domain = defaultdict(list)
    for family in sorted(families, key=lambda row: row['family_id']):
        by_domain[family['domain']].append(family['family_id'])
    pairs = {}
    for domain, identities in sorted(by_domain.items()):
        if len(identities) < 2:
            raise ValueError(f'Need at least two families per domain: {domain}')
        rng.shuffle(identities)
        padded = list(identities)
        if len(padded) % 2:
            padded.append(rng.choice(padded[:-1]))
        pairs[domain] = [padded[index:index + 2] for index in range(0, len(padded), 2)]
    if sum(len(items) for items in pairs.values()) % 2:
        domain = min(pairs, key=lambda item: (len(pairs[item]), item))
        pairs[domain].append(rng.sample(by_domain[domain], 2))
    pair_count = sum(len(items) for items in pairs.values())
    if max(len(items) for items in pairs.values()) > pair_count // 2:
        raise ValueError('One domain has too many families for two-domain batches')
    queue = [(-len(items), rng.random(), domain) for domain, items in sorted(pairs.items())]
    heapq.heapify(queue)
    plan = []
    while queue:
        if len(queue) < 2:
            raise ValueError('Cannot complete a two-domain batch')
        selected = [heapq.heappop(queue), heapq.heappop(queue)]
        identities = []
        for remaining, _, domain in selected:
            identities.extend(pairs[domain].pop())
            if remaining < -1:
                heapq.heappush(queue, (remaining + 1, rng.random(), domain))
        plan.append({'family_ids': identities,
                     'hard_negative_indices': [hard_indices(identity, seed, epoch) for identity in identities]})
    seen = set()
    for batch in plan:
        batch['query_is_padding'] = [identity in seen for identity in batch['family_ids']]
        seen.update(batch['family_ids'])
    return plan


def materialize_batch(plan, families_by_id, query_style='natural'):
    query_column = QUERY_COLUMNS[query_style]
    selected = [families_by_id[identity] for identity in plan['family_ids']]
    if len(selected) != 4 or len(set(plan['family_ids'])) != 4:
        raise ValueError('A batch needs four distinct source families')
    if sorted(Counter(row['domain'] for row in selected).values()) != [2, 2]:
        raise ValueError('A batch needs two families from each of two domains')
    if len({row['split'] for row in selected}) != 1:
        raise ValueError('Batch mixes splits')
    if len(plan['hard_negative_indices']) != 4:
        raise ValueError('A batch needs four hard-negative selections')
    documents, document_ids, document_domains, document_families = [], [], [], []
    own_distances = []
    for family, indices in zip(selected, plan['hard_negative_indices']):
        if len(indices) != HARD_NEGATIVES or len(set(indices)) != HARD_NEGATIVES or any(
                index not in range(10) for index in indices):
            raise ValueError('Select seven distinct hard negatives from ten')
        documents.extend([family['positive_example'], *[family['hard_negatives'][index] for index in indices]])
        document_ids.extend([family['positive_id'], *[family['hard_negative_ids'][index] for index in indices]])
        document_domains.extend([family['domain']] * 8)
        document_families.extend([family['family_id']] * 8)
        own_distances.append([0, *[family['hard_distances'][index] for index in indices]])
    if len({content_key(text) for text in documents}) != 32:
        raise ValueError('Batch contains duplicate document content')
    distances = []
    for query_index in range(4):
        row = [None] * 32
        row[query_index * 8:(query_index + 1) * 8] = own_distances[query_index]
        distances.append(row)
    return {'queries': [family[query_column] for family in selected],
            'family_ids': list(plan['family_ids']), 'domains': [family['domain'] for family in selected],
            'documents': documents, 'document_ids': document_ids,
            'document_family_ids': document_families, 'document_domains': document_domains,
            'positive_indices': [0, 8, 16, 24], 'query_distances': distances,
            'query_is_padding': list(plan['query_is_padding']),
            'same_domain': [[family['domain'] == domain for domain in document_domains] for family in selected],
            'split': selected[0]['split']}


def iter_batches(dataset_path, split='train', epoch=0, query_style='natural'):
    """Yield whole batches; use batch_size=None with a downstream DataLoader.

    Each yielded batch has four queries and 32 documents, yielding a 4 x 32 score
    matrix. Distances for other families remain None; they are assumed retrieval
    negatives, not measured violations. Do not feed this to the triplet trainer.
    """
    import json
    from pathlib import Path
    from datasets import load_from_disk

    if split not in SPLITS:
        raise ValueError(f'Unknown split: {split}')
    if split != 'train' and epoch != 0:
        raise ValueError('Validation and test batches use fixed epoch-zero selections')
    root = Path(dataset_path)
    report = json.loads((root / 'report.json').read_text())
    families = load_from_disk(str(root / 'families')).to_list()
    validate_families(families)
    selected = [family for family in families if family['split'] == split]
    lookup = {family['family_id']: family for family in selected}
    for plan in batch_plan(selected, report['seed'], epoch):
        yield materialize_batch(plan, lookup, query_style)
