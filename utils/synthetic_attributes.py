"""Generate literal attribute documents and their matching conjunctive queries."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np


ATTRIBUTES = (
    'red', 'large', 'warm', 'rough', 'shiny', 'fragrant', 'sweet', 'magnetic',
    'transparent', 'heavy', 'round', 'loud', 'elastic', 'sticky', 'wet', 'hollow',
    'edible', 'fragile', 'striped', 'expensive',
)
SPLITS = ('train', 'validation', 'test')
STATES = (-1, 0, 1)


def distance_matrix(query_states, document_states):
    queries = np.asarray(query_states, dtype=np.int16)
    documents = np.asarray(document_states, dtype=np.int16)
    if queries.ndim != 2 or documents.ndim != 2:
        raise ValueError('Expected two state matrices')
    if queries.shape[1] != len(ATTRIBUTES) or documents.shape[1] != len(ATTRIBUTES):
        raise ValueError('Unexpected number of attributes')
    if not np.isin(queries, STATES).all() or not np.isin(documents, STATES).all():
        raise ValueError('Unexpected attribute state')
    present = (documents == 1).astype(np.int16)
    return ((queries == 1).astype(np.int16) @ (1 - present).T
            + (queries == -1).astype(np.int16) @ present.T).astype(np.uint8)


def render(states, rng):
    clauses = [f'is {attribute}' if state == 1 else f'is not {attribute}'
               for attribute, state in zip(ATTRIBUTES, states) if state != 0]
    if not clauses:
        raise ValueError('A query must have at least one condition')
    rng.shuffle(clauses)
    document = 'Thing: ' + '; '.join(clauses) + '.'
    rng.shuffle(clauses)
    query = "I'm looking for a thing that " + ', '.join(clauses) + '.'
    return document, query


def generate(count, seed):
    if count < 5 or count > 2 ** len(ATTRIBUTES):
        raise ValueError('Count must be between 5 and the number of binary signatures')
    state_rng = random.Random(seed)
    text_rng = random.Random(seed + 1)
    split_rng = random.Random(seed + 2)
    seen, rows = set(), []
    rejected = Counter()
    while len(rows) < count:
        states = [state_rng.choice(STATES) for _ in ATTRIBUTES]
        if all(state == 0 for state in states):
            rejected['empty_query'] += 1
            continue
        signature = ''.join('1' if state == 1 else '0' for state in states)
        if signature in seen:
            rejected['duplicate_binary_signature'] += 1
            continue
        seen.add(signature)
        document, query = render(states, text_rng)
        rows.append({'id': f'thing-{len(rows):05d}', 'document': document, 'query': query,
                     'states': states, 'binary_signature': signature})
    split_rng.shuffle(rows)
    boundaries = (int(count * .6), int(count * .8))
    for index, row in enumerate(rows):
        row['split'] = SPLITS[0 if index < boundaries[0] else 1 if index < boundaries[1] else 2]
    return rows, dict(rejected)


def validate(rows):
    if len({row['binary_signature'] for row in rows}) != len(rows):
        raise ValueError('Repeated effective attribute assignment')
    for field in ('id', 'document', 'query'):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f'Repeated {field}')
    for row in rows:
        if row['split'] not in SPLITS:
            raise ValueError('Unexpected split')
        states = row['states']
        expected = ''.join('1' if state == 1 else '0' for state in states)
        if expected != row['binary_signature']:
            raise ValueError('Stored binary signature disagrees with states')
        if distance_matrix([states], [states])[0, 0] != 0:
            raise ValueError('Source document does not satisfy its own query')


def build(output, count, seed):
    if output.exists():
        raise FileExistsError(output)
    rows, rejected = generate(count, seed)
    validate(rows)
    preview = random.Random(seed + 3).sample(rows, 3)
    report = {
        'protocol': 'synthetic-literal-attributes-v1', 'seed': seed, 'count': count,
        'attributes': list(ATTRIBUTES),
        'states': {'positive': 1, 'explicit_negative': -1, 'unmentioned': 0},
        'sampling': 'Independent uniform ternary draws; reject repeated binary signatures and empty queries.',
        'rejected': rejected,
        'split_counts': dict(Counter(row['split'] for row in rows)),
        'state_counts': {attribute: dict(Counter(str(row['states'][index]) for row in rows))
                         for index, attribute in enumerate(ATTRIBUTES)},
        'distance': 'Count unmet positive and negative query conditions; unmentioned document attributes are absent.',
        'relevance': 'Every document at distance zero is relevant, including documents other than the source.',
        'query_conditions': 'All explicitly positive and negative source attributes; omit unmentioned attributes.',
        'probe_targets': ['binary_present_absent', 'ternary_positive_negative_unmentioned'],
        'checks': {'unique_binary_signatures': True, 'unique_document_text': True,
                   'unique_query_text': True, 'all_source_distances_zero': True},
        'preview_ids': [row['id'] for row in preview],
    }
    output.mkdir(parents=True)
    for split in SPLITS:
        path = output / f'{split}.jsonl'
        with path.open('w') as handle:
            for row in rows:
                if row['split'] == split:
                    handle.write(json.dumps(row) + '\n')
    report['sha256'] = {f'{split}.jsonl': hashlib.sha256((output / f'{split}.jsonl').read_bytes()).hexdigest()
                        for split in SPLITS}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'preview.json').write_text(json.dumps(preview, indent=2) + '\n')
    print(json.dumps({'output': str(output.resolve()), 'report': report, 'preview': preview}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=10_000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    build(args.output, args.count, args.seed)


if __name__ == '__main__':
    main()
