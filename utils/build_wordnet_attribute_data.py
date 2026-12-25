"""Build sparse synonym retrieval data with separate attribute and lexical holdouts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from utils.wordnet_attribute_splits import PARTITIONS, eligible_groups, split_inventory, signature_split


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distances(query_states, document_states):
    queries = np.asarray(query_states, dtype=np.int16)
    documents = np.asarray(document_states, dtype=np.int16)
    if queries.ndim != 2 or documents.ndim != 2 or queries.shape[1] != documents.shape[1]:
        raise ValueError('Expected compatible attribute-state matrices')
    if not np.isin(queries, (-1, 0, 1)).all() or not np.isin(documents, (-1, 0, 1)).all():
        raise ValueError('Unknown attribute state')
    present = (documents == 1).astype(np.int16)
    return ((queries == 1).astype(np.int16) @ (1 - present).T
            + (queries == -1).astype(np.int16) @ present.T).astype(np.uint16)


def make_row(indices, positive_count, groups, partition, condition, rng):
    positives, negatives = sorted(indices[:positive_count]), sorted(indices[positive_count:])
    states = [0] * len(groups)
    query_clauses, document_clauses, facts, used = [], [], [], set()
    for index in sorted(indices, key=lambda item: len(groups[item]['document_expressions'][partition])):
        group = groups[index]
        pool = (group['document_expressions'][partition] if condition != 'unseen_attributes'
                else [word for role in PARTITIONS for word in group['document_expressions'][role]])
        available = [word for word in pool if group['expression_families'][word] not in used]
        if not available:
            return None
        expression = rng.choice(available)
        used.add(group['expression_families'][expression])
        state = 1 if index in positives else -1
        states[index] = state
        prefix = 'is ' if state == 1 else 'is not '
        query_clauses.append(prefix + group['query_expression'])
        document_clauses.append(prefix + expression)
        facts.append({'attribute_index': index, 'synset': group['synset'], 'state': state,
                      'query_expression': group['query_expression'], 'document_expression': expression})
    rng.shuffle(query_clauses)
    rng.shuffle(document_clauses)
    return {'split': partition, 'condition': condition,
            'query': "I'm looking for a thing that " + ', '.join(query_clauses) + '.',
            'document': 'Thing: ' + '; '.join(document_clauses) + '.',
            'positive_attributes': positives, 'negated_attributes': negatives,
            'states': states, 'facts': sorted(facts, key=lambda item: item['attribute_index'])}


def generate(groups, seed, count=10000):
    if count != 10000:
        raise ValueError('This reviewed protocol uses 10000 documents')
    rng = random.Random(seed)
    specifications = (('train', 'familiar_attributes', 6000),
                      ('validation', 'unseen_synonyms', 1000),
                      ('validation', 'unseen_attributes', 1000),
                      ('test', 'unseen_synonyms', 1000),
                      ('test', 'unseen_attributes', 1000))
    rows, observed, observed_documents, rejected = [], set(), set(), Counter()
    for partition, condition, size in specifications:
        attribute_partition = partition if condition == 'unseen_attributes' else 'train'
        allowed = [group['attribute_index'] for group in groups if group['attribute_partition'] == attribute_partition]
        if len(allowed) < 10:
            raise ValueError('Insufficient attributes for the requested maximum clause counts')
        accepted = 0
        attempts = 0
        while accepted < size:
            attempts += 1
            if attempts > size * 1000:
                raise ValueError('Cannot generate enough distinct examples under the requested constraints')
            positive_count, negative_count = rng.randint(1, 5), rng.randint(0, 5)
            indices = rng.sample(allowed, positive_count + negative_count)
            positive_key = tuple(sorted(indices[:positive_count]))
            if condition != 'unseen_attributes' and signature_split(positive_key, seed) != partition:
                rejected['present_vector_assigned_to_another_split'] += 1
                continue
            key = (positive_key, tuple(sorted(indices[positive_count:])))
            if key in observed:
                rejected['repeated_ternary_assignment'] += 1
                continue
            row = make_row(indices, positive_count, groups, partition, condition, rng)
            if row is None:
                rejected['repeated_document_expression_family'] += 1
                continue
            document_key = tuple(sorted((fact['state'], fact['document_expression']) for fact in row['facts']))
            if document_key in observed_documents:
                rejected['repeated_document_modulo_clause_order'] += 1
                continue
            observed.add(key)
            observed_documents.add(document_key)
            row['id'] = f'wordnet-thing-{len(rows):05d}'
            row['equivalence_group'] = ','.join(map(str, positive_key))
            rows.append(row)
            accepted += 1
    return rows, dict(rejected)


def audit(groups, rows):
    query_families = {group['expression_families'][group['query_expression']] for group in groups}
    role_families = {partition: {group['expression_families'][word] for group in groups
                                for word in group['document_expressions'][partition]} for partition in PARTITIONS}
    for partition in PARTITIONS:
        if query_families & role_families[partition]:
            raise ValueError('A query expression family appears in document vocabulary')
        for other in PARTITIONS:
            if partition != other and role_families[partition] & role_families[other]:
                raise ValueError('Synonym spelling families cross vocabulary partitions')
    owners = {}
    ternary = set()
    normalized_queries, normalized_documents = set(), set()
    for row in rows:
        positives, negatives = row['positive_attributes'], row['negated_attributes']
        if not 1 <= len(positives) <= 5 or not 0 <= len(negatives) <= 5 or set(positives) & set(negatives):
            raise ValueError('Invalid clause counts')
        signature = tuple(positives)
        if signature in owners and owners[signature] != row['split']:
            raise ValueError('Equivalent truth assignments cross document splits')
        owners[signature] = row['split']
        key = (signature, tuple(negatives))
        if key in ternary:
            raise ValueError('Repeated ternary assignment')
        ternary.add(key)
        canonical_query = tuple(sorted((fact['state'], fact['query_expression']) for fact in row['facts']))
        canonical_document = tuple(sorted((fact['state'], fact['document_expression']) for fact in row['facts']))
        if canonical_query in normalized_queries or canonical_document in normalized_documents:
            raise ValueError('Repeated query or document modulo clause order')
        normalized_queries.add(canonical_query)
        normalized_documents.add(canonical_document)
        required_attribute_partition = row['split'] if row['condition'] == 'unseen_attributes' else 'train'
        for fact in row['facts']:
            index = fact['attribute_index']
            group = groups[index]
            if group['attribute_partition'] != required_attribute_partition:
                raise ValueError('Held-out attribute appears in the wrong condition')
            allowed = (group['document_expressions'][row['split']] if row['condition'] != 'unseen_attributes'
                       else [word for role in PARTITIONS for word in group['document_expressions'][role]])
            if fact['document_expression'] not in allowed or fact['query_expression'] != group['query_expression']:
                raise ValueError('Held-out expression appears in the wrong condition')
            if row['states'][index] != fact['state'] or fact['state'] != (1 if index in positives else -1):
                raise ValueError('Natural-language fact does not match stored state')
        if distances([row['states']], [row['states']])[0, 0] != 0:
            raise ValueError('Positive document does not match query')
    return {'unique_present_vectors': len(owners), 'unique_ternary_assignments': len(ternary),
            'equivalent_vectors_disjoint_across_splits': True,
            'normalized_queries_and_documents_unique': True,
            'query_and_document_expression_families_disjoint': True,
            'synonym_expression_families_disjoint_across_roles': True,
            'all_positive_distances_zero': True}


def previews(groups, rows, seed):
    rng = random.Random(seed)
    settings = (('train', 'familiar_attributes'), ('test', 'unseen_synonyms'), ('test', 'unseen_attributes'))
    examples = []
    for partition, condition in settings:
        query = rng.choice([row for row in rows if row['split'] == partition and row['condition'] == condition])
        corpus = [row for row in rows if row['split'] == partition]
        values = distances([query['states']], [row['states'] for row in corpus])[0]
        candidates = list(range(len(corpus)))
        rng.shuffle(candidates)
        ranked = sorted((index for index in candidates if values[index] > 0), key=lambda index: int(values[index]))
        negatives = []
        for index in ranked[:2]:
            candidate = corpus[index]
            violations = [{'synset': fact['synset'], 'attribute': fact['query_expression'],
                           'required_state': fact['state'], 'candidate_state': candidate['states'][fact['attribute_index']]}
                          for fact in query['facts']
                          if (fact['state'] == 1 and candidate['states'][fact['attribute_index']] != 1)
                          or (fact['state'] == -1 and candidate['states'][fact['attribute_index']] == 1)]
            if len(violations) != int(values[index]):
                raise ValueError('Hard-negative explanation disagrees with computed distance')
            negatives.append({'id': candidate['id'], 'document': candidate['document'],
                              'distance': int(values[index]), 'violations': violations})
        examples.append({'id': query['id'], 'split': partition, 'condition': condition,
                         'query': query['query'], 'positive': query['document'], 'facts': query['facts'],
                         'hard_negatives': negatives})
    return examples


def markdown_preview(examples):
    lines = ['# Three seeded examples, one per generalization condition', '']
    for number, example in enumerate(examples, 1):
        lines.extend([f'## {number}. {example["condition"]}: {example["id"]}', '',
                      '**Query:** ' + example['query'], '', '**Positive, distance 0:** ' + example['positive'], ''])
        for negative in example['hard_negatives']:
            lines.extend([f'**Hard negative, distance {negative["distance"]}:** ' + negative['document'], '',
                          '**Unmet conditions:** ' + ', '.join(('not ' if fact['required_state'] == -1 else '') + fact['attribute']
                                                              for fact in negative['violations']), ''])
    return '\n'.join(lines) + '\n'


def build(inventory_path, output, seed):
    if output.exists():
        raise FileExistsError(output)
    inventory = json.loads(inventory_path.read_text())
    selected, excluded = eligible_groups(inventory['groups'])
    groups = split_inventory(dict(inventory, groups=selected), seed)
    print(json.dumps({'phase': 'vocabulary_split', 'groups': len(groups)}), flush=True)
    rows, rejected = generate(groups, seed)
    checks = audit(groups, rows)
    examples = previews(groups, rows, seed + 2)
    output.mkdir(parents=True)
    for partition in PARTITIONS:
        with (output / f'{partition}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == partition:
                    handle.write(json.dumps(row) + '\n')
    (output / 'attributes.json').write_text(json.dumps(groups, indent=2) + '\n')
    (output / 'preview.json').write_text(json.dumps(examples, indent=2) + '\n')
    (output / 'preview.md').write_text(markdown_preview(examples))
    by_condition = Counter((row['split'], row['condition']) for row in rows)
    report = {
        'protocol': 'wordnet-sparse-attribute-synonym-holdouts-v1', 'seed': seed, 'count': len(rows),
        'wordnet_version': inventory['wordnet_version'], 'inventory': str(inventory_path.resolve()),
        'inventory_sha256': digest(inventory_path), 'attribute_count': len(groups),
        'excluded_groups': excluded,
        'attribute_partitions': dict(Counter(group['attribute_partition'] for group in groups)),
        'document_partitions': dict(Counter(row['split'] for row in rows)),
        'conditions': {f'{partition}/{condition}': count for (partition, condition), count in by_condition.items()},
        'clause_sampling': 'Uniform proposals: 1..5 positive and 0..5 negated; distinct attributes; reject repeated ternary assignments, wrong semantic-group split, and duplicate expression families.',
        'positive_count_histogram': dict(Counter(len(row['positive_attributes']) for row in rows)),
        'negative_count_histogram': dict(Counter(len(row['negated_attributes']) for row in rows)),
        'rejected_proposals': rejected,
        'equivalence': 'Same present-attribute vector may have different explicit negations; all such descriptions remain in one split.',
        'distance': 'Unmet positive conditions plus violated negative conditions; omission is absence; every distance-zero candidate is relevant.',
        'vocabulary': 'One exclusive query expression family per attribute; remaining spelling families assigned globally to train/validation/test near 60/20/20, with nonempty pools.',
        'new_attribute_condition': 'All non-query expressions allowed for that split-exclusive attribute; synonym holdout roles apply to familiar-attribute conditions.',
        'spelling_rules': 'Ignore case, spaces and hyphens; group listed US/UK spelling replacements and any expression containing another vocabulary expression as a complete word or phrase. Other morphological relatives and tokenizer subwords are not held out.',
        'source_attribution': 'Princeton WordNet 3.0: https://wordnet.princeton.edu/',
        'attribute_selection': 'Lexically connected senses stay together; large connected components constrain which attributes can be held out.',
        'limitations': ['Raw adjective synsets include rare words, slang, idioms and intensity variation.',
                        'Polysemy and semantic overlap are retained; labels reflect the selected WordNet sense.',
                        'Fine-tuning holdouts do not imply absence from GTE pretraining.',
                        'This is retrieval data; held-out-attribute probes require a separate labeled probe corpus.'],
        'checks': checks,
        'sha256': {f'{partition}.jsonl': digest(output / f'{partition}.jsonl') for partition in PARTITIONS},
        'code_sha256': {path.name: digest(path) for path in (Path(__file__), Path(__file__).with_name('wordnet_attribute_splits.py'))},
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(output.resolve()), 'counts': report['document_partitions'], 'checks': checks}), flush=True)
    print(markdown_preview(examples), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=48)
    args = parser.parse_args()
    build(args.inventory, args.output, args.seed)


if __name__ == '__main__':
    main()
