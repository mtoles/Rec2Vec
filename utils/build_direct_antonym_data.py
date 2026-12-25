"""Generate an antonym benchmark from direct, dimension-matched WordNet pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from zipfile import ZipFile

import nltk
from nltk.corpus import wordnet

from utils.build_wordnet_attribute_data import distances, digest, markdown_preview
from utils.synthetic_attribute_protocol import write
from utils.wordnet_attribute_splits import PARTITIONS, signature_split
from utils.wordnet_direct_inventory import inventory


def generate(groups, seed):
    rng = random.Random(seed)
    rows, seen_documents, seen_queries, seen_document_text, seen_query_text, rejected = [], set(), set(), set(), set(), Counter()
    settings = (('train', 'familiar_attributes', 6000), ('validation', 'seen_attributes', 1000),
                ('validation', 'unseen_attributes', 1000), ('test', 'seen_attributes', 1000),
                ('test', 'unseen_attributes', 1000))
    for split, condition, count in settings:
        partition = split if condition == 'unseen_attributes' else 'train'
        allowed = [group['attribute_index'] for group in groups if group['attribute_partition'] == partition]
        accepted = 0
        attempts = 0
        while accepted < count:
            attempts += 1
            if attempts > count * 1000:
                raise ValueError('Insufficient examples under semantic split constraints')
            positive_count, negative_count = rng.randint(1, 5), rng.randint(0, 5)
            chosen = rng.sample(allowed, positive_count + negative_count)
            positives, negatives = sorted(chosen[:positive_count]), sorted(chosen[positive_count:])
            if condition != 'unseen_attributes' and signature_split(positives, seed) != split:
                rejected['document_semantic_vector_owned_by_another_split'] += 1
                continue
            document_key = (tuple(positives), tuple(negatives))
            if document_key in seen_documents:
                rejected['repeated_document_assignment'] += 1
                continue
            query_positive = sorted(rng.sample(positives, rng.randint(1, len(positives))))
            query_negative = sorted(rng.sample([index for index in allowed if index not in positives], rng.randint(0, 5)))
            query_key = (tuple(query_positive), tuple(query_negative))
            if query_key in seen_queries:
                rejected['repeated_query_conjunction'] += 1
                continue
            document_states, query_states = [0] * len(groups), [0] * len(groups)
            facts, query_facts, clauses, query_clauses = [], [], [], []
            for index in positives + negatives:
                group = groups[index]
                state = 1 if index in positives else -1
                expression = group['query_expression'] if state == 1 else group['negative_expression']
                document_states[index] = state
                clauses.append('is ' + expression)
                facts.append({'attribute_index': index, 'state': state, 'document_expression': expression,
                              'dimension': group['dimension'], 'attribute_synset': group['attribute_synset'],
                              'value_synset': group['positive_synset'] if state == 1 else group['negative_synset'],
                              'realization': 'positive' if state == 1 else 'direct_antonym'})
            for index in query_positive + query_negative:
                group = groups[index]
                state = 1 if index in query_positive else -1
                query_states[index] = state
                query_clauses.append(('is ' if state == 1 else 'is not ') + group['query_expression'])
                basis = 'positive' if document_states[index] == 1 else 'direct_antonym' if document_states[index] == -1 else 'unmentioned'
                query_facts.append({'attribute_index': index, 'state': state, 'query_expression': group['query_expression'],
                                    'basis': basis, 'source_document_state': document_states[index]})
            document_text_key, query_text_key = tuple(sorted(clauses)), tuple(sorted(query_clauses))
            if document_text_key in seen_document_text or query_text_key in seen_query_text:
                rejected['repeated_rendered_document_or_query'] += 1
                continue
            seen_document_text.add(document_text_key)
            seen_query_text.add(query_text_key)
            rng.shuffle(clauses)
            rng.shuffle(query_clauses)
            rows.append({'id': f'direct-antonym-{len(rows):05d}', 'split': split, 'condition': condition,
                         'query': "I'm looking for a thing that " + ', '.join(query_clauses) + '.',
                         'document': 'Thing: ' + '; '.join(clauses) + '.',
                         'document_states': document_states, 'query_states': query_states,
                         'document_positive_attributes': positives, 'document_negated_attributes': negatives,
                         'query_positive_attributes': query_positive, 'query_negated_attributes': query_negative,
                         'document_facts': sorted(facts, key=lambda fact: fact['attribute_index']),
                         'query_facts': sorted(query_facts, key=lambda fact: fact['attribute_index'])})
            seen_documents.add(document_key)
            seen_queries.add(query_key)
            accepted += 1
    return rows, dict(rejected)


def audit(groups, rows, require_distinct_labels=True):
    truth_owners, documents, queries = {}, set(), set()
    document_text, query_text = set(), set()
    values = [group[key].casefold() for group in groups for key in ('query_expression', 'negative_expression')]
    if require_distinct_labels and len(set(values)) != len(values):
        raise ValueError('Different dimension-values have identical surface labels')
    for row in rows:
        positives, negatives = row['document_positive_attributes'], row['document_negated_attributes']
        if not 1 <= len(positives) <= 5 or not 0 <= len(negatives) <= 5 or set(positives) & set(negatives):
            raise ValueError('Invalid document dimensions')
        signature = tuple(positives)
        if signature in truth_owners and truth_owners[signature] != row['split']:
            raise ValueError('Equivalent present vectors cross splits')
        truth_owners[signature] = row['split']
        document_key = (signature, tuple(negatives))
        query_key = (tuple(row['query_positive_attributes']), tuple(row['query_negated_attributes']))
        if document_key in documents or query_key in queries:
            raise ValueError('Repeated document assignment or query conjunction')
        documents.add(document_key)
        queries.add(query_key)
        rendered_document = tuple(sorted(row['document'].removeprefix('Thing: ').removesuffix('.').casefold().split('; ')))
        rendered_query = tuple(sorted(row['query'].removeprefix("I'm looking for a thing that ").removesuffix('.').casefold().split(', ')))
        if rendered_document in document_text or rendered_query in query_text:
            raise ValueError('Rendered text repeats modulo clause order')
        document_text.add(rendered_document)
        query_text.add(rendered_query)
        required = row['split'] if row['condition'] == 'unseen_attributes' else 'train'
        for index in positives + negatives + row['query_positive_attributes'] + row['query_negated_attributes']:
            if groups[index]['attribute_partition'] != required:
                raise ValueError('Incorrect held-out attribute')
        if not set(row['query_positive_attributes']) <= set(positives) or set(row['query_negated_attributes']) & set(positives):
            raise ValueError('Source document violates its query')
        if distances([row['query_states']], [row['document_states']])[0, 0] != 0:
            raise ValueError('Source positive has nonzero distance')
        if len({fact['attribute_index'] for fact in row['document_facts']}) != len(row['document_facts']):
            raise ValueError('A dimension receives multiple values')
    checks = {'document_and_query_assignments_unique': True, 'document_truth_vectors_disjoint_across_splits': True,
            'attribute_partitions_respected': True, 'one_value_per_dimension_per_document': True,
            'all_source_positive_distances_zero': True, 'unique_present_vectors': len(truth_owners),
            'rendered_queries_and_documents_unique': True}
    if require_distinct_labels:
        checks['dimension_value_labels_unique'] = True
    return checks


def preview(groups, rows, seed, nonprefix=False):
    rng = random.Random(seed)
    examples = []
    for split in PARTITIONS:
        pool = [row for row in rows if row['split'] == split
                and any(not nonprefix or not groups[index]['morphological_opposition']
                        for index in set(row['query_negated_attributes']) & set(row['document_negated_attributes']))]
        source = rng.choice(pool)
        corpus = [row for row in rows if row['split'] == split]
        values = distances([source['query_states']], [row['document_states'] for row in corpus])[0]
        order = list(range(len(corpus)))
        rng.shuffle(order)
        ranked = sorted((index for index in order if values[index] > 0), key=lambda index: int(values[index]))
        negatives = []
        for index in ranked[:2]:
            row = corpus[index]
            violations = [{'attribute': fact['query_expression'], 'required_state': fact['state']}
                          for fact in source['query_facts']
                          if (fact['state'] == 1 and row['document_states'][fact['attribute_index']] != 1)
                          or (fact['state'] == -1 and row['document_states'][fact['attribute_index']] == 1)]
            if len(violations) != values[index]:
                raise ValueError('Incorrect preview distance')
            negatives.append({'id': row['id'], 'document': row['document'], 'distance': int(values[index]), 'violations': violations})
        support = [{'query': 'not ' + groups[index]['query_expression'], 'document': groups[index]['negative_expression']}
                   for index in sorted(set(source['query_negated_attributes']) & set(source['document_negated_attributes']))]
        examples.append({'id': source['id'], 'split': split, 'condition': source['condition'], 'query': source['query'],
                         'positive': source['document'], 'antonym_support': support, 'hard_negatives': negatives})
    return examples


def build(output, corpus, seed, dimension_labels=False):
    if output.exists():
        raise FileExistsError(output)
    nltk.data.path.insert(0, str(corpus))
    groups, selection = inventory(wordnet, seed)
    if not dimension_labels:
        for group in groups:
            group['query_expression'] = group['positive_word']
            group['negative_expression'] = group['negative_word']
    print(json.dumps({'phase': 'inventory', 'retained_dimensions': len(groups)}), flush=True)
    rows, rejected = generate(groups, seed)
    checks = audit(groups, rows, require_distinct_labels=dimension_labels)
    examples = preview(groups, rows, seed + 1)
    lexical_examples = preview(groups, rows, seed + 3, nonprefix=True)
    occurrences = []
    for row in rows:
        for fact in row['document_facts']:
            if fact['state'] == -1:
                group = groups[fact['attribute_index']]
                occurrences.append(dict(fact, document_id=row['id'], split=row['split'], query=row['query'],
                                        document=row['document'], positive_word=group['positive_word'],
                                        opposite_word=group['negative_word'], positive_meaning=group['positive_meaning'],
                                        opposite_meaning=group['negative_meaning'], dimension_meaning=group['dimension_meaning']))
    sample = random.Random(seed + 2).sample(occurrences, 100)
    for index, item in enumerate(sample):
        item['audit_id'] = index
    output.mkdir(parents=True)
    for split in PARTITIONS:
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == split:
                    handle.write(json.dumps(row) + '\n')
    write(output / 'attributes.json', groups)
    write(output / 'inventory_selection.json', selection)
    write(output / 'preview.json', examples)
    write(output / 'lexical_preview.json', lexical_examples)
    write(output / 'audit_sample.json', sample)
    (output / 'preview.md').write_text(markdown_preview(examples))
    (output / 'lexical_preview.md').write_text(markdown_preview(lexical_examples))
    with ZipFile(corpus / 'corpora/wordnet.zip') as archive:
        (output / 'WORDNET_LICENSE.txt').write_bytes(archive.read('wordnet/LICENSE'))
    report = {'protocol': 'wordnet-direct-shared-attribute-antonyms-v1', 'seed': seed,
              'wordnet_version': wordnet.get_version(), 'document_count': len(rows), 'attribute_count': len(groups),
              'raw_direct_shared_attribute_pairs': selection['raw_direct_shared_attribute_pairs'],
              'raw_attribute_nouns': selection['raw_attribute_nouns'],
              'excluded_duplicate_dimension_pairs': selection['excluded_duplicate_dimension_pairs'],
              'renamed_dimension_labels': [{'attribute_synset': group['attribute_synset'],
                                            'old': group['original_dimension_label'], 'new': group['dimension']}
                                           for group in groups if 'original_dimension_label' in group],
              'attribute_partitions': dict(Counter(group['attribute_partition'] for group in groups)),
              'document_partitions': dict(Counter(row['split'] for row in rows)),
              'morphological_opposition_dimensions': sum(group['morphological_opposition'] for group in groups),
              'lexical_opposition_dimensions': sum(not group['morphological_opposition'] for group in groups),
              'opposition_count_note': 'The morphological flag detects simple negative prefixes only. Other oppositions may share stems or use suffixes.',
              'antonym_clauses': len(occurrences),
              'documents_with_antonyms': sum(bool(row['document_negated_attributes']) for row in rows),
              'queries_with_explicit_antonym_support': sum(bool(set(row['query_negated_attributes']) & set(row['document_negated_attributes'])) for row in rows),
              'conditions': dict(Counter(f'{row["split"]}/{row["condition"]}' for row in rows)),
              'selection': 'One direct linked lemma pair per shared attribute noun; prefer frequently attested senses, exclude attributive-only words, merge duplicate selected oppositions. No satellite expansion.',
              'text': ('Dimension labels included in text.' if dimension_labels else 'Plain adjective text; dimension labels and WordNet senses retained only in metadata.'),
              'dimension_labels_in_text': dimension_labels,
              'scope': 'Same entity, time, reference and criterion per dimension. Intermediate values are allowed by not-A but are not lexicalized here.',
              'distance': 'Failed query-positive and query-negative conditions; omission still treated as absence of the primary adjective.',
              'holdouts': '60/20/20 dimensions and documents, with shared word families grouped. No synonym-vocabulary holdout; familiar dimensions reuse their head vocabulary.',
              'sampling': 'One to five positive dimensions, zero to five opposite dimensions. Queries request a nonempty subset of primary values and zero to five compatible negatives.',
              'rejected_proposals': rejected, 'checks': checks,
              'audit': {'sample_size': 100, 'sample_unit': 'Uniform actual antonym-clause occurrences', 'seed': seed + 2, 'status': 'Pending semantic review'},
              'sha256': {f'{split}.jsonl': digest(output / f'{split}.jsonl') for split in PARTITIONS},
              'code_sha256': {Path(__file__).name: digest(__file__), 'wordnet_direct_inventory.py': digest(Path(__file__).with_name('wordnet_direct_inventory.py'))}}
    write(output / 'report.json', report)
    print(json.dumps({key: report[key] for key in ('document_count', 'attribute_count', 'attribute_partitions', 'morphological_opposition_dimensions', 'lexical_opposition_dimensions', 'antonym_clauses', 'queries_with_explicit_antonym_support')}), flush=True)
    print(markdown_preview(examples), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--dimension-labels', action='store_true')
    args = parser.parse_args()
    build(args.output, args.corpus, args.seed, args.dimension_labels)


if __name__ == '__main__':
    main()
