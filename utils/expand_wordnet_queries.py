"""Generate broader conjunctive queries while preserving the reviewed documents."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from utils.build_wordnet_attribute_data import audit, digest, distances, markdown_preview
from utils.wordnet_attribute_splits import PARTITIONS


def sample_query(document, groups, allowed, rng):
    positives = sorted(rng.sample(document['positive_attributes'], rng.randint(1, len(document['positive_attributes']))))
    absent = [index for index in allowed if document['states'][index] != 1]
    negatives = sorted(rng.sample(absent, rng.randint(0, 5)))
    facts, clauses, states = [], [], [0] * len(groups)
    for index in positives + negatives:
        group = groups[index]
        state = 1 if index in positives else -1
        states[index] = state
        source_state = document['states'][index]
        basis = 'positive' if source_state == 1 else 'explicit_negative' if source_state == -1 else 'unmentioned'
        facts.append({'attribute_index': index, 'synset': group['synset'], 'state': state,
                      'query_expression': group['query_expression'], 'source_document_state': source_state,
                      'basis': basis})
        clauses.append(('is ' if state == 1 else 'is not ') + group['query_expression'])
    rng.shuffle(clauses)
    return {'query': "I'm looking for a thing that " + ', '.join(clauses) + '.',
            'query_positive_attributes': positives, 'query_negated_attributes': negatives,
            'query_states': states, 'query_facts': sorted(facts, key=lambda item: item['attribute_index'])}


def expand(rows, groups, seed):
    rng = random.Random(seed)
    seen, output, rejected = set(), [], Counter()
    for document in rows:
        partition = document['split'] if document['condition'] == 'unseen_attributes' else 'train'
        allowed = [group['attribute_index'] for group in groups if group['attribute_partition'] == partition]
        for attempt in range(10000):
            query = sample_query(document, groups, allowed, rng)
            key = (tuple(query['query_positive_attributes']), tuple(query['query_negated_attributes']))
            if key in seen:
                rejected['repeated_query_conjunction'] += 1
                continue
            seen.add(key)
            break
        else:
            raise ValueError(f'Cannot generate a unique query for {document["id"]}')
        facts = [{'attribute_index': fact['attribute_index'], 'synset': fact['synset'], 'state': fact['state'],
                  'canonical_expression': fact['query_expression'], 'document_expression': fact['document_expression']}
                 for fact in document['facts']]
        output.append(dict(query, id=document['id'], split=document['split'], condition=document['condition'],
                           document=document['document'], equivalence_group=document['equivalence_group'],
                           document_states=document['states'], document_positive_attributes=document['positive_attributes'],
                           document_negated_attributes=document['negated_attributes'], document_facts=facts))
    return output, dict(rejected)


def audit_expanded(groups, originals, rows):
    seen_queries, semantic_owners = set(), {}
    for original, row in zip(originals, rows):
        for field in ('id', 'split', 'condition', 'document', 'equivalence_group'):
            if row[field] != original[field]:
                raise ValueError(f'Source document field changed: {field}')
        if row['document_states'] != original['states']:
            raise ValueError('Source document attributes changed')
        positives, negatives = row['query_positive_attributes'], row['query_negated_attributes']
        if (not 1 <= len(positives) <= 5 or not 0 <= len(negatives) <= 5
                or not set(positives) <= set(row['document_positive_attributes'])
                or set(negatives) & set(row['document_positive_attributes'])):
            raise ValueError('Query invalidates its source positive')
        key = (tuple(positives), tuple(negatives))
        if key in seen_queries:
            raise ValueError('Repeated query conjunction')
        seen_queries.add(key)
        signature = tuple(row['document_positive_attributes'])
        if signature in semantic_owners and semantic_owners[signature] != row['split']:
            raise ValueError('Equivalent document truth vectors cross splits')
        semantic_owners[signature] = row['split']
        required_partition = row['split'] if row['condition'] == 'unseen_attributes' else 'train'
        expected = [0] * len(groups)
        for fact in row['query_facts']:
            index = fact['attribute_index']
            group = groups[index]
            if group['attribute_partition'] != required_partition:
                raise ValueError('Query uses an attribute from another partition')
            if fact['query_expression'] != group['query_expression'] or fact['state'] != (1 if index in positives else -1):
                raise ValueError('Query wording does not match its structured condition')
            if fact['source_document_state'] != row['document_states'][index]:
                raise ValueError('Incorrect source evidence')
            expected[index] = fact['state']
        if expected != row['query_states']:
            raise ValueError('Query state vector disagrees with query facts')
        if distances([row['query_states']], [row['document_states']])[0, 0] != 0:
            raise ValueError('Source positive has nonzero query distance')
    if len(rows) != len(originals):
        raise ValueError('Document count changed')
    return {'source_documents_states_and_splits_unchanged': True,
            'query_positive_conditions_satisfied': True, 'query_negative_conditions_satisfied': True,
            'all_source_positive_distances_zero': True, 'query_conjunctions_unique': True,
            'document_semantic_groups_disjoint_across_splits': True, 'query_attribute_partitions_valid': True}


def previews(rows, seed):
    rng = random.Random(seed)
    settings = (('train', 'familiar_attributes'), ('test', 'unseen_synonyms'), ('test', 'unseen_attributes'))
    examples = []
    for partition, condition in settings:
        query = rng.choice([row for row in rows if row['split'] == partition and row['condition'] == condition])
        corpus = [row for row in rows if row['split'] == partition]
        values = distances([query['query_states']], [row['document_states'] for row in corpus])[0]
        indices = list(range(len(corpus)))
        rng.shuffle(indices)
        ranked = sorted((index for index in indices if values[index] > 0), key=lambda index: int(values[index]))
        negatives = []
        for index in ranked[:2]:
            document = corpus[index]
            violations = [{'attribute': fact['query_expression'], 'required_state': fact['state'],
                           'candidate_state': document['document_states'][fact['attribute_index']]}
                          for fact in query['query_facts']
                          if (fact['state'] == 1 and document['document_states'][fact['attribute_index']] != 1)
                          or (fact['state'] == -1 and document['document_states'][fact['attribute_index']] == 1)]
            if len(violations) != int(values[index]):
                raise ValueError('Preview distance explanation is incorrect')
            negatives.append({'id': document['id'], 'document': document['document'],
                              'distance': int(values[index]), 'violations': violations})
        examples.append({'id': query['id'], 'split': partition, 'condition': condition,
                         'query': query['query'], 'positive': query['document'], 'facts': query['query_facts'],
                         'hard_negatives': negatives})
    return examples


def build(source, output, seed):
    if output.exists():
        raise FileExistsError(output)
    source_report = json.loads((source / 'report.json').read_text())
    groups = json.loads((source / 'attributes.json').read_text())
    originals = []
    for partition in PARTITIONS:
        path = source / f'{partition}.jsonl'
        if digest(path) != source_report['sha256'][path.name]:
            raise ValueError('Source dataset changed')
        originals.extend(json.loads(line) for line in path.read_text().splitlines())
    audit(groups, originals)
    rows, rejected = expand(originals, groups, seed)
    checks = audit_expanded(groups, originals, rows)
    examples = previews(rows, seed + 1)
    output.mkdir(parents=True)
    for partition in PARTITIONS:
        with (output / f'{partition}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == partition:
                    handle.write(json.dumps(row) + '\n')
    for name in ('attributes.json', 'WORDNET_LICENSE.txt'):
        (output / name).write_bytes((source / name).read_bytes())
    (output / 'preview.json').write_text(json.dumps(examples, indent=2) + '\n')
    (output / 'preview.md').write_text(markdown_preview(examples))
    report = dict(source_report, protocol='wordnet-sparse-expanded-queries-v1',
                  source_dataset=str(source.resolve()), source_dataset_sha256=source_report['sha256'],
                  query_seed=seed, source_document_seed=source_report['seed'],
                  query_generation='Uniform nonempty subset size from source positives; uniformly 0..5 negatives sampled from all allowed attributes absent in source. Reject repeated query conjunctions.',
                  query_positive_count_histogram=dict(Counter(len(row['query_positive_attributes']) for row in rows)),
                  query_negative_count_histogram=dict(Counter(len(row['query_negated_attributes']) for row in rows)),
                  query_negative_basis=dict(Counter(fact['basis'] for row in rows for fact in row['query_facts'] if fact['state'] == -1)),
                  query_positive_subset_examples=sum(set(row['query_positive_attributes']) < set(row['document_positive_attributes']) for row in rows),
                  query_rejected_proposals=rejected, schema='Separate query_states/query_facts and document_states/document_facts; no ambiguous states column.',
                  checks=dict(source_report['checks'], **checks),
                  query_code_sha256=digest(__file__))
    report['sha256'] = {f'{partition}.jsonl': digest(output / f'{partition}.jsonl') for partition in PARTITIONS}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(output.resolve()), 'counts': report['document_partitions'],
                      'query_positive_subset_examples': report['query_positive_subset_examples'],
                      'negative_basis': report['query_negative_basis'], 'checks': checks}), flush=True)
    print(markdown_preview(examples), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=49)
    args = parser.parse_args()
    build(args.source, args.output, args.seed)


if __name__ == '__main__':
    main()
