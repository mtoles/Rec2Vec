"""Balanced attribute probes with independent contexts and held-out vocabulary."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from utils.synthetic_attribute_protocol import digest, load_rows, read, write
from utils.wordnet_attribute_splits import PARTITIONS, signature_split


def render_context(groups, focus, positives, negatives, split, rng):
    indices = [focus, *positives, *negatives]
    expressions, used = {}, set()
    for index in sorted(indices, key=lambda item: (item != focus, len(groups[item]['document_expressions'][split]))):
        pool = [word for word in groups[index]['document_expressions'][split]
                if groups[index]['expression_families'][word] not in used]
        if not pool:
            return None
        expression = rng.choice(pool)
        expressions[index] = expression
        used.add(groups[index]['expression_families'][expression])
    rng.shuffle(indices)
    result = []
    for state in (-1, 0, 1):
        clauses = []
        for index in indices:
            value = state if index == focus else 1 if index in positives else -1
            if value != 0:
                clauses.append(('is ' if value == 1 else 'is not ') + expressions[index])
        result.append({'focal_state': state, 'document': 'Thing: ' + '; '.join(clauses) + '.',
                       'positive_attributes': sorted([*positives, *([focus] if state == 1 else [])]),
                       'negated_attributes': sorted([*negatives, *([focus] if state == -1 else [])])})
    return result


def generate(groups, forbidden_vectors, per_state, seed, renderer=render_context):
    if per_state != 200:
        raise ValueError('The approved probe protocol uses 200 examples per state and attribute')
    rng = random.Random(seed)
    counts = {'train': 120, 'validation': 40, 'test': 40}
    rows, rejected, contexts = [], Counter(), set()
    text_splits = {}
    for focus in range(len(groups)):
        allowed = [index for index in range(len(groups)) if index != focus]
        for split in PARTITIONS:
            accepted = 0
            attempts = 0
            while accepted < counts[split]:
                attempts += 1
                if attempts > counts[split] * 100000:
                    raise ValueError('Cannot generate independent probe contexts')
                positive_count, negative_count = rng.randint(1, 4), rng.randint(0, 4)
                indices = rng.sample(allowed, positive_count + negative_count)
                positives, negatives = sorted(indices[:positive_count]), sorted(indices[positive_count:])
                signatures = (tuple(positives), tuple(sorted([*positives, focus])))
                if any(signature in forbidden_vectors for signature in signatures):
                    rejected['retrieval_present_vector_overlap'] += 1
                    continue
                if any(signature_split(signature, seed + 1) != split for signature in signatures):
                    rejected['probe_present_vector_assigned_to_another_split'] += 1
                    continue
                key = (focus, tuple(positives), tuple(negatives))
                if key in contexts:
                    rejected['repeated_focal_context'] += 1
                    continue
                rendered = renderer(groups, focus, positives, negatives, split, rng)
                if rendered is None:
                    rejected['expression_family_collision'] += 1
                    continue
                if any(row['document'] in text_splits and text_splits[row['document']] != split
                       for row in rendered):
                    rejected['probe_text_assigned_to_another_split'] += 1
                    continue
                for row in rendered:
                    text_splits[row['document']] = split
                contexts.add(key)
                context_id = f'attr-{focus:03d}-{split}-{accepted:03d}'
                for row in rendered:
                    rows.append(dict(row, id=f'{context_id}-state{row["focal_state"]}', context_id=context_id,
                                     split=split, focal_attribute=focus,
                                     attribute_partition=groups[focus]['attribute_partition']))
                accepted += 1
        if focus % 25 == 0:
            print(json.dumps({'probe_attributes_complete': focus + 1, 'total_attributes': len(groups)}), flush=True)
    return rows, dict(rejected)


def audit(groups, rows, forbidden):
    truth_owners, context_owners, text_owners = {}, {}, {}
    counts = Counter()
    for row in rows:
        focus, state = row['focal_attribute'], row['focal_state']
        positives, negatives = row['positive_attributes'], row['negated_attributes']
        if (not 1 <= len(positives) <= 5 or not 0 <= len(negatives) <= 5
                or set(positives) & set(negatives)):
            raise ValueError('Invalid probe document assignment')
        expected = 1 if focus in positives else -1 if focus in negatives else 0
        if state != expected:
            raise ValueError('Focal state does not match document assignment')
        signature = tuple(positives)
        if signature in forbidden:
            raise ValueError('Probe truth vector overlaps retrieval corpus')
        for owners, key in ((truth_owners, signature), (context_owners, row['context_id']),
                            (text_owners, row['document'])):
            if key in owners and owners[key] != row['split']:
                raise ValueError('Probe context, truth vector or text crosses probe splits')
            owners[key] = row['split']
        counts[(focus, row['split'], state)] += 1
    expected_counts = {'train': 120, 'validation': 40, 'test': 40}
    for focus in range(len(groups)):
        for split in PARTITIONS:
            for state in (-1, 0, 1):
                if counts[(focus, split, state)] != expected_counts[split]:
                    raise ValueError('Probe class counts are unbalanced')
    return {'classes_balanced_per_attribute_and_split': True, 'contexts_disjoint_across_splits': True,
            'truth_vectors_disjoint_across_probe_splits': True, 'texts_disjoint_across_probe_splits': True,
            'retrieval_truth_vectors_excluded': True}


def build(retrieval, output, seed):
    if output.exists():
        report = read(output / 'report.json')
        if report['source_report_sha256'] != digest(retrieval / 'report.json') or report['seed'] != seed:
            raise ValueError('Existing probe corpus uses another protocol')
        for name, expected in report['sha256'].items():
            if digest(output / name) != expected:
                raise ValueError('Existing probe corpus changed')
        return report
    groups = read(retrieval / 'attributes.json')
    retrieval_rows = [row for split in PARTITIONS for row in load_rows(retrieval, split)]
    forbidden = {tuple(row['document_positive_attributes']) for row in retrieval_rows}
    rows, rejected = generate(groups, forbidden, 200, seed)
    checks = audit(groups, rows, forbidden)
    output.mkdir(parents=True)
    for split in PARTITIONS:
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == split:
                    handle.write(json.dumps(row) + '\n')
    (output / 'attributes.json').write_bytes((retrieval / 'attributes.json').read_bytes())
    (output / 'WORDNET_LICENSE.txt').write_bytes((retrieval / 'WORDNET_LICENSE.txt').read_bytes())
    report = {'protocol': 'wordnet-balanced-frozen-encoder-probes-v1', 'seed': seed,
              'source': str(retrieval.resolve()), 'source_report_sha256': digest(retrieval / 'report.json'),
              'attribute_count': len(groups), 'document_count': len(rows), 'contexts_per_attribute': 200,
              'examples_per_state_per_attribute': 200, 'split_counts': dict(Counter(row['split'] for row in rows)),
              'rejected_proposals': rejected, 'checks': checks, 'code_sha256': digest(__file__),
              'design': 'Three focal-state variants per context; whole contexts and present vectors assigned to one split. Encoder remains frozen. All probe attributes occur in probe training. Lexical pools follow probe split.',
              'distractors': 'One to four positive and zero to four negated distractors proposed; rejecting retrieval-vector overlap can change accepted counts.',
              'sha256': {f'{split}.jsonl': digest(output / f'{split}.jsonl') for split in PARTITIONS}}
    write(output / 'report.json', report)
    print(json.dumps({'probe_dataset': str(output.resolve()), 'documents': len(rows), 'checks': checks}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=943)
    args = parser.parse_args()
    build(args.retrieval, args.output, args.seed)


if __name__ == '__main__':
    main()
