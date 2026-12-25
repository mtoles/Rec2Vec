"""Independent balanced probes using the retrieval corpus's direct opposite words."""

import argparse
from collections import Counter
import json
from pathlib import Path

from utils.synthetic_attribute_protocol import digest, load_rows, read, write
from utils.wordnet_attribute_splits import PARTITIONS
from utils.wordnet_probe_data import audit, generate


def render_context(groups, focus, positives, negatives, split, rng):
    indices = [focus, *positives, *negatives]
    words = [groups[index][key] for index in indices for key in ('positive_word', 'negative_word')]
    if len(set(words)) != len(words):
        return None
    rng.shuffle(indices)
    result = []
    for state in (-1, 0, 1):
        clauses = []
        for index in indices:
            value = state if index == focus else 1 if index in positives else -1
            if value:
                key = 'positive_word' if value == 1 else 'negative_word'
                clauses.append('is ' + groups[index][key])
        result.append({'focal_state': state, 'document': 'Thing: ' + '; '.join(clauses) + '.',
                       'positive_attributes': sorted([*positives, *([focus] if state == 1 else [])]),
                       'negated_attributes': sorted([*negatives, *([focus] if state == -1 else [])])})
    return result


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
    forbidden = {tuple(row['document_positive_attributes'])
                 for split in PARTITIONS for row in load_rows(retrieval, split)}
    rows, rejected = generate(groups, forbidden, 200, seed, renderer=render_context)
    checks = audit(groups, rows, forbidden)
    output.mkdir(parents=True)
    for split in PARTITIONS:
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == split:
                    handle.write(json.dumps(row) + '\n')
    write(output / 'attributes.json', [dict(group, synset=group['attribute_synset']) for group in groups])
    (output / 'WORDNET_LICENSE.txt').write_bytes((retrieval / 'WORDNET_LICENSE.txt').read_bytes())
    report = {'protocol': 'wordnet-direct-opposites-balanced-probes-v1', 'seed': seed,
              'source': str(retrieval.resolve()), 'source_report_sha256': digest(retrieval / 'report.json'),
              'attribute_count': len(groups), 'document_count': len(rows), 'contexts_per_attribute': 200,
              'examples_per_state_per_attribute': 200, 'split_counts': dict(Counter(row['split'] for row in rows)),
              'rejected_proposals': rejected, 'checks': checks,
              'code_sha256': {name: digest(Path(__file__).parent / name) for name in
                              ('direct_antonym_probe_data.py', 'wordnet_probe_data.py')},
              'design': 'Three focal states per context: primary word, direct opposite, unmentioned. '
                        'Contexts and present vectors split 60/20/20, excluding retrieval present vectors. '
                        'All attributes occur in probe training; encoder frozen. Fixed vocabulary, no synonym holdout.',
              'sha256': {name: digest(output / name) for name in
                         ('train.jsonl', 'validation.jsonl', 'test.jsonl', 'attributes.json')}}
    write(output / 'report.json', report)
    print(json.dumps({'documents': len(rows), 'checks': checks}), flush=True)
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
