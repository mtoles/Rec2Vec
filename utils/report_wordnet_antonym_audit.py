"""Summarize explicit semantic-review labels separately from automatic diagnostics."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from utils.synthetic_attribute_protocol import digest, read, write


def wilson(count, total):
    z = 1.959963984540054
    proportion = count / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [center - half, center + half]


def report(dataset, labels_path):
    sample = read(dataset / 'audit_sample.json')
    with labels_path.open() as handle:
        labels = list(csv.DictReader(handle, delimiter='\t'))
    if [int(row['audit_id']) for row in labels] != list(range(len(sample))):
        raise ValueError('Labels do not cover the ordered audit sample')
    if any(row['judgment'] not in ('supported', 'invalid', 'uncertain') or not row['reason'] for row in labels):
        raise ValueError('Invalid or incomplete audit labels')
    reviewed = [dict(item, judgment=label['judgment'], review_reason=label['reason'])
                for item, label in zip(sample, labels)]
    rows = [json.loads(line) for split in ('train', 'validation', 'test')
            for line in (dataset / f'{split}.jsonl').read_text().splitlines()]
    flagged = [row for row in rows if row['automatic_semantic_flags']]
    required_query_flags = [row for row in flagged if any(flag['attribute_index'] in row['query_positive_attributes']
                                                         for flag in row['automatic_semantic_flags'])]
    counts = Counter(row['judgment'] for row in labels)
    summary = {category: {'count': counts[category], 'fraction': counts[category] / len(labels),
                          'wilson95': wilson(counts[category], len(labels))}
               for category in ('invalid', 'uncertain', 'supported')}
    direct = Counter((change['source_synset'], change['expression'], change['opposite_synset'])
                     for row in rows for change in row['antonym_replacements'] if change['route'] == 'direct')
    direct_labels = {
        ('clinker-built.a.01', 'carvel-built', 'carvel-built.a.01'):
            ('supported', 'Flush and overlapping hull-plank construction are opposed for the same hull section.'),
        ('platyrrhine.a.01', 'leptorrhine', 'leptorrhine.a.01'):
            ('uncertain', 'Broad versus narrow nose morphology supports the opposition, but the source also has a primate-taxonomy reading.'),
        ('platyrrhine.a.01', 'catarrhine', 'catarrhine.a.01'):
            ('uncertain', 'The contrast is between primate categories; it does not by itself settle every individual nose-morphology reading.'),
    }
    if set(direct) != set(direct_labels):
        raise ValueError('Direct mapping review does not cover this generated corpus')
    direct_review = [{'source_synset': key[0], 'expression': key[1], 'opposite_synset': key[2],
                      'occurrences': count, 'judgment': direct_labels[key][0], 'reason': direct_labels[key][1]}
                     for key, count in sorted(direct.items())]
    result = {
        'reviewer': 'Assistant semantic assessment; not independent human annotation or an automatic measured ground-truth error rate.',
        'sample_unit': 'Uniformly sampled antonym replacement occurrences; not uniformly sampled documents.',
        'sample_size': len(labels), 'unique_sampled_documents': len({row['document_id'] for row in sample}),
        'sample_routes': dict(Counter(row['route'] for row in sample)),
        'rubric': {
            'invalid': 'A normal counterexample defeats the desired negative-attribute inference in the stated senses.',
            'uncertain': 'Missing scope, subject type, or ordinary word-sense ambiguity prevents a reliable judgment.',
            'supported': 'No obvious inference failure under the stated same-subject, same-respect senses; not a formal proof.',
        },
        'categories': summary,
        'invalid_or_uncertain': {'count': counts['invalid'] + counts['uncertain'],
                                 'fraction': (counts['invalid'] + counts['uncertain']) / len(labels),
                                 'wilson95': wilson(counts['invalid'] + counts['uncertain'], len(labels))},
        'interval_scope': 'Approximate sampling uncertainty conditional on this single reviewer and rubric; reviewer uncertainty is not included.',
        'automatic_flagged_documents': len(flagged),
        'automatic_flags_affecting_required_query_positives': len(required_query_flags),
        'automatic_flag_note': 'Potential conflicts under the same broader-adjective rule; flags are not verified errors.',
        'direct_mapping_review': direct_review,
        'preexisting_rendering_examples': [58, 64, 83, 84, 90],
        'preexisting_rendering_note': 'These sampled contexts already contain incomplete phrases such as dependent on or taken with, or a standalone prenominal intensifier. This is not a representative document-rate estimate.',
        'audit_sample_sha256': digest(dataset / 'audit_sample.json'), 'review_labels_sha256': digest(labels_path),
        'code_sha256': digest(__file__),
    }
    write(dataset / 'audit_reviewed.json', reviewed)
    write(dataset / 'audit_summary.json', result)
    lines = ['# Automatic WordNet antonym audit', '',
             'One assistant reviewed 100 uniformly sampled actual replacement occurrences. These are judgments, not independently verified ground truth.', '',
             '| Judgment | Count | Fraction | Approximate 95% Wilson interval |', '|---|---:|---:|---:|']
    for category in ('invalid', 'uncertain', 'supported'):
        item = summary[category]
        lines.append(f'| {category} | {item["count"]}/100 | {100 * item["fraction"]:.0f}% | '
                     f'{100 * item["wilson95"][0]:.1f}–{100 * item["wilson95"][1]:.1f}% |')
    lines.extend(['', 'All 100 sampled occurrences used the broader-adjective rule. Direct links contribute 73 of 13,316 substitutions; their three used mappings were assessed separately in audit_summary.json.',
                  '', 'The intervals describe sampling variation conditional on these judgments. They do not measure reviewer reliability or a document-level error rate.',
                  '', 'Examples of invalid inference:', '',
                  '- Unformed material can still be ductile: current form is not capacity to be shaped.',
                  '- Nonvolatile substances may still be evaporable: not readily evaporating is not inability to evaporate.',
                  '- A humorless character can still be unintentionally amusing.',
                  '- A wholesome item can still be nauseating.', '',
                  f'Automatic checks flagged {len(flagged)} of {len(rows)} documents for a possible conflict with another positive; {len(required_query_flags)} involve a required query positive. These flags are diagnostics, not verified error counts.',
                  '', 'The raw synonym source also contains incomplete and context-dependent descriptions. The audit does not attribute all existing data noise to antonym replacement.',
                  '', 'Full judgments and rationales: audit_reviewed.json. Audit labels are separate from the automatic generation rule.'])
    (dataset / 'audit_summary.md').write_text('\n'.join(lines) + '\n')
    generation = read(dataset / 'report.json')
    generation['audit']['reviews'] = 'Completed assistant review; see audit_summary.json and audit_reviewed.json.'
    generation['audit']['summary_sha256'] = digest(dataset / 'audit_summary.json')
    generation['status'] = 'Automatic candidate generation and sampled semantic review complete; substantial inferred-label noise identified; no models trained on this version.'
    write(dataset / 'report.json', generation)
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    args = parser.parse_args()
    report(args.dataset, args.labels)


if __name__ == '__main__':
    main()
