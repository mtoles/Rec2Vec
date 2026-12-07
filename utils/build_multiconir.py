"""Build a 60/20/20 MultiConIR family dataset and 32-document batch manifests.

python -m utils.build_multiconir --source dataset/raw/multiconir --output \
    dataset/processed/multiconir-60-20-20 --revision <source-commit>
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from datasets import Dataset

from utils.multiconir import (
    DOMAINS, INVALID_TEXT, SPLITS, batch_plan, content_key, materialize_batch,
    split_families, validate_families,
)


def read_sources(source):
    families, excluded, files = [], [], {}
    for domain in DOMAINS:
        path = source / f'{domain}_Task2_&_3.csv'
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline='', encoding='utf-8-sig') as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                identity = f'{domain}:{index}'
                invalid = [name for name, text in row.items() if content_key(text) in INVALID_TEXT]
                if invalid:
                    excluded.append({'family_id': identity, 'invalid_columns': invalid})
                    continue
                families.append({'family_id': identity, 'domain': domain, 'source_row': index,
                                 'nl_query': row['Query10'], 'rephrased_query': row['Natural_Query10'],
                                 'condition_count': 10, 'positive_id': identity + ':Positive',
                                 'positive_example': row['Positive'],
                                 'hard_negative_ids': [f'{identity}:HN{number}' for number in range(1, 11)],
                                 'hard_negatives': [row[f'HN{number}'] for number in range(1, 11)],
                                 'hard_distances': list(range(1, 11))})
    return families, excluded, files


def build(source, output, revision, seed=42):
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    families, excluded, files = read_sources(source)
    families = split_families(families, seed)
    counts = validate_families(families)
    lookup = {family['family_id']: family for family in families}
    plans, batch_reports = {}, {}
    for split in SPLITS:
        selected = [family for family in families if family['split'] == split]
        plans[split] = batch_plan(selected, seed)
        seen = Counter()
        for plan in plans[split]:
            materialize_batch(plan, lookup)
            seen.update(plan['family_ids'])
        if set(seen) != {family['family_id'] for family in selected}:
            raise ValueError(f'Incomplete source-family coverage: {split}')
        batch_reports[split] = {'batches': len(plans[split]), 'unique_families': len(seen),
                                'family_appearances': sum(seen.values()),
                                'padding_repeats': sum(seen.values()) - len(seen),
                                'max_appearances_per_family': max(seen.values())}
    report = {'protocol': 'multiconir-four-query-32-document-v1', 'seed': seed,
              'source': str(source.resolve()), 'source_revision': revision, 'source_sha256': files,
              'source_repository': 'https://github.com/EIT-NLP/MultiConIR',
              'query_style': 'natural', 'split_fractions': [0.6, 0.2, 0.2],
              'families_by_split': counts, 'families_by_domain': dict(Counter(row['domain'] for row in families)),
              'families_by_split_and_domain': {split: dict(Counter(row['domain'] for row in families
                                                                    if row['split'] == split)) for split in SPLITS},
              'excluded_families': excluded, 'batch_reports': batch_reports,
              'queries_per_batch': 4, 'documents_per_batch': 32, 'domains_per_batch': 2,
              'families_per_domain': 2, 'hard_negatives_per_family': 7,
              'available_hard_negatives_per_family': 10, 'explicit_easy_negatives_per_family': 0,
              'hard_selection': 'Seeded family permutation; rotate seven positions per training epoch. All ten appear within two epochs.',
              'padding': 'Repeat source families within their own split to complete two-domain batches; no families are dropped.',
              'evaluation': 'Exclude queries marked query_is_padding from metric aggregation. All ten hard negatives remain available in families/.',
              'distance_semantics': 'Own positive: 0; own hard negatives: 1..10; other-family documents: null (unmeasured).',
              'checks': {'family_disjoint': True, 'normalized_query_disjoint': True,
                         'normalized_document_disjoint': True, 'all_batches_validated': True},
              'trainer_compatibility': 'Requires multi-negative loss/collation for four queries and 32 documents; not a triplet dataset.'}
    output.mkdir(parents=True)
    Dataset.from_list(families).save_to_disk(str(output / 'families'))
    (output / 'batches').mkdir()
    for split, rows in plans.items():
        with (output / 'batches' / f'{split}.jsonl').open('w') as handle:
            for row in rows:
                handle.write(json.dumps(row) + '\n')
    (output / 'split_manifest.json').write_text(json.dumps({family['family_id']: family['split'] for family in families}, indent=2) + '\n')
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    build(args.source, args.output, args.revision, args.seed)


if __name__ == '__main__':
    main()
