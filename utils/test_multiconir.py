"""MultiConIR split separation, batch composition, and violation-label tests."""

from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
import unittest

from utils.build_multiconir import build, read_sources
from utils.multiconir import (
    DOMAINS, SPLITS, batch_plan, hard_indices, iter_batches, materialize_batch,
    split_families, validate_families,
)


def fixture(count=21):
    rows = []
    for domain in DOMAINS:
        for index in range(count):
            identity = f'{domain}:{index}'
            rows.append({'family_id': identity, 'domain': domain, 'source_row': index,
                         'nl_query': f'numbered query {identity}',
                         'rephrased_query': f'natural query {identity}', 'condition_count': 10,
                         'positive_id': identity + ':Positive', 'positive_example': identity + ' positive',
                         'hard_negative_ids': [f'{identity}:HN{number}' for number in range(1, 11)],
                         'hard_negatives': [f'{identity} negative {number}' for number in range(1, 11)],
                         'hard_distances': list(range(1, 11))})
    return rows


class MultiConIRTests(unittest.TestCase):
    def test_split_is_deterministic_order_independent_and_sixty_twenty_twenty(self):
        rows = fixture()
        result = split_families(rows)
        self.assertEqual(result, split_families(list(reversed(rows))))
        self.assertEqual(validate_families(result), {'train': 63, 'validation': 21, 'test': 21})
        self.assertEqual(len({row['family_id'] for row in result}), len(rows))
        for side in SPLITS:
            self.assertEqual({row['domain'] for row in result if row['split'] == side}, set(DOMAINS))

    def test_overlap_checks_cover_queries_and_documents_in_any_role(self):
        rows = split_families(fixture())
        a = next(row for row in rows if row['split'] == 'train')
        b = next(row for row in rows if row['split'] == 'test')
        old = b['hard_negatives'][0]
        b['hard_negatives'][0] = '  ' + a['positive_example'].upper() + '\n'
        with self.assertRaisesRegex(ValueError, 'Cross-split document'):
            validate_families(rows)
        b['hard_negatives'][0] = old
        b['rephrased_query'] = a['nl_query'].upper()
        with self.assertRaisesRegex(ValueError, 'Cross-split query'):
            validate_families(rows)

    def test_batch_composition_labels_coverage_and_padding(self):
        all_rows = split_families(fixture())
        lookup = {row['family_id']: row for row in all_rows}
        for side in SPLITS:
            rows = [row for row in all_rows if row['split'] == side]
            plan = batch_plan(rows)
            self.assertEqual(plan, batch_plan(list(reversed(rows))))
            seen = set()
            nonpadding = []
            for item in plan:
                batch = materialize_batch(item, lookup)
                seen.update(batch['family_ids'])
                nonpadding.extend(identity for identity, padding in zip(batch['family_ids'], batch['query_is_padding']) if not padding)
                self.assertEqual(len(batch['queries']), 4)
                self.assertEqual(len(batch['documents']), 32)
                self.assertEqual(sorted(Counter(batch['domains']).values()), [2, 2])
                self.assertEqual(batch['positive_indices'], [0, 8, 16, 24])
                for query_index, distances in enumerate(batch['query_distances']):
                    self.assertEqual(distances[8 * query_index], 0)
                    self.assertEqual(sum(distance is None for distance in distances), 24)
                    self.assertEqual(sum(distance is not None and distance > 0 for distance in distances), 7)
                    self.assertEqual(sum(batch['same_domain'][query_index]), 16)
                    own = distances[query_index * 8 + 1:(query_index + 1) * 8]
                    self.assertEqual(own, [index + 1 for index in item['hard_negative_indices'][query_index]])
            self.assertEqual(seen, {row['family_id'] for row in rows})
            self.assertEqual(len(nonpadding), len(seen))
            self.assertEqual(set(nonpadding), seen)
            self.assertGreaterEqual(4 * len(plan), len(rows))

    def test_hard_selection_covers_all_ten_in_two_epochs(self):
        first, second = (hard_indices('Books:0', 42, epoch) for epoch in (0, 1))
        self.assertEqual(len(set(first)), 7)
        self.assertEqual(set(first + second), set(range(10)))
        self.assertNotEqual(first, second)

    def test_batch_rejects_mixed_splits_and_repeated_hard_negatives(self):
        rows = split_families(fixture())
        with self.assertRaisesRegex(ValueError, 'one split'):
            batch_plan(rows)
        lookup = {row['family_id']: row for row in rows}
        plan = batch_plan([row for row in rows if row['split'] == 'train'])[0]
        plan['hard_negative_indices'][0] = [0] * 7
        with self.assertRaisesRegex(ValueError, 'seven distinct'):
            materialize_batch(plan, lookup)

    def test_build_and_reload_preserve_split_manifest_and_batch_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / 'source', Path(directory) / 'output'
            source.mkdir()
            rows = fixture(11)
            for domain in DOMAINS:
                with (source / f'{domain}_Task2_&_3.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=['Query10', 'Natural_Query10', 'Positive',
                                                               *[f'HN{number}' for number in range(1, 11)]])
                    writer.writeheader()
                    for row in rows:
                        if row['domain'] == domain:
                            writer.writerow({'Query10': row['nl_query'], 'Natural_Query10': row['rephrased_query'],
                                             'Positive': row['positive_example'],
                                             **{f'HN{number}': row['hard_negatives'][number - 1] for number in range(1, 11)}})
                    writer.writerow({'Query10': 'Error', 'Natural_Query10': 'Error', 'Positive': 'invalid',
                                     **{f'HN{number}': f'invalid {number}' for number in range(1, 11)}})
            parsed, excluded, files = read_sources(source)
            self.assertEqual(len(parsed), 55)
            self.assertEqual(len(excluded), 5)
            self.assertEqual(len(files), 5)
            report = build(source, output, 'fixture-revision')
            self.assertEqual(sum(report['families_by_split'].values()), 55)
            self.assertEqual(len(json.loads((output / 'split_manifest.json').read_text())), 55)
            for side in SPLITS:
                stored = [json.loads(line) for line in (output / 'batches' / f'{side}.jsonl').read_text().splitlines()]
                batches = list(iter_batches(output, side))
                self.assertEqual([row['family_ids'] for row in stored], [row['family_ids'] for row in batches])
                self.assertTrue(all(query.startswith('natural query') for batch in batches for query in batch['queries']))
            with self.assertRaisesRegex(ValueError, 'fixed epoch-zero'):
                list(iter_batches(output, 'test', epoch=1))
            with self.assertRaises(FileExistsError):
                build(source, output, 'fixture-revision')


if __name__ == '__main__':
    unittest.main()
