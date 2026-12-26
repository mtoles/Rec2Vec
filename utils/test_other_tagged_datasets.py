import random
import unittest

from utils.other_tagged_datasets import normalized_name, predicates
from utils.fetch_cspaper_documents import source_url
from utils.prepare_tagged_dataset import grouped_splits
from utils.tagged_benchmark_data import make_queries, merge_documents


class OtherTaggedDatasetsTests(unittest.TestCase):
    def test_ambiguous_explicit_binary_labels_are_excluded(self):
        documents = [dict(id='a', title='A', text='The same contract.', attributes=['common', 'clause']),
                     dict(id='b', title='B', text='The same contract.', attributes=['common'])]
        retained, report = merge_documents(documents, 'exclude')
        self.assertEqual(retained, [])
        self.assertEqual(report['excluded_conflicting_rows'], 2)

    def test_arxiv_source_requires_the_exact_supplied_version(self):
        self.assertEqual(source_url('2401.01511v1_Paper.pdf', {}), 'https://arxiv.org/pdf/2401.01511v1')
        self.assertIsNone(source_url('Unidentified paper.pdf', {}))

    def test_field_values_preserve_explicit_no_and_skip_unknown(self):
        self.assertEqual(predicates('uses_reranker', ['No'], 'values'), ['uses_reranker = no'])
        self.assertEqual(predicates('Color', ['Black', 'n/a', 'Unknown'], 'values'), ['color = black'])
        self.assertEqual(predicates('Color', ['n/a'], 'presence'), [])

    def test_cuad_filename_normalization_handles_only_case_and_punctuation(self):
        self.assertEqual(normalized_name('SightLife Surgical, Inc. - STRATEGIC SALES & MARKETING AGREEMENT'),
                         normalized_name('SightLife Surgical, Inc. - STRATEGIC SALES _ MARKETING AGREEMENT'))
        self.assertNotEqual(normalized_name('Contract 2008'), normalized_name('Contract 2009'))

    def test_cluster_connections_cannot_cross_splits(self):
        documents = [dict(id=str(index), split_groups=[str(index)]) for index in range(40)]
        documents[0]['split_groups'] = ['A']
        documents[1]['split_groups'] = ['A', 'B']
        documents[2]['split_groups'] = ['B']
        rows = grouped_splits(documents, 42)
        linked = [row['split'] for row in rows if row['id'] in ('0', '1', '2')]
        self.assertEqual(len(set(linked)), 1)
        owners = {}
        for row in rows:
            for group in row['split_groups']:
                if group in owners:
                    self.assertEqual(owners[group], row['split'])
                owners[group] = row['split']

    def test_test_value_vocabulary_cannot_enter_training_queries(self):
        rng = random.Random(3)
        known = [f'value-{index}' for index in range(20)]
        unseen = 'held-out-test-only-value'
        rows = [dict(id=str(index), attributes=rng.sample(known, 3),
                     split='train' if index < 30 else 'validation' if index < 40 else 'test')
                for index in range(50)]
        vocabularies = {'train': known, 'validation': known, 'test': [*known, unseen]}
        queries = make_queries(rows, [*known, unseen], 'product', 42,
                               query_vocabulary_by_split=vocabularies)
        for row in queries:
            if row['split'] == 'train':
                self.assertNotIn(unseen, row['query_positive_attributes'])
                self.assertNotIn(unseen, row['query_negative_attributes'])


if __name__ == '__main__':
    unittest.main()
