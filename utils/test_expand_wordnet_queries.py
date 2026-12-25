import random
import unittest

from utils.build_wordnet_attribute_data import distances
from utils.expand_wordnet_queries import audit_expanded, expand, sample_query


class ExpandedQueryTest(unittest.TestCase):
    def setUp(self):
        self.groups = [{'attribute_index': index, 'attribute_partition': 'train', 'synset': f'attr{index}',
                        'query_expression': f'attribute{index}'} for index in range(20)]
        self.document = {'id': 'example', 'split': 'train', 'condition': 'familiar_attributes',
                         'document': 'Thing: is doc0; is doc1; is doc2; is not doc3.',
                         'equivalence_group': '0,1,2', 'positive_attributes': [0, 1, 2],
                         'negated_attributes': [3], 'states': [1, 1, 1, -1] + [0] * 16,
                         'facts': [{'attribute_index': index, 'synset': f'attr{index}',
                                    'state': 1 if index < 3 else -1,
                                    'query_expression': f'attribute{index}', 'document_expression': f'doc{index}'}
                                   for index in range(4)]}

    def test_queries_use_positive_subsets_and_both_absence_sources(self):
        rng = random.Random(49)
        subsets, bases = False, set()
        for _ in range(100):
            query = sample_query(self.document, self.groups, list(range(20)), rng)
            self.assertTrue(set(query['query_positive_attributes']) <= {0, 1, 2})
            self.assertFalse(set(query['query_negated_attributes']) & {0, 1, 2})
            self.assertLessEqual(len(query['query_negated_attributes']), 5)
            self.assertEqual(distances([query['query_states']], [self.document['states']])[0, 0], 0)
            subsets |= len(query['query_positive_attributes']) < 3
            bases.update(fact['basis'] for fact in query['query_facts'] if fact['state'] == -1)
        self.assertTrue(subsets)
        self.assertEqual(bases, {'explicit_negative', 'unmentioned'})

    def test_different_query_and_document_states_are_audited(self):
        rows, _ = expand([self.document], self.groups, 49)
        result = audit_expanded(self.groups, [self.document], rows)
        self.assertTrue(result['all_source_positive_distances_zero'])
        self.assertNotIn('states', rows[0])
        self.assertNotIn('facts', rows[0])

    def test_positive_extra_attributes_do_not_count_as_violations(self):
        query = [[1, 0, -1, -1]]
        self.assertEqual(distances(query, [[1, 1, -1, 0]])[0, 0], 0)
        self.assertEqual(distances(query, [[1, 1, 1, 0]])[0, 0], 1)
        self.assertEqual(distances(query, [[0, 1, 1, 0]])[0, 0], 2)


if __name__ == '__main__':
    unittest.main()
