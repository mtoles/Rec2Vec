import itertools
import random
import unittest

import numpy as np

from utils.tagged_benchmark_data import (
    assign_splits, content_key, distance_matrix, ideal_negative_assignment, make_queries, merge_documents,
)


class TaggedBenchmarkDataTests(unittest.TestCase):
    def test_assignment_is_global_optimum_not_query_greedy(self):
        values = np.array([[1, 2, 3, 4], [1, 10, 10, 10]])
        chosen, cost = ideal_negative_assignment(values, [], [1], np.random.default_rng(42))
        optimum = min(sum(abs(values[row, column] - 1) for row, column in enumerate(columns))
                      for columns in itertools.permutations(range(4), 2))
        self.assertEqual(cost, optimum)
        self.assertEqual(cost, 1)
        self.assertEqual(len(set(chosen.ravel())), 2)

    def test_assignment_excludes_matches_and_reserved_documents(self):
        values = np.array([[0, 1, 2, 3, 4, 5, 6]])
        chosen, _ = ideal_negative_assignment(values, [1], [1, 2, 3], np.random.default_rng(42))
        self.assertNotIn(0, chosen)
        self.assertNotIn(1, chosen)
        self.assertTrue(np.all(values[0, chosen] > 0))

    def test_distance_counts_both_required_and_forbidden_conditions(self):
        queries = [dict(query_positive_attributes=['red', 'huge'], query_negative_attributes=['spicy'])]
        documents = [dict(attributes=['red', 'huge']), dict(attributes=['red', 'spicy']), dict(attributes=[])]
        np.testing.assert_array_equal(distance_matrix(queries, documents, ['red', 'huge', 'spicy']), [[0, 2, 2]])

    def test_duplicates_merge_labels_before_split(self):
        documents = [dict(id='a', title='A', text='The same plot.', attributes=['comedy']),
                     dict(id='b', title='B', text=' THE SAME  PLOT. ', attributes=['fantasy'])]
        merged, report = merge_documents(documents, 'union')
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]['attributes'], ['comedy', 'fantasy'])
        self.assertEqual(merged[0]['source_ids'], ['a', 'b'])
        self.assertEqual(report['duplicate_label_disagreements'], 1)
        self.assertEqual(content_key(documents[0]['text']), content_key(documents[1]['text']))

    def test_queries_satisfy_source_and_never_repeat_across_splits(self):
        rng = random.Random(7)
        vocabulary = [f'attribute{index}' for index in range(20)]
        documents = [dict(id=str(index), title=str(index), text=str(index), attributes=rng.sample(vocabulary, 4))
                     for index in range(50)]
        rows = make_queries(assign_splits(documents, 42), vocabulary, 'movie', 43)
        signatures = {(tuple(row['query_positive_attributes']), tuple(row['query_negative_attributes'])) for row in rows}
        self.assertEqual(len(signatures), len(rows))
        self.assertTrue(np.all(distance_matrix(rows, rows, vocabulary).diagonal() == 0))
        self.assertEqual(sum(row['split'] == 'train' for row in rows), 30)
        self.assertEqual(sum(row['split'] == 'validation' for row in rows), 10)
        self.assertEqual(sum(row['split'] == 'test' for row in rows), 10)


if __name__ == '__main__':
    unittest.main()
