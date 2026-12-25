"""Independent recall checks for ties, multiple positives, and corpus layouts."""

import itertools
import unittest

import numpy as np

from utils.recall_at_k import esci_recall, multiconir_recall, recall_at_k


class RecallTests(unittest.TestCase):
    def test_boundary_tie_matches_explicit_permutations(self):
        scores = np.array([[3., 2., 2., 2., 1.]])
        values = []
        for tied in itertools.permutations([1, 2, 3]):
            top = {0, tied[0]}
            values.append(len(top & {1, 2}) / 2)
        self.assertAlmostEqual(recall_at_k(scores, [[1, 2]], 2)[0], np.mean(values))

    def test_full_corpus_r10_is_not_own_family_top10(self):
        families = [{'family_id': 'a'}, {'family_id': 'b'}]
        scores = np.zeros((2, 22))
        scores[0, 11:] = 1
        scores[1, 11] = 2
        np.testing.assert_array_equal(multiconir_recall(scores, families), [0., 1.])

    def test_multiple_positives_use_frozen_corpus_and_column_mapping(self):
        plan = {'documents': [str(i) for i in range(5)], 'corpus': [3, 1, 4],
                'queries': [{'relevant': [1, 3, 0]}]}
        scores = np.array([[100., 1., 200., 3., 2.]])
        np.testing.assert_array_equal(esci_recall(scores, plan, 1), [.5])
        np.testing.assert_array_equal(esci_recall(scores[:, plan['corpus']], plan, 1, 'corpus'), [.5])

    def test_expected_recall_is_monotone_and_saturates(self):
        scores = np.zeros((1, 25))
        values = [recall_at_k(scores, [[0, 1]], k)[0] for k in (5, 10, 25, 50)]
        np.testing.assert_allclose(values, [.2, .4, 1, 1])


if __name__ == '__main__':
    unittest.main()
