import unittest
import numpy as np
from utils.evaluate_hybrid_ordering import ordering_metrics

class OrderingTests(unittest.TestCase):
    def test_complete_and_adjacent_differ_when_only_one_step_wins(self):
        scores = np.array([[3., 2., 2., 1.], [3., 4., 4., 1.], [3., 2., 2., 2.], [1., 3., 3., 2.]])
        result = ordering_metrics(scores, np.ones(4, dtype=bool))
        self.assertEqual(result['triple_complete'], .25)
        self.assertEqual(result['triple_adjacent'], .625)
        self.assertEqual(result['winrate'], .5)

    def test_hard_sources_are_averaged_and_excluded_queries_do_not_count(self):
        scores = np.array([[3., 2., 4., 1.], [0., 2., 2., 3.]])
        result = ordering_metrics(scores, np.array([True, False]))
        self.assertEqual(result['triple_complete'], .5)
        self.assertEqual(result['triple_adjacent'], .75)
        self.assertEqual(result['winrate'], .5)

    def test_all_ties_lose(self):
        result = ordering_metrics(np.ones((2, 4)), np.ones(2, dtype=bool))
        self.assertEqual(result, dict(triple_complete=0., triple_adjacent=0., winrate=0.))

    def test_nonfinite_scores_fail(self):
        with self.assertRaises(ValueError):
            ordering_metrics(np.array([[3., 2., 1., np.nan]]), np.array([True]))

if __name__ == '__main__':
    unittest.main()
