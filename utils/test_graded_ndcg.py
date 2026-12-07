import math
import unittest

from sklearn.metrics import ndcg_score

from utils.graded_ndcg import pair_ndcg


class GradedNDCGTests(unittest.TestCase):
    def test_matches_reference_for_wins_losses_and_ties(self):
        for conditions in (1, 4, 10):
            for distance in range(conditions + 1):
                gains = [[1, 1 - distance / conditions]]
                for scores in ([0.8, 0.2], [0.2, 0.8], [0.5, 0.5]):
                    with self.subTest(conditions=conditions, distance=distance, scores=scores):
                        expected = ndcg_score(gains, [scores], k=2)
                        actual = pair_ndcg(*scores, distance, conditions)
                        self.assertAlmostEqual(actual, expected, places=12)

    def test_more_violations_receive_larger_penalty(self):
        scores = [pair_ndcg(0, 1, distance, 4) for distance in range(5)]
        self.assertEqual(scores[0], 1)
        self.assertEqual(scores[-1], 1 / math.log2(3))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_invalid_or_missing_labels_fail(self):
        for distance, conditions in [(None, 4), (-1, 4), (5, 4), (1, 0), (1.5, 4), (1, 4.5)]:
            with self.subTest(distance=distance, conditions=conditions), self.assertRaises(ValueError):
                pair_ndcg(0.2, 0.3, distance, conditions)
        with self.assertRaises(ValueError):
            pair_ndcg(float('nan'), 0.2, 1, 4)


if __name__ == '__main__':
    unittest.main()
