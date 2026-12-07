"""Check multi-negative GOLD against its weighted denominator and exact rankings."""

import math
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from utils.alpha_infonce import ALPHAS
from utils.multiconir_training import multiconir_objective, retrieval_metrics
from utils.signed_v12 import SIGNED_V_VALUES


class MultiConIRTrainingTests(unittest.TestCase):
    def setUp(self):
        self.scores = torch.randn(4, 32, generator=torch.Generator().manual_seed(42), requires_grad=True) / 5
        self.distances = torch.full((4, 32), float('nan'))
        for row in range(4):
            self.distances[row, row * 8:(row + 1) * 8] = torch.tensor([0, 10, 3, 5, 6, 1, 2, 8])

    def test_full_grid_matches_weighted_denominator_and_gradients(self):
        for value in SIGNED_V_VALUES:
            for alpha in ALPHAS:
                losses = []
                for row in range(4):
                    terms = []
                    for column in range(32):
                        distance = self.distances[row, column].item()
                        weight = ((1 + distance / abs(value)) ** (math.copysign(1, value) * alpha)
                                  if math.isfinite(distance) and distance > 0 else 1)
                        terms.append((self.scores[row, column] * 20).exp() * weight)
                    losses.append(torch.stack(terms).sum().log() - self.scores[row, row * 8] * 20)
                expected = torch.stack(losses).mean()
                actual, ordinary = multiconir_objective(self.scores, self.distances, alpha, value)
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=3e-6)
                torch.testing.assert_close(torch.autograd.grad(actual, self.scores)[0],
                                           torch.autograd.grad(expected, self.scores)[0], rtol=5e-6, atol=5e-6)
                torch.testing.assert_close(ordinary, F.cross_entropy(self.scores * 20, torch.arange(4) * 8))

    def test_zero_alpha_is_v_independent_and_uses_all_32_candidates(self):
        expected = F.cross_entropy(self.scores * 20, torch.arange(4) * 8)
        for value in SIGNED_V_VALUES:
            actual, ordinary = multiconir_objective(self.scores, self.distances, 0, value)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual, ordinary, rtol=0, atol=0)

    def test_invalid_or_invented_distances_fail(self):
        invalid = self.distances.clone()
        invalid[0, 8] = 10
        with self.assertRaisesRegex(ValueError, 'Invalid own-family'):
            multiconir_objective(self.scores, invalid, 1, 1)
        for alpha, value in ((-1, 1), (1, 0), (float('nan'), 1)):
            with self.assertRaises(ValueError):
                multiconir_objective(self.scores, self.distances, alpha, value)

    def test_perfect_and_reversed_ordering(self):
        families = [{'family_id': 'a', 'domain': 'Books'}, {'family_id': 'b', 'domain': 'Movies'}]
        scores = np.full((2, 22), -20.0)
        scores[0, :11] = np.arange(10, -1, -1)
        scores[1, 11:] = np.arange(10, -1, -1)
        perfect = retrieval_metrics(scores, families)['metrics']
        for key, value in perfect.items():
            if key != 'positive_tied_with_other_document':
                self.assertAlmostEqual(value, 1)
        scores[0, :11] = np.arange(11)
        scores[1, 11:] = np.arange(11)
        reversed_metrics = retrieval_metrics(scores, families)['metrics']
        for key in ('precision_at_1', 'recall_at_5', 'adjacent_win_rate', 'complete_ordering', 'positive_vs_hard_win_rate'):
            self.assertEqual(reversed_metrics[key], 0)
        self.assertLess(reversed_metrics['ndcg_at_11'], 1)

    def test_ties_receive_average_retrieval_credit_without_positive_first_bias(self):
        families = [{'family_id': 'a', 'domain': 'Books'}, {'family_id': 'b', 'domain': 'Movies'}]
        report = retrieval_metrics(np.zeros((2, 22)), families)
        self.assertAlmostEqual(report['metrics']['precision_at_1'], 1 / 22)
        self.assertAlmostEqual(report['metrics']['recall_at_5'], 5 / 22)
        self.assertEqual(report['metrics']['adjacent_win_rate'], 0)
        self.assertEqual(report['metrics']['complete_ordering'], 0)
        for side in report['by_domain'].values():
            self.assertAlmostEqual(side['precision_at_1'], 1 / 22)


if __name__ == '__main__':
    unittest.main()
