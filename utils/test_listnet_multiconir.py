"""Check ListNet targets, gradients, and exclusion of ungraded documents."""

import math
import unittest

import torch

from utils.listnet_multiconir import listnet_objective


class ListNetTests(unittest.TestCase):
    def setUp(self):
        self.distances = torch.full((4, 32), float('nan'))
        for query in range(4):
            self.distances[query, query * 8:(query + 1) * 8] = torch.tensor([0, 1, 2, 4, 6, 7, 9, 10])
        self.config = {'score_scale': 20.0}

    def test_uniform_scores_and_analytic_gradient(self):
        scores = torch.zeros(4, 32, requires_grad=True)
        loss, ordinary = listnet_objective(scores, self.distances, self.config)
        self.assertAlmostEqual(loss.item(), math.log(8), places=6)
        self.assertAlmostEqual(ordinary.item(), math.log(32), places=6)
        loss.backward()
        distances = [0, 1, 2, 4, 6, 7, 9, 10]
        denominator = sum(math.exp(-d) for d in distances)
        expected = torch.zeros_like(scores)
        for query in range(4):
            for index, distance in enumerate(distances):
                expected[query, query * 8 + index] = 5 * (1 / 8 - math.exp(-distance) / denominator)
        torch.testing.assert_close(scores.grad, expected)

    def test_matched_distribution_is_stationary(self):
        scores = torch.nan_to_num(-self.distances, nan=100) / 20
        scores.requires_grad_()
        loss, _ = listnet_objective(scores, self.distances, self.config)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.zeros_like(scores), atol=1e-6, rtol=0)
        altered = scores.detach().clone()
        altered[torch.isnan(self.distances)] = -100
        altered_loss, _ = listnet_objective(altered, self.distances, self.config)
        torch.testing.assert_close(loss, altered_loss)

    def test_preference_reversal_increases_loss(self):
        correct = torch.nan_to_num(-self.distances, nan=0) / 20
        correct_loss, _ = listnet_objective(correct, self.distances, self.config)
        reversed_loss, _ = listnet_objective(-correct, self.distances, self.config)
        self.assertGreater(reversed_loss.item(), correct_loss.item())

    def test_invalid_labels_fail(self):
        self.distances[0, 8] = 10
        with self.assertRaises(ValueError):
            listnet_objective(torch.zeros(4, 32), self.distances, self.config)


if __name__ == '__main__':
    unittest.main()
