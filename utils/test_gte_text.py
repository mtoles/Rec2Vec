"""Independent checks of GTE loss gradients and evaluation policies."""

import math
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from utils.gte_text import metrics, objective


class GteTextTests(unittest.TestCase):
    def test_vanilla_loss_and_gradient(self):
        scores = torch.tensor([[.2, -.1, .4, .3], [.1, .3, -.2, .2]], requires_grad=True)
        distances = torch.tensor([float('nan'), float('nan')])
        actual, ordinary = objective(scores, distances, 0, 1)
        expected = F.cross_entropy(scores * 20, torch.arange(2))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(ordinary, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, scores, retain_graph=True)[0],
                                   torch.autograd.grad(expected, scores)[0])

    def test_signed_own_negative_only(self):
        for value in (-.25, 5):
            scores = torch.tensor([[.2, -.1, .4, .3], [.1, .3, -.2, .2]], requires_grad=True)
            loss, _ = objective(scores, torch.tensor([2., float('nan')]), 4, value)
            offset = math.copysign(1., value) * 4 * math.log1p(2 / abs(value))
            first = torch.stack([scores[0, i] * 20 + (offset if i == 2 else 0) for i in range(4)])
            second = scores[1] * 20
            expected = (torch.logsumexp(first, 0) - first[0] +
                        torch.logsumexp(second, 0) - second[1]) / 2
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(torch.autograd.grad(loss, scores, retain_graph=True)[0],
                                       torch.autograd.grad(expected, scores)[0])

    def test_ties_and_strict_ordering_population(self):
        scores = np.array([[.8, .8, .4, .2], [.5, .6, .7, .1]])
        plan = {'documents': ['p', 'g', 'b', 'e'], 'corpus': [0, 1, 2, 3], 'queries': [
            {'query_id': 0, 'relevant': [0], 'ordering_ids': [0, 1, 2, 3], 'strict': True},
            {'query_id': 1, 'relevant': [0, 2], 'ordering_ids': [0, 1, 2, 3], 'strict': False}]}
        result = metrics(scores, plan)
        self.assertEqual(result['metrics']['precision_at_1'], .75)
        self.assertEqual(result['metrics']['recall_at_5'], 1)
        self.assertEqual(result['metrics']['paired_win_rate'], .5)
        self.assertEqual(result['metrics']['triple_complete'], .5)
        self.assertEqual(result['metrics']['relevance_monotonicity'], .75)
        self.assertEqual(result['strict_queries'], 1)


if __name__ == '__main__':
    unittest.main()
