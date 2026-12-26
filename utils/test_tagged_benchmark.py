import unittest

import numpy as np
import torch
from torch.nn import functional as F

from utils.tagged_benchmark_losses import TaggedBenchmarkLoss
from utils.tagged_benchmark_metrics import ranking_values, recall_values


class TaggedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.embeddings = F.normalize(torch.randn(36, 12, generator=torch.Generator().manual_seed(42)), dim=1)
        self.distances = torch.full((4, 32), 3.)
        self.distances[torch.arange(4), torch.arange(4) * 8] = 0
        self.distances[0, 8] = 0
        self.conditions = torch.full((4,), 5.)
        self.ids = [str(index) for index in range(32)]

    def objective(self, method, **kwargs):
        return TaggedBenchmarkLoss(torch.nn.Identity(), dict(method=method, score_scale=20., margin=.5,
                                                             alpha=1., V=20., **kwargs))

    def test_infonce_uses_both_matching_documents_as_positive_targets(self):
        actual = self.objective('InfoNCE')(self.embeddings, self.distances, self.conditions, self.ids)
        scores = 20 * self.embeddings[:4] @ self.embeddings[4:].T
        logp = F.log_softmax(scores, dim=1)
        expected = -(logp[0, [0, 8]].mean() + logp[1, 8] + logp[2, 16] + logp[3, 24]) / 4
        torch.testing.assert_close(actual, expected)

    def test_gold_mse_uses_exact_cross_query_distances_including_zero(self):
        actual = self.objective('MSE-GOLD')(self.embeddings, self.distances, self.conditions, self.ids)
        scores = self.embeddings[:4] @ self.embeddings[4:].T
        margins = scores[torch.arange(4), torch.arange(4) * 8, None] - scores
        own = torch.arange(32)[None, :] // 8 == torch.arange(4)[:, None]
        source = torch.zeros_like(own)
        source[torch.arange(4), torch.arange(4) * 8] = True
        errors = (margins - self.distances / 20).square()
        expected = .5 * errors[own & ~source].mean() + .5 * errors[~own].mean()
        torch.testing.assert_close(actual, expected)

    def test_binary_siglip_uses_cross_query_matches_as_positive(self):
        objective = self.objective('SigLIP')
        actual = objective(self.embeddings, self.distances, self.conditions, self.ids)
        scores = self.embeddings[:4] @ self.embeddings[4:].T
        logits = objective.inner.logit_scale.exp() * scores + objective.inner.logit_bias
        errors = F.binary_cross_entropy_with_logits(logits, (self.distances == 0).float(), reduction='none')
        own = torch.arange(32)[None, :] // 8 == torch.arange(4)[:, None]
        torch.testing.assert_close(actual, .5 * errors[own].mean() + .5 * errors[~own].mean())

    def test_recall_handles_multiple_matches_and_score_ties(self):
        scores = np.array([.9, .9, .8, .7])
        relevant = np.array([True, False, True, False])
        self.assertEqual(recall_values(scores, relevant, 1), .25)
        self.assertEqual(recall_values(scores, relevant, 2), .5)
        self.assertEqual(recall_values(scores, relevant, 3), 1.)

    def test_ordering_does_not_impose_order_between_equal_grades(self):
        self.assertEqual(ranking_values(np.array([4., 2., 3., 1.]), np.array([0, 1, 1, 2])), (1., 1.))
        monotonicity, complete = ranking_values(np.array([4., 1., 3., 2.]), np.array([0, 1, 1, 2]))
        self.assertLess(monotonicity, 1.)
        self.assertEqual(complete, 0.)


if __name__ == '__main__':
    unittest.main()
