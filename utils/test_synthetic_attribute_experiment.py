import unittest

import numpy as np
import torch
from torch import nn
from sentence_transformers import util

from utils.graded_losses import BatchGradedMarginMSELoss
from utils.synthetic_attributes import generate
from utils.synthetic_attribute_protocol import make_batches, ndcg
from utils.synthetic_attribute_probes import holm, paired_statistics


class SyntheticExperimentTest(unittest.TestCase):
    def test_full_distance_loss_and_gradients(self):
        generator = torch.Generator().manual_seed(11)
        embeddings = [torch.randn(count, 9, generator=generator, requires_grad=True) for count in (4, 4, 28)]
        distances = torch.randint(1, 20, (4, 32), generator=generator).float() / 40
        distances[torch.arange(4), torch.arange(4)] = 0
        distances[0, 1] = 0
        designated = torch.zeros((4, 32), dtype=torch.bool)
        for query in range(4):
            designated[query, 4 + 7 * query:4 + 7 * (query + 1)] = True
        for binary in (True, False):
            objective = BatchGradedMarginMSELoss(nn.Identity(), .25, binary=binary)
            actual = objective.compute_loss_from_embeddings(embeddings, distances[designated], designated,
                                                            candidate_targets=distances)
            scores = util.cos_sim(embeddings[0], torch.cat(embeddings[1:]))
            own, other = [], []
            for query in range(4):
                for document in range(32):
                    if query == document:
                        continue
                    target = (0. if distances[query, document] == 0 else .25) if binary else distances[query, document]
                    term = (scores[query, query] - scores[query, document] - target).square()
                    (own if designated[query, document] else other).append(term)
            expected = .5 * (torch.stack(own).mean() + torch.stack(other).mean())
            torch.testing.assert_close(actual, expected)
            for first, second in zip(torch.autograd.grad(actual, embeddings, retain_graph=True),
                                     torch.autograd.grad(expected, embeddings, retain_graph=True)):
                torch.testing.assert_close(first, second)

    def test_ndcg_ideal_and_tied_scores(self):
        distance = np.array([[0, 1, 2]])
        np.testing.assert_allclose(ndcg([[3., 2., 1.]], distance, [2]), [1.])
        discounts = 1 / np.log2(np.arange(3) + 2)
        expected = discounts.sum() / (np.array([2., 1., 0.]) @ discounts)
        np.testing.assert_allclose(ndcg([[1., 1., 1.]], distance, [2]), [expected])
        self.assertLess(ndcg([[1., 2., 3.]], distance, [2])[0], 1)

    def test_batch_coverage_and_candidates(self):
        rows, _ = generate(80, 8)
        queries, negatives = make_batches(rows)
        self.assertEqual(sorted(queries.ravel().tolist()), list(range(80)))
        self.assertEqual(negatives.shape, (20, 28))
        for positive, negative in zip(queries, negatives):
            self.assertEqual(len(set(np.r_[positive, negative])), 32)

    def test_paired_statistics_and_multiple_testing(self):
        result = paired_statistics(np.zeros(5), np.arange(1, 6) / 100)
        self.assertAlmostEqual(result['mean_delta'], .03)
        self.assertEqual(result['p_one_sided_sign_flip'], 1 / 32)
        np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])


if __name__ == '__main__':
    unittest.main()
