"""Verify the MultiConIR adapter against the released loss and its gradients."""

import unittest

import torch
from torch.nn import functional as F

from third_party.gienapp.loss import MarginLoss
from utils.gienapp_multiconir import triplet_embeddings


class GienappAdapterTests(unittest.TestCase):
    def test_existing_examples_are_repeated_without_new_documents(self):
        embeddings = torch.arange(36 * 3, dtype=torch.float32).reshape(36, 3)
        queries, positives, negatives = triplet_embeddings(embeddings)
        for query in range(4):
            for hard in range(7):
                row = query * 7 + hard
                torch.testing.assert_close(queries[row], embeddings[query])
                torch.testing.assert_close(positives[row], embeddings[4 + query * 8])
                torch.testing.assert_close(negatives[row], embeddings[5 + query * 8 + hard])

    def test_released_distributed_equation_and_full_gradient(self):
        embeddings = torch.randn(36, 11, generator=torch.Generator().manual_seed(42), requires_grad=True)
        queries, positives, negatives = triplet_embeddings(embeddings)
        actual = MarginLoss(target='distributed', in_batch=False, error_fn='l2')(queries, positives, negatives)
        q, p, n = [F.normalize(x, dim=1) for x in (queries, positives, negatives)]
        margin = (q * p).sum(dim=1) - (q * n).sum(dim=1)
        target = (p @ n.T + 1) / 2
        expected = torch.stack([(margin[j] - target[i, j]).square()
                                for i in range(28) for j in range(28)]).mean()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
        actual_gradient = torch.autograd.grad(actual, embeddings, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(expected, embeddings, retain_graph=True)[0]
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-5, atol=3e-7)
        detached = (margin[None, :] - target.detach()).square().mean()
        detached_gradient = torch.autograd.grad(detached, embeddings)[0]
        self.assertGreater((actual_gradient - detached_gradient).abs().max().item(), 1e-4)

    def test_invalid_batch_shape_fails(self):
        with self.assertRaises(ValueError):
            triplet_embeddings(torch.zeros(35, 8))


if __name__ == '__main__':
    unittest.main()
