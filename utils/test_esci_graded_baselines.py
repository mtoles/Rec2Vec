"""Check loss equivalence, native grades, and gradients for the ESCI adapters."""

import math
import unittest

import torch
from torch.nn import functional as F

from utils.esci_graded_baselines import esci_gienapp_objective, esci_lambdaloss_objective, ndcg_loss2pp_grades
from utils.lambdaloss_multiconir import ndcg_loss2pp


class ESCIGradedBaselineTests(unittest.TestCase):
    def test_generalized_lambda_matches_existing_multiconir_values_and_gradients(self):
        scores = torch.randn(3, 8, generator=torch.Generator().manual_seed(42), dtype=torch.float64, requires_grad=True)
        distances = torch.tensor([[0, 1, 3, 4, 5, 7, 8, 10]] * 3, dtype=torch.float64)
        ids = [[f'doc{i}' for i in range(8)]] * 3
        actual = ndcg_loss2pp_grades(scores, 10 - distances, ids)
        previous = ndcg_loss2pp(scores, distances, ids)
        torch.testing.assert_close(actual, previous, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual, scores)[0], torch.autograd.grad(previous, scores)[0], rtol=0, atol=0)

    def test_two_document_lambda_matches_scalar_equation_and_excludes_cross_rows(self):
        scores = torch.zeros(2, 4, requires_grad=True)
        distances = torch.tensor([2., float('nan')])
        rows = [{'conditions': 12, 'positive': 'p0', 'negative': 'n0'},
                {'conditions': 9, 'positive': 'p1', 'negative': 'n1'}]
        actual, _ = esci_lambdaloss_objective(scores, distances, rows)
        discount = 1 / math.log2(3)
        terms = []
        for i, (positive_grade, negative_grade) in enumerate(((12, 10), (9, 0))):
            positive_gain, negative_gain = 2 ** positive_grade - 1, 2 ** negative_grade - 1
            weight = (positive_gain - negative_gain) / (positive_gain + discount * negative_gain) * 6 * (1 - discount)
            terms.append(weight * F.softplus(20 * (scores[i, i + 2] - scores[i, i])) / math.log(2))
        expected = torch.stack(terms).mean()
        torch.testing.assert_close(actual, expected)
        gradient = torch.autograd.grad(actual, scores)[0]
        torch.testing.assert_close(gradient, torch.autograd.grad(expected, scores)[0])
        self.assertEqual(torch.count_nonzero(gradient[torch.tensor([[False, True, False, True], [True, False, True, False]])]).item(), 0)

    def test_gienapp_released_broadcasting_and_target_gradients(self):
        generator = torch.Generator().manual_seed(43)
        raw = [torch.randn(4, 7, generator=generator, requires_grad=True) for _ in range(3)]
        embeddings = [F.normalize(t, dim=1) for t in raw]
        q, p, n = embeddings
        scores = q @ torch.cat((p, n)).T
        actual, _ = esci_gienapp_objective(scores, torch.tensor([1., 3., float('nan'), 8.]), embeddings)
        margin = (q * p).sum(dim=1) - (q * n).sum(dim=1)
        target = (p @ n.T + 1) / 2
        expected = torch.stack([(margin[j] - target[i, j]).square() for i in range(4) for j in range(4)]).mean()
        torch.testing.assert_close(actual, expected)
        actual_gradient = torch.autograd.grad(actual, raw, retain_graph=True)
        expected_gradient = torch.autograd.grad(expected, raw, retain_graph=True)
        for a, b in zip(actual_gradient, expected_gradient):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        detached = (margin[None, :] - target.detach()).square().mean()
        detached_gradient = torch.autograd.grad(detached, raw)
        self.assertGreater(max((a - b).abs().max().item() for a, b in zip(actual_gradient, detached_gradient)), 1e-4)

    def test_invalid_grades_fail(self):
        with self.assertRaises(ValueError):
            ndcg_loss2pp_grades(torch.zeros(1, 2), torch.tensor([[1., -1.]]), [['p', 'n']])


if __name__ == '__main__':
    unittest.main()
