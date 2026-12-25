"""Check LambdaLoss against scalar paper equations and numerical gradients."""
import math
import unittest
import torch
from torch.nn import functional as F
from utils.lambdaloss_multiconir import ndcg_loss2pp, lambdaloss_objective


def scalar_loss(scores, distances, ids):
    terms = []
    for row in range(len(scores)):
        order = sorted(range(8), key=lambda i: (-scores[row, i].item(), ids[row][i]))
        ranks = {item: rank + 1 for rank, item in enumerate(order)}
        gains = [2 ** (10 - d) - 1 for d in distances[row].tolist()]
        ideal = sum(g / math.log2(rank + 2) for rank, g in enumerate(sorted(gains, reverse=True)))
        pairs = []
        for i in range(8):
            for j in range(8):
                if distances[row, i] < distances[row, j]:
                    gap = abs(ranks[i] - ranks[j])
                    rho = abs(1 / math.log2(ranks[i] + 1) - 1 / math.log2(ranks[j] + 1))
                    delta = 1 / math.log2(gap + 1) - 1 / math.log2(gap + 2)
                    weight = abs(gains[i] - gains[j]) / ideal * (rho + 5 * delta)
                    pairs.append(weight * F.softplus(scores[row, j] - scores[row, i]) / math.log(2))
        if len(pairs) != 28:
            raise ValueError('Expected 28 pairs')
        terms.append(torch.stack(pairs).sum())
    return torch.stack(terms).mean()


class LambdaLossTests(unittest.TestCase):
    def setUp(self):
        self.scores = torch.randn(4, 8, generator=torch.Generator().manual_seed(47), dtype=torch.float64, requires_grad=True)
        self.distances = torch.tensor([[0, 10, 3, 5, 6, 1, 2, 8]] * 4, dtype=torch.float64)
        self.ids = [[f'doc-{i}' for i in (5, 2, 4, 7, 6, 0, 1, 3)]] * 4

    def test_paper_equations_and_gradients(self):
        actual = ndcg_loss2pp(self.scores, self.distances, self.ids)
        expected = scalar_loss(self.scores, self.distances, self.ids)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(actual, self.scores)[0], torch.autograd.grad(expected, self.scores)[0], rtol=1e-12, atol=1e-12)

    def test_numerical_gradient(self):
        self.assertTrue(torch.autograd.gradcheck(lambda x: ndcg_loss2pp(x, self.distances, self.ids), (self.scores,)))

    def test_ties_use_ids_and_preserve_permutation(self):
        scores = torch.zeros_like(self.scores, requires_grad=True)
        actual = ndcg_loss2pp(scores, self.distances, self.ids)
        torch.testing.assert_close(actual, scalar_loss(scores, self.distances, self.ids))
        p = [7, 2, 5, 0, 1, 6, 3, 4]
        permuted = ndcg_loss2pp(scores[:, p], self.distances[:, p], [[row[i] for i in p] for row in self.ids])
        torch.testing.assert_close(actual, permuted)
        torch.testing.assert_close(torch.autograd.grad(actual, scores)[0], torch.autograd.grad(permuted, scores)[0])

    def test_extreme_scores_are_finite(self):
        scores = (self.scores.detach() * 10000).requires_grad_()
        loss = ndcg_loss2pp(scores, self.distances, self.ids)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, scores)[0]).all())

    def test_cross_family_scores_have_zero_gradient(self):
        scores = torch.randn(4, 32, generator=torch.Generator().manual_seed(9), requires_grad=True)
        distances = torch.full((4, 32), float('nan'))
        for i in range(4):
            distances[i, i * 8:(i + 1) * 8] = self.distances[i].float()
        ids = [f'{row}-{doc}' for row in range(4) for doc in self.ids[row]]
        actual, ordinary = lambdaloss_objective(scores, distances, {'score_scale': 20}, ids)
        expected = scalar_loss(torch.stack([scores[i, i * 8:(i + 1) * 8] * 20 for i in range(4)]), self.distances, [ids[i * 8:(i + 1) * 8] for i in range(4)])
        torch.testing.assert_close(actual, expected)
        gradient = torch.autograd.grad(actual, scores)[0]
        self.assertEqual(torch.count_nonzero(gradient[torch.isnan(distances)]).item(), 0)
        torch.testing.assert_close(ordinary, F.cross_entropy(scores * 20, torch.arange(4) * 8))

    def test_invalid_grades_fail(self):
        for value in (float('nan'), -1, 11, 0.5, 0):
            invalid = self.distances.clone()
            invalid[0, 1] = value
            with self.assertRaises(ValueError):
                ndcg_loss2pp(self.scores, invalid, self.ids)


if __name__ == '__main__':
    unittest.main()
