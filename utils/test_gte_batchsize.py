"""Check matched optimizer updates and independent batch-size loss calculations."""

import math
import unittest

import torch

from utils.gte_batchsize import split_updates
from utils.gte_text import objective


class BatchSizeTests(unittest.TestCase):
    def test_preserves_reference_optimizer_updates_and_partial_tail(self):
        batches = [list(range(start, start + 32)) for start in range(0, 128, 32)]
        batches += [list(range(128, 160)), list(range(160, 169)), [169]]
        for size in (32, 16, 8, 4, 2, 1):
            updates = split_updates(batches, size)
            self.assertEqual(len(updates), 2)
            self.assertEqual([i for b in updates[0] for i in b], list(range(128)))
            self.assertEqual([i for b in updates[1] for i in b], list(range(128, 170)))
            self.assertTrue(all(0 < len(b) <= size for group in updates for b in group))

    def test_single_query_signed_loss_and_gradient(self):
        for value in (-5, 5):
            scores = torch.tensor([[.2, .1]], requires_grad=True)
            loss, ordinary = objective(scores, torch.tensor([2.]), 4, value)
            offset = math.copysign(1., value) * 4 * math.log1p(2 / abs(value))
            negative = 20 * (scores[0, 1] - scores[0, 0]) + offset
            expected = torch.nn.functional.softplus(negative)
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(torch.autograd.grad(loss, scores)[0],
                                       torch.autograd.grad(expected, scores)[0])
            torch.testing.assert_close(ordinary, torch.nn.functional.softplus(
                20 * (scores[0, 1] - scores[0, 0])))

    def test_accumulated_loss_weights_examples_not_microbatches(self):
        parameter = torch.tensor(.3, requires_grad=True)
        batches = [[0, 1, 2], [3]]
        summed = sum(torch.stack([(parameter - i) ** 2 for i in batch]).mean() * len(batch) / 4
                     for batch in batches)
        reference = torch.stack([(parameter - i) ** 2 for i in range(4)]).mean()
        torch.testing.assert_close(summed, reference)
        torch.testing.assert_close(torch.autograd.grad(summed, parameter)[0],
                                   torch.autograd.grad(reference, parameter)[0])


if __name__ == '__main__':
    unittest.main()
