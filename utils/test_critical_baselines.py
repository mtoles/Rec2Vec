"""Verify native ListNet grades and matched negative-selection controls."""

import math
import unittest

import torch

from utils.critical_baselines import bm25_selection, esci_listnet_objective, random_training_rows


class CriticalBaselineTests(unittest.TestCase):
    def test_listnet_gradient_uses_native_distance_and_original_condition_count(self):
        scores = torch.zeros(2, 4, requires_grad=True)
        distances = torch.tensor([2., float('nan')])
        selected = [{'conditions': 12}, {'conditions': 9}]
        loss, _ = esci_listnet_objective(scores, distances, selected)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        expected = torch.zeros(2, 4)
        for row, gap in enumerate((2, 9)):
            positive = math.exp(gap) / (1 + math.exp(gap))
            expected[row, row] = 10 * (.5 - positive)
            expected[row, row + 2] = -expected[row, row]
        torch.testing.assert_close(scores.grad, expected)

    def test_listnet_rejects_impossible_violation_count(self):
        with self.assertRaises(ValueError):
            esci_listnet_objective(torch.zeros(1, 2), torch.tensor([3.]), [{'conditions': 2}])

    def test_random_sampling_preserves_examples_and_uses_only_training_pool(self):
        rows = []
        for i in range(8):
            for measured in (True, False):
                rows.append({'query': f'query {i}', 'positive': f'positive {i}',
                             'negative': f'hard {i}' if measured else f'easy {i}',
                             'distance': 2 if measured else None})
        batches = [[i for i in range(0, 16, 2)], [i for i in range(1, 16, 2)]]
        result = random_training_rows(rows, [batches])
        self.assertEqual(result, random_training_rows(rows, [batches]))
        pool = {row['positive'] for row in rows} | {row['negative'] for row in rows if row['distance'] is None}
        for original, updated in zip(rows, result):
            self.assertEqual(original['query'], updated['query'])
            self.assertEqual(original['positive'], updated['positive'])
            self.assertIsNone(updated['distance'])
            if original['distance'] is None:
                self.assertEqual(original, updated)
            else:
                self.assertIn(updated['negative'], pool)

    def test_bm25_never_selects_other_family_documents(self):
        families = [{'split': 'train', 'family_id': f'f{i}', 'rephrased_query': 'zebra',
                     'positive_example': f'zebra positive {i}',
                     'hard_negatives': [f'{"zebra" if j == 9 else "horse"} family {i} item {j}' for j in range(10)]}
                    for i in range(2)]
        selection = bm25_selection(families)
        for family in families:
            indices = selection[family['family_id']]
            self.assertEqual(len(set(indices)), 7)
            self.assertEqual(indices[0], 9)
            self.assertTrue(all(0 <= i < 10 for i in indices))
        families[0]['split'] = 'test'
        with self.assertRaises(ValueError):
            bm25_selection(families)


if __name__ == '__main__':
    unittest.main()
