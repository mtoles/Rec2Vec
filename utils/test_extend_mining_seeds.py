import unittest

import numpy as np

from utils.extend_mining_seeds import conditions, exact_p_greater, win_counts


class MiningExtensionTests(unittest.TestCase):
    def test_plan_has_sixteen_matched_new_seeds_for_both_modalities(self):
        rows = conditions()
        self.assertEqual(len(rows), 64)
        for modality in ('text', 'multimodal'):
            for group in ('labeled', 'baseline-bm25' if modality == 'text' else 'baseline'):
                selected = [r for r in rows if r.modality == modality and r.negs == group]
                self.assertEqual({r.seed for r in selected}, set(range(47, 63)))
                self.assertTrue(all(r.alpha == 0 and r.V == 1 and r.split == 'val' for r in selected))

    def test_exact_pvalues_enumerate_the_null_including_ties(self):
        self.assertEqual(exact_p_greater([1, 1]), .25)
        self.assertEqual(exact_p_greater([-1, -1]), 1)
        self.assertEqual(exact_p_greater([1, -1]), .75)
        self.assertEqual(exact_p_greater([0, 0]), 1)
        self.assertEqual(exact_p_greater([1, 1, 0]), .25)

    def test_metric_counts_keep_both_hard_sources_and_strict_population(self):
        scores = np.array([[3., 2., 4., 1.], [0., 2., 2., 3.]])
        result = win_counts(scores, np.array([True, False]))
        self.assertEqual(result['denominator'], 2)
        self.assertEqual(result['counts'], dict(triple_complete=1, pairwise_precision=1))
        self.assertEqual(result['metrics'], dict(triple_complete=.5, pairwise_precision=.5))

    def test_invalid_seed_differences_fail(self):
        with self.assertRaises(ValueError):
            exact_p_greater([])
        with self.assertRaises(ValueError):
            exact_p_greater([.5, 1.])


if __name__ == '__main__':
    unittest.main()
