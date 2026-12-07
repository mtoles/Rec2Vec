import unittest

import pandas as pd

from utils.plot_v12_mixed import summarize


class FiveSeedSummaryTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([dict(style='v12', negs='labeled', alpha=1, V=5, seed=seed,
                                  winrate=value, recall=value)
                             for seed, value in zip(range(42, 47), (.70, .72, .74, .76, .78))])

    def test_mean_and_seed_uncertainty(self):
        row = summarize(self.frame()).iloc[0]
        self.assertAlmostEqual(row['recall'], .74)
        self.assertEqual(row['seeds'], 5)
        self.assertGreater(row['recall_lower'], .700)
        self.assertLess(row['recall_lower'], .701)
        self.assertGreater(row['recall_upper'], .779)
        self.assertLess(row['recall_upper'], .780)

    def test_missing_seed_fails(self):
        with self.assertRaises(ValueError):
            summarize(self.frame().iloc[:-1])

    def test_single_seed_preview_is_explicit_and_has_no_seed_interval(self):
        frame = self.frame().iloc[[0]]
        row = summarize(frame, seeds=(42,)).iloc[0]
        self.assertEqual(row['seeds'], 1)
        self.assertAlmostEqual(row['recall'], .70)
        self.assertEqual(row['recall_lower'], row['recall_upper'])
        with self.assertRaises(ValueError):
            summarize(self.frame(), seeds=(42,))

    def test_duplicate_seed_fails_even_with_all_seeds_present(self):
        frame = self.frame()
        with self.assertRaises(ValueError):
            summarize(pd.concat([frame, frame.iloc[[0]]], ignore_index=True))


if __name__ == '__main__':
    unittest.main()
