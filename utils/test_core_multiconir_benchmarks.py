"""Verify per-metric three-seed selection without using test scores."""

import unittest

import pandas as pd

from utils.core_multiconir_benchmarks import METRICS, select_metric_cells, formatted_table


class GoldSelectionTests(unittest.TestCase):
    def inputs(self):
        cells, rows = [], []
        for order, key in enumerate(('a', 'b')):
            paths = [f'{key}_{seed}' for seed in (42, 43, 44)]
            cells.append(dict(style='ours-mse-batched', grid_order=order, configs=paths))
            for seed, path in zip((42, 43, 44), paths):
                values = {metric: .4 for metric in METRICS}
                values['precision_at_1'] = (1 if seed == 42 else 0) if key == 'a' else .5
                values['recall_at_5'] = .9 if key == 'a' else .8
                rows.append(dict(config=path, seed=seed, **values))
        return dict(styles=['ours-mse-batched'], cells=cells), pd.DataFrame(rows)

    def test_uses_three_seed_mean_and_selects_each_metric(self):
        plan, frame = self.inputs()
        selected, grid = select_metric_cells(plan, frame)
        self.assertEqual(selected['ours-mse-batched']['precision_at_1']['grid_order'], 1)
        self.assertEqual(selected['ours-mse-batched']['recall_at_5']['grid_order'], 0)
        self.assertEqual(selected['ours-mse-batched']['ndcg_at_11']['grid_order'], 0)
        self.assertEqual(len(grid), 2)

    def test_rejects_missing_or_repeated_seed(self):
        plan, frame = self.inputs()
        with self.assertRaises(ValueError):
            select_metric_cells(plan, frame.iloc[1:])
        frame.loc[0, 'seed'] = 43
        with self.assertRaises(ValueError):
            select_metric_cells(plan, frame)

    def test_gold_deltas_use_the_matching_loss_baseline(self):
        table = pd.DataFrame({'precision_at_1': [80., 90., 60., 75., 70., 85.]},
                             index=['InfoNCE', 'InfoNCE-GOLD', 'MSE', 'MSE-GOLD', 'SigLIP', 'SigLIP-GOLD'])
        result = formatted_table(table)
        self.assertEqual(result.loc['InfoNCE', 'P@1'], '80.00')
        self.assertEqual(result.loc['MSE', 'P@1'], '60.00')
        self.assertEqual(result.loc['InfoNCE-GOLD', 'P@1'], '90.00 (+10.00)')
        self.assertEqual(result.loc['MSE-GOLD', 'P@1'], '75.00 (+15.00)')
        self.assertEqual(result.loc['SigLIP-GOLD', 'P@1'], '85.00 (+15.00)')


if __name__ == '__main__':
    unittest.main()
