import unittest

import torch

from utils.hybrid import Evaluation, WEIGHTS, average_parameters, average_scores


class HybridTests(unittest.TestCase):
    def test_weight_grid_includes_extrapolation_and_endpoints(self):
        self.assertEqual(len(WEIGHTS), 31)
        self.assertEqual(WEIGHTS[0], -1.5)
        self.assertEqual(WEIGHTS[-1], 1.5)
        self.assertIn(0, WEIGHTS)
        self.assertIn(1, WEIGHTS)

    def test_parameter_interpolation_and_extrapolation(self):
        baseline = {'weight': torch.tensor([2., 4.]), 'counter': torch.tensor(3)}
        gold = {'weight': torch.tensor([6., 8.]), 'counter': torch.tensor(3)}
        target = {name: torch.empty_like(value) for name, value in baseline.items()}
        for weight, expected in ((0, [2., 4.]), (1, [6., 8.]), (.5, [4., 6.]),
                                 (-1.5, [-4., -2.]), (1.5, [8., 10.])):
            average_parameters(target, baseline, gold, weight)
            torch.testing.assert_close(target['weight'], torch.tensor(expected))
            self.assertEqual(target['counter'], 3)
        torch.testing.assert_close(baseline['weight'], torch.tensor([2., 4.]))
        torch.testing.assert_close(gold['weight'], torch.tensor([6., 8.]))

    def test_mismatched_integer_buffers_fail(self):
        with self.assertRaises(ValueError):
            average_parameters({'counter': torch.tensor(0)}, {'counter': torch.tensor(1)},
                               {'counter': torch.tensor(2)}, .5)

    def test_full_corpus_ranking_changes_at_hybrid_midpoint(self):
        plan = dict(documents=['positive', 'gold', 'baseline', 'other'], cutoff=1,
                    corpora={'mixed': [0, 1, 2, 3]}, queries=[dict(query_id='q', positive=0, relevant=[0])])
        evaluation = Evaluation(plan, {'q': dict(gold='gold', baseline='baseline')},
                                {'q': dict(d_baseline=1)}, 'cpu')
        baseline = torch.tensor([[.7, .8, .0, .1]])
        gold = torch.tensor([[.7, .0, .8, .1]])
        self.assertEqual(evaluation.measure(baseline)[0]['recall'], 0)
        self.assertEqual(evaluation.measure(gold)[0]['recall'], 0)
        metrics, _, _ = evaluation.measure(average_scores(baseline, gold, .5))
        self.assertEqual(metrics['recall'], 1)
        self.assertEqual(metrics['winrate'], 1)
        self.assertIs(average_scores(baseline, gold, 0), baseline)
        self.assertIs(average_scores(baseline, gold, 1), gold)

    def test_relevance_intersection_strict_subset_and_ties(self):
        plan = dict(documents=['positive', 'gold', 'baseline', 'outside'], cutoff=1,
                    corpora={'mixed': [0, 1, 2]},
                    queries=[dict(query_id='a', positive=0, relevant=[0, 3]),
                             dict(query_id='b', positive=0, relevant=[0])])
        pairs = {key: dict(gold='gold', baseline='baseline') for key in ('a', 'b')}
        labels = {'a': dict(d_baseline=1), 'b': dict(d_baseline=0)}
        evaluation = Evaluation(plan, pairs, labels, 'cpu')
        metrics, recalls, _ = evaluation.measure(torch.tensor([[.5, .5, .4, .9], [.1, .3, .2, .9]]))
        self.assertEqual(metrics['winrate'], .5)
        self.assertEqual(recalls[1], 0)
        self.assertEqual(evaluation.relevant_counts[0], 1)


if __name__ == '__main__':
    unittest.main()
