import unittest

from utils.evaluate_v12_mixed import pair_metrics, verify_score


class MixedEvaluationTests(unittest.TestCase):
    def test_paper_average_and_frozen_mixture_are_distinct(self):
        metrics = pair_metrics([.8, .8], [.7, .9], [.9, .7], [True, True], ['gold', 'baseline'])
        self.assertEqual(metrics['winrate'], .5)
        self.assertEqual(metrics['mixed_winrate'], 1)
        self.assertEqual(metrics['gold_winrate'], .5)
        self.assertEqual(metrics['baseline_winrate'], .5)

    def test_relevant_alternatives_are_excluded_and_ties_lose(self):
        metrics = pair_metrics([.8, .8], [.8, .1], [.7, .1], [True, False], ['gold', 'baseline'])
        self.assertEqual(metrics['n_strict_pairs'], 1)
        self.assertEqual(metrics['winrate'], .5)
        self.assertEqual(metrics['mixed_winrate'], 0)

    def test_missing_strict_pairs_and_misalignment_fail(self):
        with self.assertRaises(ValueError):
            pair_metrics([.8], [.7], [.6], [False], ['gold'])
        with self.assertRaises(ValueError):
            pair_metrics([.8], [], [.6], [True], ['gold'])

    def test_reuses_first_seed_only_for_unchanged_model_and_approved_manifest(self):
        spec = {'model_path': '/models/checkpoint', 'model_mtime_ns': 123}
        saved = {'spec': spec.copy(), 'signature': {'manifest_sha256': 'first-seed', 'model_mtime_ns': 123}}
        manifest = {'previous_manifest_sha256': ['first-seed']}
        verify_score(saved, spec, manifest, 'five-seeds')
        with self.assertRaises(ValueError):
            verify_score(saved, spec, {}, 'five-seeds')
        with self.assertRaises(ValueError):
            verify_score(saved, dict(spec, model_mtime_ns=124), manifest, 'five-seeds')
        with self.assertRaises(ValueError):
            verify_score(saved, dict(spec, model_path='/models/other'), manifest, 'five-seeds')


if __name__ == '__main__':
    unittest.main()
