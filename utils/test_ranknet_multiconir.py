"""Verify RankNet pair coverage, independent gradients, and trainer integration."""

import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from utils.multiconir import batch_plan, materialize_batch, validate_families
from utils.multiconir_training import distance_tensor
from utils.ranknet_multiconir import ranknet_objective


class RankNetTests(unittest.TestCase):
    def setUp(self):
        self.distances = torch.full((4, 32), float('nan'))
        for query in range(4):
            self.distances[query, query * 8:(query + 1) * 8] = torch.tensor([0, 7, 2, 10, 1, 6, 9, 4])
        self.config = {'score_scale': 20.0}

    def test_uniform_scores_and_analytic_gradient(self):
        scores = torch.zeros(4, 32, requires_grad=True)
        loss, ordinary = ranknet_objective(scores, self.distances, self.config)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertAlmostEqual(ordinary.item(), math.log(32), places=6)
        loss.backward()
        expected = torch.zeros_like(scores)
        for query in range(4):
            for index in range(8):
                row = self.distances[query, query * 8:(query + 1) * 8]
                better = int((row < row[index]).sum())
                worse = int((row > row[index]).sum())
                expected[query, query * 8 + index] = 20 * (better - worse) / (2 * 112)
        torch.testing.assert_close(scores.grad, expected)

    def test_independent_bce_value_and_gradient(self):
        scores = torch.randn(4, 32, generator=torch.Generator().manual_seed(17), requires_grad=True)
        actual, _ = ranknet_objective(scores, self.distances, self.config)
        losses = []
        for query in range(4):
            own = range(query * 8, (query + 1) * 8)
            for a in own:
                for b in own:
                    if self.distances[query, a] < self.distances[query, b]:
                        difference = 20 * (scores[query, a] - scores[query, b])
                        losses.append(F.binary_cross_entropy_with_logits(difference, torch.ones_like(difference)))
        self.assertEqual(len(losses), 112)
        expected = torch.stack(losses).mean()
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual, scores, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, scores)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_hard_negative_pairs_and_cross_family_exclusion(self):
        scores = torch.nan_to_num(-self.distances, nan=0) / 20
        correct, _ = ranknet_objective(scores, self.distances, self.config)
        swapped = scores.clone()
        swapped[0, 1], swapped[0, 2] = scores[0, 2], scores[0, 1]
        incorrect, _ = ranknet_objective(swapped, self.distances, self.config)
        self.assertGreater(incorrect.item(), correct.item())
        scores[torch.isnan(self.distances)] = 100
        altered, _ = ranknet_objective(scores, self.distances, self.config)
        torch.testing.assert_close(correct, altered)

    def test_document_permutation_and_query_offset_invariance(self):
        scores = torch.randn(4, 32, generator=torch.Generator().manual_seed(3))
        actual, _ = ranknet_objective(scores, self.distances, self.config)
        permuted_scores, permuted_distances = scores.clone(), self.distances.clone()
        permutation = torch.tensor([0, 4, 7, 2, 1, 6, 3, 5])
        for query in range(4):
            own = torch.arange(query * 8, (query + 1) * 8)
            permuted_scores[query, own] = scores[query, own[permutation]] + query
            permuted_distances[query, own] = self.distances[query, own[permutation]]
        altered, _ = ranknet_objective(permuted_scores, permuted_distances, self.config)
        torch.testing.assert_close(actual, altered)

    def test_extreme_scores_have_finite_loss_and_gradients(self):
        scores = (torch.randn(4, 32, generator=torch.Generator().manual_seed(1)) * 1000).requires_grad_()
        loss, _ = ranknet_objective(scores, self.distances, self.config)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_duplicate_grades_and_invalid_inputs_fail(self):
        duplicate = self.distances.clone()
        duplicate[0, 1] = duplicate[0, 2]
        unmeasured = self.distances.clone()
        unmeasured[0, 8] = 10
        for distances in (duplicate, unmeasured):
            with self.assertRaises(ValueError):
                ranknet_objective(torch.zeros(4, 32), distances, self.config)
        with self.assertRaises(ValueError):
            ranknet_objective(torch.zeros(4, 31), self.distances, self.config)
        with self.assertRaises(ValueError):
            ranknet_objective(torch.full((4, 32), float('nan')), self.distances, self.config)

    def test_actual_training_batches_and_embedding_backward(self):
        from datasets import load_from_disk

        root = Path(__file__).resolve().parents[1]
        families = load_from_disk(str(root / 'dataset/processed/multiconir-60-20-20/families')).to_list()
        validate_families(families)
        train = [family for family in families if family['split'] == 'train']
        lookup = {family['family_id']: family for family in train}
        plans = batch_plan(train, seed=42)
        self.assertEqual(len(plans), 346)
        for plan in plans:
            distances = distance_tensor(materialize_batch(plan, lookup), 'cpu')
            loss, _ = ranknet_objective(torch.zeros(4, 32), distances, self.config)
            self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        embeddings = torch.randn(36, 32, generator=torch.Generator().manual_seed(42), requires_grad=True)
        normalized = F.normalize(embeddings, dim=1)
        scores = normalized[:4] @ normalized[4:].T
        loss, _ = ranknet_objective(scores, distances, self.config)
        loss.backward()
        self.assertTrue(torch.isfinite(embeddings.grad).all())
        self.assertTrue((embeddings.grad.norm(dim=1) > 0).all())

    def test_frozen_trainer_and_matched_configs(self):
        from utils.run_ranknet_multiconir import REFERENCE, prepare, read

        with tempfile.TemporaryDirectory(prefix='ranknet-test-') as directory:
            work = Path(directory) / 'experiment'
            plan = prepare(work)
            self.assertEqual(prepare(work), plan)
            self.assertEqual(plan['seeds'], [42, 43, 44])
            self.assertEqual(len(plan['configs']), 3)
            reference = read(REFERENCE / 'plan.json')
            original = (Path(reference['source']) / 'utils/train_multiconir.py').read_text()
            actual = (Path(plan['source']) / 'utils/train_multiconir.py').read_text()
            old = "            loss, ordinary = multiconir_objective(scores, distances, config['alpha'], config['V'], config['score_scale'])"
            expected = original.replace(old, '            loss, ordinary = ranknet_objective(scores, distances, config)')
            expected = expected.replace(
                'from utils.multiconir import batch_plan, materialize_batch, validate_families',
                'from utils.ranknet_multiconir import ranknet_objective\nfrom utils.multiconir import batch_plan, materialize_batch, validate_families')
            self.assertEqual(actual, expected)
            compile(actual, 'frozen_ranknet_trainer', 'exec')
            allowed = {'name', 'output', 'source_sha256', 'wandb_group', 'wandb_mode', 'wandb_entity',
                       'baseline_reference', 'loss'}
            for path in plan['configs']:
                config = read(path)
                baseline = read(Path(config['baseline_reference']) / 'config.json')
                for key in baseline:
                    if key not in allowed:
                        self.assertEqual(config[key], baseline[key], key)
                self.assertEqual(config['loss']['pairs_per_batch'], 112)
                self.assertFalse(Path(config['output']).exists())
            trainer = Path(plan['source']) / 'utils/train_multiconir.py'
            trainer.write_text(actual + '\n')
            with self.assertRaises(ValueError):
                prepare(work)


if __name__ == '__main__':
    unittest.main()
