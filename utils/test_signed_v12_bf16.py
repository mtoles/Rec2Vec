import unittest

import torch
from torch.nn import functional as F

from utils.retrain_v12_bf16 import conditions
from utils.retrain_signed_v12 import STAGES
from utils.signed_v12 import signed_v12_objective
from utils.signed_v12_bf16 import BASELINE_STYLE, STYLE, V_VALUES, SCALED_STYLE, SCALED_BASELINE_STYLE, BF16V12Loss


class IdentityEmbeddings(torch.nn.Module):
    def forward(self, features):
        return {'sentence_embedding': features['embedding']}


class UnitBF16Tests(unittest.TestCase):
    def test_zero_alpha_uses_unit_scale_bf16_cross_entropy(self):
        scores = torch.tensor([[0.9, 0.1, 0.7, 0.2], [0.1, 0.8, 0.3, 0.6]], requires_grad=True)
        labels = torch.tensor([[1, 1], [4, 1]])
        with torch.autocast('cpu', enabled=False):
            actual = signed_v12_objective(scores, labels, 0, 20, scale=1, dtype=torch.bfloat16)
            expected = F.cross_entropy(scores.to(torch.bfloat16), torch.arange(2))
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(abs(actual.item() - F.cross_entropy(scores * 20, torch.arange(2)).item()), 0.1)

    def test_signed_bf16_value_matches_weighted_denominator(self):
        scores = torch.tensor([[0.9, 0.1, 0.7, 0.2], [0.1, 0.8, 0.3, 0.6]], requires_grad=True)
        labels = torch.tensor([[1.0, 1], [10.0, 1]])
        for value in V_VALUES:
            actual = signed_v12_objective(scores, labels, 2, value, scale=1, dtype=torch.bfloat16)
            weights = (1 + labels[:, 0].double() / abs(value)) ** (2 if value > 0 else -2)
            terms = scores.double().exp()
            expected = -(scores.diag().double() -
                         (terms.sum(1) + (weights - 1) * terms[torch.arange(2), torch.arange(2) + 2]).log()).mean()
            self.assertAlmostEqual(actual.item(), expected.item(), delta=0.015)
            self.assertTrue(torch.isfinite(torch.autograd.grad(actual, scores)[0]).all())

    def test_baseline_and_zero_alpha_share_identical_2b_loss(self):
        features = [{'embedding': torch.randn(4, 8, requires_grad=True)} for _ in range(3)]
        labels = torch.tensor([[1, 1], [4, 1], [10, 1], [0, 0]])
        baseline = BF16V12Loss(IdentityEmbeddings(), baseline=True)
        graded = BF16V12Loss(IdentityEmbeddings(), alpha=0)
        baseline_value = baseline(features, None)
        graded_value = graded(features, labels)
        self.assertEqual(baseline_value.dtype, torch.bfloat16)
        torch.testing.assert_close(baseline_value, graded_value, rtol=0, atol=0)
        baseline_value.backward()
        self.assertTrue(all(torch.isfinite(f['embedding'].grad).all() for f in features))

    def test_s20_baseline_and_zero_alpha_use_same_scaled_bf16_loss(self):
        features = [{'embedding': torch.randn(4, 8, requires_grad=True)} for _ in range(3)]
        labels = torch.tensor([[1, 1], [4, 1], [10, 1], [0, 0]])
        baseline = BF16V12Loss(IdentityEmbeddings(), baseline=True, scale=20)
        graded = BF16V12Loss(IdentityEmbeddings(), alpha=0, scale=20)
        actual = baseline(features, None)
        torch.testing.assert_close(actual, graded(features, labels), rtol=0, atol=0)
        from sentence_transformers import util
        with torch.autocast('cpu', enabled=False):
            scores = util.cos_sim(features[0]['embedding'].to(torch.bfloat16),
                                  torch.cat([f['embedding'] for f in features[1:]]).to(torch.bfloat16))
            expected = F.cross_entropy(scores.to(torch.bfloat16) * 20, torch.arange(4))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(baseline.metadata()['score_scale'], 20)
        actual.backward()
        self.assertTrue(all(torch.isfinite(f['embedding'].grad).all() for f in features))

    def test_s20_plan_restores_original_V_grid(self):
        from utils.signed_v12 import SIGNED_V_VALUES
        rows = conditions('text', (42,), scale=20)
        self.assertEqual(len(rows), 86)
        graded = [c for c in rows if c.style == SCALED_STYLE]
        self.assertEqual({c.V for c in graded if c.alpha > 0}, set(SIGNED_V_VALUES))
        self.assertEqual(rows[0].style, SCALED_BASELINE_STYLE)
        self.assertEqual(rows[0].negs, 'baseline-bm25')
        self.assertEqual(rows[0].alpha, 0)

    def test_near_zero_extension_reuses_controls_and_has_five_trials(self):
        values = (-80, -160, -320, 80, 160, 320)
        chunks = [conditions(modality, seeds, scale=20, values=values, include_controls=False)
                  for _, modality, seeds in STAGES]
        self.assertEqual([len(rows) for rows in chunks], [36, 36, 144, 144])
        self.assertEqual(sum(map(len, chunks)), 360)
        rows = [c for chunk in chunks for c in chunk]
        self.assertEqual({c.V for c in rows}, set(values))
        self.assertTrue(all(c.alpha > 0 and c.style == SCALED_STYLE and c.negs == 'labeled' for c in rows))
        for modality in ('text', 'multimodal'):
            for value in values:
                for alpha in (.25, .5, 1, 2, 4, 8):
                    self.assertEqual({c.seed for c in rows if c.modality == modality
                                      and c.V == value and c.alpha == alpha}, set(range(42, 47)))

    def test_plan_has_four_ordered_chunks_and_matching_controls(self):
        self.assertEqual([len(conditions(m, s)) for _, m, s in STAGES], [86, 86, 344, 344])
        self.assertEqual(set(V_VALUES), {-800, -400, -200, -100, -20, -10, -5, 5, 10, 20, 100, 200, 400, 800})
        for _, modality, seeds in STAGES:
            rows = conditions(modality, seeds)
            for seed in seeds:
                baseline = [c for c in rows if c.seed == seed and c.style == BASELINE_STYLE]
                self.assertEqual(len(baseline), 1)
                self.assertEqual(baseline[0].alpha, 0)
                self.assertEqual(baseline[0].negs, 'baseline-bm25' if modality == 'text' else 'baseline')
                self.assertEqual(sum(c.seed == seed and c.style == STYLE for c in rows), 85)
                self.assertTrue(all(c.split == 'val' for c in rows))


if __name__ == '__main__':
    unittest.main()
