import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from train import LABELED_STYLES, TrainingStyle, build_loss, parse_args
from utils.clean_infonce_variants import (
    CLEAN_PACKED_STYLES, CLEAN_VARIANT_STYLES, PAIRWISE_CONTROL,
    CleanInfoNCELoss, clean_infonce_objective,
)


VARIANTS = tuple(range(11, 19)) + ('pairwise',)


def sample_scores(batch=4, seed=42):
    return 2 * torch.rand(batch, 2 * batch, generator=torch.Generator().manual_seed(seed)) - 1


def reference_objective(scores, labels, variant, scale):
    terms = []
    for index, row in enumerate(scores.double() * scale):
        positive, negative = row[index], row[len(scores) + index]
        positive_mass, negative_mass = positive.exp(), negative.exp()
        cross_mass = sum(value.exp() for column, value in enumerate(row)
                         if column not in (index, len(scores) + index))
        normalization = positive_mass + negative_mass + cross_mass
        ordinary = normalization.log() - positive
        if not labels[index, 1]:
            terms.append(ordinary)
            continue
        distance = labels[index, 0].double()
        margin = scale * distance
        cross = torch.log1p(cross_mass / positive_mass)
        gap = positive - negative
        if variant == 11:
            loss = (positive_mass + cross_mass + margin / (1 + margin) * negative_mass).log() - positive
        elif variant == 12:
            loss = (positive_mass + cross_mass + (1 + margin) * negative_mass).log() - positive
        elif variant == 13:
            loss = torch.log1p(cross_mass / positive_mass + (-gap / (1 + margin)).exp())
        elif variant == 14:
            loss = cross + torch.log1p((margin - gap).exp())
        elif variant == 15:
            loss = normalization.log() - (positive_mass + negative_mass / (1 + margin)).log()
        elif variant == 16:
            positive_target, negative_target = (1 + margin) / (2 + margin), 1 / (2 + margin)
            loss = -positive_target * (positive_mass / normalization).log()
            loss = loss - negative_target * (negative_mass / normalization).log()
        elif variant == 17:
            shortfall = (margin - gap).clamp_min(0)
            loss = cross + torch.sqrt(1 + shortfall ** 2) - 1
        elif variant == 18:
            loss = (1 - distance) * cross + distance * ordinary
        elif variant == 'pairwise':
            loss = cross + torch.log1p((-gap).exp())
        else:
            raise ValueError(variant)
        terms.append(loss)
    return torch.stack(terms).mean()


class CleanInfoNCEMathematicsTests(unittest.TestCase):
    def test_values_and_gradients_match_independent_probability_references(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.25, 1.0], [1.0, 1.0], [0.5, 0.0]])
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                actual = clean_infonce_objective(scores, labels, variant, scale=3.0)
                expected = reference_objective(scores, labels, variant, scale=3.0)
                torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=2e-6)
                torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                           torch.autograd.grad(expected, scores)[0], atol=1e-6, rtol=2e-6)

    def test_all_random_rows_are_exactly_ordinary_infonce(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.5, 0.0], [1.0, 0.0]])
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                actual = clean_infonce_objective(scores, labels, variant, scale=4.0)
                expected = F.cross_entropy(scores * 4, torch.arange(4))
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                           torch.autograd.grad(expected, scores)[0])

    def test_repulsive_variants_do_not_attract_negatives(self):
        for variant in (11, 12, 13, 14, 17, 18, 'pairwise'):
            for seed in range(4):
                with self.subTest(variant=variant, seed=seed):
                    scores = sample_scores(seed=seed).requires_grad_()
                    labels = torch.tensor([[0.0, 1.0], [0.05, 1.0], [1.0, 1.0], [0.5, 0.0]])
                    gradient, = torch.autograd.grad(clean_infonce_objective(scores, labels, variant), scores)
                    positive = torch.eye(4, 8, dtype=torch.bool)
                    self.assertTrue(torch.all(gradient[~positive] >= -1e-7))
                    self.assertTrue(torch.all(gradient[positive] <= 1e-7))

    def test_zero_margin_masks_own_negative_in_v11_and_v18(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        masked = scores.clone()
        masked[0, 4] = masked[2, 6] = -torch.inf
        expected = F.cross_entropy(masked * 4, torch.arange(4))
        expected_gradient, = torch.autograd.grad(expected, scores)
        for variant in (11, 18):
            with self.subTest(variant=variant):
                actual = clean_infonce_objective(scores, labels, variant, scale=4.0)
                torch.testing.assert_close(actual, expected)
                gradient, = torch.autograd.grad(actual, scores)
                torch.testing.assert_close(gradient, expected_gradient)
                self.assertEqual(gradient[0, 4].item(), 0.0)
                self.assertEqual(gradient[2, 6].item(), 0.0)
                self.assertGreater(gradient[1, 5].item(), 0)

    def test_zero_margin_v12_v13_and_unit_distance_v18_recover_infonce(self):
        scores = sample_scores().requires_grad_()
        for variant, distance in ((12, 0.0), (13, 0.0), (18, 1.0)):
            with self.subTest(variant=variant):
                labels = torch.tensor([[distance, 1.0]] * 4)
                actual = clean_infonce_objective(scores, labels, variant, scale=3.0)
                expected = F.cross_entropy(scores * 3, torch.arange(4))
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                           torch.autograd.grad(expected, scores)[0])

    def test_v14_zero_margin_matches_pairwise_control(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        actual = clean_infonce_objective(scores, labels, 14, scale=3.0)
        expected = clean_infonce_objective(scores, labels, 'pairwise', scale=3.0)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                   torch.autograd.grad(expected, scores)[0])

    def test_v13_scales_both_positive_and_negative_pair_derivatives(self):
        scores = torch.tensor([[0.4, 0.2]], requires_grad=True)
        labels = torch.tensor([[0.25, 1.0]])
        value = clean_infonce_objective(scores, labels, 13, scale=4.0)
        gradient, = torch.autograd.grad(value, scores)
        expected_positive_gradient = -2 * torch.sigmoid(torch.tensor(-0.4))
        torch.testing.assert_close(value, F.softplus(torch.tensor(-0.4)))
        torch.testing.assert_close(gradient[0, 0], expected_positive_gradient)
        torch.testing.assert_close(gradient[0, 1], -expected_positive_gradient)

    def test_v15_singleton_prefers_positive_and_zero_margin_is_flat(self):
        for distance in (0.0, 0.25, 1.0):
            labels = torch.tensor([[distance, 1.0]])
            values = []
            for gap in (-0.5, 0.0, 0.5):
                with self.subTest(distance=distance, gap=gap):
                    scores = torch.tensor([[gap, 0.0]], requires_grad=True)
                    value = clean_infonce_objective(scores, labels, 15, scale=4.0)
                    gradient, = torch.autograd.grad(value, scores)
                    values.append(value.item())
                    if distance == 0.0:
                        torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-6, rtol=0)
                        torch.testing.assert_close(gradient, torch.zeros_like(scores), atol=1e-6, rtol=0)
                    else:
                        self.assertLess(gradient[0, 0].item(), 0)
                        self.assertGreater(gradient[0, 1].item(), 0)
            if distance:
                self.assertGreater(values[0], values[1])
                self.assertGreater(values[1], values[2])

    def test_v15_can_attract_own_negative_when_cross_candidates_dominate(self):
        scores = torch.tensor([[0.0, 0.8, 0.0, 0.8], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
        labels = torch.tensor([[0.25, 1.0], [0.25, 1.0]])
        gradient, = torch.autograd.grad(clean_infonce_objective(scores, labels, 15, scale=4.0), scores)
        self.assertLess(gradient[0, 2].item(), 0)
        self.assertLess(gradient[0, 0].item(), 0)
        self.assertGreater(gradient[0, 1].item(), 0)
        self.assertGreater(gradient[0, 3].item(), 0)

    def test_v16_singleton_optimum_is_log_one_plus_scaled_distance(self):
        distance, scale = 0.25, 4.0
        target = math.log1p(scale * distance) / scale
        labels = torch.tensor([[distance, 1.0]])
        for gap, sign in ((target - 0.1, -1), (target, 0), (target + 0.1, 1)):
            with self.subTest(gap=gap):
                scores = torch.tensor([[gap, 0.0]], requires_grad=True)
                gradient, = torch.autograd.grad(clean_infonce_objective(scores, labels, 16, scale=scale), scores)
                if sign == 0:
                    torch.testing.assert_close(gradient, torch.zeros_like(scores), atol=3e-7, rtol=0)
                else:
                    self.assertGreater(sign * gradient[0, 0].item(), 0)
                    self.assertLess(sign * gradient[0, 1].item(), 0)

    def test_v17_pair_term_stops_at_target(self):
        labels = torch.tensor([[0.25, 1.0]])
        for gap in (0.0, 0.25, 0.5, 1.0):
            with self.subTest(gap=gap):
                scores = torch.tensor([[gap, 0.0]], requires_grad=True)
                value = clean_infonce_objective(scores, labels, 17, scale=4.0)
                gradient, = torch.autograd.grad(value, scores)
                if gap >= 0.25:
                    torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-7, rtol=0)
                    torch.testing.assert_close(gradient, torch.zeros_like(scores), atol=1e-7, rtol=0)
                else:
                    self.assertGreater(value.item(), 0)
                    self.assertLess(gradient[0, 0].item(), 0)
                    self.assertGreater(gradient[0, 1].item(), 0)

    def test_common_row_shifts_preserve_values_and_gradients(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.2, 1.0], [0.5, 0.0], [1.0, 1.0]])
        shifted = (scores.detach() + torch.tensor([[0.1], [-0.3], [0.5], [-0.2]])).requires_grad_()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                original = clean_infonce_objective(scores, labels, variant, scale=3.0)
                translated = clean_infonce_objective(shifted, labels, variant, scale=3.0)
                torch.testing.assert_close(original, translated)
                torch.testing.assert_close(torch.autograd.grad(original, scores)[0],
                                           torch.autograd.grad(translated, shifted)[0], atol=1e-6, rtol=2e-6)

    def test_batch_permutations_preserve_values_and_gradients(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.2, 1.0], [0.5, 0.0], [1.0, 1.0]])
        permutation = torch.tensor([2, 0, 3, 1])
        columns = torch.cat((permutation, 4 + permutation))
        permuted = scores.detach()[permutation][:, columns].requires_grad_()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                original = clean_infonce_objective(scores, labels, variant, scale=3.0)
                reordered = clean_infonce_objective(permuted, labels[permutation], variant, scale=3.0)
                torch.testing.assert_close(original, reordered)
                torch.testing.assert_close(torch.autograd.grad(original, scores)[0][permutation][:, columns],
                                           torch.autograd.grad(reordered, permuted)[0], atol=1e-6, rtol=2e-6)

    def test_mixed_precision_singleton_and_full_batches_are_finite(self):
        for variant in VARIANTS:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for batch in (1, 4):
                    for distance in (0.0, 0.05, 1.0):
                        for measured in (0.0, 1.0):
                            with self.subTest(variant=variant, dtype=dtype, batch=batch,
                                              distance=distance, measured=measured):
                                scores = sample_scores(batch).to(dtype).requires_grad_()
                                labels = torch.tensor([[distance, measured]] * batch, dtype=dtype)
                                value = clean_infonce_objective(scores, labels, variant)
                                gradient, = torch.autograd.grad(value, scores)
                                self.assertEqual(value.dtype, torch.float32)
                                self.assertTrue(torch.isfinite(value))
                                self.assertTrue(torch.isfinite(gradient).all())


class CleanInfoNCEIntegrationTests(unittest.TestCase):
    def test_every_style_routes_through_packed_labels_and_cli(self):
        self.assertEqual(CLEAN_VARIANT_STYLES, tuple(f'infonce-ours-v{version}' for version in range(11, 19)))
        self.assertEqual(CLEAN_PACKED_STYLES, CLEAN_VARIANT_STYLES + (PAIRWISE_CONTROL,))
        for style, variant in zip(CLEAN_PACKED_STYLES, VARIANTS):
            with self.subTest(style=style):
                self.assertEqual(TrainingStyle(style).value, style)
                self.assertIn(style, LABELED_STYLES)
                with patch('sys.argv', ['train.py', '--modality', 'text', '--training-style', style]):
                    args = parse_args()
                self.assertEqual(args.training_style, style)
                loss = build_loss(None, style)
                self.assertIsInstance(loss, CleanInfoNCELoss)
                self.assertEqual(loss.variant, variant)


if __name__ == '__main__':
    unittest.main()
