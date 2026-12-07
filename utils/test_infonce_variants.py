import unittest
from unittest.mock import patch

from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainer
from sentence_transformers.base.sampler import NoDuplicatesBatchSampler
from sentence_transformers.sentence_transformer.data_collator import SentenceTransformerDataCollator
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
import torch
from torch.nn import functional as F

from train import LABELED_STYLES, TRIPLET_STYLES, TrainingStyle, build_loss, parse_args, prepare_dataset_for_trainer
from utils.distance_labels import to_training_labels
from utils.infonce_variants import (
    BINARY_CONTROL, DCL_CONTROL, V3_CONTROL, ExperimentalInfoNCELoss, VARIANT_STYLES,
    infonce_objective, pack_distance_labels,
)


VARIANTS = tuple(range(4, 11))


def sample_scores(batch=4, seed=42):
    return 2 * torch.rand(batch, 2 * batch, generator=torch.Generator().manual_seed(seed)) - 1


def ordinary_ce(scores, scale):
    return F.cross_entropy(scores.float() * scale, torch.arange(len(scores)))


def ordinary_dcl(scores, scale):
    terms = []
    for index, row in enumerate(scores.float() * scale):
        negatives = torch.cat((row[:index], row[index + 1:]))
        terms.append(torch.logsumexp(negatives, dim=0) - row[index])
    return torch.stack(terms).mean()


class InfoNCEMathematicsTests(unittest.TestCase):
    def test_random_rows_reduce_to_binary_reference_in_value_and_gradient(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.7, 0.0], [1.0, 0.0]])
        for variant in (*VARIANTS, 'dcl', 'binary', 'v3'):
            with self.subTest(variant=variant):
                reference = ordinary_dcl if variant in (9, 'dcl') else ordinary_ce
                expected = reference(scores, 7.0)
                actual = infonce_objective(scores, labels, variant, scale=7.0)
                torch.testing.assert_close(actual, expected)
                actual_gradient, = torch.autograd.grad(actual, scores)
                expected_gradient, = torch.autograd.grad(expected, scores)
                torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_repulsive_variants_never_attract_any_negative(self):
        for variant in (4, 5, 7, 9, 10):
            for seed in range(5):
                with self.subTest(variant=variant, seed=seed):
                    scores = sample_scores(seed=seed).requires_grad_()
                    labels = torch.tensor([[0.0, 1.0], [0.05, 1.0], [1.0, 1.0], [0.5, 0.0]])
                    gradient, = torch.autograd.grad(infonce_objective(scores, labels, variant), scores)
                    positive = torch.eye(4, 8, dtype=torch.bool)
                    self.assertTrue(torch.all(gradient[~positive] >= -1e-7))
                    self.assertTrue(torch.all(gradient[positive] <= 1e-7))

    def test_v4_zero_margin_masks_measured_negative_only(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        masked = scores.clone()
        masked[0, 4] = -torch.inf
        masked[2, 6] = -torch.inf
        actual = infonce_objective(scores, labels, 4, scale=3.0)
        expected = ordinary_ce(masked, 3.0)
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual, scores)
        self.assertEqual(gradient[0, 4].item(), 0.0)
        self.assertEqual(gradient[2, 6].item(), 0.0)
        self.assertGreater(gradient[1, 5].item(), 0.0)
        self.assertGreater(gradient[3, 7].item(), 0.0)

    def test_v4_large_scaled_margin_recovers_ordinary_ce(self):
        scores = sample_scores().requires_grad_()
        labels = torch.ones(4, 2)
        actual = infonce_objective(scores, labels, 4, scale=40.0)
        expected = ordinary_ce(scores, 40.0)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                   torch.autograd.grad(expected, scores)[0])

    def test_zero_margin_v5_is_ce_and_v9_is_dcl(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0]] * 4)
        for variant, reference in ((5, ordinary_ce), (9, ordinary_dcl)):
            with self.subTest(variant=variant):
                actual = infonce_objective(scores, labels, variant, scale=5.0)
                expected = reference(scores, 5.0)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                           torch.autograd.grad(expected, scores)[0])

    def test_v6_pair_gap_has_exact_distance_optimum(self):
        labels = torch.tensor([[0.25, 1.0]])
        for gap, expected_sign in ((0.125, -1), (0.25, 0), (0.5, 1)):
            with self.subTest(gap=gap):
                scores = torch.tensor([[gap, 0.0]], requires_grad=True)
                value = infonce_objective(scores, labels, 6, scale=4.0)
                gradient, = torch.autograd.grad(value, scores)
                if expected_sign == 0:
                    torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-7, rtol=0)
                    torch.testing.assert_close(gradient, torch.zeros_like(scores), atol=1e-7, rtol=0)
                else:
                    self.assertGreater(value.item(), 0)
                    self.assertGreater(expected_sign * gradient[0, 0].item(), 0)
                    self.assertLess(expected_sign * gradient[0, 1].item(), 0)

    def test_v10_stops_pair_pressure_at_target_without_pullback(self):
        labels = torch.tensor([[0.25, 1.0]])
        for gap in (0.25, 0.5, 1.0):
            with self.subTest(gap=gap):
                scores = torch.tensor([[gap, 0.0]], requires_grad=True)
                value = infonce_objective(scores, labels, 10, scale=4.0)
                gradient, = torch.autograd.grad(value, scores)
                torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-7, rtol=0)
                torch.testing.assert_close(gradient, torch.zeros_like(scores), atol=1e-7, rtol=0)
        scores = torch.tensor([[0.125, 0.0]], requires_grad=True)
        gradient, = torch.autograd.grad(infonce_objective(scores, labels, 10, scale=4.0), scores)
        self.assertLess(gradient[0, 0].item(), 0)
        self.assertGreater(gradient[0, 1].item(), 0)

    def test_large_margin_pair_gradients_survive_float32_tail_saturation(self):
        labels = torch.tensor([[1.0, 1.0]])
        for variant in (6, 10):
            for gap in (0.9, 1.0, 1.1):
                with self.subTest(variant=variant, gap=gap):
                    scores = torch.tensor([[gap, 0.0]], requires_grad=True)
                    value = infonce_objective(scores, labels, variant, scale=20.0)
                    gradient, = torch.autograd.grad(value, scores)
                    if variant == 10 and gap >= 1.0:
                        torch.testing.assert_close(gradient, torch.zeros_like(scores), rtol=0, atol=1e-12)
                    else:
                        reference = 20 * (torch.sigmoid(torch.tensor(-20.0, dtype=torch.float64))
                                          - torch.sigmoid(torch.tensor(-20 * gap, dtype=torch.float64)))
                        torch.testing.assert_close(gradient[0, 0], reference.float(), rtol=2e-6, atol=1e-12)
                        torch.testing.assert_close(gradient[0, 1], -reference.float(), rtol=2e-6, atol=1e-12)
                    self.assertGreaterEqual(value.item(), -1e-12)

    def test_v3_control_matches_exponential_soft_target_cross_entropy(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.0, 1.0], [0.1, 1.0], [0.7, 1.0], [1.0, 0.0]])
        weights = torch.eye(4, 8)
        for index in range(4):
            weights[index, 4 + index] = torch.exp(-5 * labels[index, 0]) if labels[index, 1] else 0.0
        targets = weights / weights.sum(dim=1, keepdim=True)
        expected = F.cross_entropy(scores * 5, targets)
        actual = infonce_objective(scores, labels, 'v3', scale=5.0)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, scores)[0],
                                   torch.autograd.grad(expected, scores)[0])

    def test_binary_controls_accept_no_labels(self):
        scores = sample_scores()
        for variant, reference in (('binary', ordinary_ce), ('dcl', ordinary_dcl)):
            with self.subTest(variant=variant):
                torch.testing.assert_close(infonce_objective(scores, None, variant, scale=5),
                                           reference(scores, 5))

    def test_permutation_invariance_of_values_and_gradients(self):
        scores = sample_scores().requires_grad_()
        labels = torch.tensor([[0.1, 1.0], [0.5, 0.0], [0.7, 1.0], [1.0, 0.0]])
        permutation = torch.tensor([2, 0, 3, 1])
        columns = torch.cat((permutation, 4 + permutation))
        permuted = scores.detach()[permutation][:, columns].requires_grad_()
        for variant in (*VARIANTS, 'dcl', 'binary', 'v3'):
            with self.subTest(variant=variant):
                original_loss = infonce_objective(scores, labels, variant, scale=3.0)
                permuted_loss = infonce_objective(permuted, labels[permutation], variant, scale=3.0)
                torch.testing.assert_close(original_loss, permuted_loss)
                original_gradient, = torch.autograd.grad(original_loss, scores)
                permuted_gradient, = torch.autograd.grad(permuted_loss, permuted)
                torch.testing.assert_close(original_gradient[permutation][:, columns], permuted_gradient)

    def test_row_logit_shifts_leave_loss_unchanged(self):
        scores = sample_scores()
        labels = torch.tensor([[0.0, 1.0], [0.2, 1.0], [0.5, 0.0], [1.0, 1.0]])
        shifts = torch.tensor([[0.1], [-0.2], [0.5], [-0.3]])
        for variant in (*VARIANTS, 'dcl', 'binary', 'v3'):
            with self.subTest(variant=variant):
                torch.testing.assert_close(infonce_objective(scores, labels, variant, scale=3.0),
                                           infonce_objective(scores + shifts, labels, variant, scale=3.0))

    def test_singleton_and_mixed_precision_have_finite_values_and_gradients(self):
        for variant in (*VARIANTS, 'dcl', 'binary', 'v3'):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for batch in (1, 4):
                    for measured in (0.0, 1.0):
                        for distance in (0.0, 0.05, 1.0):
                            with self.subTest(variant=variant, dtype=dtype, batch=batch,
                                              measured=measured, distance=distance):
                                scores = sample_scores(batch).to(dtype).requires_grad_()
                                labels = torch.tensor([[distance, measured]] * batch, dtype=dtype)
                                value = infonce_objective(scores, labels, variant)
                                gradient, = torch.autograd.grad(value, scores)
                                self.assertEqual(value.dtype, torch.float32)
                                self.assertTrue(torch.isfinite(value))
                                self.assertTrue(torch.isfinite(gradient).all())

    def test_malformed_inputs_are_refused(self):
        for scores in (torch.empty(0, 0), torch.zeros(2, 3), torch.zeros(4)):
            with self.subTest(shape=scores.shape), self.assertRaises(ValueError):
                infonce_objective(scores, torch.ones(2, 2), 4)
        for labels in (None, torch.ones(4), torch.ones(4, 3)):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                infonce_objective(sample_scores(), labels, 4)
        with self.assertRaises(ValueError):
            infonce_objective(sample_scores(), torch.ones(4, 2), 3)
        for scale in (0.0, -1.0):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                infonce_objective(sample_scores(), torch.ones(4, 2), 4, scale=scale)


class InfoNCELabelIntegrationTests(unittest.TestCase):
    def test_measured_indicator_survives_transformed_label_collisions(self):
        dataset = Dataset.from_dict({
            'anchor': ['query one', 'query two', 'query three'],
            'positive': ['positive one', 'positive two', 'positive three'],
            'negative': ['negative one', 'negative two', 'negative three'],
            'negative_example_source': ['bm25', 'random', 'gemini-2.5-flash'],
            'query_distance': [10.0, None, 2.0],
            'group_id': ['group one', 'group two', 'group three'],
        })
        for easy_distance in (10.0, 20.0):
            with self.subTest(easy_distance=easy_distance):
                transformed, _ = to_training_labels(dataset, V=5, easy_negative_distance=easy_distance,
                                                     transform='linear')
                packed = pack_distance_labels(transformed)
                self.assertEqual(packed['label'], [[1.0, 1.0], [1.0, 0.0], [0.4, 1.0]])
                prepared = prepare_dataset_for_trainer(packed)
                self.assertEqual(prepared.column_names, ['anchor', 'positive', 'negative', 'label'])
                self.assertEqual(prepared['label'], packed['label'])
                self.assertNotIn('label', dataset.column_names)

    def test_collator_and_trainer_feature_collection_preserve_two_dimensional_labels(self):
        vocabulary = {'[UNK]': 0, '[PAD]': 1, 'query': 2, 'positive': 3, 'negative': 4,
                      'one': 5, 'two': 6}
        tokenizer = Tokenizer(WordLevel(vocabulary, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]')

        def preprocess(texts, prompt=None, task=None):
            self.assertIsNone(prompt)
            self.assertIsNone(task)
            return tokenizer(texts, padding=True, return_tensors='pt')

        dataset = Dataset.from_dict({
            'negative': ['negative one', 'negative two'],
            'anchor': ['query one', 'query two'],
            'positive': ['positive one', 'positive two'],
            'label': [1.0, 1.0],
            'negative_example_source': ['bm25', 'random'],
            'group_id': ['one', 'two'],
        })
        prepared = prepare_dataset_for_trainer(pack_distance_labels(dataset))
        collator = SentenceTransformerDataCollator(preprocess_fn=preprocess)
        batch = collator(list(prepared))
        features, labels = SentenceTransformerTrainer.collect_features(None, batch)
        self.assertEqual(labels.shape, (2, 2))
        torch.testing.assert_close(labels, torch.tensor([[1.0, 1.0], [1.0, 0.0]]))
        self.assertEqual(len(features), 3)
        for feature, token in zip(features, ('query', 'positive', 'negative')):
            self.assertEqual(feature['input_ids'][:, 0].tolist(), [vocabulary[token]] * 2)
        self.assertFalse(any('group_id' in key or 'negative_example_source' in key for key in batch))

    def test_duplicate_sampler_ignores_vector_labels_and_separates_query_twins(self):
        dataset = Dataset.from_dict({
            'anchor': ['query one', 'query one', 'query two', 'query two'],
            'positive': ['positive one', 'positive one', 'positive two', 'positive two'],
            'negative': ['hard one', 'easy one', 'hard two', 'easy two'],
            'label': [[0.1, 1.0], [1.0, 0.0], [0.1, 1.0], [1.0, 0.0]],
        })
        sampler = NoDuplicatesBatchSampler(dataset, batch_size=2, drop_last=False,
                                           valid_label_columns=['label'], seed=42,
                                           generator=torch.Generator().manual_seed(42))
        batches = list(sampler)
        self.assertEqual(sorted(index for batch in batches for index in batch), list(range(4)))
        for batch in batches:
            anchors = [dataset[index]['anchor'] for index in batch]
            self.assertEqual(len(anchors), len(set(anchors)))

    def test_unmeasured_mined_and_baseline_rows_are_refused(self):
        for source in ('mined', 'baseline'):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'measured GOLD'):
                pack_distance_labels(Dataset.from_dict({'label': [0.5], 'negative_example_source': [source]}))

    def test_styles_are_accepted_by_cli_and_route_to_correct_loss(self):
        for style, variant in zip((*VARIANT_STYLES, DCL_CONTROL, BINARY_CONTROL, V3_CONTROL),
                                  (*VARIANTS, 'dcl', 'binary', 'v3')):
            with self.subTest(style=style):
                self.assertEqual(TrainingStyle(style).value, style)
                self.assertIn(style, (*TRIPLET_STYLES, *LABELED_STYLES))
                self.assertEqual(style in LABELED_STYLES, variant not in ('dcl', 'binary'))
                with patch('sys.argv', ['train.py', '--modality', 'text', '--training-style', style]):
                    args = parse_args()
                self.assertEqual(args.training_style, style)
                loss = build_loss(None, style)
                self.assertIsInstance(loss, ExperimentalInfoNCELoss)
                self.assertEqual(loss.variant, variant)


if __name__ == '__main__':
    unittest.main()
