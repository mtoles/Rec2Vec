import tempfile
import unittest

import torch
from torch.nn import functional as F
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainingArguments, models

from train import SeededTrainer, build_loss, prepare_dataset_for_trainer
from utils.count_infonce import (
    COUNT_STYLE, OrdinalCountModel, conditional_count_log_probability,
    count_infonce_objective, pack_count_labels,
)


class CountInfoNCETests(unittest.TestCase):
    def test_probabilities_match_direct_cdf_and_normalize_for_each_support(self):
        raw = torch.tensor([-1.2, 0.1, 1.3, 0.5], dtype=torch.float64, requires_grad=True)
        for k in range(1, 6):
            d = torch.arange(1, k + 1)
            for value in (-8., -2., 0., 2., 8.):
                z = torch.full((k,), value, dtype=torch.float64, requires_grad=True)
                logp = conditional_count_log_probability(z, d, torch.full_like(d, k), raw)
                thresholds = torch.cat((raw.new_zeros(1), F.softplus(raw).cumsum(0)))
                cdf = torch.sigmoid(z[0] + thresholds[:k])
                direct = (torch.cat((cdf[1:], cdf.new_ones(1))) - cdf) / (1 - cdf[0])
                torch.testing.assert_close(logp.exp(), direct, atol=1e-12, rtol=1e-10)
                torch.testing.assert_close(logp.exp().sum(), z.new_tensor(1.))
                actual = torch.autograd.grad(logp.sum(), (z, raw), retain_graph=True)
                # Each direct probability uses the same scalar z, so compare the summed derivative.
                expected = torch.autograd.grad(direct.log().sum(), (z, raw))
                torch.testing.assert_close(actual[0].sum(), expected[0].sum(), atol=1e-10, rtol=1e-8)
                torch.testing.assert_close(actual[1], expected[1], atol=1e-10, rtol=1e-8)

    def test_extreme_logits_and_narrow_intervals_have_finite_gradients(self):
        for dtype in (torch.float32, torch.float64):
            raw = torch.tensor([-30., 0., 30.], dtype=dtype, requires_grad=True)
            z = torch.tensor([-1000., 1000., -1000., 1000.], dtype=dtype, requires_grad=True)
            logp = conditional_count_log_probability(z, torch.arange(1, 5), torch.full((4,), 4), raw)
            self.assertTrue(torch.isfinite(logp).all())
            for gradient in torch.autograd.grad(logp.sum(), (raw, z)):
                self.assertTrue(torch.isfinite(gradient).all())

    def test_gradcheck_of_conditional_count_likelihood(self):
        z = torch.tensor([-3., -1., 0., 2.], dtype=torch.float64, requires_grad=True)
        raw = torch.tensor([0.2, -0.4, 0.8], dtype=torch.float64, requires_grad=True)
        d, k = torch.arange(1, 5), torch.full((4,), 4)
        self.assertTrue(torch.autograd.gradcheck(
            lambda x, t: conditional_count_log_probability(x, d, k, t), (z, raw)))

    def test_easy_rows_match_infonce_and_single_condition_has_no_count_information(self):
        torch.manual_seed(42)
        for batch in (1, 4):
            scores = torch.randn(batch, 2 * batch, requires_grad=True)
            count = OrdinalCountModel(1)
            ordinary = F.cross_entropy(20 * scores, torch.arange(batch))
            for label in ([0, 1, 0], [1, 1, 1]):
                loss = count_infonce_objective(scores, torch.tensor([label] * batch), count)
                torch.testing.assert_close(loss, ordinary, rtol=0, atol=0)
                actual = torch.autograd.grad(loss, scores, retain_graph=True)[0]
                expected = torch.autograd.grad(ordinary, scores, retain_graph=True)[0]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_mixed_rows_add_only_the_measured_conditional_log_likelihood(self):
        scores = torch.tensor([[0.3, 0.1, 0.2, -0.2], [0.1, 0.5, -0.1, 0.2]], requires_grad=True)
        count = OrdinalCountModel(3)
        labels = torch.tensor([[2, 3, 1], [0, 3, 0]])
        z = 20 * scores[0, 2] + count.offset
        a = torch.cat((z.new_zeros(1), F.softplus(count.raw_increments).cumsum(0)))
        probability = (torch.sigmoid(z+a[2])-torch.sigmoid(z+a[1])) / torch.sigmoid(-z)
        expected = F.cross_entropy(20*scores, torch.arange(2)) - probability.log()/2
        actual = count_infonce_objective(scores, labels, count)
        torch.testing.assert_close(actual, expected)
        parameters = (scores, count.offset, count.raw_increments)
        for left, right in zip(torch.autograd.grad(actual, parameters, retain_graph=True),
                               torch.autograd.grad(expected, parameters)):
            torch.testing.assert_close(left, right)

    def test_raw_labels_and_metadata_columns(self):
        dataset = Dataset.from_dict({
            'anchor': ['q', 'q'], 'positive': ['p', 'p'], 'negative': ['n', 'easy'],
            'query_distance': [2, None], 'negative_example_source': ['labeled', 'random'],
            'selected_pos_features': [['red'], ['red']],
            'selected_neg_features': [['logo'], ['logo']],
            'selected_common_features': [['warm'], ['warm']],
            'selected_neither_features': [[], []],
        })
        packed = pack_count_labels(dataset, 'unused')
        self.assertEqual(packed['label'], [[2, 3, 1], [0, 3, 0]])
        self.assertEqual(prepare_dataset_for_trainer(packed).column_names,
                         ['anchor', 'positive', 'negative', 'label'])
        malformed = dataset.remove_columns('query_distance').add_column('query_distance', [4, None])
        with self.assertRaises(ValueError):
            pack_count_labels(malformed, 'unused')

    def test_real_trainer_optimizer_includes_and_updates_count_parameters(self):
        torch.manual_seed(42)
        bow = models.BoW(['red', 'blue', 'warm', 'shirt'])
        encoder = SentenceTransformer(modules=[bow, models.Dense(4, 4)])
        loss = build_loss(encoder, COUNT_STYLE, max_conditions=3)
        dataset = Dataset.from_dict({'anchor': ['red shirt', 'warm shirt'],
                                     'positive': ['red warm', 'warm blue'],
                                     'negative': ['blue shirt', 'red blue'],
                                     'label': [[1, 3, 1], [3, 3, 1]]})
        with tempfile.TemporaryDirectory() as directory:
            args = SentenceTransformerTrainingArguments(output_dir=directory, report_to='none',
                                                         learning_rate=2e-5, use_cpu=True)
            trainer = SeededTrainer(model=encoder, args=args, loss=loss, train_dataset=dataset)
            optimizer = trainer.create_optimizer()
            ids = [id(p) for group in optimizer.param_groups for p in group['params']]
            for p in loss.parameters():
                self.assertEqual(ids.count(id(p)), 1)
            self.assertTrue(all(group['lr'] == 2e-5 for group in optimizer.param_groups))
            initial = [p.detach().clone() for p in loss.count_model.parameters()]
            features = [encoder.tokenize(dataset[key]) for key in ('anchor', 'positive', 'negative')]
            objective = loss(features, torch.tensor(dataset['label']))
            objective.backward()
            optimizer.step()
            for before, after in zip(initial, loss.count_model.parameters()):
                self.assertTrue(torch.isfinite(after).all())
                self.assertFalse(torch.equal(before, after))


if __name__ == '__main__':
    unittest.main()
