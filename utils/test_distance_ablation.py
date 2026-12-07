import unittest

from datasets import Dataset
from sentence_transformers import losses
import torch
from torch import nn

from train import build_loss, build_pair_dataset
from utils.distance_ablation import FLAG_BASES, GRADED_COSENT
from utils.retrain_distance_ablation import screening_conditions


class Embeddings(nn.Module):
    def forward(self, features):
        return features


class DistanceAblationTests(unittest.TestCase):
    def test_flag_matches_fixed_distance_base_loss_and_gradient(self):
        for style, base in FLAG_BASES.items():
            with self.subTest(style=style):
                features = [{'sentence_embedding': torch.randn(4, 5, requires_grad=True)} for _ in range(3)]
                labels = torch.tensor([[0.05, 1], [0.4, 1], [0.5, 1], [0.5, 0]])
                expected_labels = torch.tensor([0.05, 0.05, 0.05, 0.5])
                if style == 'infonce-v18-flag':
                    expected_labels = torch.stack((expected_labels, labels[:, 1]), dim=1)
                control = build_loss(Embeddings(), style, easy_label=0.5, batch_size=4, hard_label=0.05)
                original = build_loss(Embeddings(), base, easy_label=0.5, batch_size=4)
                expected = original(features, expected_labels)
                actual = control(features, labels)
                torch.testing.assert_close(actual, expected)
                embeddings = [f['sentence_embedding'] for f in features]
                for a, b in zip(torch.autograd.grad(actual, embeddings, retain_graph=True),
                                torch.autograd.grad(expected, embeddings)):
                    torch.testing.assert_close(a, b)
                changed = labels.clone()
                changed[:3, 0] = torch.tensor([0.4, 0.2, 0.1])
                torch.testing.assert_close(control(features, changed), actual)
                self.assertTrue(torch.equal(labels, torch.tensor([[0.05, 1], [0.4, 1], [0.5, 1], [0.5, 0]])))

    def test_graded_cosent_preserves_pairs_and_orders_distances(self):
        data = Dataset.from_dict(dict(anchor=['q1', 'q1', 'q2', 'q2', 'q3', 'q3'],
                                      positive=['p1', 'p1', 'p2', 'p2', 'p3', 'p3'],
                                      negative=['h1', 'e1', 'h2', 'e2', 'h3', 'e3'],
                                      query_distance=[1, None, 10, None, 1, None],
                                      negative_example_source=['synthetic', 'random'] * 3))
        tiered = build_pair_dataset(data, True, tiered=True)
        graded = build_pair_dataset(data, True, graded=True)
        self.assertEqual(tiered.remove_columns('label').to_dict(), graded.remove_columns('label').to_dict())
        self.assertEqual(graded['label'], [11, 10, 0, 11, 1, 0, 11, 10, 0])
        self.assertEqual(tiered['label'], [1, 0.5, 0, 1, 0.5, 0, 1, 0.5, 0])
        model = Embeddings()
        features = [{'sentence_embedding': torch.randn(9, 4)} for _ in range(2)]
        loss = build_loss(model, GRADED_COSENT)
        self.assertIsInstance(loss, losses.CoSENTLoss)
        labels = torch.tensor(graded['label'])
        torch.testing.assert_close(loss(features, labels), loss(features, labels * 7 + 3))
        changed = data.to_dict()
        changed['query_distance'][0] = None
        with self.assertRaises(ValueError):
            build_pair_dataset(Dataset.from_dict(changed), True, graded=True)

    def test_screening_matches_original_grids(self):
        rows = screening_conditions()
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(set(rows)), 36)
        for modality in ('text', 'multimodal'):
            self.assertEqual(sum(c.modality == modality and c.style == 'mse-flag' for c in rows), 9)
            self.assertEqual(sum(c.modality == modality and c.style == 'infonce-v18-flag' for c in rows), 4)
        self.assertTrue(all(c.split == 'val' and c.seed == 42 and c.negs == 'labeled' for c in rows))


if __name__ == '__main__':
    unittest.main()
