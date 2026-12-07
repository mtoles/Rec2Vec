import unittest

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util

from train import build_loss, TRIPLET_STYLES
from utils.inbatch_control import INBATCH_STYLE


class Embeddings(nn.Module):
    def forward(self, features):
        return features


class InBatchControlTests(unittest.TestCase):
    def test_matches_B_by_B_cross_entropy_and_ignores_supplied_negatives(self):
        generator = torch.Generator().manual_seed(42)
        features = [{'sentence_embedding': torch.randn(4, 5, generator=generator, requires_grad=True)} for _ in range(3)]
        loss = build_loss(Embeddings(), INBATCH_STYLE)
        expected = F.cross_entropy(20 * util.cos_sim(features[0]['sentence_embedding'], features[1]['sentence_embedding']),
                                   torch.arange(4))
        actual = loss(features, None)
        torch.testing.assert_close(actual, expected)
        gradients = torch.autograd.grad(actual, [f['sentence_embedding'] for f in features], allow_unused=True)
        self.assertIsNone(gradients[2])
        changed = features[:2] + [{'sentence_embedding': 100 * features[2]['sentence_embedding']}]
        torch.testing.assert_close(loss(changed, None), expected)
        self.assertIn(INBATCH_STYLE, TRIPLET_STYLES)


if __name__ == '__main__':
    unittest.main()
