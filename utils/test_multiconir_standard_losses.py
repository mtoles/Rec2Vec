"""Verify existing loss formulas and their multiple-negative adaptation."""

import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util

from utils.graded_losses import BatchGradedMarginMSELoss, GradedSigLIPLoss
from utils.multiconir_standard_losses import MultiConIRStandardLoss


class Identity(nn.Module):
    def forward(self, features):
        return features


class StandardLossTests(unittest.TestCase):
    def test_multiconir_graded_targets_and_gradients(self):
        embeddings = F.normalize(torch.randn(36, 5, generator=torch.Generator().manual_seed(42)), dim=1).requires_grad_()
        scores = util.cos_sim(embeddings[:4], embeddings[4:])
        distances = torch.full((4, 32), float('nan'))
        for i in range(4):
            distances[i, i * 8:(i + 1) * 8] = torch.tensor([0, 1, 2, 4, 6, 8, 9, 10])
        for style in ('ours-mse-batched', 'siglip-v3'):
            config = {'loss_style': style, 'loss_V': 40, 'easy_distance': 20, 'score_scale': 20}
            objective = MultiConIRStandardLoss(Identity(), config)
            actual, _ = objective(embeddings, scores, distances, config)
            own, cross = [], []
            for i in range(4):
                for j in range(32):
                    distance = distances[i, j]
                    if style == 'ours-mse-batched':
                        if j == i * 8:
                            continue
                        target = .5 if torch.isnan(distance) else distance / 40
                        term = (scores[i, i * 8] - scores[i, j] - target).square()
                    else:
                        target = 0 if torch.isnan(distance) else torch.exp(-20 * distance / 40)
                        logit = scores[i, j] * objective.loss.logit_scale.exp() + objective.loss.logit_bias
                        term = F.softplus(logit) - target * logit
                    (cross if torch.isnan(distance) else own).append(term)
            expected = .5 * (torch.stack(own).mean() + torch.stack(cross).mean())
            torch.testing.assert_close(actual, expected)
            params = [embeddings, *objective.parameters()]
            a = torch.autograd.grad(actual, params, retain_graph=True)
            b = torch.autograd.grad(expected, params, retain_graph=True)
            for first, second in zip(a, b):
                torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)

    def test_original_one_negative_mse_and_tail(self):
        for batch in (1, 3):
            raw = [torch.randn(batch, 5, dtype=torch.float64, requires_grad=True) for _ in range(3)]
            q, p, n = raw
            labels = torch.linspace(.1, .3, batch, dtype=torch.float64)
            scores = util.cos_sim(q, torch.cat((p, n)))
            for binary in (False, True):
                actual = BatchGradedMarginMSELoss(Identity(), .5, binary=binary)([{'sentence_embedding': t} for t in raw], labels)
                hard = torch.stack([(scores[i, i] - scores[i, batch + i] - (.5 if binary else labels[i])).square() for i in range(batch)]).mean()
                cross = [(scores[i, i] - scores[i, j] - .5).square() for i in range(batch) for j in range(2 * batch) if j not in (i, batch + i)]
                expected = hard if not cross else .5 * (hard + torch.stack(cross).mean())
                torch.testing.assert_close(actual, expected)
                a = torch.autograd.grad(actual, raw, retain_graph=True)
                b = torch.autograd.grad(expected, raw, retain_graph=True)
                for first, second in zip(a, b):
                    torch.testing.assert_close(first, second)

    def test_original_siglip_targets_and_trainable_parameters(self):
        raw = [torch.randn(3, 5, requires_grad=True) for _ in range(3)]
        labels = torch.tensor([.1, .2, .5])
        for binary, exponential in ((True, False), (False, False), (False, True)):
            loss = GradedSigLIPLoss(Identity(), .5, binary=binary, exponential=exponential, batch_size=3)
            actual = loss([{'sentence_embedding': t} for t in raw], labels)
            z = util.cos_sim(raw[0], torch.cat(raw[1:])) * loss.logit_scale.exp() + loss.logit_bias
            targets = torch.zeros_like(z) if binary or exponential else torch.full_like(z, .5)
            own = []
            cross = []
            for i in range(3):
                targets[i, i] = 1
                if exponential:
                    targets[i, 3 + i] = 0 if labels[i] >= .5 - 1e-6 else torch.exp(-20 * labels[i])
                elif not binary:
                    targets[i, 3 + i] = 1 - labels[i]
            for i in range(3):
                for j in range(6):
                    term = F.softplus(z[i, j]) - targets[i, j] * z[i, j]
                    (own if j in (i, 3 + i) else cross).append(term)
            expected = .5 * (torch.stack(own).mean() + torch.stack(cross).mean())
            torch.testing.assert_close(actual, expected)
            a = torch.autograd.grad(actual, [*raw, loss.logit_scale, loss.logit_bias], retain_graph=True)
            b = torch.autograd.grad(expected, [*raw, loss.logit_scale, loss.logit_bias], retain_graph=True)
            for first, second in zip(a, b):
                torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)

    def test_multiconir_mse_uses_all_28_own_and_96_other_negatives(self):
        raw = [torch.randn(4, 5, requires_grad=True), torch.randn(4, 5, requires_grad=True),
               torch.randn(28, 5, requires_grad=True)]
        hard = torch.zeros(4, 32, dtype=torch.bool)
        for i in range(4):
            hard[i, 4 + i * 7:4 + (i + 1) * 7] = True
        actual = BatchGradedMarginMSELoss(Identity(), .5, binary=True).compute_loss_from_embeddings(raw, torch.ones(28), hard)
        scores = util.cos_sim(raw[0], torch.cat(raw[1:]))
        own, other = [], []
        for i in range(4):
            for j in range(32):
                if j == i:
                    continue
                term = (scores[i, i] - scores[i, j] - .5).square()
                (own if 4 + i * 7 <= j < 4 + (i + 1) * 7 else other).append(term)
        self.assertEqual((len(own), len(other)), (28, 96))
        expected = .5 * (torch.stack(own).mean() + torch.stack(other).mean())
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, raw, retain_graph=True), torch.autograd.grad(expected, raw)):
            torch.testing.assert_close(a, b)

    def test_multiconir_cosent_emits_each_positive_once(self):
        embeddings = F.normalize(torch.randn(36, 5, generator=torch.Generator().manual_seed(42)), dim=1).requires_grad_()
        scores = embeddings[:4] @ embeddings[4:].T
        distances = torch.full((4, 32), float('nan'))
        for i in range(4):
            distances[i, i * 8:(i + 1) * 8] = torch.arange(8)
        config = {'loss_style': 'cosent', 'loss_V': None, 'easy_distance': None, 'score_scale': 20}
        loss = MultiConIRStandardLoss(Identity(), config)
        actual, _ = loss(embeddings, scores, distances, config)
        pairs = util.pairwise_cos_sim(embeddings[:4].repeat_interleave(8, dim=0), embeddings[4:]) * 20
        positive = [8 * i for i in range(4)]
        negative = [i for i in range(32) if i not in positive]
        expected = torch.log1p(torch.stack([torch.exp(pairs[n] - pairs[p]) for p in positive for n in negative]).sum())
        torch.testing.assert_close(actual, expected)
        self.assertEqual(len(positive), 4)
        self.assertEqual(len(negative), 28)

    def test_multiconir_siglip_registers_head_and_all_own_negatives(self):
        config = {'loss_style': 'siglip-mined', 'loss_V': None, 'easy_distance': None, 'score_scale': 20}
        objective = MultiConIRStandardLoss(Identity(), config)
        self.assertEqual(set(dict(objective.named_parameters())), {'loss.logit_scale', 'loss.logit_bias'})
        self.assertAlmostEqual(objective.loss.logit_bias.item(), -math.log(31), places=6)
        raw = [torch.randn(4, 5), torch.randn(4, 5), torch.randn(28, 5)]
        hard = torch.zeros(4, 32, dtype=torch.bool)
        for i in range(4):
            hard[i, 4 + 7 * i:4 + 7 * (i + 1)] = True
        actual = objective.loss.compute_loss_from_embeddings(raw, torch.ones(28), hard)
        z = util.cos_sim(raw[0], torch.cat(raw[1:])) * objective.loss.logit_scale.exp() + objective.loss.logit_bias
        targets = torch.zeros_like(z)
        targets[torch.arange(4), torch.arange(4)] = 1
        mask = hard.clone()
        mask[torch.arange(4), torch.arange(4)] = True
        cells = F.binary_cross_entropy_with_logits(z, targets, reduction='none')
        torch.testing.assert_close(actual, .5 * (cells[mask].mean() + cells[~mask].mean()))
        self.assertEqual(int(hard.sum()), 28)
        self.assertEqual(int((~mask).sum()), 96)
        actual.backward()
        self.assertNotEqual(objective.loss.logit_scale.grad.item(), 0)
        self.assertNotEqual(objective.loss.logit_bias.grad.item(), 0)


if __name__ == '__main__':
    unittest.main()
