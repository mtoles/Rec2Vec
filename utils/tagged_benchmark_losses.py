"""Existing benchmark losses with known distances for every in-batch document."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import losses

from utils.graded_losses import BatchGradedMarginMSELoss, GradedSigLIPLoss


class TaggedBenchmarkLoss(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        method = config['method']
        if method in ('MSE', 'MSE-GOLD'):
            self.inner = BatchGradedMarginMSELoss(model, config['margin'], binary=method == 'MSE')
        elif method in ('SigLIP', 'SigLIP-GOLD'):
            self.inner = GradedSigLIPLoss(model, 1., binary=method == 'SigLIP',
                                         exponential=method == 'SigLIP-GOLD', batch_size=4,
                                         init_bias=-math.log(31))
        elif method == 'CoSENT':
            self.inner = losses.CoSENTLoss(model=model)

    def forward(self, embeddings, distances, conditions, document_ids):
        if embeddings.ndim != 2 or len(embeddings) != 36 or distances.shape != (4, 32):
            raise ValueError('Expected four queries and 32 documents')
        if (conditions.shape != (4,) or not torch.all(conditions > 0)
                or not torch.isfinite(distances).all() or not torch.all(distances >= 0)
                or not torch.all(distances <= conditions[:, None])
                or not torch.all(distances == distances.round())):
            raise ValueError('Distances must be finite condition-violation counts')
        query, documents = embeddings[:4], embeddings[4:]
        scores = query @ documents.T
        indices = torch.arange(4, device=scores.device)
        positive_indices = indices * 8
        if not torch.all(distances[indices, positive_indices] == 0):
            raise ValueError('Source document does not satisfy its query')
        own = torch.arange(32, device=scores.device)[None, :] // 8 == indices[:, None]
        matching = distances == 0
        method = self.config['method']
        if method in ('InfoNCE', 'InfoNCE-GOLD'):
            logits = scores * self.config['score_scale']
            if method == 'InfoNCE-GOLD':
                value = self.config['V']
                logits = logits + math.copysign(1., value) * self.config['alpha'] * torch.log1p(distances / abs(value))
            targets = matching.float() / matching.sum(dim=1, keepdim=True)
            return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        if method in ('MSE', 'MSE-GOLD'):
            other = torch.arange(32, device=scores.device)
            other = other[other % 8 != 0]
            order = torch.cat((positive_indices, other))
            hard = own[:, order].clone()
            hard[:, :4] = False
            targets = distances[:, order]
            targets = (targets > 0).float() if method == 'MSE' else (targets / self.config['V']).clamp(0, 1)
            return self.inner.compute_loss_from_embeddings(
                [query, documents[positive_indices], documents[other]], targets[hard], hard,
                candidate_targets=targets)
        if method in ('SigLIP', 'SigLIP-GOLD'):
            logits = scores * self.inner.logit_scale.exp() + self.inner.logit_bias
            targets = matching.float() if method == 'SigLIP' else torch.exp(-20 * distances / self.config['V'])
            cells = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
            return .5 * cells[own].mean() + .5 * cells[~own].mean()
        if method == 'CoSENT':
            queries = query.repeat_interleave(8, dim=0)
            return self.inner.compute_loss_from_embeddings([queries, documents], matching[own].float())
        if method == 'Gienapp distributed':
            from utils.gienapp_multiconir import DISTRIBUTED_LOSS, triplet_embeddings
            return DISTRIBUTED_LOSS(*triplet_embeddings(embeddings))
        own_scores = scores[own].reshape(4, 8).float() * self.config['score_scale']
        own_distances = distances[own].reshape(4, 8)
        grades = conditions[:, None] - own_distances
        if method == 'ListNet':
            return -(F.softmax(grades, dim=1) * F.log_softmax(own_scores, dim=1)).sum(dim=1).mean()
        if method == 'LambdaLoss2++':
            from utils.esci_graded_baselines import ndcg_loss2pp_grades
            ids = [document_ids[index * 8:(index + 1) * 8] for index in range(4)]
            return ndcg_loss2pp_grades(own_scores, grades, ids)
        raise ValueError('Unknown benchmark loss')
