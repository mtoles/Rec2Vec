"""Use existing CoSENT, margin-MSE, and SigLIP losses on MultiConIR batches."""

import math

import torch
from torch import nn
from sentence_transformers import losses

from utils.distance_transform import transform_normalized_distance
from utils.graded_losses import BatchGradedMarginMSELoss, GradedSigLIPLoss
from utils.multiconir_training import multiconir_objective


class MultiConIRStandardLoss(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.style = config['loss_style']
        self.normalizer = config['loss_V']
        easy = config['easy_distance']
        easy_label = None if easy is None else transform_normalized_distance(easy / self.normalizer, 'linear')
        if self.style in ('cosent', 'cosent-graded'):
            self.loss = losses.CoSENTLoss(model=model)
        elif self.style in ('mse-mined', 'ours-mse-batched'):
            self.loss = BatchGradedMarginMSELoss(model, easy_label, binary=self.style == 'mse-mined')
        elif self.style in ('siglip-mined', 'siglip-v3'):
            self.loss = GradedSigLIPLoss(model, easy_label, binary=self.style == 'siglip-mined',
                                       exponential=self.style == 'siglip-v3', batch_size=4,
                                       init_bias=-math.log(31))
        else:
            raise ValueError('Unsupported existing loss style')

    def forward(self, embeddings, scores, distances, config):
        _, ordinary = multiconir_objective(scores, distances, 0, 1, config['score_scale'])
        if embeddings.ndim != 2 or len(embeddings) != 36:
            raise ValueError('Expected the unchanged four-query, 32-document forward pass')
        queries, documents = embeddings[:4], embeddings[4:]
        if self.style in ('cosent', 'cosent-graded'):
            pair_queries = queries.repeat_interleave(8, dim=0)
            own_distances = distances[torch.isfinite(distances)]
            labels = ((own_distances == 0).float() if self.style == 'cosent' else 11 - own_distances)
            return self.loss.compute_loss_from_embeddings([pair_queries, documents], labels), ordinary
        grouped = documents.reshape(4, 8, documents.shape[1])
        positives = grouped[:, 0]
        negatives = grouped[:, 1:].reshape(28, documents.shape[1])
        hard = torch.zeros((4, 32), dtype=torch.bool, device=embeddings.device)
        for query in range(4):
            hard[query, 4 + query * 7:4 + (query + 1) * 7] = True
        labels = distances[torch.isfinite(distances) & (distances > 0)]
        labels = labels if self.normalizer is None else (labels / self.normalizer).clamp(0, 1)
        value = self.loss.compute_loss_from_embeddings([queries, positives, negatives], labels, hard)
        return value, ordinary

    def diagnostics(self):
        if self.style in ('siglip-mined', 'siglip-v3'):
            return {'train/siglip_scale': self.loss.logit_scale.exp().item(),
                    'train/siglip_bias': self.loss.logit_bias.item()}
        return {}
