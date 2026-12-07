"""Compact graded objectives for the second validation-only InfoNCE experiment."""

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util

CLEAN_VARIANT_STYLES = tuple(f'infonce-ours-v{version}' for version in range(11, 19))
PAIRWISE_CONTROL = 'infonce-pairwise'
CLEAN_PACKED_STYLES = CLEAN_VARIANT_STYLES + (PAIRWISE_CONTROL,)


def clean_infonce_objective(scores, labels, variant, scale=20.0):
    """Mean loss for B x 2B cosine scores and [clipped distance/V, measured] labels."""
    if variant not in (*range(11, 19), 'pairwise'):
        raise ValueError(f'Unknown clean InfoNCE variant: {variant}')
    if scores.ndim != 2 or scores.shape[1] != 2 * scores.shape[0] or not scores.shape[0]:
        raise ValueError('Expected a nonempty B x 2B score matrix')
    if labels is None or labels.shape != (scores.shape[0], 2):
        raise ValueError('Clean InfoNCE needs [distance, measured] labels')
    if scale <= 0:
        raise ValueError('scale must be positive')
    logits = scores.float() * scale
    batch = logits.shape[0]
    idx = torch.arange(batch, device=logits.device)
    own_negative = batch + idx
    positive, negative = logits[idx, idx], logits[idx, own_negative]
    gap = positive - negative
    distance = labels[:, 0].to(device=logits.device, dtype=torch.float32)
    measured = labels[:, 1].to(device=logits.device).bool()
    margin = scale * distance
    ordinary = F.cross_entropy(logits, idx, reduction='none')

    if variant in (11, 12, 13):
        adjusted = logits.clone()
        if variant == 11:
            adjusted[idx, own_negative] = negative + torch.log(margin) - torch.log1p(margin)
        elif variant == 12:
            adjusted[idx, own_negative] = negative + torch.log1p(margin)
        else:
            adjusted[idx, own_negative] = positive - gap / (1 + margin)
        graded = F.cross_entropy(adjusted, idx, reduction='none')
    elif variant == 15:
        numerator = torch.logaddexp(positive, negative - torch.log1p(margin))
        graded = torch.logsumexp(logits, dim=1) - numerator
    elif variant == 16:
        graded = ordinary + gap / (2 + margin)
    else:
        mask = F.one_hot(own_negative, 2 * batch).bool()
        cross = F.cross_entropy(logits.masked_fill(mask, -torch.inf), idx, reduction='none')
        if variant == 14:
            graded = cross + F.softplus(margin - gap)
        elif variant == 'pairwise':
            graded = cross + F.softplus(-gap)
        elif variant == 17:
            residual = F.relu(margin - gap)
            penalty = residual.square() / (torch.hypot(torch.ones_like(residual), residual) + 1)
            graded = cross + penalty
        else:
            graded = cross + distance * (ordinary - cross)
    return torch.where(measured, graded, ordinary).mean()


class CleanInfoNCELoss(nn.Module):
    def __init__(self, model, variant, scale=20.0):
        super().__init__()
        self.model = model
        self.variant = variant
        self.scale = scale

    def forward(self, sentence_features, labels):
        anchors, positives, negatives = [self.model(features)['sentence_embedding']
                                         for features in sentence_features]
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            scores = util.cos_sim(anchors.float(), torch.cat((positives, negatives), dim=0).float())
        return clean_infonce_objective(scores, labels, self.variant, self.scale)
