"""Experimental graded InfoNCE objectives; formulas live in analysis/experiments/infonce-variants/design.md."""

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util

VARIANT_STYLES = tuple(f'infonce-ours-v{version}' for version in range(4, 11))
DCL_CONTROL = 'infonce-dcl'
BINARY_CONTROL = 'infonce-fp32'
V3_CONTROL = 'infonce-v3-fp32'
PACKED_STYLES = VARIANT_STYLES + (V3_CONTROL,)


def pack_distance_labels(dataset):
    unmeasured = set(dataset['negative_example_source']) & {'mined', 'baseline'}
    if unmeasured:
        raise ValueError(f'Experimental graded InfoNCE requires measured GOLD distances: {unmeasured}')
    return dataset.map(
        lambda batch: {'label': [[value, float(source != 'random')]
                                 for value, source in zip(batch['label'], batch['negative_example_source'])]},
        batched=True, desc='Packing distance and measured-negative indicator')


def infonce_objective(scores, labels, variant, scale=20.0):
    """Mean loss from B x 2B cosine scores and B x 2 (distance, measured) labels."""
    if variant not in (*range(4, 11), 'dcl', 'binary', 'v3'):
        raise ValueError(f'Unknown InfoNCE variant: {variant}')
    if scores.ndim != 2 or scores.shape[1] != 2 * scores.shape[0] or not scores.shape[0]:
        raise ValueError('Expected a nonempty B x 2B score matrix')
    if scale <= 0:
        raise ValueError('scale must be positive')
    logits = scores.float() * scale
    batch = logits.shape[0]
    idx = torch.arange(batch, device=logits.device)
    own_negative = batch + idx
    positive = logits[idx, idx]
    negative = logits[idx, own_negative]
    if variant == 'binary':
        return F.cross_entropy(logits, idx)
    if variant == 'dcl':
        mask = F.one_hot(idx, 2 * batch).bool()
        return (torch.logsumexp(logits.masked_fill(mask, -torch.inf), dim=1) - positive).mean()
    if labels is None or labels.shape != (batch, 2):
        raise ValueError('Experimental graded InfoNCE needs [distance, measured] labels')
    margin = labels[:, 0].to(device=logits.device, dtype=torch.float32) * scale
    measured = labels[:, 1].to(device=logits.device).bool()
    hard_margin = torch.where(measured, margin, 0.0)

    if variant == 'v3':
        retrieval = F.cross_entropy(logits, idx, reduction='none')
        soft_mass = torch.where(measured, torch.sigmoid(-margin), 0.0)
        return (retrieval + soft_mass * (positive - negative)).mean()
    if variant == 4:
        weight = torch.where(measured, -torch.expm1(-margin), 1.0)
        adjusted = logits.clone()
        adjusted[idx, own_negative] = negative + torch.log(weight)
        return F.cross_entropy(adjusted, idx)
    if variant in (5, 9):
        adjusted = logits.clone()
        adjusted[idx, own_negative] = negative + hard_margin
        if variant == 5:
            return F.cross_entropy(adjusted, idx)
        mask = F.one_hot(idx, 2 * batch).bool()
        return (torch.logsumexp(adjusted.masked_fill(mask, -torch.inf), dim=1) - positive).mean()
    if variant in (6, 10):
        mask = F.one_hot(own_negative, 2 * batch).bool() & measured[:, None]
        retrieval = F.cross_entropy(logits.masked_fill(mask, -torch.inf), idx, reduction='none')
        gap = positive - negative
        if variant == 10:
            gap = torch.minimum(gap, margin)
        negative_probability = torch.sigmoid(-margin)
        pair = (F.softplus(-gap) - F.softplus(-margin)
                + negative_probability * (gap - margin))
        return (retrieval + torch.where(measured, pair, 0.0)).mean()
    retrieval = F.cross_entropy(logits, idx, reduction='none')
    if variant == 7:
        pair = F.softplus(margin - (positive - negative))
        return (retrieval + 0.5 * torch.where(measured, pair, 0.0)).mean()
    mask = F.one_hot(idx, 2 * batch).bool()
    ordinal = F.cross_entropy(logits.masked_fill(mask, -torch.inf), own_negative, reduction='none')
    return (retrieval + torch.where(measured, torch.exp(-margin) * ordinal, 0.0)).mean()


class ExperimentalInfoNCELoss(nn.Module):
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
        return infonce_objective(scores, labels, self.variant, self.scale)
