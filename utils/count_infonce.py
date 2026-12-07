"""InfoNCE v19: positive identification plus conditional violation-count likelihood."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util

from utils.condition_counts import FEATURE_KEYS, original_condition_counts, stated_counts

COUNT_STYLE = 'infonce-ours-v19'


def pack_count_labels(dataset, dataset_path):
    have_lists = all(key in dataset.column_names for key in FEATURE_KEYS)
    counts = None if have_lists else original_condition_counts(
        dataset_path, set(dataset['rephrased_query']))

    def label(row):
        required, forbidden = stated_counts(row) if have_lists else counts[row['rephrased_query']]
        total = required + forbidden
        source, distance = row['negative_example_source'], row['query_distance']
        if total < 1:
            raise ValueError('Count InfoNCE requires at least one query condition')
        if source == 'random':
            if distance is not None:
                raise ValueError('Random negatives must have unmeasured distance')
            return {'label': [0, total, 0]}
        if source in ('mined', 'baseline') or distance is None:
            raise ValueError('Count InfoNCE requires measured GOLD negatives')
        if not math.isfinite(distance) or distance != int(distance) or not 1 <= distance <= total:
            raise ValueError(f'Invalid violation count {distance} for {total} conditions')
        return {'label': [int(distance), total, 1]}

    return dataset.map(label, desc='Packing raw violation and condition counts')


def conditional_count_log_probability(z, distance, total, raw_increments):
    """log P(D=d | D>0,z), with a_0=0 and a_k=infinity for each row."""
    increments = F.softplus(raw_increments)
    thresholds = torch.cat((increments.new_zeros(1), increments.cumsum(0)))
    lower = thresholds[distance - 1]
    terminal = distance == total
    padded_increments = torch.cat((increments, increments.new_ones(1)))
    width = torch.where(terminal, torch.ones_like(z), padded_increments[distance - 1])
    interior = (F.logsigmoid(z + lower) + F.logsigmoid(-z - lower - width)
                + width + torch.log(-torch.expm1(-width)) + F.softplus(z))
    tail = F.softplus(z) - F.softplus(z + lower)
    return torch.where(terminal, tail, interior)


class OrdinalCountModel(nn.Module):
    def __init__(self, max_conditions, initial_offset=-10.0):
        super().__init__()
        if max_conditions < 1:
            raise ValueError('max_conditions must be positive')
        self.max_conditions = max_conditions
        self.offset = nn.Parameter(torch.tensor(initial_offset))
        self.raw_increments = nn.Parameter(torch.full(
            (max_conditions - 1,), math.log(math.expm1(1.0))))

    def forward(self, logits, distance, total):
        return conditional_count_log_probability(
            logits + self.offset, distance, total, self.raw_increments)

    def metadata(self):
        increments = F.softplus(self.raw_increments.detach()).cpu()
        return {'max_conditions': self.max_conditions,
                'offset': self.offset.detach().cpu().item(),
                'thresholds': [0.0, *increments.cumsum(0).tolist()]}


def count_infonce_objective(scores, labels, count_model, scale=20.0):
    if scores.ndim != 2 or scores.shape[1] != 2 * scores.shape[0] or not scores.shape[0]:
        raise ValueError('Expected a nonempty B x 2B score matrix')
    if labels.shape != (scores.shape[0], 3):
        raise ValueError('Count InfoNCE needs [distance, conditions, measured] labels')
    if scale <= 0:
        raise ValueError('scale must be positive')
    if not torch.isfinite(labels).all() or not torch.equal(labels, labels.round()):
        raise ValueError('Count labels must be finite integers')
    distance, total, measured = labels.to(device=scores.device, dtype=torch.long).unbind(1)
    if (torch.any((measured != 0) & (measured != 1))
            or torch.any((total < 1) | (total > count_model.max_conditions))
            or torch.any((measured == 1) & ((distance < 1) | (distance > total)))
            or torch.any((measured == 0) & (distance != 0))):
        raise ValueError('Invalid count label support or measured indicator')
    measured = measured.bool()
    logits = scores.float() * scale
    idx = torch.arange(len(logits), device=logits.device)
    retrieval = F.cross_entropy(logits, idx)
    own_negative = logits[idx, idx + len(logits)]
    log_probability = count_model(own_negative[measured], distance[measured], total[measured])
    return retrieval - log_probability.sum() / len(logits)


class CountInfoNCELoss(nn.Module):
    def __init__(self, model, max_conditions, scale=20.0):
        super().__init__()
        self.model = model
        self.scale = scale
        self.count_model = OrdinalCountModel(max_conditions)

    def forward(self, sentence_features, labels):
        anchors, positives, negatives = [self.model(features)['sentence_embedding']
                                         for features in sentence_features]
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            scores = util.cos_sim(anchors.float(), torch.cat((positives, negatives)).float())
            return count_infonce_objective(scores, labels, self.count_model, self.scale)
