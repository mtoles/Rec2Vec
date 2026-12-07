"""Signed v12 grading from raw distances, with a separate similarity scale."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util


SIGNED_STYLE = 'infonce-v12-signed'
SIGNED_V_VALUES = (-40, -20, -10, -5, -1, -0.5, -0.25, 0.25, 0.5, 1, 5, 10, 20, 40)
SIGNED_SEEDS = (42, 43, 44, 45, 46)


def pack_raw_distance_labels(dataset):
    def pack(row):
        distance = row['query_distance']
        if row['negative_example_source'] == 'random':
            if distance is not None:
                raise ValueError('Random negatives must have unmeasured distance')
            return {'label': [0.0, 0.0]}
        if distance is None or not math.isfinite(distance) or distance != int(distance) or not 1 <= distance <= 10:
            raise ValueError(f'Expected a measured violation count in 1..10, received {distance}')
        return {'label': [float(distance), 1.0]}

    if 'label' in dataset.column_names:
        dataset = dataset.remove_columns('label')
    return dataset.map(pack, desc='Packing raw distances and measured-negative flags')


def signed_v12_objective(scores, labels, alpha, V, scale=20.0, dtype=torch.float32):
    if not math.isfinite(V) or V == 0 or not math.isfinite(alpha) or alpha < 0 or scale <= 0:
        raise ValueError('Signed v12 requires finite nonzero V, nonnegative alpha, and positive score scale')
    if scores.ndim != 2 or not len(scores) or scores.shape[1] != 2 * len(scores):
        raise ValueError('Expected nonempty B x 2B scores')
    if labels.shape != (len(scores), 2):
        raise ValueError('Signed v12 requires [raw distance, measured] labels')
    distance, measured = labels.to(device=scores.device, dtype=dtype).unbind(dim=1)
    if (not torch.isfinite(labels).all() or torch.any((measured != 0) & (measured != 1))
            or torch.any((measured == 0) & (distance != 0))
            or torch.any((measured == 1) & ((distance < 1) | (distance > 10) | (distance != distance.round())))):
        raise ValueError('Invalid raw distance or measured flag')
    logits = scores.to(dtype=dtype) * scale
    indices = torch.arange(len(logits), device=logits.device)
    offset = math.copysign(1.0, V) * alpha * torch.log1p(distance / abs(V))
    adjusted = logits.clone()
    adjusted[indices, len(logits) + indices] += offset
    return F.cross_entropy(adjusted, indices)


class SignedV12Loss(nn.Module):
    def __init__(self, model, alpha, V, scale=20.0):
        super().__init__()
        if V is None or not math.isfinite(V) or V == 0 or not math.isfinite(alpha) or alpha < 0:
            raise ValueError('Signed v12 requires finite nonzero V and nonnegative alpha')
        self.model = model
        self.alpha = alpha
        self.V = V
        self.scale = scale

    def forward(self, sentence_features, labels):
        anchors, positives, negatives = [self.model(features)['sentence_embedding'] for features in sentence_features]
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            scores = util.cos_sim(anchors.float(), torch.cat((positives, negatives)).float())
            return signed_v12_objective(scores, labels, self.alpha, self.V, self.scale)
