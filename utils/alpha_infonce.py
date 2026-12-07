"""Alpha extensions of InfoNCE v3-v18; alpha=1 recovers each original objective."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util


ALPHA_STYLE = 'infonce-alpha'
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
VERSIONS = tuple(range(3, 19))
ALPHA_RULES = {
    3: 'Multiply measured-negative soft-target odds by alpha',
    4: 'Raise own-negative denominator weight 1-exp(-s*d/V) to alpha',
    5: 'Multiply the additive logit margin s*d/V by alpha',
    6: 'Multiply the independent calibrated pair KL by alpha',
    7: 'Multiply the extra half-weighted pair-margin penalty by alpha',
    8: 'Multiply the extra measured-negative-versus-other-negatives term by alpha',
    9: 'Multiply the DCL own-negative logit margin by alpha',
    10: 'Multiply the one-sided calibrated pair KL by alpha',
    11: 'Raise the rational own-negative denominator weight to alpha',
    12: 'Multiply the log(1+s*d/V) own-negative logit margin by alpha',
    13: 'Replace own-pair temperature 1+s*d/V by 1+alpha*s*d/V',
    14: 'Multiply the independent softplus(s*d/V-gap) pair penalty by alpha',
    15: 'Use partial relevance credit alpha/(alpha+s*d/V); zero credit at alpha=0',
    16: 'Multiply measured-negative rational soft-target odds by alpha',
    17: 'Multiply the one-sided bounded-gradient margin penalty by alpha',
    18: 'Scale inclusion odds: w=alpha*(d/V)/(1-d/V+alpha*d/V); w=0 at alpha=0',
}


def alpha_infonce_objective(scores, labels, version, alpha, scale=20.0):
    if version not in VERSIONS or not math.isfinite(alpha) or alpha < 0 or scale <= 0:
        raise ValueError('Invalid InfoNCE version, alpha, or scale')
    if scores.ndim != 2 or not len(scores) or scores.shape[1] != 2 * len(scores):
        raise ValueError('Expected nonempty B x 2B scores')
    if labels.shape != (len(scores), 2):
        raise ValueError('Expected [distance, measured] labels')
    logits = scores.float() * scale
    idx = torch.arange(len(logits), device=logits.device)
    own = len(logits) + idx
    pos, neg = logits[idx, idx], logits[idx, own]
    gap = pos - neg
    distance = labels[:, 0].to(logits)
    measured = labels[:, 1].to(device=logits.device).bool()
    margin = distance * scale
    ordinary = F.cross_entropy(logits, idx, reduction='none')
    mask = F.one_hot(own, logits.shape[1]).bool()
    cross = F.cross_entropy(logits.masked_fill(mask, -torch.inf), idx, reduction='none')

    if version in (3, 16):
        if alpha == 0:
            graded = ordinary
        else:
            odds_log = -margin if version == 3 else -torch.log1p(margin)
            mass = torch.sigmoid(math.log(alpha) + odds_log)
            graded = ordinary + mass * gap
    elif version in (4, 5, 9, 11, 12, 13):
        adjusted = logits.clone()
        if version == 4:
            offset = torch.zeros_like(margin) if alpha == 0 else alpha * torch.log(-torch.expm1(-margin))
        elif version in (5, 9):
            offset = alpha * margin
        elif version == 11:
            offset = torch.zeros_like(margin) if alpha == 0 else alpha * (torch.log(margin) - torch.log1p(margin))
        elif version == 12:
            offset = alpha * torch.log1p(margin)
        else:
            offset = gap - gap / (1 + alpha * margin)
        adjusted[idx, own] = neg + offset
        if version == 9:
            positive_mask = F.one_hot(idx, logits.shape[1]).bool()
            graded = torch.logsumexp(adjusted.masked_fill(positive_mask, -torch.inf), dim=1) - pos
            ordinary = torch.logsumexp(logits.masked_fill(positive_mask, -torch.inf), dim=1) - pos
        else:
            graded = F.cross_entropy(adjusted, idx, reduction='none')
    elif version in (6, 10):
        calibrated_gap = torch.minimum(gap, margin) if version == 10 else gap
        pair = (F.softplus(-calibrated_gap) - F.softplus(-margin)
                + torch.sigmoid(-margin) * (calibrated_gap - margin))
        graded = cross + alpha * pair
    elif version == 7:
        graded = ordinary + 0.5 * alpha * F.softplus(margin - gap)
    elif version == 8:
        positive_mask = F.one_hot(idx, logits.shape[1]).bool()
        ordinal = F.cross_entropy(logits.masked_fill(positive_mask, -torch.inf), own, reduction='none')
        graded = ordinary + alpha * torch.exp(-margin) * ordinal
    elif version == 14:
        graded = cross + alpha * F.softplus(margin - gap)
    elif version == 15:
        if alpha == 0:
            graded = ordinary
        else:
            credit = -torch.log1p(margin / alpha)
            graded = torch.logsumexp(logits, dim=1) - torch.logaddexp(pos, neg + credit)
    elif version == 17:
        residual = F.relu(margin - gap)
        graded = cross + alpha * residual.square() / (torch.hypot(torch.ones_like(residual), residual) + 1)
    else:
        if alpha == 0:
            weight = torch.zeros_like(distance)
        else:
            weight = alpha * distance / (1 - distance + alpha * distance)
        graded = cross + weight * (ordinary - cross)
    return torch.where(measured, graded, ordinary).mean()


class AlphaInfoNCELoss(nn.Module):
    def __init__(self, model, version, alpha, mean_distance=None, scale=20.0):
        super().__init__()
        self.model = model
        self.version = version
        self.alpha = alpha
        self.mean_distance = mean_distance
        self.scale = scale

    def forward(self, sentence_features, labels):
        anchors, positives, negatives = [self.model(features)['sentence_embedding'] for features in sentence_features]
        if self.mean_distance is not None:
            distance, measured = labels.unbind(dim=1)
            distance = torch.where(measured.bool(), self.mean_distance, distance)
            labels = torch.stack((distance, measured), dim=1)
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            scores = util.cos_sim(anchors.float(), torch.cat((positives, negatives)).float())
            return alpha_infonce_objective(scores, labels, self.version, self.alpha, self.scale)
