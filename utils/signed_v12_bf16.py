"""Signed v12 and matched 2B controls with bf16 score/loss arithmetic."""

import torch
from torch import nn
from sentence_transformers import util

from utils.signed_v12 import SIGNED_V_VALUES, signed_v12_objective


STYLE = 'infonce-v12-unit-bf16'
BASELINE_STYLE = 'infonce-2b-unit-bf16'
V_VALUES = tuple(20 * value for value in SIGNED_V_VALUES)
SCALED_STYLE = 'infonce-v12-s20-bf16'
SCALED_BASELINE_STYLE = 'infonce-2b-s20-bf16'
GRADED_STYLES = (STYLE, SCALED_STYLE)
BASELINE_STYLES = (BASELINE_STYLE, SCALED_BASELINE_STYLE)


class BF16V12Loss(nn.Module):
    def __init__(self, model, alpha=0.0, V=20, baseline=False, scale=1.0):
        super().__init__()
        self.model = model
        self.alpha = alpha
        self.V = V
        self.baseline = baseline
        self.scale = scale

    def forward(self, sentence_features, labels):
        anchors, positives, negatives = [self.model(features)['sentence_embedding'] for features in sentence_features]
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            scores = util.cos_sim(anchors.to(torch.bfloat16),
                                  torch.cat((positives, negatives)).to(torch.bfloat16))
            if self.baseline:
                labels = torch.zeros((len(anchors), 2), device=anchors.device, dtype=torch.bfloat16)
            return signed_v12_objective(scores, labels, self.alpha, self.V,
                                        scale=self.scale, dtype=torch.bfloat16)

    def metadata(self):
        return dict(alpha=self.alpha, V=self.V, score_scale=self.scale, compute_dtype='bfloat16',
                    supplied_negatives=True, candidate_layout='B x 2B', baseline=self.baseline,
                    offset='sign(V) * alpha * log1p(raw_distance / abs(V))')
