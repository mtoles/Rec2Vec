"""FP32 in-batch InfoNCE, omitting supplied-negative scores from the loss."""

import torch
from torch import nn
from torch.nn import functional as F
from sentence_transformers import util


INBATCH_STYLE = 'infonce-inbatch-fp32'


class InBatchInfoNCELoss(nn.Module):
    def __init__(self, model, scale=20.0):
        super().__init__()
        self.model = model
        self.scale = scale

    def forward(self, sentence_features, labels):
        anchors, positives = [self.model(features)['sentence_embedding'] for features in sentence_features[:2]]
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            scores = util.cos_sim(anchors.float(), positives.float()) * self.scale
            return F.cross_entropy(scores, torch.arange(len(scores), device=scores.device))
