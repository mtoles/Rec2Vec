"""Loss controls that retain hard/easy identity and remove distance variation."""

import torch
from torch import nn


FLAG_BASES = {
    'infonce-v18-flag': 'infonce-ours-v18',
    'mse-flag': 'ours-mse-batched',
    'siglip-flag': 'siglip-v3',
}
GRADED_COSENT = 'cosent-graded'
V18_STYLE = 'infonce-ours-v18'


class FixedHardDistanceLoss(nn.Module):
    def __init__(self, loss, hard_label, packed=False):
        super().__init__()
        self.loss = loss
        self.hard_label = hard_label
        self.packed = packed

    @property
    def model(self):
        return self.loss.model

    def forward(self, sentence_features, labels):
        distance, measured = labels.unbind(dim=1)
        fixed = torch.where(measured.bool(), self.hard_label, distance)
        targets = torch.stack((fixed, measured), dim=1) if self.packed else fixed
        return self.loss(sentence_features, targets)
