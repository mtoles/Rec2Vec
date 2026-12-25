"""Original top-one ListNet on each query's eight graded documents."""

import torch
from torch.nn import functional as F

from utils.multiconir_training import multiconir_objective


def listnet_objective(scores, distances, config):
    _, ordinary = multiconir_objective(scores, distances, 0, 1, config['score_scale'])
    measured = ~torch.isnan(distances)
    grades = 10 - distances[measured].reshape(4, 8).float()
    logits = scores[measured].reshape(4, 8).float() * config['score_scale']
    targets = F.softmax(grades, dim=1)
    loss = -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    return loss, ordinary
