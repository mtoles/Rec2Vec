"""Equal-weight RankNet over each query's eight graded MultiConIR documents."""

import torch
from torch.nn import functional as F

from utils.multiconir_training import multiconir_objective


def ranknet_objective(scores, distances, config):
    _, ordinary = multiconir_objective(scores, distances, 0, 1, config['score_scale'])
    measured = torch.isfinite(distances)
    own_distances = distances[measured].reshape(4, 8)
    ordered_distances = own_distances.sort(dim=1).values
    if torch.any(ordered_distances[:, 1:] == ordered_distances[:, :-1]):
        raise ValueError('RankNet requires distinct own-family grades')
    logits = scores[measured].reshape(4, 8).float() * config['score_scale']
    left, right = torch.triu_indices(8, 8, offset=1, device=scores.device)
    preference = torch.where(own_distances[:, left] < own_distances[:, right], 1., -1.)
    differences = logits[:, left] - logits[:, right]
    loss = F.softplus(-preference * differences).mean(dim=1).mean()
    return loss, ordinary
