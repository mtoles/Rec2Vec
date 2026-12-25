"""NDCG-Loss2++ (Wang et al., CIKM 2018), equations 4, 15 and 19."""

import math

import torch
from torch.nn import functional as F

from utils.multiconir_training import multiconir_objective


def ndcg_loss2pp(scores, distances, document_ids):
    if scores.ndim != 2 or scores.shape != distances.shape or scores.shape[1] != 8:
        raise ValueError('Expected query-by-eight score and distance matrices')
    if (not torch.isfinite(scores).all() or not torch.isfinite(distances).all()
            or not torch.all((distances >= 0) & (distances <= 10))
            or not torch.all(distances == distances.round())):
        raise ValueError('Expected finite scores and integer distances from zero to ten')
    if len(document_ids) != scores.shape[0] or any(len(row) != 8 or len(set(row)) != 8 for row in document_ids):
        raise ValueError('Expected eight distinct document IDs per query')
    if any(len(set(row)) != 8 for row in distances.tolist()):
        raise ValueError('Expected eight distinct measured distances per query')
    with torch.no_grad():
        gains = torch.exp2(10 - distances) - 1
        positions = torch.arange(1, 9, device=scores.device, dtype=scores.dtype)
        discounts = 1 / torch.log2(positions + 1)
        ideal_dcg = (gains.sort(dim=1, descending=True).values * discounts).sum(dim=1)
        gains = gains / ideal_dcg[:, None]
        id_order = torch.tensor([sorted(range(8), key=lambda i: row[i]) for row in document_ids],
                                device=scores.device)
        ranked = scores.gather(1, id_order).argsort(dim=1, descending=True, stable=True)
        order = id_order.gather(1, ranked)
        ranks = order.argsort(dim=1)
        rho = (discounts[ranks[:, :, None]] - discounts[ranks[:, None, :]]).abs()
        separation = (ranks[:, :, None] - ranks[:, None, :]).abs().to(scores.dtype)
        safe_separation = separation.clamp_min(1)
        delta = 1 / torch.log2(safe_separation + 1) - 1 / torch.log2(safe_separation + 2)
        delta = torch.where(separation > 0, delta, torch.zeros_like(delta))
        weights = (gains[:, :, None] - gains[:, None, :]).abs() * (rho + 5 * delta)
        preferred = distances[:, :, None] < distances[:, None, :]
    pair_losses = F.softplus(scores[:, None, :] - scores[:, :, None]) / math.log(2)
    return (weights * pair_losses * preferred).sum(dim=(1, 2)).mean()


def lambdaloss_objective(scores, distances, config, document_ids):
    ordinary, _ = multiconir_objective(scores, distances, 0, 1, config['score_scale'])
    own_scores = torch.stack([scores[i, i * 8:(i + 1) * 8] for i in range(4)])
    own_distances = torch.stack([distances[i, i * 8:(i + 1) * 8] for i in range(4)])
    own_ids = [document_ids[i * 8:(i + 1) * 8] for i in range(4)]
    return ndcg_loss2pp(own_scores * config['score_scale'], own_distances, own_ids), ordinary
