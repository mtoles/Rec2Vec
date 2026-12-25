"""ESCI adapters for the existing NDCG-Loss2++ and released Gienapp loss."""

import math
import importlib.metadata
import importlib.metadata

import torch
from torch.nn import functional as F

from utils.gte_text import objective
from utils.gienapp_multiconir import DISTRIBUTED_LOSS


def verify_runtime():
    expected = {'torch': '2.6.0+cu124', 'transformers': '5.18.0', 'sentence-transformers': '6.0.1',
                'huggingface-hub': '1.31.0', 'tokenizers': '0.23.1', 'wandb': '0.29.0',
                'numpy': '2.2.6', 'torchmetrics': '1.3.0', 'lightning-utilities': '0.10.0',
                'setuptools': '69.5.1'}
    for package, version in expected.items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'Experiment dependency changed: {package}')


def verify_runtime():
    expected = {'torch': '2.6.0+cu124', 'transformers': '5.18.0', 'sentence-transformers': '6.0.1',
                'huggingface-hub': '1.31.0', 'tokenizers': '0.23.1', 'wandb': '0.29.0',
                'numpy': '2.2.6', 'torchmetrics': '1.3.0', 'lightning-utilities': '0.10.0',
                'setuptools': '69.5.1'}
    for package, version in expected.items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'Experiment dependency changed: {package}')


def ndcg_loss2pp_grades(scores, grades, document_ids):
    if scores.ndim != 2 or scores.shape != grades.shape or scores.shape[1] < 2:
        raise ValueError('Expected matching query-by-document scores and grades')
    if (not torch.isfinite(scores).all() or not torch.isfinite(grades).all()
            or not torch.all((grades >= 0) & (grades <= 20))
            or not torch.all(grades == grades.round())):
        raise ValueError('Expected finite scores and native integer grades from zero to twenty')
    size = scores.shape[1]
    if len(document_ids) != len(scores) or any(len(row) != size or len(set(row)) != size for row in document_ids):
        raise ValueError('Expected distinct document identities within each list')
    with torch.no_grad():
        gains = torch.exp2(grades) - 1
        positions = torch.arange(1, size + 1, device=scores.device, dtype=scores.dtype)
        discounts = 1 / torch.log2(positions + 1)
        ideal_dcg = (gains.sort(dim=1, descending=True).values * discounts).sum(dim=1)
        if not torch.all(ideal_dcg > 0):
            raise ValueError('Each list requires a relevant document')
        gains = gains / ideal_dcg[:, None]
        id_order = torch.tensor([sorted(range(size), key=lambda i: row[i]) for row in document_ids], device=scores.device)
        ranked = scores.gather(1, id_order).argsort(dim=1, descending=True, stable=True)
        order = id_order.gather(1, ranked)
        ranks = order.argsort(dim=1)
        rho = (discounts[ranks[:, :, None]] - discounts[ranks[:, None, :]]).abs()
        separation = (ranks[:, :, None] - ranks[:, None, :]).abs().to(scores.dtype)
        safe_separation = separation.clamp_min(1)
        delta = 1 / torch.log2(safe_separation + 1) - 1 / torch.log2(safe_separation + 2)
        delta = torch.where(separation > 0, delta, torch.zeros_like(delta))
        weights = (gains[:, :, None] - gains[:, None, :]).abs() * (rho + 5 * delta)
        preferred = grades[:, :, None] > grades[:, None, :]
    pair_losses = F.softplus(scores[:, None, :] - scores[:, :, None]) / math.log(2)
    return (weights * pair_losses * preferred).sum(dim=(1, 2)).mean()


def esci_lambdaloss_objective(scores, distances, selected):
    _, ordinary = objective(scores, distances, 0, 1)
    if len(selected) != len(scores):
        raise ValueError('Training rows and score rows differ')
    counts = torch.tensor([r['conditions'] for r in selected], device=scores.device, dtype=torch.float32)
    measured = torch.isfinite(distances)
    if not torch.all(counts > 0) or torch.any(measured & (distances > counts)):
        raise ValueError('Invalid original condition count')
    grades = torch.stack((counts, torch.where(measured, counts - distances, 0)), dim=1)
    indices = torch.arange(len(scores), device=scores.device)
    own_scores = torch.stack((scores[indices, indices], scores[indices, len(scores) + indices]), dim=1)
    ids = [[row['positive'], row['negative']] for row in selected]
    return ndcg_loss2pp_grades(own_scores.float() * 20, grades, ids), ordinary


def esci_gienapp_objective(scores, distances, embeddings):
    if len(embeddings) != 3 or any(t.ndim != 2 or t.shape != embeddings[0].shape for t in embeddings):
        raise ValueError('Expected matching query, positive, and negative embeddings')
    if len(embeddings[0]) != len(scores):
        raise ValueError('Embedding batch and score batch differ')
    _, ordinary = objective(scores, distances, 0, 1)
    return DISTRIBUTED_LOSS(*embeddings), ordinary
