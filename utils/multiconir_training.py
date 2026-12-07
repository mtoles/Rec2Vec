"""Multi-negative GOLD objective and source-family evaluation for MultiConIR."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def distance_tensor(batch, device):
    return torch.tensor([[float('nan') if value is None else value for value in row]
                         for row in batch['query_distances']], device=device, dtype=torch.float32)


def multiconir_objective(scores, distances, alpha, V, scale=20.0):
    if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(V) or V == 0 or scale <= 0:
        raise ValueError('Require finite nonnegative alpha, finite nonzero V, and positive score scale')
    if scores.shape != (4, 32) or distances.shape != scores.shape:
        raise ValueError('MultiConIR requires four queries and 32 documents')
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite similarity score')
    measured = ~torch.isnan(distances)
    expected = torch.arange(32, device=scores.device)[None, :] // 8 == torch.arange(4, device=scores.device)[:, None]
    positives = torch.arange(4, device=scores.device) * 8
    hard = measured & (distances > 0)
    if (not torch.equal(measured, expected)
            or not torch.all(distances[torch.arange(4, device=scores.device), positives] == 0)
            or not torch.all(hard.sum(dim=1) == 7)
            or not torch.isfinite(distances[measured]).all()
            or not torch.all((distances[hard] >= 1) & (distances[hard] <= 10))
            or not torch.all(distances[hard] == distances[hard].round())):
        raise ValueError('Invalid own-family distances or unmeasured cross-family labels')
    logits = scores.float() * scale
    raw = torch.where(hard, distances, torch.zeros_like(distances))
    offsets = math.copysign(1.0, V) * alpha * torch.log1p(raw / abs(V))
    adjusted = logits + offsets
    loss = F.cross_entropy(adjusted, positives)
    ordinary = F.cross_entropy(logits, positives)
    return loss, ordinary


def encode_texts(model, texts, device, max_length):
    features = model.tokenizer(texts, padding=True, truncation=False, return_tensors='pt')
    if features['input_ids'].shape[1] > max_length:
        raise ValueError('Overlength input; refuse to discard source text')
    features = {name: tensor.to(device) for name, tensor in features.items()}
    embeddings = model(features)['sentence_embedding'].float()
    return F.normalize(embeddings, dim=1)


def tie_averaged_ndcg(scores):
    gains = np.arange(10, -1, -1, dtype=np.float64)
    order = np.argsort(-scores, kind='stable')
    ranked_scores, ranked_gains = scores[order], gains[order]
    discounts = 1 / np.log2(np.arange(2, 13))
    start = 0
    dcg = 0.0
    while start < 11:
        end = start + 1
        while end < 11 and ranked_scores[end] == ranked_scores[start]:
            end += 1
        dcg += ranked_gains[start:end].mean() * discounts[start:end].sum()
        start = end
    return float(dcg / (gains * discounts).sum())


def retrieval_metrics(scores, families):
    scores = np.asarray(scores)
    if scores.shape != (len(families), 11 * len(families)) or not np.isfinite(scores).all():
        raise ValueError('Expected finite query-by-corpus scores with eleven documents per family')
    rows = []
    for index, family in enumerate(families):
        positive = scores[index, index * 11]
        better = int(np.sum(scores[index] > positive))
        tied = int(np.sum(scores[index] == positive))
        own = scores[index, index * 11:(index + 1) * 11]
        adjacent = own[:-1] > own[1:]
        rows.append({'family_id': family['family_id'], 'domain': family['domain'],
                     'precision_at_1': float(np.clip((1 - better) / tied, 0, 1)),
                     'recall_at_5': float(np.clip((5 - better) / tied, 0, 1)),
                     'adjacent_win_rate': float(adjacent.mean()),
                     'complete_ordering': float(adjacent.all()),
                     'ndcg_at_11': tie_averaged_ndcg(own),
                     'positive_vs_hard_win_rate': float((positive > own[1:]).mean()),
                     'positive_tied_with_other_document': float(tied > 1)})
    keys = [key for key in rows[0] if key not in ('family_id', 'domain')]
    aggregate = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    by_domain = {domain: {key: float(np.mean([row[key] for row in rows if row['domain'] == domain]))
                          for key in keys} for domain in sorted({row['domain'] for row in rows})}
    return {'metrics': aggregate, 'by_domain': by_domain, 'families': rows,
            'queries': len(families), 'corpus_documents': scores.shape[1],
            'tie_policy': 'Average retrieval credit over tied ranks; strict ordering wins; tie-averaged linear-gain nDCG.'}
