"""Inference and metrics for score and parameter interpolation."""

import torch
import torch.nn.functional as F


WEIGHTS = tuple(step / 10 for step in range(-15, 16))


def average_scores(baseline, gold, weight):
    if baseline.shape != gold.shape:
        raise ValueError('Score matrices have different shapes')
    if weight == 0:
        return baseline
    if weight == 1:
        return gold
    return torch.lerp(baseline, gold, weight)


def average_parameters(target, baseline, gold, weight):
    if target.keys() != baseline.keys() or baseline.keys() != gold.keys():
        raise ValueError('Model state dictionaries have different keys')
    with torch.no_grad():
        for name, value in target.items():
            left, right = baseline[name], gold[name]
            if left.shape != right.shape or value.shape != left.shape:
                raise ValueError(f'Model tensor shapes differ: {name}')
            if value.dtype != left.dtype or left.dtype != right.dtype:
                raise ValueError(f'Model tensor dtypes differ: {name}')
            if left.is_floating_point():
                value.copy_(average_scores(left, right, weight))
            else:
                if not torch.equal(left, right):
                    raise ValueError(f'Non-floating model buffers differ: {name}')
                value.copy_(left)


class Evaluation:
    def __init__(self, plan, pairs, labels, device):
        self.plan = plan
        queries = plan['queries']
        document_ids = {text: index for index, text in enumerate(plan['documents'])}
        self.candidates = torch.tensor(plan['corpora']['mixed'], device=device)
        self.rows = torch.arange(len(queries), device=device)
        self.positive = torch.tensor([q['positive'] for q in queries], device=device)
        self.gold = torch.tensor([document_ids[pairs[q['query_id']]['gold']] for q in queries], device=device)
        self.baseline = torch.tensor([document_ids[pairs[q['query_id']]['baseline']] for q in queries], device=device)
        self.strict = torch.tensor([labels[q['query_id']]['d_baseline'] > 0 for q in queries], device=device)
        if not self.strict.any():
            raise ValueError('No strictly negative baseline alternatives')
        candidate_set = set(plan['corpora']['mixed'])
        relevant = torch.zeros((len(queries), len(plan['documents'])), dtype=torch.bool, device=device)
        counts = []
        for index, query in enumerate(queries):
            available = set(query['relevant']) & candidate_set
            if not available:
                raise ValueError('Query has no relevant document in the mixed corpus')
            relevant[index, list(available)] = True
            counts.append(len(available))
        self.relevant = relevant
        self.relevant_counts = torch.tensor(counts, device=device)

    def measure(self, scores):
        expected = (len(self.plan['queries']), len(self.plan['documents']))
        if scores.shape != expected or not torch.isfinite(scores).all():
            raise ValueError('Invalid full-corpus score matrix')
        top = scores[:, self.candidates].topk(self.plan['cutoff'], dim=1).indices
        retrieved = self.candidates[top]
        recall = self.relevant.gather(1, retrieved).sum(1) / self.relevant_counts
        positive = scores[self.rows, self.positive]
        gold = scores[self.rows, self.gold]
        baseline = scores[self.rows, self.baseline]
        wins = ((positive > gold).float() + (positive > baseline).float()) / 2
        metrics = dict(recall=recall.double().mean().item(),
                       winrate=wins[self.strict].double().mean().item())
        return metrics, recall, wins


def encode_scores(model, plan):
    with torch.inference_mode():
        queries = F.normalize(model.encode([q['query'] for q in plan['queries']], batch_size=32,
            convert_to_tensor=True, show_progress_bar=False).float(), dim=1)
        if plan['modality'] == 'text':
            encoded = model.encode(plan['documents'], batch_size=32,
                convert_to_tensor=True, show_progress_bar=False)
        else:
            from train import encode_documents
            encoded = encode_documents(model, plan['documents'], plan['modality'], 32, False)
        documents = F.normalize(encoded.float(), dim=1)
        return queries @ documents.T
