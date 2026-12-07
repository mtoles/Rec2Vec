"""Frozen ESCI batches and paired retrieval evaluation."""

from pathlib import Path
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from utils.multiconir_training import encode_texts
from utils.signed_v12 import signed_v12_objective
from utils.train_multiconir import autocast, digest, write_json


def objective(scores, distances, alpha, value):
    measured = torch.isfinite(distances)
    labels = torch.stack((torch.where(measured, distances, 0), measured.float()), dim=1)
    loss = signed_v12_objective(scores, labels, alpha, value)
    ordinary = F.cross_entropy(scores.float() * 20, torch.arange(len(scores), device=scores.device))
    return loss, ordinary


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def encode(model, texts, config):
    model.eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            with autocast(True):
                vectors.append(encode_texts(model, texts[start:start + 16], 'cuda:0', 8192).cpu())
    return torch.cat(vectors)


def metrics(scores, plan):
    scores = np.asarray(scores)
    if scores.shape != (len(plan['queries']), len(plan['documents'])) or not np.isfinite(scores).all():
        raise ValueError('Evaluation score matrix is invalid')
    candidates = np.asarray(plan['corpus'])
    corpus = set(plan['corpus'])
    records = []
    for values, query in zip(scores, plan['queries']):
        relevant = sorted(set(query['relevant']) & corpus)
        if not relevant:
            raise ValueError('No relevant document in evaluation corpus')
        selected = values[candidates]
        highest = selected.max()
        top = candidates[selected == highest]
        record = {'query_id': query['query_id'],
                  'precision_at_1': float(np.isin(top, relevant).mean())}
        for cutoff in (5, 25):
            credit = sum(np.clip((cutoff - np.sum(selected > values[index])) /
                                 np.sum(selected == values[index]), 0, 1) for index in relevant)
            record[f'recall_at_{cutoff}'] = float(credit / len(relevant))
        positive, gold, baseline, easy = values[query['ordering_ids']]
        record.update(strict=query['strict'], paired_win_rate=float(((positive > gold) +
                      float(positive > baseline)) / 2),
                      triple_complete=float(((positive > gold and gold > easy) +
                      float(positive > baseline and baseline > easy)) / 2),
                      relevance_monotonicity=float(((positive > gold) + float(gold > easy) +
                      float(positive > baseline) + float(baseline > easy)) / 4))
        records.append(record)
    strict = [row for row in records if row['strict']]
    if not strict:
        raise ValueError('No strict-negative evaluation pairs')
    aggregate = {key: float(np.mean([row[key] for row in records]))
                 for key in ('precision_at_1', 'recall_at_5', 'recall_at_25')}
    aggregate.update({key: float(np.mean([row[key] for row in strict]))
                      for key in ('paired_win_rate', 'triple_complete', 'relevance_monotonicity')})
    return {'metrics': aggregate, 'queries': records, 'strict_queries': len(strict),
            'corpus_documents': len(candidates)}


def evaluate(model, plan_path, config):
    plan = json.loads(Path(plan_path).read_text())
    queries = encode(model, [row['query'] for row in plan['queries']], config)
    documents = encode(model, plan['documents'], config)
    return metrics((queries @ documents.T).numpy(), plan)


def verify_files(hashes):
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f'Experiment input changed: {path}')


def audit_history(output, expected_steps):
    records = load_rows(output / 'training.jsonl')
    if [row['train/step'] for row in records] != list(range(1, expected_steps + 1)):
        raise ValueError('Missing or duplicate optimizer-step loss records')
    for row in records:
        if not all(math.isfinite(row[key]) for key in row if isinstance(row[key], (float, int))):
            raise ValueError('Nonfinite training diagnostic')
    write_json(output / 'logging_audit.json', {'finite_records': len(records),
               'logged_loss': 'Mean per-query weighted cross entropy over each accumulation group',
               'ordinary_loss': 'Mean per-query unweighted cross entropy on the same scores',
               'wandb': 'Same scalar dictionary passed to persistent offline W&B SDK run'})
