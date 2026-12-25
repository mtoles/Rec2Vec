"""Triplet adapter for the unmodified released Gienapp distributed loss."""

from third_party.gienapp.loss import MarginLoss
from utils.multiconir_training import multiconir_objective


DISTRIBUTED_LOSS = MarginLoss(target='distributed', in_batch=False, error_fn='l2')


def triplet_embeddings(embeddings):
    if embeddings.ndim != 2 or embeddings.shape[0] != 36:
        raise ValueError('Expected four query embeddings and 32 document embeddings')
    documents = embeddings[4:].reshape(4, 8, embeddings.shape[1])
    queries = embeddings[:4].repeat_interleave(7, dim=0)
    positives = documents[:, 0].repeat_interleave(7, dim=0)
    negatives = documents[:, 1:].reshape(28, embeddings.shape[1])
    return queries, positives, negatives


def gienapp_objective(embeddings, scores, distances, config):
    queries, positives, negatives = triplet_embeddings(embeddings)
    loss = DISTRIBUTED_LOSS(queries, positives, negatives)
    ordinary, _ = multiconir_objective(scores, distances, 0, 1, config['score_scale'])
    return loss, ordinary
