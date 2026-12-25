"""Train the approved literal-attribute MSE comparison using the existing loss."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import get_cosine_schedule_with_warmup, set_seed
import wandb

from utils.graded_losses import BatchGradedMarginMSELoss
from utils.multiconir_training import encode_texts
from utils.synthetic_attributes import distance_matrix
from utils.synthetic_attribute_protocol import digest, load_rows, ndcg, read, write


def check_config(config):
    for path, expected in config['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen input changed: {path}')
    for package, expected in config['package_versions'].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f'Package version changed: {package}')
    if not torch.cuda.is_available():
        raise ValueError('Training requires a visible GPU')


def load_model(config, checkpoint=None):
    torch.set_num_threads(config['cpu_threads'])
    set_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    arguments = {'trust_remote_code': False, 'local_files_only': True,
                 'model_kwargs': {'attn_implementation': 'sdpa'}, 'device': 'cuda:0'}
    if checkpoint is None:
        arguments['revision'] = config['model_revision']
    model = SentenceTransformer(config['model_name'] if checkpoint is None else str(checkpoint), **arguments)
    model.max_seq_length = config['max_length']
    return model


def embed(model, texts, config):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                value = encode_texts(model, texts[start:start + 64], 'cuda:0', config['max_length'])
            values.append(value.cpu().numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite embeddings')
    return result


def evaluate(model, rows, config, output, split):
    documents = embed(model, [row['document'] for row in rows], config)
    queries = embed(model, [row['query'] for row in rows], config)
    states = np.array([row['states'] for row in rows])
    scores = queries @ documents.T
    distances = distance_matrix(states, states)
    values = ndcg(scores, distances, np.sum(states != 0, axis=1))
    np.save(output / f'{split}_documents.npy', documents)
    np.save(output / f'{split}_ndcg.npy', values)
    write(output / f'{split}.json', {'ndcg': float(values.mean()), 'queries': len(rows),
                                    'corpus_documents': len(rows)})
    return float(values.mean())


def checkpoint_hashes(output):
    return {str(path.relative_to(output)): digest(path) for path in sorted((output / 'final').rglob('*'))
            if path.is_file()}


def model_digest(model):
    result = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def preflight(config_path):
    config = read(config_path)
    check_config(config)
    rows = load_rows(Path(config['dataset']), 'train')
    states = np.array([row['states'] for row in rows])
    batches = np.load(Path(config['work']) / 'batches.npz')
    queries, negatives = batches['queries'][0], batches['negatives'][0]
    documents = np.r_[queries, negatives]
    texts = [rows[index]['query'] for index in queries] + [rows[index]['document'] for index in documents]
    model = load_model(config)
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        embeddings = encode_texts(model, texts, 'cuda:0', config['max_length'])
    targets = torch.tensor(distance_matrix(states[queries], states[documents]), device='cuda:0').float() / 40
    own = torch.zeros((4, 32), device='cuda:0', dtype=torch.bool)
    for query in range(4):
        own[query, 4 + 7 * query:4 + 7 * (query + 1)] = True
    losses = {}
    for binary in (True, False):
        objective = BatchGradedMarginMSELoss(model, .25, binary=binary)
        loss = objective.compute_loss_from_embeddings([embeddings[:4], embeddings[4:8], embeddings[8:]],
                                                       targets[own], own, candidate_targets=targets)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite preflight loss')
        losses['MSE' if binary else 'MSE-GOLD'] = float(loss.detach())
        gradients = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
        if not all(gradient is None or torch.isfinite(gradient).all() for gradient in gradients):
            raise ValueError('Nonfinite preflight gradient')
    write(Path(config['work']) / 'preflight.json', {'finite_losses_and_gradients': True, 'losses': losses})
    print(json.dumps({'preflight': 'passed', 'losses': losses}), flush=True)


def train(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Incomplete or existing run must be inspected: {output}')
    train_rows = load_rows(Path(config['dataset']), 'train')
    validation_rows = load_rows(Path(config['dataset']), 'validation')
    states = np.array([row['states'] for row in train_rows])
    batches = np.load(Path(config['work']) / 'batches.npz')
    if len(batches['queries']) != config['optimizer_steps']:
        raise ValueError('Unexpected optimizer step count')
    model = load_model(config)
    initial_digest = model_digest(model)
    objective = BatchGradedMarginMSELoss(model, config['margin'], binary=config['method'] == 'MSE')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = get_cosine_schedule_with_warmup(optimizer, config['warmup_steps'], config['optimizer_steps'])
    output.mkdir(parents=True)
    write(output / 'config.json', config)
    run = wandb.init(project=config['wandb_project'], group=config['wandb_group'], entity=config['wandb_entity'],
                     name=config['name'], config=config, mode=config['wandb_mode'], dir=str(output))
    run.define_metric('train/step')
    run.define_metric('train/*', step_metric='train/step')
    write(output / 'wandb.json', {'id': run.id, 'path': run.path, 'mode': config['wandb_mode']})
    own = torch.zeros((4, 32), device='cuda:0', dtype=torch.bool)
    for query in range(4):
        own[query, 4 + 7 * query:4 + 7 * (query + 1)] = True
    started = time.monotonic()
    losses = []
    model.train()
    with (output / 'training.jsonl').open('w') as history:
        for step, (queries, negatives) in enumerate(zip(batches['queries'], batches['negatives']), 1):
            documents = np.r_[queries, negatives]
            if len(set(documents)) != 32:
                raise ValueError('Duplicate document within batch')
            texts = ([train_rows[index]['query'] for index in queries]
                     + [train_rows[index]['document'] for index in documents])
            raw_distances = torch.tensor(distance_matrix(states[queries], states[documents]), device='cuda:0', dtype=torch.float32)
            normalized = (raw_distances / (config['V'] if config['V'] is not None else 1)).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embeddings = encode_texts(model, texts, 'cuda:0', config['max_length'])
            raw = [embeddings[:4], embeddings[4:8], embeddings[8:]]
            loss = objective.compute_loss_from_embeddings(raw, normalized[own], own, candidate_targets=normalized)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss at step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'], error_if_nonfinite=True)
            learning_rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            scores = embeddings[:4] @ embeddings[4:].T
            record = {'train/step': step, 'train/loss': loss.item(), 'train/gradient_norm': norm.item(),
                      'train/learning_rate': learning_rate, 'train/positive_cosine': scores.diagonal().mean().item(),
                      'train/designated_negative_cosine': scores[own].mean().item(),
                      'train/designated_negative_distance': raw_distances[own].mean().item(),
                      'train/seconds': time.monotonic() - started}
            history.write(json.dumps(record, allow_nan=False) + '\n')
            history.flush()
            run.log(record, step=step)
            losses.append(loss.item())
            if step == 1 or step % 100 == 0 or step == config['optimizer_steps']:
                print(json.dumps(record), flush=True)
    model.save(str(output / 'final'))
    validation = evaluate(model, validation_rows, config, output, 'validation')
    run.log({'validation/ndcg': validation}, step=config['optimizer_steps'] + 1)
    run.finish()
    write(output / 'complete.json', {'config_sha256': digest(config_path), 'validation_ndcg': validation,
                                    'steps': len(losses), 'first_100_loss': float(np.mean(losses[:100])),
                                    'last_100_loss': float(np.mean(losses[-100:])),
                                    'checkpoint_sha256': checkpoint_hashes(output),
                                    'initial_encoder_sha256': initial_digest,
                                    'seconds': time.monotonic() - started})
    print(json.dumps({'complete': config['name'], 'validation_ndcg': validation}), flush=True)


def evaluate_selected(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    complete = read(output / 'complete.json')
    if complete['config_sha256'] != digest(config_path) or read(output / 'config.json') != config:
        raise ValueError('Completed model differs from selected configuration')
    if checkpoint_hashes(output) != complete['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    marker = output / 'selected_complete.json'
    if marker.exists():
        if read(marker)['config_sha256'] != digest(config_path):
            raise ValueError('Selected evaluation configuration changed')
        return
    model = load_model(config, output / 'final')
    dataset = Path(config['dataset'])
    train_rows = load_rows(dataset, 'train')
    np.save(output / 'train_documents.npy', embed(model, [row['document'] for row in train_rows], config))
    test = evaluate(model, load_rows(dataset, 'test'), config, output, 'test')
    write(marker, {'config_sha256': digest(config_path), 'test_ndcg': test})


def untrained(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['work']) / 'untrained'
    marker = output / 'selected_complete.json'
    if marker.exists():
        if read(marker)['reference_config_sha256'] != digest(config_path):
            raise ValueError('Untrained reference configuration changed')
        return
    output.mkdir(exist_ok=True)
    model = load_model(config)
    dataset = Path(config['dataset'])
    train_rows = load_rows(dataset, 'train')
    np.save(output / 'train_documents.npy', embed(model, [row['document'] for row in train_rows], config))
    for split in ('validation', 'test'):
        evaluate(model, load_rows(dataset, split), config, output, split)
    write(marker, {'reference_config_sha256': digest(config_path), 'encoder': config['model_name'],
                   'revision': config['model_revision']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('train', 'selected', 'untrained', 'preflight'), default='train')
    args = parser.parse_args()
    {'train': train, 'selected': evaluate_selected, 'untrained': untrained, 'preflight': preflight}[args.mode](args.config)


if __name__ == '__main__':
    main()
