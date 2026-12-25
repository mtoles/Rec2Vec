"""Use the existing MSE objective on independently generated attribute queries."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup
import wandb

from utils.build_wordnet_attribute_data import distances
from utils.graded_losses import BatchGradedMarginMSELoss
from utils.multiconir_training import encode_texts
from utils.synthetic_attribute_protocol import digest, load_rows, ndcg, read, write
from utils.synthetic_attribute_training import check_config, checkpoint_hashes, embed, load_model, model_digest


def evaluate(model, rows, config, output, split):
    documents = embed(model, [row['document'] for row in rows], config)
    queries = embed(model, [row['query'] for row in rows], config)
    query_states = np.array([row['query_states'] for row in rows])
    document_states = np.array([row['document_states'] for row in rows])
    values = ndcg(queries @ documents.T, distances(query_states, document_states), (query_states != 0).sum(axis=1))
    result = {'ndcg': float(values.mean()), 'queries': len(rows), 'corpus_documents': len(rows),
              'by_condition': {condition: float(values[[row['condition'] == condition for row in rows]].mean())
                               for condition in sorted({row['condition'] for row in rows})}}
    np.save(output / f'{split}_documents.npy', documents)
    np.save(output / f'{split}_ndcg.npy', values)
    write(output / f'{split}.json', result)
    return result


def train(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Inspect an existing run before restarting: {output}')
    if config['epochs'] != 1:
        raise ValueError('This experiment uses one epoch')
    rows = load_rows(Path(config['dataset']), 'train')
    query_states = np.array([row['query_states'] for row in rows])
    document_states = np.array([row['document_states'] for row in rows])
    batches = np.load(Path(config['work']) / 'batches.npz')
    if len(batches['queries']) != config['optimizer_steps']:
        raise ValueError('Optimizer step count changed')
    model = load_model(config)
    initial_digest = model_digest(model)
    objective = BatchGradedMarginMSELoss(model, config['margin'], binary=config['method'] == 'MSE')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = get_cosine_schedule_with_warmup(optimizer, config['warmup_steps'], config['optimizer_steps'])
    own = torch.zeros((4, 32), device='cuda:0', dtype=torch.bool)
    for index in range(4):
        own[index, 4 + 7 * index:4 + 7 * (index + 1)] = True
    output.mkdir(parents=True)
    write(output / 'config.json', config)
    run = wandb.init(project=config['wandb_project'], group=config['wandb_group'], entity=config['wandb_entity'],
                     name=config['name'], config=config, mode=config['wandb_mode'], dir=str(output))
    run.define_metric('train/step')
    run.define_metric('train/*', step_metric='train/step')
    write(output / 'wandb.json', {'id': run.id, 'path': run.path, 'mode': config['wandb_mode']})
    started, losses = time.monotonic(), []
    model.train()
    with (output / 'training.jsonl').open('w') as handle:
        for step, (queries, negatives) in enumerate(zip(batches['queries'], batches['negatives']), 1):
            documents = np.r_[queries, negatives]
            if len(set(documents)) != 32:
                raise ValueError('Repeated document within a batch')
            raw_distances = torch.tensor(distances(query_states[queries], document_states[documents]),
                                         device='cuda:0', dtype=torch.float32)
            if not torch.all(raw_distances.diagonal() == 0) or not torch.all(raw_distances[own] > 0):
                raise ValueError('Incorrect positive or designated-negative labels')
            targets = (raw_distances / (config['V'] if config['V'] is not None else 1)).clamp(0, 1)
            texts = [rows[index]['query'] for index in queries] + [rows[index]['document'] for index in documents]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embeddings = encode_texts(model, texts, 'cuda:0', config['max_length'])
            loss = objective.compute_loss_from_embeddings([embeddings[:4], embeddings[4:8], embeddings[8:]],
                                                          targets[own], own, candidate_targets=targets)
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
            handle.write(json.dumps(record, allow_nan=False) + '\n')
            handle.flush()
            run.log(record, step=step)
            losses.append(loss.item())
            if step == 1 or step % 100 == 0 or step == config['optimizer_steps']:
                print(json.dumps(record), flush=True)
    model.save(str(output / 'final'))
    validation = evaluate(model, load_rows(Path(config['dataset']), 'validation'), config, output, 'validation')
    run.log({'validation/ndcg': validation['ndcg'],
             **{f'validation/{key}/ndcg': value for key, value in validation['by_condition'].items()}},
            step=config['optimizer_steps'] + 1)
    run.finish()
    write(output / 'complete.json', {'config_sha256': digest(config_path), 'validation_ndcg': validation['ndcg'],
                                    'validation_by_condition': validation['by_condition'],
                                    'steps': len(losses), 'first_100_loss': float(np.mean(losses[:100])),
                                    'last_100_loss': float(np.mean(losses[-100:])),
                                    'checkpoint_sha256': checkpoint_hashes(output), 'initial_encoder_sha256': initial_digest,
                                    'seconds': time.monotonic() - started})
    print(json.dumps({'complete': config['name'], 'validation_ndcg': validation['ndcg']}), flush=True)


def selected(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    complete = read(output / 'complete.json')
    if complete['config_sha256'] != digest(config_path) or read(output / 'config.json') != config:
        raise ValueError('Selected configuration changed')
    if checkpoint_hashes(output) != complete['checkpoint_sha256']:
        raise ValueError('Selected encoder changed')
    marker = output / 'selected_complete.json'
    if marker.exists():
        if read(marker)['config_sha256'] != digest(config_path):
            raise ValueError('Selected evaluation changed')
        return
    model = load_model(config, output / 'final')
    result = evaluate(model, load_rows(Path(config['dataset']), 'test'), config, output, 'test')
    write(marker, {'config_sha256': digest(config_path), 'test': result})


def untrained(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['work']) / 'untrained'
    marker = output / 'selected_complete.json'
    if marker.exists():
        if read(marker)['reference_config_sha256'] != digest(config_path):
            raise ValueError('Reference encoder configuration changed')
        return
    output.mkdir(exist_ok=True)
    model = load_model(config)
    for split in ('validation', 'test'):
        evaluate(model, load_rows(Path(config['dataset']), split), config, output, split)
    write(marker, {'reference_config_sha256': digest(config_path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('train', 'selected', 'untrained'), default='train')
    args = parser.parse_args()
    {'train': train, 'selected': selected, 'untrained': untrained}[args.mode](args.config)


if __name__ == '__main__':
    main()
