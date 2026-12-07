"""Train and validate one frozen MultiConIR InfoNCE/GOLD configuration."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from datasets import load_from_disk
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import get_cosine_schedule_with_warmup, set_seed
import wandb

from utils.multiconir import batch_plan, materialize_batch, validate_families
from utils.multiconir_training import distance_tensor, encode_texts, multiconir_objective, retrieval_metrics


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def autocast(enabled):
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16) if enabled else nullcontext()


def embed(model, texts, config, batch_size=64):
    model.eval()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            with autocast(config['bf16_encoder']):
                batch = encode_texts(model, texts[start:start + batch_size], config['device'], config['max_length'])
            embeddings.append(batch.cpu())
    return torch.cat(embeddings)


def evaluate(model, families, config):
    queries = [family['rephrased_query'] for family in families]
    corpus = [text for family in families for text in [family['positive_example'], *family['hard_negatives']]]
    query_embeddings = embed(model, queries, config)
    document_embeddings = embed(model, corpus, config)
    scores = (query_embeddings @ document_embeddings.T).numpy()
    return retrieval_metrics(scores, families)


def logged_step(run, handle, record):
    handle.write(json.dumps(record, allow_nan=False) + '\n')
    handle.flush()
    run.log(record, step=record['train/step'])


def train(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Use a new run directory: {output}')
    if config['epochs'] != 1:
        raise ValueError('This experiment is fixed to one epoch')
    if config['device'] != 'cuda:0' or not torch.cuda.is_available():
        raise ValueError('Launch one visible CUDA device per process')
    for package, version in config['package_versions'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'Experiment dependency changed: {package}')
    torch.set_num_threads(config['cpu_threads'])
    set_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = Path(config['dataset'])
    for relative, expected in config['dataset_sha256'].items():
        if digest(dataset / relative) != expected:
            raise ValueError(f'Dataset changed: {relative}')
    for relative, expected in config['source_sha256'].items():
        if digest(Path(__file__).resolve().parents[1] / relative) != expected:
            raise ValueError(f'Frozen training source changed: {relative}')
    families = load_from_disk(str(dataset / 'families')).to_list()
    validate_families(families)
    train_families = [family for family in families if family['split'] == 'train']
    validation_families = [family for family in families if family['split'] == 'validation']
    lookup = {family['family_id']: family for family in train_families}
    plans = batch_plan(train_families, seed=config['batch_seed'])
    if len(plans) != config['optimizer_steps']:
        raise ValueError('Batch count does not match the frozen training plan')
    model = SentenceTransformer(config['model_name'], revision=config['model_revision'],
                                trust_remote_code=config['trust_remote_code'], local_files_only=True,
                                model_kwargs={'attn_implementation': 'sdpa'},
                                device=config['device'])
    model.max_seq_length = config['max_length']
    output.mkdir(parents=True)
    write_json(output / 'config.json', config)
    wandb_mode = config['wandb_mode'] if 'wandb_mode' in config else 'online'
    wandb_entity = config['wandb_entity'] if 'wandb_entity' in config else None
    run = wandb.init(project=config['wandb_project'], group=config['wandb_group'], entity=wandb_entity,
                     name=config['name'], config=config, mode=wandb_mode, dir=str(output),
                     settings=wandb.Settings(init_timeout=90))
    run.define_metric('train/step')
    run.define_metric('train/*', step_metric='train/step')
    wandb_url = run.url if wandb_mode == 'online' else None
    write_json(output / 'wandb.json', {'id': run.id, 'url': wandb_url, 'path': run.path, 'mode': wandb_mode})
    print(json.dumps({'event': 'wandb_initialized', 'mode': wandb_mode,
                      'url': wandb_url, 'name': config['name']}), flush=True)
    if config['alpha'] == 0:
        untrained = evaluate(model, validation_families, config)
        write_json(output / 'untrained_validation.json', untrained)
        run.log({f'untrained/{key}': value for key, value in untrained['metrics'].items()}, step=0)
        print(json.dumps({'event': 'untrained_validation', **untrained['metrics']}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=config['warmup_steps'],
                                               num_training_steps=len(plans))
    losses = []
    started = time.monotonic()
    model.train()
    with (output / 'training.jsonl').open('w') as history:
        for step, plan in enumerate(plans, 1):
            batch = materialize_batch(plan, lookup)
            optimizer.zero_grad(set_to_none=True)
            with autocast(config['bf16_encoder']):
                embeddings = encode_texts(model, batch['queries'] + batch['documents'], config['device'], config['max_length'])
            scores = embeddings[:4] @ embeddings[4:].T
            distances = distance_tensor(batch, config['device'])
            loss, ordinary = multiconir_objective(scores, distances, config['alpha'], config['V'], config['score_scale'])
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss at optimizer step {step}')
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'], error_if_nonfinite=True)
            learning_rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            indices = torch.arange(4, device=scores.device)
            positive = indices * 8
            hard = torch.isfinite(distances) & (distances > 0)
            same_domain = torch.tensor(batch['same_domain'], device=scores.device)
            cross_family = ~torch.isfinite(distances)
            record = {'train/step': step, 'train/epoch': step / len(plans),
                      'train/loss': loss.item(), 'train/infonce_loss': ordinary.item(),
                      'train/gradient_norm': gradient_norm.item(), 'train/learning_rate': learning_rate,
                      'train/positive_cosine': scores[indices, positive].mean().item(),
                      'train/own_hard_cosine': scores[hard].mean().item(),
                      'train/same_domain_other_family_cosine': scores[cross_family & same_domain].mean().item(),
                      'train/other_domain_cosine': scores[~same_domain].mean().item(),
                      'train/padding_queries': sum(batch['query_is_padding']),
                      'train/queries_seen': step * 4, 'train/documents_seen': step * 32,
                      'train/elapsed_seconds': time.monotonic() - started}
            logged_step(run, history, record)
            losses.append(record['train/loss'])
            if step == 1 or step % 10 == 0 or step == len(plans):
                print(json.dumps(record, allow_nan=False), flush=True)
    model.save(str(output / 'final'))
    validation = evaluate(model, validation_families, config)
    write_json(output / 'validation.json', validation)
    log = {f'validation/{key}': value for key, value in validation['metrics'].items()}
    for domain, metrics in validation['by_domain'].items():
        log.update({f'validation/{domain}/{key}': value for key, value in metrics.items()})
    run.log(log, step=len(plans) + 1)
    training_summary = {'optimizer_steps': len(plans), 'mean_loss': float(np.mean(losses)),
                        'first_10_mean_loss': float(np.mean(losses[:10])),
                        'last_10_mean_loss': float(np.mean(losses[-10:])),
                        'elapsed_seconds': time.monotonic() - started}
    run.summary.update({'training_mean_loss': training_summary['mean_loss'],
                        'training_first_10_mean_loss': training_summary['first_10_mean_loss'],
                        'training_last_10_mean_loss': training_summary['last_10_mean_loss']})
    run.finish()
    write_json(output / 'complete.json', {'config_sha256': digest(output / 'config.json'),
                                         'validation': validation['metrics'], 'training': training_summary})
    print(json.dumps({'event': 'complete', 'validation': validation['metrics'], 'training': training_summary}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    train(json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
