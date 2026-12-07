"""Train one pinned GTE ESCI run with fixed batches and FP32 InfoNCE."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import get_cosine_schedule_with_warmup, set_seed
import wandb

from utils.gte_text import audit_history, evaluate, load_rows, objective, verify_files
from utils.multiconir_training import encode_texts
from utils.train_multiconir import autocast, digest, logged_step, write_json


def train(config, profile=False):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(output)
    verify_files(config['input_hashes'])
    for relative, expected in config['source_hashes'].items():
        if digest(Path(__file__).resolve().parents[1] / relative) != expected:
            raise ValueError(f'Frozen training source changed: {relative}')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    set_seed(config['seed'])
    model = SentenceTransformer(config['model']['model'], revision=config['model']['revision'],
                                local_files_only=True, trust_remote_code=False, device='cuda:0',
                                model_kwargs={'attn_implementation': 'sdpa'})
    model.max_seq_length = 8192
    rows = load_rows(config['rows'])
    batches = json.loads(Path(config['batches']).read_text())
    if profile:
        batches = sorted(batches, key=lambda batch: sum(max(rows[i]['lengths'][key] for i in batch)
                         for key in range(3)) * len(batch), reverse=True)[:4]
    steps = math.ceil(len(batches) / 4)
    output.mkdir(parents=True)
    write_json(output / 'config.json', config)
    run = wandb.init(project='Rec2Vec', entity='mattslab', group=config['group'], name=config['name'],
                     config=config, mode='offline', dir=str(output))
    run.define_metric('train/step')
    run.define_metric('train/*', step_metric='train/step')
    write_json(output / 'wandb.json', {'id': run.id, 'mode': 'offline', 'path': run.path})
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * .1), steps)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (output / 'training.jsonl').open('w') as history:
        for step, start in enumerate(range(0, len(batches), 4), 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            group = batches[start:start + 4]
            count = sum(map(len, group))
            weighted, vanilla = 0., 0.
            for batch in group:
                selected = [rows[index] for index in batch]
                with autocast(True):
                    embeddings = [encode_texts(model, [row[key] for row in selected], 'cuda:0', 8192)
                                  for key in ('query', 'positive', 'negative')]
                anchors, positives, negatives = embeddings
                scores = anchors @ torch.cat((positives, negatives)).T
                distances = torch.tensor([float('nan') if row['distance'] is None else row['distance']
                                          for row in selected], device='cuda:0')
                loss, ordinary = objective(scores, distances, config['alpha'], config['V'])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                (loss * (len(batch) / count)).backward()
                weighted += loss.item() * len(batch) / count
                vanilla += ordinary.item() * len(batch) / count
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            learning_rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            record = {'train/step': step, 'train/loss': weighted, 'train/infonce_loss': vanilla,
                      'train/gradient_norm': norm.item(), 'train/learning_rate': learning_rate,
                      'train/epoch': min(start + 4, len(batches)) / len(batches),
                      'train/queries': count, 'train/elapsed_seconds': time.monotonic() - started}
            logged_step(run, history, record)
            if step == 1 or step % 10 == 0 or step == steps:
                print(json.dumps(record), flush=True)
    audit_history(output, steps)
    peak = torch.cuda.max_memory_reserved() / 2**30
    if profile:
        write_json(output / 'profile.json', {'peak_reserved_gib': peak,
                   'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                   'seconds': time.monotonic() - started})
        run.finish()
        return
    model.save_pretrained(str(output / 'final'))
    if config['condition'] == 'gold' and config['seed'] == 42:
        initial = SentenceTransformer(config['model']['model'], revision=config['model']['revision'],
                    local_files_only=True, device='cuda:0', model_kwargs={'attn_implementation': 'sdpa'})
        write_json(output / 'untrained_validation.json', evaluate(initial, config['validation'], config))
        del initial
        torch.cuda.empty_cache()
    result = evaluate(model, config['validation'], config)
    write_json(output / 'validation.json', result)
    run.log({f'validation/{key}': value for key, value in result['metrics'].items()}, step=steps + 1)
    records = load_rows(output / 'training.jsonl')
    summary = {'steps': steps, 'peak_reserved_gib': peak,
               'training_seconds': records[-1]['train/elapsed_seconds'],
               'total_seconds': time.monotonic() - started,
               'first_10_loss': float(np.mean([row['train/loss'] for row in records[:10]])),
               'last_10_loss': float(np.mean([row['train/loss'] for row in records[-10:]]))}
    run.finish()
    write_json(output / 'complete.json', {'config_sha256': digest(output / 'config.json'),
               'validation': result['metrics'], 'training': summary})
    print(json.dumps({'event': 'complete', **summary, 'metrics': result['metrics']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--test-plan', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.test_plan is None:
        train(config, args.profile)
    else:
        output = Path(config['output'])
        verify_files(config['input_hashes'])
        torch.set_num_threads(4)
        model = SentenceTransformer(str(output / 'final'), device='cuda:0',
                                    model_kwargs={'attn_implementation': 'sdpa'})
        result = evaluate(model, args.test_plan, config)
        result['plan_sha256'] = digest(args.test_plan)
        result['config_sha256'] = digest(output / 'config.json')
        write_json(output / 'test.json', result)


if __name__ == '__main__':
    main()
