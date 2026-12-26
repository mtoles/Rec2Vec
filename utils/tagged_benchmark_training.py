"""Train or evaluate one frozen configuration of the annotated-document benchmark."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup
import wandb

from utils.multiconir_training import encode_texts
from utils.synthetic_attribute_protocol import digest, load_rows, read, write
from utils.synthetic_attribute_training import check_config, checkpoint_hashes, load_model, model_digest
from utils.tagged_benchmark_data import distance_matrix
from utils.tagged_benchmark_losses import TaggedBenchmarkLoss
from utils.tagged_benchmark_metrics import evaluate_scores


def encode_batch(model, texts, config):
    size = config['encoder_microbatch_size']
    return torch.cat([encode_texts(model, texts[start:start + size], 'cuda:0', config['max_length'])
                      for start in range(0, len(texts), size)])


def embed(model, texts, config):
    size = config['evaluation_batch_size'] if 'evaluation_batch_size' in config else 8
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(texts), size):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                value = encode_texts(model, texts[start:start + size], 'cuda:0', config['max_length'])
            values.append(value.cpu().numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite evaluation embeddings')
    return result


def evaluate(model, config, output, split):
    dataset = Path(config['dataset'])
    rows = load_rows(dataset, split)
    documents = embed(model, [row['document'] for row in rows], config)
    queries = embed(model, [row['query'] for row in rows], config)
    distances = distance_matrix(rows, rows, read(dataset / 'attributes.json'))
    family = np.load(dataset / f'{split}_families.npz')['negatives']
    result = evaluate_scores(queries @ documents.T, distances, [row['conditions'] for row in rows], family)
    result['inference_batch_size'] = config['evaluation_batch_size'] if 'evaluation_batch_size' in config else 8
    result['inference_source_sha256'] = digest(__file__)
    np.save(output / f'{split}_documents.npy', documents)
    np.save(output / f'{split}_queries.npy', queries)
    write(output / f'{split}.json', result)
    return result


def train(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(f'Inspect incomplete run before restarting: {output}')
    rows = load_rows(Path(config['dataset']), 'train')
    batches = np.load(Path(config['dataset']) / 'train_batches.npz')
    model = load_model(config)
    initial = model_digest(model)
    if config['gradient_checkpointing']:
        model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    objective = TaggedBenchmarkLoss(model, config).to('cuda:0')
    optimizer = torch.optim.AdamW(objective.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    schedule = get_cosine_schedule_with_warmup(optimizer, config['warmup_steps'], config['optimizer_steps'])
    output.mkdir(parents=True)
    write(output / 'config.json', config)
    run = wandb.init(project='Rec2Vec', entity='mattslab', group=Path(config['work']).name,
                     name=config['name'], config=config, mode='offline', dir=str(output))
    run.define_metric('train/step')
    run.define_metric('train/*', step_metric='train/step')
    write(output / 'wandb.json', {'id': run.id, 'path': run.path, 'mode': 'offline'})
    started = time.monotonic()
    model.train()
    first_scores = None
    started_record = {'config_sha256': digest(config_path), 'initial_encoder_sha256': initial}
    write(output / 'training_started.json', started_record)
    with (output / 'training.jsonl').open('w') as handle:
        for step, (sources, negatives, values) in enumerate(zip(batches['sources'], batches['negatives'], batches['distances']), 1):
            candidates = np.concatenate((sources[:, None], negatives), axis=1).ravel()
            texts = [rows[int(index)]['query'] for index in sources] + [rows[int(index)]['document'] for index in candidates]
            distances = torch.tensor(values, device='cuda:0', dtype=torch.float32)
            conditions = torch.tensor([rows[int(index)]['conditions'] for index in sources], device='cuda:0', dtype=torch.float32)
            ids = [rows[int(index)]['id'] for index in candidates]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embeddings = encode_batch(model, texts, config)
            if first_scores is None:
                first_scores = (embeddings[:4] @ embeddings[4:].T).detach().cpu().tolist()
                write(output / 'training_started.json', dict(started_record, first_scores=first_scores))
            loss = objective(embeddings, distances, conditions, ids)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss at step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(objective.parameters(), config['max_grad_norm'], error_if_nonfinite=True)
            rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            schedule.step()
            record = {'train/step': step, 'train/loss': loss.item(), 'train/gradient_norm': norm.item(),
                      'train/learning_rate': rate, 'train/seconds': time.monotonic() - started}
            handle.write(json.dumps(record, allow_nan=False) + '\n')
            handle.flush()
            run.log(record, step=step)
            if step == 1 or step % 100 == 0:
                print(json.dumps(record), flush=True)
    if step != config['optimizer_steps']:
        raise ValueError('Optimizer step count differs from the frozen configuration')
    model.save(str(output / 'final'))
    if config['method'].startswith('SigLIP'):
        write(output / 'loss_parameters.json', {'scale': objective.inner.logit_scale.exp().item(),
                                               'bias': objective.inner.logit_bias.item()})
    optimizer.zero_grad(set_to_none=True)
    del optimizer, schedule, objective, embeddings, loss
    torch.cuda.empty_cache()
    result = evaluate(model, config, output, 'validation')
    run.log({f'validation/{key}': value for key, value in result['metrics'].items()}, step=step + 1)
    run.finish()
    write(output / 'complete.json', {'config_sha256': digest(config_path), 'steps': step,
                                    'checkpoint_sha256': checkpoint_hashes(output), 'initial_encoder_sha256': initial,
                                    'first_scores': first_scores, 'seconds': time.monotonic() - started,
                                    'validation_metrics': result['metrics']})


def test(config_path):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    complete = read(output / 'complete.json')
    if complete['config_sha256'] != digest(config_path) or checkpoint_hashes(output) != complete['checkpoint_sha256']:
        raise ValueError('Selected configuration or checkpoint changed')
    marker = output / 'test_complete.json'
    if marker.exists():
        if read(marker)['config_sha256'] != digest(config_path):
            raise ValueError('Test configuration changed')
        return
    model = load_model(config, output / 'final')
    evaluate(model, config, output, 'test')
    write(marker, {'config_sha256': digest(config_path), 'test_sha256': digest(output / 'test.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('train', 'test'), required=True)
    args = parser.parse_args()
    (train if args.mode == 'train' else test)(args.config)


if __name__ == '__main__':
    main()
