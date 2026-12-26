"""Recover validation from saved encoder weights without retraining."""

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from utils.synthetic_attribute_protocol import digest, load_rows, read, write
from utils.synthetic_attribute_training import check_config, checkpoint_hashes, load_model, model_digest
from utils.tagged_benchmark_losses import TaggedBenchmarkLoss
from utils.tagged_benchmark_training import encode_batch, evaluate


def initial_record(config, reference_path):
    reference_config = read(reference_path)
    reference = read(Path(reference_config['output']) / 'complete.json')
    if 'first_scores_origin' in reference and reference['first_scores_origin'].startswith('Replayed'):
        raise ValueError('Initial-forward replay requires an observed reference, not another replay')
    if reference_config['seed'] != config['seed'] or reference_config['dataset'] != config['dataset']:
        raise ValueError('Initial-forward recovery reference must share seed and dataset')
    model = load_model(config)
    initial = model_digest(model)
    if initial != reference['initial_encoder_sha256']:
        raise ValueError('Recovered pretrained weights differ from the matched seed reference')
    if config['gradient_checkpointing']:
        model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    objective = TaggedBenchmarkLoss(model, config).to('cuda:0')
    rows = load_rows(Path(config['dataset']), 'train')
    batches = np.load(Path(config['dataset']) / 'train_batches.npz')
    sources, negatives = batches['sources'][0], batches['negatives'][0]
    candidates = np.concatenate((sources[:, None], negatives), axis=1).ravel()
    texts = [rows[int(index)]['query'] for index in sources] + [rows[int(index)]['document'] for index in candidates]
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        embeddings = encode_batch(model, texts, config)
    scores = (embeddings[:4] @ embeddings[4:].T).detach().cpu().numpy()
    np.testing.assert_allclose(scores, reference['first_scores'], rtol=0, atol=1e-6)
    del objective, embeddings, model
    torch.cuda.empty_cache()
    return {'initial_encoder_sha256': initial, 'first_scores': scores.tolist(),
            'first_scores_origin': 'Replayed pretrained forward, not a measurement recovered from the failed process.',
            'initial_encoder_sha256_origin': 'Reloaded pinned pretrained weights for recovery.',
            'initial_replay_reference_config_sha256': digest(reference_path)}


def recover(config_path, reference_path=None):
    config = read(config_path)
    check_config(config)
    output = Path(config['output'])
    if read(output / 'config.json') != config:
        raise ValueError('Saved training configuration changed')
    history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
    if ([row['train/step'] for row in history] != list(range(1, config['optimizer_steps'] + 1))
            or not all(math.isfinite(value) for row in history for value in row.values())):
        raise ValueError('Cannot recover an incomplete or nonfinite training history')
    before = checkpoint_hashes(output)
    marker = output / 'complete.json'
    if marker.exists():
        completed = read(marker)
        if completed['config_sha256'] != digest(config_path) or completed['checkpoint_sha256'] != before:
            raise ValueError('Completed checkpoint or configuration changed')
        if 'validation_inference' in completed and completed['validation_inference']['batch_size'] == 8:
            return
        validation = output / 'validation.json'
        if validation.exists():
            previous = read(validation)
            if ('inference_batch_size' in previous and previous['inference_batch_size'] == 8
                    and completed['validation_metrics'] == previous['metrics']):
                return
    elif (output / 'training_started.json').exists():
        started = read(output / 'training_started.json')
        if started['config_sha256'] != digest(config_path):
            raise ValueError('Initial training record belongs to another configuration')
        completed = dict(started, steps=len(history), checkpoint_sha256=before,
                         seconds=history[-1]['train/seconds'],
                         seconds_origin='Last recorded training elapsed time; excludes recovery.')
    else:
        if reference_path is None:
            raise ValueError('An older failed job needs a matched-seed reference for initial-forward replay')
        completed = dict(initial_record(config, reference_path), config_sha256=digest(config_path),
                         steps=len(history), checkpoint_sha256=before, seconds=history[-1]['train/seconds'],
                         seconds_origin='Last recorded training elapsed time; excludes recovery.')
    archive = output / 'old/validation-batch64'
    archive.mkdir(parents=True, exist_ok=True)
    for name in ('complete.json', 'validation.json', 'validation_documents.npy', 'validation_queries.npy'):
        path = output / name
        if path.exists() and not (archive / name).exists():
            shutil.copy2(path, archive / name)
    started = time.monotonic()
    model = load_model(config, output / 'final')
    result = evaluate(model, config, output, 'validation')
    if checkpoint_hashes(output) != before:
        raise ValueError('Encoder weights changed during validation recovery')
    completed['validation_metrics'] = result['metrics']
    completed['validation_inference'] = {'batch_size': 8, 'source_sha256': digest(__file__),
                                         'worker_source_sha256': result['inference_source_sha256'],
                                         'validation_sha256': digest(output / 'validation.json'),
                                         'seconds': time.monotonic() - started,
                                         'training_weights_unchanged': True}
    write(marker, completed)
    print(f'Validation recovered: {config["name"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--reference-config', type=Path)
    args = parser.parse_args()
    recover(args.config, args.reference_config)


if __name__ == '__main__':
    main()
