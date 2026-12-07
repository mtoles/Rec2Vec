"""Matched ESCI microbatch ablation with fixed signed GOLD hyperparameters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'logs/retrain/gte-text-outline-20261201'
METRICS = ('paired_win_rate', 'precision_at_1', 'recall_at_5', 'recall_at_25',
           'triple_complete', 'relevance_monotonicity', 'ndcg_binary', 'ndcg_graded')
SOURCES = ('utils/gte_batchsize.py', 'utils/gte_text.py', 'utils/multiconir.py', 'utils/multiconir_training.py',
           'utils/train_multiconir.py', 'utils/signed_v12.py',
           'utils/evaluate_gte_ndcg.py', 'utils/cache_gte_graded_scores.py')
MEMORY_GIB = {16: 35, 8: 22, 4: 15, 2: 12, 1: 10}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from utils.train_multiconir import write_json
    write_json(path, value)


def split_updates(batches, size):
    if size not in (1, 2, 4, 8, 16, 32):
        raise ValueError('Require a power-of-two microbatch size from 1 through 32')
    updates = []
    for start in range(0, len(batches), 4):
        original = batches[start:start + 4]
        pieces = [batch[offset:offset + size] for batch in original
                  for offset in range(0, len(batch), size)]
        if [i for batch in pieces for i in batch] != [i for batch in original for i in batch]:
            raise ValueError('Optimizer-update population changed')
        updates.append(pieces)
    return updates


def prepare(work):
    from utils.train_multiconir import digest
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen ablation input changed: {path}')
        return plan
    execution = read(REFERENCE / 'execution.json')
    for path, expected in execution['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Reference experiment changed: {path}')
    work.mkdir(parents=True)
    (work / 'inputs').mkdir()
    (work / 'configs').mkdir()
    (work / 'jobs').mkdir()
    source = work / 'source'
    for relative in SOURCES:
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (source / 'utils/__init__.py').touch()
    (work / 'python-packages').symlink_to((REFERENCE / 'python-packages').resolve(), target_is_directory=True)
    source_hashes = {relative: digest(source / relative) for relative in SOURCES}
    val_grade = REFERENCE / 'graded_score_cache/validation/manifest.json'
    test_grade = REFERENCE / 'graded_score_cache/test/manifest.json'
    evaluation = {'validation': execution['validation'], 'test': execution['test'],
                  'validation_grades': str(val_grade), 'test_grades': str(test_grade)}
    references = []
    jobs = []
    audit = []
    for seed in (42, 43, 44):
        baseline = read(REFERENCE / f'configs/gold_seed{seed}_a0_v1.json')
        original_batches = read(baseline['batches'])
        rows = [json.loads(line) for line in Path(baseline['rows']).read_text().splitlines()]
        for size in (16, 8, 4, 2, 1):
            updates = split_updates(original_batches, size)
            if len(updates) != 273 or sorted(i for group in updates for batch in group for i in batch) != list(range(34890)):
                raise ValueError('Training exposure or optimizer-step count changed')
            if any(len(batch) > size or not batch for group in updates for batch in group):
                raise ValueError('Invalid microbatch')
            update_path = work / 'inputs' / f'updates_b{size}_seed{seed}.json'
            write(update_path, updates)
            audit.append({'seed': seed, 'microbatch': size, 'optimizer_steps': len(updates),
                          'rows': 34890, 'microbatches': sum(map(len, updates)),
                          'hard_rows': sum(row['distance'] is not None for row in rows),
                          'last_update_rows': sum(map(len, updates[-1]))})
            for condition, alpha, value in [('gold', 0, 1), ('gold_reweighted', 4, 5)]:
                name = f'b{size}_{condition}_seed{seed}'
                output = ROOT / 'models' / work.name / name
                input_paths = [Path(baseline['rows']), update_path, *map(Path, evaluation.values())]
                config = {**baseline, 'name': name, 'condition': condition, 'alpha': alpha, 'V': value,
                          'output': str(output), 'group': work.name, 'microbatch': size,
                          'updates': str(update_path), 'evaluation': evaluation,
                          'source_hashes': source_hashes,
                          'input_hashes': {str(path): digest(path) for path in input_paths},
                          'primary_selection': 'Fixed alpha=4,V=5 from prior validation hard-negative win rate',
                          'accumulation_policy': 'Partition original size-32 batches; preserve each original optimizer-update row group',
                          'expected_steps': 273}
                path = work / 'configs' / f'{name}.json'
                write(path, config)
                jobs.append(str(path))
        for condition, alpha, value, suffix in [('gold', 0, 1, 'a0_v1'), ('gold_reweighted', 4, 5, 'a4_v5')]:
            config_path = REFERENCE / f'configs/{condition}_seed{seed}_{suffix}.json'
            config = read(config_path)
            notebook_run = ROOT / 'safety/core_results_runs/20261202T225420506973Z'
            result = notebook_run / 'esci_test' / f'{config["name"]}.json'
            saved = read(result)
            if (saved['seed'], saved['alpha'], saved['V']) != (seed, alpha, value):
                raise ValueError('Size-32 reference configuration differs')
            references.append({'microbatch': 32, 'condition': condition, 'seed': seed,
                               'config': str(config_path), 'result': str(result),
                               'result_sha256': digest(result), 'metrics': saved['result']['metrics']})
    write(work / 'batch_audit.json', audit)
    plan = {'name': work.name, 'source': str(source), 'jobs': jobs, 'reference': str(REFERENCE),
            'reference_execution_sha256': digest(REFERENCE / 'execution.json'),
            'batch_sizes': [32, 16, 8, 4, 2, 1], 'seeds': [42, 43, 44], 'epochs': 1,
            'alpha': 4, 'V': 5, 'effective_batch': 128, 'optimizer_steps': 273,
            'primary_metric': 'paired_win_rate', 'secondary_metrics': list(METRICS[1:]),
            'selection': 'Fixed prior-validation primary-metric winner; no retuning or test-based selection',
            'statistics': 'One-sided paired t-tests across three seeds; Holm correction across six primary batch-size comparisons; secondary tests exploratory',
            'evaluation': evaluation, 'reused_size32': references,
            'frozen_hashes': {str(p): digest(p) for p in [work / 'batch_audit.json',
                *[Path(p) for p in jobs], *(work / 'inputs').glob('*.json'),
                *[source / relative for relative in SOURCES]]}}
    write(work / 'plan.json', plan)
    return plan


def evaluate_all(model, config, split):
    from sklearn.metrics import ndcg_score
    from utils.gte_text import encode, metrics
    from utils.evaluate_gte_ndcg import gain_arrays
    evaluation = config['evaluation']
    plan = read(evaluation[split])
    manifest = read(evaluation[split + '_grades'])
    if manifest['plan'] != evaluation[split]:
        raise ValueError('Graded judgments do not match the evaluation plan')
    binary, graded = gain_arrays(plan, manifest)
    q = encode(model, [r['query'] for r in plan['queries']], config)
    d = encode(model, plan['documents'], config)
    scores = (q @ d.T).numpy()
    result = metrics(scores, plan)
    selected = scores[:, plan['corpus']]
    result['metrics'].update(ndcg_binary=float(ndcg_score(binary, selected, k=None, ignore_ties=False)),
                             ndcg_graded=float(ndcg_score(graded, selected, k=None, ignore_ties=False)))
    np.save(Path(config['output']) / f'{split}_scores.npy', scores)
    return result


def train(config):
    import torch
    import wandb
    from sentence_transformers import SentenceTransformer
    from transformers import get_cosine_schedule_with_warmup, set_seed
    from utils.gte_text import audit_history, load_rows, objective, verify_files
    from utils.multiconir_training import encode_texts
    from utils.train_multiconir import autocast, digest, logged_step
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(output)
    verify_files(config['input_hashes'])
    for relative, expected in config['source_hashes'].items():
        if digest(Path(__file__).resolve().parents[1] / relative) != expected:
            raise ValueError(f'Frozen source changed: {relative}')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    set_seed(config['seed'])
    model = SentenceTransformer(config['model']['model'], revision=config['model']['revision'],
            local_files_only=True, trust_remote_code=False, device='cuda:0',
            model_kwargs={'attn_implementation': 'sdpa'})
    model.max_seq_length = 8192
    rows = load_rows(config['rows'])
    updates = read(config['updates'])
    if len(updates) != config['expected_steps']:
        raise ValueError('Optimizer-step budget changed')
    output.mkdir(parents=True)
    write(output / 'config.json', config)
    run = wandb.init(project='Rec2Vec', entity='mattslab', group=config['group'], name=config['name'],
                     config=config, mode='offline', dir=str(output))
    run.define_metric('train/step')
    run.define_metric('train/*', step_metric='train/step')
    write(output / 'wandb.json', {'id': run.id, 'mode': 'offline', 'path': run.path})
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(len(updates) * .1), len(updates))
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (output / 'training.jsonl').open('w') as history:
        for step, group in enumerate(updates, 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            count = sum(map(len, group))
            weighted, vanilla, ordinary_mass, reweighted_mass, measured_count = 0., 0., 0., 0., 0
            for batch in group:
                selected = [rows[i] for i in batch]
                with autocast(True):
                    embeddings = [encode_texts(model, [r[key] for r in selected], 'cuda:0', 8192)
                                  for key in ('query', 'positive', 'negative')]
                anchors, positives, negatives = embeddings
                scores = anchors @ torch.cat((positives, negatives)).T
                distances = torch.tensor([float('nan') if r['distance'] is None else r['distance']
                                          for r in selected], device='cuda:0')
                loss, ordinary = objective(scores, distances, config['alpha'], config['V'])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                (loss * (len(batch) / count)).backward()
                weighted += loss.item() * len(batch) / count
                vanilla += ordinary.item() * len(batch) / count
                with torch.no_grad():
                    indices = torch.arange(len(batch), device='cuda:0')
                    measured = torch.isfinite(distances)
                    logits = scores.detach().float() * 20
                    probabilities = logits.softmax(dim=1)
                    ordinary_mass += probabilities[indices[measured], len(batch) + indices[measured]].sum().item()
                    raw = torch.where(measured, distances, 0)
                    logits[indices, len(batch) + indices] += math.copysign(1., config['V']) * config['alpha'] * torch.log1p(raw / abs(config['V']))
                    probabilities = logits.softmax(dim=1)
                    reweighted_mass += probabilities[indices[measured], len(batch) + indices[measured]].sum().item()
                    measured_count += int(measured.sum())
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            if measured_count == 0:
                raise ValueError('Optimizer update contains no measured hard negatives')
            record = {'train/step': step, 'train/loss': weighted, 'train/infonce_loss': vanilla,
                      'train/gradient_norm': norm.item(), 'train/learning_rate': rate,
                      'train/epoch': step / len(updates), 'train/queries': count,
                      'train/microbatch': config['microbatch'], 'train/microbatches': len(group),
                      'train/measured_hard_rows': measured_count,
                      'train/ordinary_hard_probability': ordinary_mass / measured_count,
                      'train/reweighted_hard_probability': reweighted_mass / measured_count,
                      'train/ordinary_hard_mass_per_query': ordinary_mass / count,
                      'train/elapsed_seconds': time.monotonic() - started}
            logged_step(run, history, record)
            if step == 1 or step % 10 == 0 or step == len(updates):
                print(json.dumps(record), flush=True)
    audit_history(output, len(updates))
    training_seconds = time.monotonic() - started
    peak = torch.cuda.max_memory_reserved() / 2**30
    model.save_pretrained(str(output / 'final'))
    del optimizer, scheduler, anchors, positives, negatives, embeddings, scores, loss, ordinary
    torch.cuda.empty_cache()
    for split in ('validation', 'test'):
        result = evaluate_all(model, config, split)
        write(output / f'{split}.json', result)
        run.log({f'{split}/{key}': value for key, value in result['metrics'].items()}, step=len(updates) + (split == 'test') + 1)
    run.finish()
    write(output / 'complete.json', {'config_sha256': digest(output / 'config.json'),
            'training': {'steps': len(updates), 'queries': sum(sum(map(len, g)) for g in updates),
                         'training_seconds': training_seconds, 'peak_reserved_gib': peak},
            'validation': read(output / 'validation.json')['metrics'],
            'test': read(output / 'test.json')['metrics']})


def report(work, plan):
    from scipy.stats import ttest_1samp, t
    records = [{**r, 'batch_size': r['microbatch'], **r['metrics']} for r in plan['reused_size32']]
    for path in plan['jobs']:
        config = read(path)
        result = read(Path(config['output']) / 'test.json')
        records.append({**{key: config[key] for key in ('condition', 'seed', 'alpha', 'V')},
                        'batch_size': config['microbatch'], **result['metrics']})
    comparisons = []
    for size in plan['batch_sizes']:
        base = {r['seed']: r for r in records if r['batch_size'] == size and r['condition'] == 'gold'}
        ours = {r['seed']: r for r in records if r['batch_size'] == size and r['condition'] == 'gold_reweighted'}
        if set(base) != {42, 43, 44} or set(ours) != set(base):
            raise ValueError('Missing paired seed')
        for metric in METRICS:
            differences = np.array([100 * (ours[s][metric] - base[s][metric]) for s in sorted(base)])
            margin = float(t.ppf(.975, 2) * differences.std(ddof=1) / np.sqrt(3))
            if np.max(np.abs(differences)) <= 1e-12:
                p_value = 1.
            elif np.ptp(differences) <= 1e-12:
                p_value = None
            else:
                p_value = float(ttest_1samp(differences, 0, alternative='greater').pvalue)
            comparisons.append({'batch_size': size, 'metric': metric,
                'baseline_test': float(np.mean([r[metric] for r in base.values()])),
                'reweighted_test': float(np.mean([r[metric] for r in ours.values()])),
                'delta_pp': float(differences.mean()), 'seed_deltas_pp': differences.tolist(),
                'seeds_improved': int((differences > 0).sum()),
                'p_one_sided': p_value,
                'paired_seed_ci95_pp': [float(differences.mean() - margin), float(differences.mean() + margin)]})
    primary = sorted([r for r in comparisons if r['metric'] == 'paired_win_rate'], key=lambda r: r['p_one_sided'] if r['p_one_sided'] is not None else 1.)
    adjusted = 0.
    for rank, row in enumerate(primary):
        raw_p = row['p_one_sided'] if row['p_one_sided'] is not None else 1.
        adjusted = max(adjusted, min(1., raw_p * (len(primary) - rank)))
        row['p_primary_holm'] = adjusted
    write(work / 'test_results.json', records)
    write(work / 'comparison.json', comparisons)
    with (work / 'primary_win_rate.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(primary[0]))
        writer.writeheader()
        writer.writerows(sorted(primary, key=lambda r: -r['batch_size']))
    print(json.dumps(primary, indent=2), flush=True)


def run(work, plan):
    from utils.train_multiconir import digest
    pending = []
    for path in plan['jobs']:
        config = read(path)
        if (Path(config['output']) / 'complete.json').exists():
            if digest(Path(config['output']) / 'config.json') != read(Path(config['output']) / 'complete.json')['config_sha256']:
                raise ValueError('Completed job configuration changed')
        else:
            pending.append(path)
    pending.sort(key=lambda p: (-read(p)['microbatch'], read(p)['seed'], read(p)['alpha']))
    running = {}
    usage = [0] * 8
    failures = []
    with ThreadPoolExecutor(max_workers=56) as pool:
        def launch(path, gpu):
            config = read(path)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       TOKENIZERS_PARALLELISM='false', WANDB_CONSOLE='off',
                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                       PYTHONPATH=os.pathsep.join((plan['source'], str(work / 'python-packages'))))
            log = work / 'jobs' / f'{config["name"]}.log'
            with log.open('w') as handle:
                result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.gte_batchsize',
                    '--work', str(work), '--train-config', str(path)], cwd=plan['source'],
                    env=env, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Training failed: {log}')
        while pending or running:
            for task in list(running):
                if task.done():
                    gpu, memory, path = running.pop(task)
                    usage[gpu] -= memory
                    if task.exception() is not None:
                        failures.append({'config': path, 'error': str(task.exception())})
                    else:
                        print(json.dumps({'event': 'completed', 'name': read(path)['name']}), flush=True)
            if failures:
                write(work / 'failures.json', failures)
                pending.clear()
            else:
                for path in list(pending):
                    memory = MEMORY_GIB[read(path)['microbatch']]
                    eligible = [gpu for gpu in range(8) if usage[gpu] + memory <= 70]
                    if eligible:
                        gpu = min(eligible, key=lambda g: usage[g])
                        usage[gpu] += memory
                        pending.remove(path)
                        task = pool.submit(launch, path, gpu)
                        running[task] = (gpu, memory, path)
                        print(json.dumps({'event': 'started', 'name': read(path)['name'], 'gpu': gpu}), flush=True)
            completed = sum((Path(read(path)['output']) / 'complete.json').exists() for path in plan['jobs'])
            write(work / 'status.json', {'status': 'failed' if failures else 'training', 'completed': completed,
                'total': len(plan['jobs']), 'running': len(running), 'pending': len(pending),
                'gpu_reserved_budget_gib': usage, 'updated': time.time()})
            if pending or running:
                time.sleep(3)
    if failures:
        raise RuntimeError('Ablation failed; inspect failures.json')
    report(work, plan)
    write(work / 'complete.json', {'new_runs': len(plan['jobs']), 'reused_size32': 6,
                                  'primary_metric': 'paired_win_rate', 'alpha': 4, 'V': 5})
    write(work / 'status.json', {'status': 'complete', 'completed': len(plan['jobs']), 'total': len(plan['jobs'])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/gte-esci-batchsize-20261203')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--train-config', type=Path)
    args = parser.parse_args()
    if args.train_config is not None:
        train(read(args.train_config))
        return
    work = args.work.resolve()
    plan = prepare(work)
    if not args.prepare_only:
        run(work, plan)


if __name__ == '__main__':
    main()
