"""Evaluate validation-selected MultiConIR checkpoints on the frozen test split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from utils.train_multiconir import digest, write_json


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('precision_at_1', 'recall_at_5', 'adjacent_win_rate',
           'complete_ordering', 'ndcg_at_11')


def prepare(reference, output):
    summary = json.loads((reference / 'summary.json').read_text())
    plan = json.loads((reference / 'plan.json').read_text())
    winners = {metric: {key: summary['best_by_mean'][metric][key] for key in ('alpha', 'V')}
               for metric in METRICS}
    selected = {(row['alpha'], row['V']) for row in winners.values()}
    configs = []
    for path in [*plan['reference_configs'], *plan['configs']]:
        config = json.loads(Path(path).read_text())
        if config['alpha'] == 0 or (config['alpha'], config['V']) in selected:
            configs.append(str(path))
    if len(configs) != 3 * (len(selected) + 1):
        raise ValueError('Incomplete three-seed checkpoint selection')
    output.mkdir(parents=True, exist_ok=True)
    selection = {'validation_only_selection': True, 'reference': str(reference),
                 'summary_sha256': digest(reference / 'summary.json'),
                 'implementation_sha256': digest(__file__),
                 'winners': winners, 'configs': configs, 'seeds': [42, 43, 44],
                 'evaluation': 'Full test corpus for retrieval; all ten own hard negatives for ordering and NDCG@11'}
    path = output / 'selection.json'
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError('Test selection or implementation changed')
    write_json(path, selection)
    return selection


def worker(output, shard, shards):
    from datasets import load_from_disk
    from sentence_transformers import SentenceTransformer
    import torch
    from utils.multiconir import validate_families
    from utils.train_multiconir import evaluate

    selection = json.loads((output / 'selection.json').read_text())
    training_plan = json.loads((Path(selection['reference']) / 'plan.json').read_text())
    if digest(__file__) != selection['implementation_sha256']:
        raise ValueError('Test implementation changed')
    for path in selection['configs'][shard::shards]:
        config = json.loads(Path(path).read_text())
        checkpoint = Path(config['output'])
        marker = output / f'{config["name"]}.json'
        if marker.exists():
            if json.loads(marker.read_text())['config_sha256'] != digest(path):
                raise ValueError('Cached test configuration changed')
            continue
        if json.loads((checkpoint / 'config.json').read_text()) != config:
            raise ValueError('Checkpoint configuration mismatch')
        complete = json.loads((checkpoint / 'complete.json').read_text())
        if complete['config_sha256'] != digest(path):
            raise ValueError('Checkpoint provenance mismatch')
        for package, version in config['package_versions'].items():
            if importlib.metadata.version(package) != version:
                raise ValueError(f'Changed dependency: {package}')
        for relative in ('utils/train_multiconir.py', 'utils/multiconir.py', 'utils/multiconir_training.py'):
            if digest(ROOT / relative) != training_plan['source_sha256'][relative]:
                raise ValueError(f'Changed evaluation implementation: {relative}')
        dataset = Path(config['dataset'])
        for relative, expected in config['dataset_sha256'].items():
            if digest(dataset / relative) != expected:
                raise ValueError(f'Changed dataset: {relative}')
        families = load_from_disk(str(dataset / 'families')).to_list()
        validate_families(families)
        validation = [r for r in families if r['split'] == 'validation']
        test = [r for r in families if r['split'] == 'test']
        torch.set_num_threads(config['cpu_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model = SentenceTransformer(str(checkpoint / 'final'), device='cuda:0',
                                    local_files_only=True,
                                    model_kwargs={'attn_implementation': 'sdpa'})
        model.max_seq_length = config['max_length']
        reproduced = evaluate(model, validation, config)
        for metric, value in complete['validation'].items():
            if abs(reproduced['metrics'][metric] - value) > 1e-8:
                raise ValueError(f'Validation reload mismatch: {metric}')
        result = evaluate(model, test, config)
        write_json(marker, {'name': config['name'], 'alpha': config['alpha'], 'V': config['V'],
                           'seed': config['seed'], 'config_sha256': digest(path),
                           'checkpoint_sha256': digest(checkpoint / 'final/model.safetensors'),
                           'validation_reproduced': True, 'test': result})
        print(json.dumps({'name': config['name'], 'test': result['metrics']}), flush=True)
        del model
        torch.cuda.empty_cache()


def summarize(output):
    selection = json.loads((output / 'selection.json').read_text())
    records = []
    for path in selection['configs']:
        config = json.loads(Path(path).read_text())
        records.append(json.loads((output / f'{config["name"]}.json').read_text()))
    baselines = {row['seed']: row for row in records if row['alpha'] == 0}
    if set(baselines) != {42, 43, 44}:
        raise ValueError('Missing baseline seed')
    rows = []
    for metric, winner in selection['winners'].items():
        hits = [r for r in records if (r['alpha'], r['V']) == (winner['alpha'], winner['V'])]
        if {r['seed'] for r in hits} != {42, 43, 44} or len(hits) != 3:
            raise ValueError('Missing reweighted seed')
        base = float(np.mean([r['test']['metrics'][metric] for r in baselines.values()]))
        value = float(np.mean([r['test']['metrics'][metric] for r in hits]))
        deltas = [100 * (r['test']['metrics'][metric] - baselines[r['seed']]['test']['metrics'][metric])
                  for r in sorted(hits, key=lambda r: r['seed'])]
        rows.append({'metric': metric, **winner, 'baseline_test': base, 'reweighted_test': value,
                     'delta_pp': 100 * (value - base), 'seed_deltas_pp': deltas,
                     'seeds_improving': sum(delta > 0 for delta in deltas)})
    write_json(output / 'comparison.json', rows)
    with (output / 'comparison.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / 'complete.json', {'checkpoints': len(records), 'split': 'test',
                                         'all_validation_metrics_reproduced': True})
    print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path,
                        default=ROOT / 'logs/retrain/multiconir-gte-base-1epoch-seeds43-44')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'logs/retrain/multiconir-gte-base-1epoch-test')
    parser.add_argument('--shard', type=int)
    parser.add_argument('--shards', type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.shard is not None:
        worker(output, args.shard, args.shards)
        return
    prepare(args.reference.resolve(), output)

    def launch(shard):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        with (output / f'worker_{shard}.log').open('w') as handle:
            result = subprocess.run([sys.executable, '-B', '-u', '-m',
                'utils.evaluate_multiconir_test', '--output', str(output),
                '--shard', str(shard), '--shards', str(args.shards)],
                env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Test evaluation failed: {output / f"worker_{shard}.log"}')

    with ThreadPoolExecutor(max_workers=args.shards) as pool:
        tasks = [pool.submit(launch, shard) for shard in range(args.shards)]
        for task in tasks:
            task.result()
    summarize(output)


if __name__ == '__main__':
    main()
