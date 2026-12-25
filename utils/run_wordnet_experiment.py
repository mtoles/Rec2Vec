"""Run the matched WordNet MSE grid and freeze validation selection before test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from utils.build_wordnet_attribute_data import distances
from utils.run_synthetic_attribute_experiment import environment, select
from utils.synthetic_attribute_protocol import ROOT, SEEDS, MARGINS, NORMALIZERS, digest, load_rows, read, write


def make_batches(rows, seed):
    queries = np.array([row['query_states'] for row in rows])
    documents = np.array([row['document_states'] for row in rows])
    values = distances(queries, documents)
    if len(rows) % 4 or not np.all(values.diagonal() == 0):
        raise ValueError('Invalid training size or source positives')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows)).reshape(-1, 4)
    batches = []
    for sources in order:
        used, batch = set(map(int, sources)), []
        for query in sources:
            shuffled = rng.permutation(len(rows))
            ranked = shuffled[np.argsort(values[query, shuffled], kind='stable')]
            selected = []
            for candidate in ranked:
                if values[query, candidate] > 0 and int(candidate) not in used:
                    used.add(int(candidate))
                    selected.append(int(candidate))
                if len(selected) == 7:
                    break
            if len(selected) != 7:
                raise ValueError('Insufficient unique nonmatches')
            batch.extend(selected)
        batches.append(batch)
    return order, np.array(batches)


def prepare(work, dataset):
    if work.exists():
        plan = read(work / 'plan.json')
        if plan['dataset'] != str(dataset):
            raise ValueError('Experiment dataset changed')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen experiment input changed: {path}')
        return plan
    rows = load_rows(dataset, 'train')
    work.mkdir(parents=True)
    (work / 'jobs').mkdir()
    (work / 'configs').mkdir()
    print('Constructing matched four-query batches.', flush=True)
    queries, negatives = make_batches(rows, 42)
    np.savez(work / 'batches.npz', queries=queries, negatives=negatives)
    reference = read(ROOT / 'logs/retrain/multiconir-standard-losses-20261222/configs/mse-mined_e10_v20_seed42.json')
    recipes = ([dict(method='MSE', cell=f'mse_m{margin:g}', margin=margin, V=None) for margin in MARGINS]
               + [dict(method='MSE-GOLD', cell=f'gold_v{value}', margin=0., V=value) for value in NORMALIZERS])
    sources = ('wordnet_training.py', 'run_wordnet_experiment.py', 'build_wordnet_attribute_data.py',
               'wordnet_attribute_splits.py', 'synthetic_attribute_training.py', 'synthetic_attribute_protocol.py',
               'run_synthetic_attribute_experiment.py', 'graded_losses.py', 'multiconir_training.py')
    files = [ROOT / 'utils' / name for name in sources]
    files.extend(dataset / name for name in ('report.json', 'attributes.json', 'train.jsonl', 'validation.jsonl', 'test.jsonl'))
    files.append(work / 'batches.npz')
    hashes = {str(path): digest(path) for path in files}
    configs = []
    for recipe in recipes:
        for seed in SEEDS:
            name = f'{recipe["cell"]}_seed{seed}'
            config = dict(recipe, name=name, seed=seed, work=str(work), dataset=str(dataset),
                          output=str(ROOT / 'models' / work.name / name), frozen_hashes=hashes,
                          model_name=reference['model_name'], model_revision=reference['model_revision'],
                          package_versions=reference['package_versions'], epochs=1, learning_rate=2e-5,
                          weight_decay=0., optimizer_steps=len(queries), warmup_steps=round(.1 * len(queries)),
                          max_grad_norm=1., max_length=8192, bf16_encoder=True, cpu_threads=2, batch_seed=42,
                          wandb_project='Rec2Vec', wandb_group=work.name, wandb_entity='mattslab', wandb_mode='offline')
            path = work / 'configs' / f'{name}.json'
            write(path, config)
            configs.append(str(path))
    frozen = dict(hashes)
    frozen.update({path: digest(path) for path in configs})
    direct = 'negative_word' in read(dataset / 'attributes.json')[0]
    plan = dict(dataset=str(dataset), work=str(work), recipes=recipes, configs=configs, seeds=list(SEEDS),
                frozen_hashes=frozen, selection='Mean validation untruncated NDCG across both conditions and five seeds; first declared cell on ties.',
                evaluation='Full 2000-document split corpus; report overall and by dataset condition.',
                loss='Existing margin MSE with 0.5 designated-negative weight; exact distance/V everywhere for GOLD, constant nonmatch margin for baseline, all matches target zero.',
                probes=('Separate frozen-encoder probe corpus: 200 contexts per attribute, three focal states; context split 60/20/20. '
                        + ('Fixed positive/opposite words; no synonym holdout.' if direct else 'Lexical pools follow probe split.')),
                training='One epoch; four queries, four source positives, 28 nearest nonmatching candidates; matched batches and seeds.',
                probe_per_attribute_per_state=200)
    write(work / 'plan.json', plan)
    return plan


def run_phase(work, paths, mode, per_gpu):
    def launch(path, gpu):
        config = read(path)
        output = Path(config['output'])
        marker = output / ('complete.json' if mode == 'train' else 'selected_complete.json')
        if marker.exists():
            if read(marker)['config_sha256'] != digest(path):
                raise ValueError('Completed configuration changed')
            return
        command = [sys.executable, '-B', '-u', '-m', 'utils.wordnet_training', '--config', path, '--mode', mode]
        env = dict(environment(), CUDA_VISIBLE_DEVICES=str(gpu))
        with (work / 'jobs' / f'{config["name"]}_{mode}.log').open('w') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{mode} failed: {config["name"]}; inspect {work}/jobs')
        print(json.dumps({'phase': mode, 'complete': config['name']}), flush=True)

    def on_gpu(gpu):
        with ThreadPoolExecutor(max_workers=per_gpu) as executor:
            tasks = [executor.submit(launch, path, gpu) for path in paths[gpu::8]]
            for task in tasks:
                task.result()
    write(work / 'status.json', {'phase': mode, 'status': 'running', 'jobs': len(paths)})
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(on_gpu, range(8)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/wordnet-mse-synonyms-20261223')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset/processed/wordnet-synonyms-min6-10000-v3')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--per-gpu', type=int, default=3)
    args = parser.parse_args()
    work = args.work.resolve()
    plan = prepare(work, args.dataset.resolve())
    if args.prepare_only:
        return
    run_phase(work, plan['configs'], 'train', args.per_gpu)
    selection = select(work, plan)
    selected = [path for cell in selection.values() for path in cell['configs']]
    run_phase(work, selected, 'selected', args.per_gpu)
    with (work / 'jobs/untrained.log').open('w') as handle:
        subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.wordnet_training', '--mode', 'untrained',
                        '--config', selected[0]], cwd=ROOT, env=dict(environment(), CUDA_VISIBLE_DEVICES='0'),
                       stdout=handle, stderr=subprocess.STDOUT, check=True)
    write(work / 'retrieval_complete.json', {'selection_sha256': digest(work / 'selection_before_test.json'),
                                           'trained_models': len(plan['configs']), 'selected_models': len(selected)})
    write(work / 'status.json', {'phase': 'awaiting_probes', 'status': 'retrieval_complete'})


if __name__ == '__main__':
    main()
