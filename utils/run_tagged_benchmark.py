"""Prepare or run the MultiConIR loss grid on annotated document datasets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event

import numpy as np
import pandas as pd

from utils.alpha_infonce import ALPHAS
from utils.core_results_table import ROW_ORDER
from utils.run_multiconir_standard_losses import declared_grid
from utils.signed_v12 import SIGNED_V_VALUES
from utils.synthetic_attribute_protocol import ROOT, digest, read, write
from utils.tagged_benchmark_metrics import METRICS


SEEDS = (42, 43, 44)


def grid():
    cells = [dict(method='InfoNCE', alpha=0., V=1., margin=0.)]
    cells.extend(dict(method='InfoNCE-GOLD', alpha=alpha, V=value, margin=0.)
                 for alpha in ALPHAS if alpha > 0 for value in SIGNED_V_VALUES)
    margins = sorted({min(1., easy / value) for easy, value in declared_grid('mse-mined')})
    cells.extend(dict(method='MSE', alpha=0., V=1., margin=margin) for margin in margins)
    normalizers = sorted({value for _, value in declared_grid('ours-mse-batched')})
    cells.extend(dict(method='MSE-GOLD', alpha=0., V=value, margin=0.) for value in normalizers)
    cells.append(dict(method='SigLIP', alpha=0., V=1., margin=0.))
    cells.extend(dict(method='SigLIP-GOLD', alpha=0., V=value, margin=0.)
                 for _, value in declared_grid('siglip-v3'))
    cells.extend(dict(method=method, alpha=0., V=1., margin=0.)
                 for method in ('CoSENT', 'Gienapp distributed', 'LambdaLoss2++', 'ListNet'))
    return [dict(cell, cell=f'cell{index:03d}') for index, cell in enumerate(cells)]


def prepare(work, dataset):
    if work.exists():
        plan = read(work / 'plan.json')
        if plan['dataset'] != str(dataset):
            raise ValueError('Run directory belongs to another dataset')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen input changed: {path}')
        return plan
    report = read(dataset / 'report.json')
    for name, expected in report['sha256'].items():
        if digest(dataset / name) != expected:
            raise ValueError('Dataset changed before experiment preparation')
    work.mkdir(parents=True)
    for name in ('source/utils', 'source/third_party/gienapp', 'configs', 'jobs'):
        (work / name).mkdir(parents=True)
    for directory in ('utils', 'third_party/gienapp'):
        for path in (ROOT / directory).rglob('*.py'):
            target = work / 'source' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ('LICENSE', 'UPSTREAM.md'):
        shutil.copy2(ROOT / 'third_party/gienapp' / name, work / 'source/third_party/gienapp' / name)
    (work / 'source/utils/__init__.py').touch()
    reference_path = ROOT / 'logs/retrain/multiconir-standard-losses-20261222/configs/mse-mined_e10_v20_seed42.json'
    reference = read(reference_path)
    steps = len(np.load(dataset / 'train_batches.npz')['sources'])
    frozen = {str(path): digest(path) for path in (work / 'source').rglob('*') if path.is_file()}
    frozen.update({str(dataset / name): digest(dataset / name) for name in report['sha256']})
    frozen[str(dataset / 'report.json')] = digest(dataset / 'report.json')
    packages = dict(reference['package_versions'])
    packages.update({name: importlib.metadata.version(name) for name in
                     ('numpy', 'scipy', 'pandas', 'torchmetrics', 'lightning-utilities', 'setuptools')})
    cells, configs = grid(), []
    for cell in cells:
        for seed in SEEDS:
            name = f'{cell["cell"]}_seed{seed}'
            config = dict(cell, name=name, seed=seed, work=str(work), dataset=str(dataset),
                          output=str(ROOT / 'models' / work.name / name), frozen_hashes=frozen,
                          model_name=reference['model_name'], model_revision=reference['model_revision'],
                          package_versions=packages, max_length=8192, epochs=1, learning_rate=2e-5,
                          weight_decay=0., warmup_steps=round(.1 * steps), optimizer_steps=steps,
                          max_grad_norm=1., score_scale=20., bf16_encoder=True, cpu_threads=2,
                          gradient_checkpointing=True, encoder_microbatch_size=8,
                          evaluation_batch_size=8)
            path = work / 'configs' / f'{name}.json'
            write(path, config)
            configs.append(str(path))
    plan = {'dataset': str(dataset), 'configs': configs, 'cells': cells, 'seeds': list(SEEDS),
            'frozen_hashes': dict(frozen, **{path: digest(path) for path in configs}),
            'methods': list(ROW_ORDER), 'selection_metrics': list(METRICS),
            'selection': 'Independent per metric, mean validation across all three seeds; first declared cell on ties; test only after freezing selection.',
            'training': 'One epoch; same frozen four-query/32-document batches for all methods and seeds; known distances for every comparison. Original learning rate, optimizer, schedule, precision and GTE revision.',
            'multiple_positives': 'InfoNCE uses uniform probability targets over every zero-distance document (standard supervised contrastive form). MSE targets zero; SigLIP targets one. Ranking losses retain each source + seven designated negatives.',
            'grade_ties': 'Equal grades impose no ordering. Local monotonicity compares pairs between adjacent distinct grades; complete ordering requires every such pair correct.',
            'sweep_equivalences': 'Binary MSE E/V cells collapse to four distinct margins. GOLD MSE has known distances everywhere, so no unmeasured easy-distance target remains; E cells collapse to three V settings.',
            'scope': 'Same ten rows as MultiConIR core results; no additional mining-strategy combinations or probe experiment.',
            'reference_config_sha256': digest(reference_path)}
    write(work / 'plan.json', plan)
    print(f'Prepared {len(cells)} settings × {len(SEEDS)} seeds = {len(configs)} training runs.', flush=True)
    return plan


def environment(work, gpu):
    packages = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201/python-packages'
    extra = ROOT / 'logs/retrain/multiconir-gte-gienapp-distributed-20261207/extra-packages'
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                PYTHONPATH=os.pathsep.join(map(str, (work / 'source', extra, packages))),
                OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def run_phase(work, paths, mode, per_gpu, source_override=None):
    failed = Event()
    def worker(slot):
        for path in paths[slot::8 * per_gpu]:
            if failed.is_set():
                return
            config = read(path)
            marker = Path(config['output']) / ('complete.json' if mode == 'train' else 'test_complete.json')
            if marker.exists():
                if read(marker)['config_sha256'] != digest(path):
                    raise ValueError('Completed configuration changed')
                continue
            with (work / 'jobs' / f'{config["name"]}_{mode}.log').open('w') as handle:
                source = (Path(source_override) if source_override is not None else
                          Path(config['execution_source']) if 'execution_source' in config else work / 'source')
                env = environment(work, slot % 8)
                env['PYTHONPATH'] = os.pathsep.join((str(source), *env['PYTHONPATH'].split(os.pathsep)[1:]))
                result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.tagged_benchmark_training',
                                         '--config', path, '--mode', mode], cwd=source,
                                        env=env, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                failed.set()
                raise RuntimeError(f'{mode} failed for {config["name"]}; inspect {work}/jobs')
            print(f'{mode} complete: {config["name"]}', flush=True)
    write(work / 'status.json', {'phase': mode, 'jobs': len(paths), 'workers': 8 * per_gpu})
    with ThreadPoolExecutor(max_workers=8 * per_gpu) as executor:
        list(executor.map(worker, range(8 * per_gpu)))


def select(work, plan):
    validation, initial, first = {}, set(), {}
    for path in plan['configs']:
        config = read(path)
        completed = read(Path(config['output']) / 'complete.json')
        if completed['config_sha256'] != digest(path) or completed['steps'] != config['optimizer_steps']:
            raise ValueError('Incomplete training configuration')
        initial.add(completed['initial_encoder_sha256'])
        if config['seed'] in first:
            np.testing.assert_allclose(completed['first_scores'], first[config['seed']], rtol=0, atol=1e-6)
        first[config['seed']] = completed['first_scores']
        validation[path] = completed['validation_metrics']
    if len(initial) != 1:
        raise ValueError('Initial encoders differ across methods')
    selection = {}
    for method in ROW_ORDER:
        selection[method] = {}
        for metric in METRICS:
            candidates = []
            for cell in plan['cells']:
                if cell['method'] == method:
                    paths = [path for path in plan['configs'] if read(path)['cell'] == cell['cell']]
                    if len(paths) != 3:
                        raise ValueError('Every setting requires three seeds')
                    candidates.append(dict(cell, configs=paths, validation_score=float(np.mean([validation[path][metric] for path in paths]))))
            selection[method][metric] = max(candidates, key=lambda cell: cell['validation_score'])
    path = work / 'selection_before_test.json'
    if path.exists() and read(path) != selection:
        raise ValueError('Frozen validation selection changed')
    write(path, selection)
    return selection


def report(work, selection):
    records, means = [], {}
    for method in ROW_ORDER:
        means[method] = {}
        for metric in METRICS:
            values = []
            for path in selection[method][metric]['configs']:
                config = read(path)
                value = read(Path(config['output']) / 'test.json')['metrics'][metric]
                values.append(value)
                records.append(dict(method=method, metric=metric, seed=config['seed'], cell=config['cell'], score=value))
            means[method][metric] = 100 * float(np.mean(values))
    frame = pd.DataFrame.from_dict(means, orient='index').loc[list(ROW_ORDER), list(METRICS)]
    frame.to_csv(work / 'core_results.csv', index_label='method')
    pd.DataFrame(records).to_csv(work / 'core_results_seeds.csv', index=False)
    labels = ('Recall@1', 'Recall@5', 'Recall@10', 'Monotonicity', 'Complete Ordering', 'NDCG@11')
    lines = ['| Method | ' + ' | '.join(labels) + ' |', '|---|' + '---:|' * len(METRICS)]
    for method in ROW_ORDER:
        values = []
        for metric in METRICS:
            value = frame.loc[method, metric]
            cell = f'{value:.2f}'
            if value == frame[metric].max():
                cell = '**' + cell + '**'
            if method.endswith('-GOLD'):
                delta = value - frame.loc[method.removesuffix('-GOLD'), metric]
                cell += f' ({delta:+.2f})'
            values.append(cell)
        lines.append('| ' + ('ARM' if method == 'Gienapp distributed' else method) + ' | ' + ' | '.join(values) + ' |')
    lines.extend(['', 'Test percentages; per-metric validation selection across seeds 42–44. GOLD deltas compare the corresponding baseline.',
                  'Recall includes every zero-distance movie. Ordering and NDCG@11 use the fixed local family. Unassigned tags are assumed absent.'])
    (work / 'core_results.md').write_text('\n'.join(lines) + '\n')
    write(work / 'complete.json', {'selection_sha256': digest(work / 'selection_before_test.json'),
                                  'table_sha256': digest(work / 'core_results.csv')})
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset/processed/mpst-conjunctive-v1')
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/mpst-core-20261225')
    parser.add_argument('--run', action='store_true', help='Train the prepared grid, select on validation, evaluate test, and print the core table')
    parser.add_argument('--per-gpu', type=int, default=1)
    args = parser.parse_args()
    work = args.work.resolve()
    plan = prepare(work, args.dataset.resolve())
    if args.run:
        if args.per_gpu < 1:
            raise ValueError('Require at least one worker per GPU')
        run_phase(work, plan['configs'], 'train', args.per_gpu)
        selection = select(work, plan)
        selected = list(dict.fromkeys(path for method in selection.values() for cell in method.values() for path in cell['configs']))
        source = plan['evaluation_source'] if 'evaluation_source' in plan else None
        run_phase(work, selected, 'test', args.per_gpu, source_override=source)
        report(work, selection)


if __name__ == '__main__':
    main()
