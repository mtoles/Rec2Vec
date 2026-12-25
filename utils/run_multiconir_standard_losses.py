"""Run the existing standard-loss baselines and validation-first MSE sweep."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from utils.distance_transform import transform_normalized_distance
from utils.training_plan import EASY_LEVELS, MSE_V_LEVELS, V_LEVELS
from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-20261201'
REPEAT = ROOT / 'logs/retrain/multiconir-gte-base-1epoch-seeds43-44'
STYLES = {'ungraded': ('cosent', 'mse-mined', 'siglip-mined'),
          'graded': ('cosent-graded', 'ours-mse-batched', 'siglip-v3')}


def read(path):
    return json.loads(Path(path).read_text())


def declared_grid(style):
    if style in ('cosent', 'cosent-graded', 'siglip-mined'):
        return [(None, None)]
    if style in ('mse-mined', 'ours-mse-batched'):
        return [(easy, value) for easy in EASY_LEVELS for value in MSE_V_LEVELS]
    if style == 'siglip-v3':
        return [(20, value) for value in V_LEVELS]
    raise ValueError('Unknown existing loss style')


def prepare(work, variants, requested_styles=None, reference_comparison=None):
    available = (*STYLES['ungraded'], *STYLES['graded']) if variants == 'both' else STYLES[variants]
    styles = tuple(available if requested_styles is None else requested_styles)
    if not styles or len(set(styles)) != len(styles) or not set(styles) <= set(available):
        raise ValueError('Requested styles must be distinct members of the selected variant')
    comparison = (ROOT / 'logs/retrain/recall10-20261222/all_methods.json'
                  if reference_comparison is None else Path(reference_comparison).resolve())
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        if plan['variants'] != variants or plan['styles'] != list(styles) or plan['reference_comparison'] != str(comparison):
            raise ValueError('Run directory uses different loss variants')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen standard-loss run changed: {path}')
        return plan
    reference, repeat = read(REFERENCE / 'plan.json'), read(REPEAT / 'plan.json')
    originals = [read(p) for p in [*reference['configs'], *repeat['configs']]]
    baselines = {c['seed']: c for c in originals if c['alpha'] == 0}
    if set(baselines) != {42, 43, 44}:
        raise ValueError('Missing matched baseline seeds')
    work.mkdir(parents=True)
    for directory in ('source/utils', 'configs', 'jobs'):
        (work / directory).mkdir(parents=True)
    source = work / 'source'
    for relative, expected in reference['source_sha256'].items():
        path = Path(reference['source']) / relative
        if digest(path) != expected:
            raise ValueError('Reference trainer changed')
        shutil.copy2(path, source / relative)
    extra = ('utils/graded_losses.py', 'utils/distance_transform.py', 'utils/multiconir_standard_losses.py',
             'utils/training_plan.py', 'utils/run_naming.py',
             'utils/test_multiconir_standard_losses.py', 'utils/run_multiconir_standard_losses.py',
             'utils/report_multiconir_standard_losses.py', 'utils/run_gienapp_multiconir.py',
             'utils/sync_esci_graded_wandb.py', 'utils/recall_at_k.py')
    for relative in extra:
        shutil.copy2(ROOT / relative, source / relative)
    (source / 'utils/__init__.py').touch()
    trainer = source / 'utils/train_multiconir.py'
    original = trainer.read_text()
    old = "            loss, ordinary = multiconir_objective(scores, distances, config['alpha'], config['V'], config['score_scale'])"
    if original.count(old) != 1:
        raise ValueError('Unexpected reference objective call')
    modified = original.replace(old, '            loss, ordinary = loss_module(embeddings, scores, distances, config)')
    modified = modified.replace('from utils.multiconir import batch_plan, materialize_batch, validate_families',
        'from utils.multiconir_standard_losses import MultiConIRStandardLoss\nfrom utils.recall_at_k import multiconir_recall\n'
        'from utils.multiconir import batch_plan, materialize_batch, validate_families')
    modified = modified.replace("    model.max_seq_length = config['max_length']", "    model.max_seq_length = config['max_length']\n    loss_module = MultiConIRStandardLoss(model, config).to(config['device'])")
    modified = modified.replace('AdamW(model.parameters()', 'AdamW(loss_module.parameters()')
    modified = modified.replace('clip_grad_norm_(model.parameters()', 'clip_grad_norm_(loss_module.parameters()')
    modified = modified.replace('            logged_step(run, history, record)',
                                '            record.update(loss_module.diagnostics())\n            logged_step(run, history, record)')
    modified = modified.replace("    model.save(str(output / 'final'))", "    write_json(output / 'loss_state.json', dict(loss_module.diagnostics(),\n"
        "        encoder_parameters=sum(p.numel() for p in model.parameters()),\n"
        "        optimized_parameters=sum(p.numel() for p in loss_module.parameters())))\n    model.save(str(output / 'final'))")
    modified = modified.replace('    return retrieval_metrics(scores, families)',
        "    result = retrieval_metrics(scores, families)\n    r10 = multiconir_recall(scores, families)\n"
        "    result['metrics']['recall_at_10'] = float(r10.mean())\n"
        "    for row, value in zip(result['families'], r10):\n        row['recall_at_10'] = float(value)\n"
        "    np.save(Path(config['output']) / (families[0]['split'] + '_scores.npy'), scores)\n    return result")
    trainer.write_text(modified)
    (work / 'trainer.patch').write_text(''.join(difflib.unified_diff(original.splitlines(keepends=True),
        modified.splitlines(keepends=True), fromfile='reference/utils/train_multiconir.py', tofile='standard_losses/utils/train_multiconir.py')))
    (work / 'python-packages').symlink_to((REFERENCE / 'python-packages').resolve(), target_is_directory=True)
    hashes = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    cells, initial = [], []
    canonical = {}
    configs = {}
    for style in styles:
        for order, (easy, value) in enumerate(declared_grid(style)):
            effective_easy = None if easy is None else transform_normalized_distance(easy / value, 'linear')
            equivalent = (style, effective_easy) if style == 'mse-mined' else (style, value, effective_easy)
            if equivalent not in canonical:
                key = f'{style}_e{easy}_v{value}'
                paths = []
                for seed in (42, 43, 44):
                    baseline = baselines[seed]
                    name = key + f'_seed{seed}'
                    config = dict(baseline, name=name, output=str(ROOT / 'models' / work.name / name),
                        source_sha256=hashes, wandb_group=work.name, wandb_mode='offline', wandb_entity='mattslab',
                        loss_style=style, loss_V=value, easy_distance=easy,
                        baseline_reference=baseline['output'],
                        selection='Existing rule: seed-42 validation R@5; ties keep first declared grid cell; repeat selected settings with seeds 43 and 44',
                        loss_details={'own_negatives': 7, 'candidate_documents': 32, 'binary': style in STYLES['ungraded']})
                    if style.startswith('cosent'):
                        config['loss_details'].update(scale=20, pairs='Four positive pairs once each and 28 own-negative pairs')
                    else:
                        config['loss_details'].update(hard_weight=.5, effective_easy_label=effective_easy)
                    if style in ('siglip-mined', 'siglip-v3'):
                        config['loss_details'].update(initial_scale=10, initial_bias='-log(32-1)',
                            parameters='Optimize learned scale and bias together with the encoder')
                    allowed = {'name', 'output', 'source_sha256', 'wandb_group', 'wandb_mode', 'wandb_entity',
                               'loss_style', 'loss_V', 'easy_distance', 'baseline_reference', 'selection', 'loss_details'}
                    if any(config[k] != baseline[k] for k in baseline if k not in allowed):
                        raise ValueError('Matched training setting changed')
                    path = work / 'configs' / (name + '.json')
                    write_json(path, config)
                    paths.append(str(path))
                canonical[equivalent] = paths
                configs[key] = paths
                initial.append(paths[0])
            cells.append({'style': style, 'grid_order': order, 'easy': easy, 'V': value,
                          'effective_easy_label': effective_easy, 'configs': canonical[equivalent]})
    reference_comparison = comparison
    reference_coverage = ROOT / 'logs/retrain/recall10-20261222/coverage.json'
    frozen = [work / 'trainer.patch', reference_comparison, reference_coverage,
              *[source / p for p in hashes], *[Path(p) for paths in configs.values() for p in paths]]
    plan = {'variants': variants, 'styles': list(styles), 'cells': cells, 'initial_configs': initial,
            'configs': configs, 'source': str(source), 'source_hashes': hashes,
            'expected_training_runs': len(initial) + 2 * len(styles), 'seeds': [42, 43, 44],
            'epochs': 1, 'learning_rate': 2e-5, 'selection_metric': 'recall_at_5', 'selection_seed': 42,
            'grid_source_sha256': digest(ROOT / 'utils/training_plan.py'),
            'reference_comparison': str(reference_comparison), 'reference_coverage': str(reference_coverage),
            'frozen_hashes': {str(p): digest(p) for p in frozen}}
    write_json(work / 'plan.json', plan)
    return plan


def run_phase(work, plan, paths, phase, test=False):
    write_json(work / 'status.json', {'status': 'running', 'phase': phase, 'models': len(paths)})
    def launch(index, path):
        config = read(path)
        output = Path(config['output'])
        marker = output / ('test.json' if test else 'complete.json')
        if marker.exists():
            if read(output / 'config.json') != config:
                raise ValueError('Completed standard baseline changed')
            return config['name']
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(index % 8), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false', WANDB_CONSOLE='off', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            PYTHONPATH=os.pathsep.join((plan['source'], str(work / 'python-packages'))))
        command = [sys.executable, '-B', '-u', '-m', 'utils.run_multiconir_standard_losses' if test else 'utils.train_multiconir',
                   '--evaluate-config' if test else '--config', path]
        with (work / 'jobs' / (config['name'] + '_' + phase + '.log')).open('w') as handle:
            result = subprocess.run(command, cwd=plan['source'], env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Standard baseline failed: {config["name"]}: {phase}; inspect {work}/jobs')
        return config['name']
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(launch, i, path) for i, path in enumerate(paths)]
        for task in as_completed(tasks):
            print(json.dumps({'phase': phase, 'complete': task.result()}), flush=True)


def select(work, plan):
    selected = {}
    table = []
    for cell in plan['cells']:
        config = read(cell['configs'][0])
        complete = read(Path(config['output']) / 'complete.json')
        if complete['config_sha256'] != digest(cell['configs'][0]):
            raise ValueError('Validation sweep model does not match its configuration')
        table.append({**cell, 'validation_recall_at_5': complete['validation']['recall_at_5']})
    for style in plan['styles']:
        group = [row for row in table if row['style'] == style]
        selected[style] = max(group, key=lambda row: row['validation_recall_at_5'])
    write_json(work / 'validation_sweep.json', table)
    write_json(work / 'selection_before_test.json', selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/multiconir-standard-losses-20261222')
    parser.add_argument('--variants', choices=('ungraded', 'graded', 'both'), default='ungraded')
    parser.add_argument('--styles', nargs='+', choices=(*STYLES['ungraded'], *STYLES['graded']))
    parser.add_argument('--reference-comparison', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--evaluate-config', type=Path)
    args = parser.parse_args()
    if args.evaluate_config is not None:
        from utils.run_gienapp_multiconir import evaluate_test
        evaluate_test(read(args.evaluate_config))
        return
    work = args.work.resolve()
    plan = prepare(work, args.variants, args.styles, args.reference_comparison)
    if args.prepare_only:
        return
    run_phase(work, plan, plan['initial_configs'], 'validation_sweep')
    selected = select(work, plan)
    final = [p for cell in selected.values() for p in cell['configs']]
    repeats = [p for p in final if read(p)['seed'] != 42]
    run_phase(work, plan, repeats, 'selected_repeats')
    run_phase(work, plan, final, 'test', test=True)
    from utils.report_multiconir_standard_losses import report
    report(work)
    write_json(work / 'complete.json', {'new_training_runs': plan['expected_training_runs'], 'test_models': len(final),
               'styles': plan['styles'], 'seeds': plan['seeds'], 'selection': 'Seed-42 validation R@5'})
    write_json(work / 'status.json', {'status': 'complete', 'training_runs': plan['expected_training_runs'], 'test_models': len(final)})


if __name__ == '__main__':
    main()
