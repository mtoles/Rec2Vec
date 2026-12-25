"""Complete existing loss grids across three seeds before per-metric selection."""

import argparse
import json
import math
from pathlib import Path

from utils.run_multiconir_standard_losses import read, run_phase
from utils.train_multiconir import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'logs/retrain/multiconir-graded-losses-20261222'
SELECTION = 'Per-metric mean validation score across seeds 42, 43, 44; first declared cell on ties'


def prepare(work, reference=REFERENCE):
    if (work / 'plan.json').exists():
        plan = read(work / 'plan.json')
        if plan['source_plan'] != str(reference / 'plan.json'):
            raise ValueError('Run directory uses a different source grid')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen selection experiment changed: {path}')
        return plan
    original = read(reference / 'plan.json')
    for path, expected in original['frozen_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'Original experiment changed: {path}')
    work.mkdir(parents=True)
    for directory in ('configs', 'jobs'):
        (work / directory).mkdir()
    (work / 'python-packages').symlink_to((reference / 'python-packages').resolve(), target_is_directory=True)
    mapped, missing, reused = {}, [], []
    for paths in original['configs'].values():
        for path in paths:
            config = read(path)
            output = Path(config['output'])
            if (output / 'complete.json').exists():
                if read(output / 'config.json') != config or read(output / 'complete.json')['config_sha256'] != digest(path):
                    raise ValueError('Existing GOLD checkpoint configuration changed')
                mapped[path] = path
                reused.append(path)
            else:
                name = config['name'] + '_allmetrics'
                updated = dict(config, name=name, output=str(ROOT / 'models' / work.name / name),
                               wandb_group=work.name, selection=SELECTION)
                allowed = {'name', 'output', 'wandb_group', 'selection'}
                if any(updated[key] != config[key] for key in config if key not in allowed):
                    raise ValueError('The original training recipe changed')
                destination = work / 'configs' / (name + '.json')
                write_json(destination, updated)
                mapped[path] = str(destination)
                missing.append(str(destination))
    cells = [dict(cell, configs=[mapped[p] for p in cell['configs']]) for cell in original['cells']]
    paths = list(dict.fromkeys(p for cell in cells for p in cell['configs']))
    if len(paths) != 3 * len(original['configs']) or len(reused) + len(missing) != len(paths):
        raise ValueError('Unexpected completed grid size')
    frozen = [reference / 'plan.json', *map(Path, paths),
              *[Path(original['source']) / relative for relative in original['source_hashes']]]
    plan = dict(source=original['source'], source_hashes=original['source_hashes'],
                source_plan=str(reference / 'plan.json'), styles=original['styles'], cells=cells,
                all_configs=paths, new_configs=missing, reused_configs=reused,
                selection=SELECTION, selection_mode='per_metric_three_seed_mean', seeds=[42, 43, 44],
                training_epochs=1, new_training_runs=len(missing),
                legacy_metadata='Reused training configurations retain their original selection text; this plan defines the new selection protocol.',
                frozen_hashes={str(path): digest(path) for path in frozen})
    write_json(work / 'plan.json', plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/multiconir-gold-metric-selection-20261222')
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    args = parser.parse_args()
    work = args.work.resolve()
    plan = prepare(work, args.reference.resolve())
    run_phase(work, plan, plan['new_configs'], 'complete_validation_grid')
    validation, audits = [], []
    for path in plan['all_configs']:
        config = read(path)
        output = Path(config['output'])
        complete = read(output / 'complete.json')
        if complete['config_sha256'] != digest(path) or read(output / 'config.json') != config:
            raise ValueError('Completed grid checkpoint changed')
        history = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
        if [row['train/step'] for row in history] != list(range(1, config['optimizer_steps'] + 1)):
            raise ValueError('Incomplete optimizer-step history')
        if not all(math.isfinite(value) for row in history for value in row.values()):
            raise ValueError('Nonfinite training diagnostic')
        baseline = Path(config['baseline_reference'])
        initial_step = json.loads((baseline / 'training.jsonl').read_text().splitlines()[0])
        if history[0]['train/infonce_loss'] != initial_step['train/infonce_loss']:
            raise ValueError('Initial forward differs from matched InfoNCE')
        initial = read(output / 'untrained_validation.json')['metrics']
        if any(initial[key] != value for key, value in read(baseline / 'untrained_validation.json')['metrics'].items()):
            raise ValueError('Initial validation model differs from InfoNCE')
        state = read(output / 'loss_state.json')
        extra = state['optimized_parameters'] - state['encoder_parameters']
        if extra != (2 if config['loss_style'].startswith('siglip') else 0):
            raise ValueError('Incorrect loss parameters in optimizer')
        audits.append(dict(name=config['name'], steps=len(history), initial_forward_matches=True,
                           extra_optimized_parameters=extra))
        validation.append(dict(config=path, seed=config['seed'], **complete['validation']))
    write_json(work / 'validation_results.json', validation)
    write_json(work / 'training_audit.json', audits)
    write_json(work / 'training_complete.json', {'new_runs': len(plan['new_configs']), 'total_grid_models': len(validation)})
    print(json.dumps({'complete': 'three-seed validation grid', 'new_runs': len(plan['new_configs']), 'models': len(validation)}), flush=True)


if __name__ == '__main__':
    main()
