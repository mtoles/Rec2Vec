"""Queue bf16 v12 and matched 2B controls in four stages."""

import argparse
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil

from utils.alpha_infonce import ALPHAS
from utils.retrain_distance_ablation import PROFILES, digest, freeze
from utils.retrain_infonce_variants import dataset_states
from utils.retrain_paper import ROOT, run_phase, save_json, status, verify_dataset
from utils.retrain_signed_v12 import STAGES, verify_sources
from utils.signed_v12 import SIGNED_V_VALUES
from utils.signed_v12_bf16 import STYLE, BASELINE_STYLE, V_VALUES, SCALED_STYLE, SCALED_BASELINE_STYLE, BASELINE_STYLES
from utils.training_plan import Condition, write_conditions


def conditions(modality, seeds, scale=1, values=None, include_controls=True):
    if scale not in (1, 20):
        raise ValueError('Supported score scales are 1 and 20')
    style, baseline_style, default_values = ((STYLE, BASELINE_STYLE, V_VALUES) if scale == 1 else
                                             (SCALED_STYLE, SCALED_BASELINE_STYLE, SIGNED_V_VALUES))
    values = default_values if values is None else values
    if len(set(values)) != len(values) or any(not math.isfinite(v) or v == 0 for v in values):
        raise ValueError('V values must be distinct, finite and nonzero')
    baseline_V = 20 if scale == 1 else 1
    rows = []
    for seed in seeds:
        if include_controls:
            rows.append(Condition(modality, baseline_style, V=baseline_V, alpha=0.0, seed=seed,
                                  negs='baseline-bm25' if modality == 'text' else 'baseline'))
        rows.extend(Condition(modality, style, V=value, alpha=alpha, seed=seed)
                    for alpha in ALPHAS if include_controls or alpha != 0
                    for value in ((baseline_V,) if alpha == 0 else values))
    return rows


def verify_models(rows, config):
    for condition in rows:
        run = Path(config['models_root']) / condition.run_name(config['bases'], config['note'])
        if not (run / 'final/modules.json').is_file():
            raise ValueError(f'Missing completed model: {run}')
        metadata = json.loads((run / 'unit_bf16_loss.json').read_text())
        expected = dict(alpha=condition.alpha, V=condition.V, score_scale=config['score_scale'], compute_dtype='bfloat16',
                        supplied_negatives=True, candidate_layout='B x 2B',
                        baseline=condition.style in BASELINE_STYLES,
                        offset='sign(V) * alpha * log1p(raw_distance / abs(V))')
        if metadata != expected:
            raise ValueError(f'Loss provenance mismatch: {run}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id')
    parser.add_argument('--scale', type=int, choices=(1, 20), default=1)
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--V-magnitudes', nargs='+', type=float)
    parser.add_argument('--reuse-controls-from')
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = 'v12-s20-bf16' if args.scale == 20 else 'v12-unit-bf16'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Use a simple run ID')
    if args.jobs_per_gpu < 1 or not args.gpus.split():
        parser.error('Supply GPUs and a positive jobs-per-gpu')
    if args.V_magnitudes is not None and any(not math.isfinite(v) or v <= 0 for v in args.V_magnitudes):
        parser.error('V magnitudes must be finite and positive')
    if args.reuse_controls_from and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.reuse_controls_from):
        parser.error('Use a simple reference run ID')
    values = None if args.V_magnitudes is None else tuple(
        sign * value for sign in (-1, 1) for value in args.V_magnitudes)
    include_controls = args.reuse_controls_from is None
    frozen = ROOT / 'source_manifest.json'
    project = Path(json.loads(frozen.read_text())['project_root']) if frozen.is_file() else ROOT
    work = project / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    if args.run and not frozen.is_file():
        source = work / 'source' if (work / 'source/source_manifest.json').is_file() else freeze(project, work)
        os.chdir(source)
        extra = []
        if args.V_magnitudes is not None:
            extra += ['--V-magnitudes', *[str(v) for v in args.V_magnitudes]]
        if args.reuse_controls_from:
            extra += ['--reuse-controls-from', args.reuse_controls_from]
        os.execv(args.python, [args.python, '-B', '-u', '-m', 'utils.retrain_v12_bf16',
                              '--run-id', args.run_id, '--python', args.python, '--scale', str(args.scale),
                              '--gpus', args.gpus, '--jobs-per-gpu', str(args.jobs_per_gpu), '--run', *extra])
    def rows_for(modality, seeds):
        return conditions(modality, seeds, args.scale, values, include_controls)
    stages = [dict(name=name, modality=mod, seeds=list(seeds), models=len(rows_for(mod, seeds)))
              for name, mod, seeds in STAGES]
    plan = dict(alpha=[a for a in ALPHAS if include_controls or a != 0],
                V=list(values if values is not None else (V_VALUES if args.scale == 1 else SIGNED_V_VALUES)),
                reuse_controls_from=args.reuse_controls_from,
                previous_V_multiplier=20 if args.scale == 1 else 1,
                score_scale=float(args.scale), compute_dtype='bfloat16', total_models=sum(s['models'] for s in stages),
                baseline='Matched 2B InfoNCE, alternative paper negatives, same score scale and bf16 loss',
                B=32, gradient_accumulation_steps=4, stages=stages,
                evaluation='Training diagnostics use original validation only; mixed-corpus reporting is separate. No test evaluation or winner selection.')
    save_json(work / 'plan.json', plan)
    for name, mod, seeds in STAGES:
        write_conditions(work / f'{name}.tsv', rows_for(mod, seeds))
    print(json.dumps(plan), flush=True)
    if not args.run:
        return
    verify_sources(ROOT)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bases = {mod: json.loads((project / profile).read_text())['bases'][mod] for mod, profile in PROFILES.items()}
        states = dataset_states(bases)
        for modality in bases:
            sibling = Path(conditions(modality, (42,), args.scale)[0].dataset(bases))
            verify_dataset(sibling, 'baseline_report.json', Path(bases[modality] + '_rephrased-in-context'))
            state = json.loads((sibling / 'state.json').read_text())
            files = [sibling / 'state.json', sibling / 'dataset_info.json', sibling / 'baseline_report.json']
            files += [sibling / item['filename'] for item in state['_data_files']]
            if (sibling / 'image_hashes.json').exists():
                files.append(sibling / 'image_hashes.json')
            states.update({str(path): digest(path) for path in files})
        config = dict(run_id=args.run_id, models_root=str(project / 'models' / args.run_id),
                      note='s20-bf16' if args.scale == 20 else 'unit-bf16', score_scale=float(args.scale),
                      python=str(Path(args.python).absolute()), bases=bases,
                      gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                      sources=json.loads(frozen.read_text()), dataset_states=states)
        if args.reuse_controls_from:
            reference_path = project / 'logs/retrain' / args.reuse_controls_from / 'config.json'
            reference = json.loads(reference_path.read_text())
            if reference['score_scale'] != config['score_scale'] or reference['dataset_states'] != states:
                raise ValueError('Reference score scale or datasets differ')
            for path in ('train.py', 'utils/signed_v12.py', 'utils/signed_v12_bf16.py'):
                if reference['sources']['hashes'][path] != config['sources']['hashes'][path]:
                    raise ValueError(f'Reference training implementation differs: {path}')
            for modality in bases:
                controls = [c for c in conditions(modality, (42, 43, 44, 45, 46), args.scale) if c.alpha == 0]
                verify_models(controls, reference)
            config['reuse_controls_from'] = str(reference_path)
            config['reference_config_sha256'] = digest(reference_path)
        manifest = work / 'config.json'
        if manifest.is_file() and json.loads(manifest.read_text()) != config:
            raise ValueError('Experiment configuration changed; use a new run ID')
        if not manifest.is_file() and Path(config['models_root']).exists():
            raise FileExistsError('New experiment requires a fresh model root')
        save_json(manifest, config)
        shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
        for name, modality, seeds in STAGES:
            rows = rows_for(modality, seeds)
            marker = work / name / 'complete.json'
            if marker.is_file():
                verify_models(rows, config)
                continue
            status(work, name, modality=modality, seeds=list(seeds), models=len(rows))
            run_phase(name, rows, config, work)
            verify_models(rows, config)
            save_json(marker, dict(stage=name, models=len(rows), seeds=list(seeds),
                                   conditions=[asdict(c) for c in rows]))
            status(work, 'chunk_complete', stage=name, models=len(rows))
        status(work, 'complete', models=plan['total_models'])


if __name__ == '__main__':
    main()
