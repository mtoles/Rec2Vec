"""Image-first alpha/V sweeps, seed repeats, held-out evaluation, and analysis."""

import argparse
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import re
import shutil

from utils.alpha_infonce import ALPHAS, ALPHA_STYLE, ALPHA_RULES, VERSIONS
from utils.retrain_distance_ablation import PROFILES, digest, freeze, score_record
from utils.retrain_infonce_variants import dataset_states
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.training_plan import Condition, MAIN_SEEDS, V_LEVELS, write_conditions


def screening_conditions(modality):
    rows = [Condition(modality, 'infonce-fp32')]
    for version in (14, 5, 12, 18, 3, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17):
        for control in ('graded', 'mean'):
            for alpha in ALPHAS:
                for value in ((V_LEVELS[0],) if alpha == 0 else V_LEVELS):
                    rows.append(Condition(modality, ALPHA_STYLE, V=value, variant=version,
                                          alpha=alpha, control=control))
    return rows


def record(condition, config):
    return dict(score_record(condition, config), variant=condition.variant, alpha=condition.alpha,
                control=condition.control, condition=asdict(condition))


def select_curves(rows, config):
    groups = {}
    for c in rows:
        result = record(c, config)
        groups.setdefault(c.group, []).append(result)
    return {key: dict(condition=max(cells, key=lambda r: (r['winrate'], r['score']))['condition'], grid=cells)
            for key, cells in groups.items()}


def repeated_conditions(selection):
    return [replace(Condition(**value['condition']), seed=seed)
            for value in selection.values() for seed in MAIN_SEEDS]


def pareto_mask(frame):
    return [not any((other.winrate >= row.winrate and other.score >= row.score)
                    and (other.winrate > row.winrate or other.score > row.score)
                    for other in frame.itertuples()) for row in frame.itertuples()]


def analyze_validation(modality, first, repeated, config, work):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = work / modality
    output.mkdir(exist_ok=True)
    screening = pd.DataFrame([record(c, config) for c in first])
    screening['alpha_over_V'] = screening['alpha'] / screening['V']
    frame = pd.DataFrame([record(c, config) for c in repeated])
    identities = set(screening['identity']) | set(frame['identity'])
    if len(identities) != 1:
        raise ValueError('Validation query/corpus/pair identities differ')
    screening.drop(columns=['identity', 'condition']).to_csv(output / 'screening.csv', index=False)
    frame.drop(columns=['identity', 'condition']).to_csv(output / 'seed_results.csv', index=False)
    curves = frame[frame['style'] == ALPHA_STYLE].groupby(
        ['variant', 'alpha', 'control', 'V'], as_index=False).agg(
            winrate=('winrate', 'mean'), winrate_std=('winrate', 'std'),
            score=('score', 'mean'), recall_std=('score', 'std'), seeds=('seed', 'nunique'))
    if not (curves['seeds'] == 3).all():
        raise ValueError('Curves require all three seeds')
    curves.to_csv(output / 'curves.csv', index=False)
    baseline = frame[frame['style'] == 'infonce-fp32']
    baseline_win, baseline_recall = baseline['winrate'].mean(), baseline['score'].mean()
    curves['winrate_delta'] = curves['winrate'] - baseline_win
    curves['recall_delta'] = curves['score'] - baseline_recall
    curves['pareto'] = pareto_mask(curves)
    curves.to_csv(output / 'curves.csv', index=False)
    curves[curves['pareto']].to_csv(output / 'pareto.csv', index=False)
    diagnostics = []
    for (version, control), group in curves.groupby(['variant', 'control']):
        group = group.sort_values('alpha')
        coefficients = np.polyfit(group['alpha'], group['winrate'], 2)
        fitted = np.polyval(coefficients, group['alpha'])
        residual = ((group['winrate'] - fitted) ** 2).sum()
        total = ((group['winrate'] - group['winrate'].mean()) ** 2).sum()
        best = group.loc[group['winrate'].idxmax()]
        interior = best['alpha'] not in (ALPHAS[0], ALPHAS[-1])
        vertex = -coefficients[1] / (2 * coefficients[0]) if coefficients[0] != 0 else None
        diagnostics.append(dict(variant=int(version), control=control, best_alpha=float(best['alpha']),
                                best_V=int(best['V']), interior_observed_maximum=interior,
                                quadratic_curvature=float(coefficients[0]), quadratic_vertex=vertex,
                                quadratic_r_squared=float(1 - residual / total) if total > 0 else None))
    pd.DataFrame(diagnostics).to_csv(output / 'peak_diagnostics.csv', index=False)
    for metric, label, reference in (('winrate', 'Hard-negative win rate', baseline_win),
                                      ('score', 'Recall@20' if modality == 'multimodal' else 'Recall@5', baseline_recall)):
        fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True)
        for version, ax in zip(VERSIONS, axes.flat):
            for control in ('graded', 'mean'):
                group = curves[(curves['variant'] == version) & (curves['control'] == control)].sort_values('alpha')
                deviation = group['winrate_std' if metric == 'winrate' else 'recall_std']
                ax.errorbar(group['alpha'], group[metric], yerr=deviation,
                            marker='o', markersize=3, label=control)
            ax.axhline(reference, color='black', linestyle=':', label='ordinary InfoNCE')
            ax.set_title(f'v{version}')
            ax.set_xlabel('alpha')
            ax.set_ylabel(label)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'{modality}: validation, three seeds; V selected by seed-42 win rate')
        fig.tight_layout()
        fig.savefig(output / f'{metric}_curves.png', dpi=160)
        fig.savefig(output / f'{metric}_curves.pdf')
        plt.close(fig)
        fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True)
        for version, ax in zip(VERSIONS, axes.flat):
            for value in V_LEVELS:
                group = screening[(screening['variant'] == version) & (screening['control'] == 'graded')
                                  & ((screening['V'] == value) | (screening['alpha'] == 0))].sort_values('alpha')
                ax.plot(group['alpha'], group[metric], marker='o', markersize=3, label=f'V={value}')
            ax.axhline(reference, color='black', linestyle=':')
            ax.set_title(f'v{version}')
            ax.set_xlabel('alpha')
            ax.set_ylabel(label)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'{modality}: fixed-V curves, seed 42')
        fig.tight_layout()
        fig.savefig(output / f'{metric}_fixed_V.png', dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    for control in ('graded', 'mean'):
        group = curves[curves['control'] == control]
        ax.scatter(group['score'], group['winrate'], alpha=0.55, label=control)
    frontier = curves[curves['pareto']].sort_values('score')
    ax.plot(frontier['score'], frontier['winrate'], color='black', linewidth=1)
    ax.scatter([baseline_recall], [baseline_win], color='red', marker='*', s=120, label='ordinary InfoNCE')
    ax.set_xlabel('Recall@20' if modality == 'multimodal' else 'Recall@5')
    ax.set_ylabel('Hard-negative win rate')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'tradeoff.png', dpi=180)
    plt.close(fig)
    candidates = []
    for control in ('graded', 'mean'):
        group = curves[curves['control'] == control]
        for metric in ('winrate', 'score'):
            best = group.loc[group[metric].idxmax()]
            candidates.append(Condition(modality, ALPHA_STYLE, V=int(best['V']),
                                        variant=int(best['variant']), alpha=float(best['alpha']), control=control))
    candidates.append(Condition(modality, 'infonce-fp32'))
    candidates = list(dict.fromkeys(candidates))
    save_json(output / 'test_selection.json', [asdict(c) for c in candidates])
    report = dict(modality=modality, baseline_winrate=float(baseline_win), baseline_recall=float(baseline_recall),
                  curve_settings=len(curves), observed_interior_maxima=sum(d['interior_observed_maximum'] for d in diagnostics),
                  settings_improving_both=int(((curves['winrate_delta'] > 0) & (curves['recall_delta'] > 0)).sum()),
                  limits='Validation-selected curves include selection seed 42. Quadratic fits are descriptive; no global optimum claim.')
    save_json(output / 'validation_analysis.json', report)
    return [replace(c, seed=seed, split='test') for c in candidates for seed in MAIN_SEEDS]


def analyze_test(modality, conditions, config, work):
    import pandas as pd
    output = work / modality
    rows = [record(c, config) for c in conditions]
    if len({r['identity'] for r in rows}) != 1:
        raise ValueError('Test query/corpus/pair identities differ')
    frame = pd.DataFrame(rows)
    frame.drop(columns=['identity', 'condition']).to_csv(output / 'test_results.csv', index=False)
    summary = frame.groupby(['style', 'variant', 'alpha', 'control', 'V'], dropna=False, as_index=False).agg(
        winrate=('winrate', 'mean'), winrate_std=('winrate', 'std'), recall=('score', 'mean'),
        recall_std=('score', 'std'), seeds=('seed', 'nunique'))
    if not (summary['seeds'] == 3).all():
        raise ValueError('Test requires three seeds')
    summary.to_csv(output / 'test_summary.csv', index=False)
    baseline = {r['seed']: r for r in rows if r['style'] == 'infonce-fp32'}
    deltas = [dict(variant=r['variant'], alpha=r['alpha'], control=r['control'], V=r['V'], seed=r['seed'],
                   winrate_delta=r['winrate'] - baseline[r['seed']]['winrate'],
                   recall_delta=r['score'] - baseline[r['seed']]['score'])
              for r in rows if r['style'] != 'infonce-fp32']
    pd.DataFrame(deltas).to_csv(output / 'test_seed_deltas.csv', index=False)
    save_json(output / 'complete.json', dict(modality=modality, test_settings=len(summary),
                                            results=str(output / 'test_summary.csv')))


def verify_sources(source):
    manifest = json.loads((source / 'source_manifest.json').read_text())
    if any(digest(source / path) != sha for path, sha in manifest['hashes'].items()):
        raise ValueError('Frozen experiment source changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='infonce-alpha')
    parser.add_argument('--python', default=str(ROOT / '.venv/bin/python'))
    parser.add_argument('--gpus', default='0 1 2 3 4 5 6 7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('Use a simple run ID')
    if args.jobs_per_gpu < 1 or not args.gpus.split():
        parser.error('Supply GPUs and a positive jobs-per-gpu')
    frozen = ROOT / 'source_manifest.json'
    project = Path(json.loads(frozen.read_text())['project_root']) if frozen.is_file() else ROOT
    work = project / 'logs/retrain' / args.run_id
    work.mkdir(parents=True, exist_ok=True)
    if args.run and not frozen.is_file():
        source = work / 'source' if (work / 'source/source_manifest.json').is_file() else freeze(project, work)
        os.chdir(source)
        os.execv(args.python, [args.python, '-B', '-u', '-m', 'utils.retrain_alpha_infonce',
                              '--run-id', args.run_id, '--python', args.python,
                              '--gpus', args.gpus, '--jobs-per-gpu', str(args.jobs_per_gpu), '--run'])
    plan = dict(versions=list(VERSIONS), alpha=list(ALPHAS), V=list(V_LEVELS), seeds=list(MAIN_SEEDS),
                screening_per_modality=801, additional_seed_models_per_modality=450, total_models=2502,
                order=['multimodal', 'text'], selection_metric='validation hard-negative win rate',
                test_selection='best win rate and recall per graded/mean control after seed repeats',
                alpha_zero='V-independent; trained at V=10 only',
                alpha_rules=ALPHA_RULES,
                equivalent_settings='v5, v9, and v13 depend on alpha/V; their alpha and V effects cannot be separated',
                control_limit='Mean controls match the input distance mean, not every nonlinear transformed coefficient',
                control='Replace measured training targets with their training-only mean, preserving alpha and V')
    save_json(work / 'plan.json', plan)
    for modality in plan['order']:
        write_conditions(work / f'{modality}_screening.tsv', screening_conditions(modality))
    print(json.dumps(plan), flush=True)
    if not args.run:
        return
    verify_sources(ROOT)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bases = {mod: json.loads((project / profile).read_text())['bases'][mod] for mod, profile in PROFILES.items()}
        config = dict(run_id=args.run_id, models_root=str(project / 'models' / args.run_id),
                      note='alpha', python=str(Path(args.python).absolute()), bases=bases,
                      gpus=args.gpus, jobs_per_gpu=args.jobs_per_gpu,
                      sources=json.loads(frozen.read_text()), dataset_states=dataset_states(bases),
                      profile_hashes={path: digest(project / path) for path in PROFILES.values()})
        manifest = work / 'config.json'
        if manifest.is_file() and json.loads(manifest.read_text()) != config:
            raise ValueError('Experiment configuration changed; use a new run ID')
        if not manifest.is_file() and Path(config['models_root']).exists():
            raise FileExistsError('New experiment requires a fresh model root')
        save_json(manifest, config)
        shutil.copy2(ROOT / 'paper.sh', work / 'paper.sh')
        for modality in plan['order']:
            if (work / modality / 'complete.json').is_file():
                continue
            first = screening_conditions(modality)
            status(work, 'screening', modality=modality, models=len(first))
            run_phase(f'{modality}_screening', first, config, work)
            selection = select_curves(first, config)
            save_json(work / f'{modality}_selection.json', selection)
            repeated = repeated_conditions(selection)
            status(work, 'seed_repeats', modality=modality, models=len(repeated), additional_models=450)
            run_phase(f'{modality}_repeats', repeated, config, work)
            status(work, 'validation_analysis', modality=modality)
            test = analyze_validation(modality, first, repeated, config, work)
            status(work, 'held_out_evaluation', modality=modality, evaluations=len(test))
            run_phase(f'{modality}_test', test, config, work)
            analyze_test(modality, test, config, work)
            status(work, 'modality_complete', modality=modality,
                   results=str(work / modality / 'test_summary.csv'))
            print(f'{modality.upper()} RUNS AND ANALYSIS COMPLETE: {work / modality}', flush=True)
        status(work, 'complete', results=str(work))


if __name__ == '__main__':
    main()
