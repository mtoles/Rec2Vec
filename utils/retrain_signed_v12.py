"""Four-stage signed-v12 sweep using raw distances and fixed score temperature."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil

from utils.alpha_infonce import ALPHAS
from utils.retrain_distance_ablation import PROFILES, digest, freeze, score_record
from utils.retrain_infonce_variants import dataset_states
from utils.retrain_paper import ROOT, run_phase, save_json, status
from utils.signed_v12 import SIGNED_STYLE, SIGNED_V_VALUES, SIGNED_SEEDS
from utils.training_plan import Condition, write_conditions


STAGES = (
    ('text_trial1', 'text', (42,)),
    ('multimodal_trial1', 'multimodal', (42,)),
    ('text_four_more', 'text', (43, 44, 45, 46)),
    ('multimodal_four_more', 'multimodal', (43, 44, 45, 46)),
)


def conditions(modality, seeds):
    return [Condition(modality, SIGNED_STYLE, V=value, alpha=alpha, seed=seed)
            for seed in seeds for alpha in ALPHAS
            for value in ((1,) if alpha == 0 else SIGNED_V_VALUES)]


def verify_sources(source):
    manifest = json.loads((source / 'source_manifest.json').read_text())
    if any(digest(source / path) != sha for path, sha in manifest['hashes'].items()):
        raise ValueError('Frozen experiment source changed')


def read_result(condition, config):
    result = score_record(condition, config)
    metadata = Path(result['run_dir']) / 'signed_v12_loss.json'
    expected = dict(alpha=condition.alpha, V=condition.V, score_scale=20.0,
                    offset='sign(V) * alpha * log1p(raw_distance / abs(V))', raw_distances=True)
    if json.loads(metadata.read_text()) != expected:
        raise ValueError(f'Signed-loss provenance mismatch: {metadata}')
    return dict(result, alpha=condition.alpha)


def analyze(stage, modality, seeds, config, work):
    import numpy as np
    import pandas as pd
    from scipy.stats import t
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = work / stage
    output.mkdir(exist_ok=True)
    rows = [read_result(c, config) for c in conditions(modality, seeds)]
    if len({r['identity'] for r in rows}) != 1:
        raise ValueError('Validation query/corpus/pair identities differ')
    frame = pd.DataFrame(rows).drop(columns='identity')
    baseline = frame[frame['alpha'] == 0].set_index('seed')
    if set(baseline.index) != set(seeds):
        raise ValueError('Missing baseline seeds')
    frame['winrate_delta'] = [row.winrate - baseline.loc[row.seed, 'winrate'] for row in frame.itertuples()]
    frame['recall_delta'] = [row.score - baseline.loc[row.seed, 'score'] for row in frame.itertuples()]
    frame.to_csv(output / 'seed_results.csv', index=False)
    records = []
    for (alpha, value), cell in frame.groupby(['alpha', 'V']):
        if set(cell['seed']) != set(seeds) or len(cell) != len(seeds):
            raise ValueError('Incomplete seed replication')
        row = dict(alpha=alpha, V=value, seeds=len(cell))
        for metric in ('winrate', 'score', 'winrate_delta', 'recall_delta'):
            mean, std = float(cell[metric].mean()), float(cell[metric].std(ddof=1))
            half = float(t.ppf(0.975, len(cell) - 1) * std / np.sqrt(len(cell))) if len(cell) > 1 else None
            row[metric] = mean
            row[metric + '_std'] = std if len(cell) > 1 else None
            row[metric + '_lower'] = mean - half if half is not None else None
            row[metric + '_upper'] = mean + half if half is not None else None
        records.append(row)
    summary = pd.DataFrame(records)
    summary.to_csv(output / 'summary.csv', index=False)
    nonzero = summary[summary['alpha'] > 0]
    best_win = nonzero.loc[nonzero['winrate'].idxmax()]
    best_recall = nonzero.loc[nonzero['score'].idxmax()]
    report = dict(stage=stage, modality=modality, seeds=list(seeds), models=len(frame), validation_only=True,
                  baseline_winrate=float(baseline['winrate'].mean()), baseline_recall=float(baseline['score'].mean()),
                  best_winrate={key: float(best_win[key]) for key in ('alpha', 'V', 'winrate', 'score', 'winrate_delta', 'recall_delta')},
                  best_recall={key: float(best_recall[key]) for key in ('alpha', 'V', 'winrate', 'score', 'winrate_delta', 'recall_delta')},
                  settings_improving_both=int(((nonzero['winrate_delta'] > 0) & (nonzero['recall_delta'] > 0)).sum()),
                  confidence_interval='95% Student t across seeds; delta intervals use same-seed baseline differences' if len(seeds) > 1 else 'One seed; no across-seed confidence interval',
                  limits='Validation exploration; no hyperparameter-search or multiple-comparison adjustment. No held-out test selection in this experiment.')
    save_json(output / 'analysis.json', report)
    magnitudes = sorted({abs(v) for v in SIGNED_V_VALUES})
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, len(magnitudes), figsize=(25, 8.5), sharey='row')
    baseline_row = summary[summary['alpha'] == 0].iloc[0]
    for column, magnitude in enumerate(magnitudes):
        for row_index, metric in enumerate(('winrate', 'score')):
            ax = axes[row_index, column]
            for sign, color, label in ((1, '#1764ab', 'Positive V: upweight'), (-1, '#c46210', 'Negative V: downweight')):
                selected = summary[(summary['V'] == sign * magnitude) & (summary['alpha'] > 0)]
                plotted = pd.concat([baseline_row.to_frame().T, selected]).sort_values('alpha')
                ax.plot(plotted['alpha'], 100 * plotted[metric], color=color, marker='o', markersize=4,
                        linestyle='-' if sign > 0 else '--', label=label)
                if len(seeds) > 1:
                    ax.errorbar(plotted['alpha'], 100 * plotted[metric],
                                yerr=100 * (plotted[metric] - plotted[metric + '_lower']),
                                color=color, fmt='none', capsize=3, linewidth=1)
            ax.axhline(100 * baseline_row[metric], color='0.35', linestyle=':', label='Ordinary InfoNCE')
            ax.set_title(f'|V| = {magnitude:g}')
            ax.set_xticks([0, 1, 2, 4, 8])
            ax.set_xlabel('α')
            if column == 0:
                ax.set_ylabel('Hard-negative win rate (%)' if metric == 'winrate' else
                              ('Recall@5 (%)' if modality == 'text' else 'Recall@20 (%)'))
            ax.grid(axis='y', alpha=0.18)
    fig.suptitle(f"Signed v12 — {'Text' if modality == 'text' else 'Images'}: {len(seeds)} seed(s), validation", fontsize=15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=3, frameon=False)
    fig.text(0.5, 0.03, 'Offset = sign(V) × α × log(1 + raw d / |V|); score scale stays 20. α=0 is one shared baseline per seed.'
             + (' Bars: 95% t confidence intervals across five seeds.' if len(seeds) > 1 else ' One seed; uncertainty across seeds is unavailable.'),
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, 0.065, 1, 0.88))
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'alpha_curves.{extension}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, metric, ylabel in zip(axes, ('winrate_delta', 'recall_delta'),
                                  ('Win-rate change (pp)', 'Recall change (pp)')):
        for sign, color, label in ((1, '#1764ab', 'Positive V'), (-1, '#c46210', 'Negative V')):
            selected = nonzero[nonzero['V'] * sign > 0]
            ax.scatter(abs(selected['V']), 100 * selected[metric], c=color, alpha=0.6, s=20, label=label)
        ax.axhline(0, color='0.4', linestyle=':')
        ax.set_xscale('log', base=2)
        ax.set_xlabel('|V|')
        ax.set_ylabel(ylabel)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'changes_vs_baseline.png', dpi=180)
    plt.close(fig)
    text = [f'{stage}: {len(seeds)} seed(s), {len(frame)} models; validation only.',
            f"Baseline: win rate {100 * report['baseline_winrate']:.3f}%, recall {100 * report['baseline_recall']:.3f}%."]
    for name in ('best_winrate', 'best_recall'):
        item = report[name]
        text.append(f"{name}: alpha={item['alpha']:g}, V={item['V']:g}; win rate {100 * item['winrate']:.3f}%, recall {100 * item['score']:.3f}%; "
                    f"paired changes {100 * item['winrate_delta']:+.3f} pp win rate, {100 * item['recall_delta']:+.3f} pp recall.")
    text.append(report['limits'])
    (output / 'report.txt').write_text('\n'.join(text) + '\n')
    save_json(output / 'complete.json', dict(stage=stage, modality=modality, seeds=list(seeds),
                                            results=str(output / 'analysis.json')))
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='v12-signed')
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
        os.execv(args.python, [args.python, '-B', '-u', '-m', 'utils.retrain_signed_v12',
                              '--run-id', args.run_id, '--python', args.python,
                              '--gpus', args.gpus, '--jobs-per-gpu', str(args.jobs_per_gpu), '--run'])
    plan = dict(alpha=list(ALPHAS), V=list(SIGNED_V_VALUES), seeds=list(SIGNED_SEEDS), total_models=850,
                offset='sign(V) * alpha * log1p(raw_distance / abs(V))', score_scale=20,
                alpha_zero='V-independent baseline trained once per seed at V=1', validation_only=True,
                stages=[dict(name=name, modality=mod, seeds=list(seeds), models=len(conditions(mod, seeds)))
                        for name, mod, seeds in STAGES])
    save_json(work / 'plan.json', plan)
    for name, mod, seeds in STAGES:
        write_conditions(work / f'{name}.tsv', conditions(mod, seeds))
    print(json.dumps(plan), flush=True)
    if not args.run:
        return
    verify_sources(ROOT)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bases = {mod: json.loads((project / profile).read_text())['bases'][mod] for mod, profile in PROFILES.items()}
        config = dict(run_id=args.run_id, models_root=str(project / 'models' / args.run_id),
                      note='signed', python=str(Path(args.python).absolute()), bases=bases,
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
        for name, mod, seeds in STAGES:
            if (work / name / 'complete.json').is_file():
                continue
            rows = conditions(mod, seeds)
            status(work, name, modality=mod, seeds=list(seeds), models=len(rows))
            run_phase(name, rows, config, work)
            status(work, 'analysis', stage=name, modality=mod)
            analyze(name, mod, (42,) if len(seeds) == 1 else SIGNED_SEEDS, config, work)
        status(work, 'complete', models=850, results=str(work))


if __name__ == '__main__':
    main()
