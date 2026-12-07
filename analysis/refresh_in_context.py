"""Finish the in-context migration without editing the paper's prose or human study.

Usage: python analysis/refresh_in_context.py [--wait-for <scheduler exit file>]
Validation selection uses seed 42; main results retain seeds 42/43/44. Run this
with the notebook Python (/opt/conda/bin/python3 here), not the training venv.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.paper_analysis import discover_runs, parse_conditions, staleness

AUDIT = ROOT / 'analysis/migrations/in_context_20260920'
SELECTION = ROOT / 'analysis/in_context_selection.json'
GRIDS = {
    'infonce-ours-v3': [(20, v) for v in (10, 20, 40, 80)],
    'ours-mse-batched': [(e, v) for e in (10, 20, 40) for v in (20, 40, 80)],
    'siglip-v3': [(20, v) for v in (10, 20, 40, 80)],
}


def status(phase, **details):
    data = {'phase': phase, 'updated_at': datetime.now(timezone.utc).isoformat(), **details}
    path = AUDIT / 'refresh_status.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)
    print(json.dumps(data), flush=True)


def select():
    runs = discover_runs(ROOT / 'models')
    runs = runs[(runs.query_kind == 'rephrased') & (runs.rephrase == 'in-context')
                & (runs.negs == 'labeled') & (runs.order == '') & (runs.seed == 42)].copy()
    runs['easy'] = runs.easy.fillna(20).astype(int)
    selections, missing = [], []
    for modality in ('text', 'multimodal'):
        k = 5 if modality == 'text' else 20
        for style, grid in GRIDS.items():
            scored = []
            for easy, v in grid:
                rows = runs[(runs.modality == modality) & (runs['style'] == style)
                            & (runs.easy == easy) & (runs.V == v)]
                if len(rows) != 1:
                    missing.append(f'{modality}/{style}/easy={easy}/V={v}: {len(rows)} runs')
                    continue
                run = rows.iloc[0]
                path = Path(run.run_dir) / 'preds_val/meta.json'
                if not path.exists():
                    missing.append(str(path))
                    continue
                reason = staleness(run.run_dir, preds_subdir='preds_val')
                if reason:
                    missing.append(f'{path}: {reason}')
                    continue
                meta = json.loads(path.read_text())
                assert meta['split'] == 'validation'
                assert meta['args']['query_kind'] == 'rephrased'
                assert '_rephrased-in-context' in meta['args']['dataset']
                assert meta['n_queries'] > 0
                scored.append({'easy': easy, 'V': v, 'recall': meta['metrics'][f'recall@{k}'],
                               'run_dir': str(Path(run.run_dir).relative_to(ROOT))})
            if len(scored) == len(grid):
                best = max(scored, key=lambda row: row['recall'])
                selections.append({'modality': modality, 'style': style, 'recall_k': k,
                                   **best, 'grid': scored})
    if missing:
        raise RuntimeError('In-context validation sweep incomplete:\n' + '\n'.join(missing))
    payload = {'training_variant': 'rephrased-in-context', 'selection_split': 'validation',
               'selection_seed': 42, 'main_seeds': [42, 43, 44], 'selections': selections}
    SELECTION.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def update_plan(payload):
    path = ROOT / 'paper.sh'
    chosen = {(r['modality'], r['style']): r for r in payload['selections']}
    lines = path.read_text().splitlines()
    begin = next(i for i, line in enumerate(lines) if line == 'CONDITIONS="')
    end = next(i for i in range(begin + 1, len(lines)) if lines[i] == '"')
    for i in range(begin + 1, end):
        fields = lines[i].split()
        if len(fields) != 5 or fields[0] not in ('text', 'multimodal'):
            continue
        mod, style, kind, v, extra = fields
        tokens = dict(token.split('=', 1) for token in extra.split(',') if '=' in token)
        if ((mod, style) not in chosen or tokens.get('split') == 'val'
                or tokens.get('negs', 'labeled') != 'labeled' or tokens.get('order', '')):
            continue
        best = chosen[mod, style]
        if style == 'ours-mse-batched':
            tokens['easy'] = str(best['easy'])
        lines[i] = f'{mod:11} {style:18} {kind:10} {best["V"]:<3} ' + ','.join(f'{k}={v}' for k, v in tokens.items())
    # Score all selected graded trials on validation as well, so recall/win-rate
    # trajectories use one split throughout. Sweep models are reused, never retrained.
    existing = set()
    for line in lines[begin+1:end]:
        f = line.split()
        if len(f) == 5 and f[0] in ('text', 'multimodal'):
            existing.add(tuple(f[:4]) + (tuple(sorted(f[4].split(','))),))
    additions = []
    for row in payload['selections']:
        for seed in (42, 43, 44):
            tokens = ['rephrase=in-context', 'split=val']
            if row['style'] == 'ours-mse-batched': tokens.append(f'easy={row["easy"]}')
            if seed != 42: tokens.append(f'seed={seed}')
            fields = [row['modality'], row['style'], 'rephrased', str(row['V'])]
            key = tuple(fields) + (tuple(sorted(tokens)),)
            if key not in existing:
                additions.append(' '.join(fields + [','.join(tokens)]))
                existing.add(key)
    if additions:
        lines[end:end] = ['# Selected in-context main trials: same-split validation diagnostics.'] + additions
    path.write_text('\n'.join(lines) + '\n')
    active = parse_conditions(path)
    assert set(active.query_kind) == {'rephrased'} and set(active.rephrase) == {'in-context'}
    subprocess.run(['bash', '-n', str(path)], check=True)


def regenerate():
    import nbformat
    from nbclient import NotebookClient
    path = ROOT / 'analysis.ipynb'
    full = nbformat.read(path, as_version=4)
    original_sources = {c.id: c.source for c in full.cells}
    first = next(c for c in full.cells if c.cell_type == 'code')
    first.source = '%matplotlib inline\n' + first.source
    stage = AUDIT / 'paper_figures_staging'
    stage.mkdir(exist_ok=True)
    old_fig_env = os.environ.get('PAPER_FIG_DIR')
    os.environ['PAPER_FIG_DIR'] = str(stage)
    try:
        client = NotebookClient(full, timeout=3600, kernel_name='python3',
                                resources={'metadata': {'path': str(ROOT)}},
                                on_cell_start=lambda cell, cell_index, **kw: print(f'Notebook cell {cell_index}: {cell.id}', flush=True))
        client.execute()
    finally:
        if old_fig_env is None: os.environ.pop('PAPER_FIG_DIR', None)
        else: os.environ['PAPER_FIG_DIR'] = old_fig_env
        nbformat.write(full, AUDIT / 'executed_analysis.ipynb')
    current = json.loads(path.read_text())
    for cell in current['cells']:
        if ''.join(cell['source']) != original_sources[cell['id']]:
            raise RuntimeError('Notebook edited during refresh; outputs were not overwritten')
        if cell['cell_type'] == 'code':
            done = next(c for c in full.cells if c.id == cell['id'])
            cell['outputs'], cell['execution_count'] = done.outputs, done.execution_count
    nbformat.validate(nbformat.from_dict(current))
    # Publish only after every analysis cell succeeds.
    required = ['text_vs_image_recall.pdf', 'infonce_condition_counts.pdf', 'baseline_loss_table.tex',
                'main_results_table.tex', 'significance_table.tex']
    for name in required:
        if not (stage / name).is_file(): raise RuntimeError(f'Missing paper artifact: {name}')
    before = AUDIT / 'paper_figures_before'
    before.mkdir(exist_ok=True)
    import shutil
    published = []
    for artifact in stage.iterdir():
        if not artifact.is_file(): continue
        destination = ROOT / 'paper/figs' / artifact.name
        if destination.exists() and not (before / artifact.name).exists(): shutil.copy2(destination, before / artifact.name)
        shutil.copy2(artifact, destination)
        published.append(str(destination.relative_to(ROOT)))
    path.write_text(json.dumps(current, indent=1, ensure_ascii=True) + '\n')
    return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for', type=Path, help='Wait for the first paper.sh scheduler exit-code file')
    parser.add_argument('--select-only', action='store_true', help='Validate/select completed sweeps and update the plan only')
    args = parser.parse_args()
    os.chdir(ROOT)
    AUDIT.mkdir(parents=True, exist_ok=True)
    protected = [ROOT/'paper/main.tex', ROOT/'paper/related-work.bib']
    original = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    try:
        if args.wait_for:
            status('waiting_for_validation_sweeps', exit_file=str(args.wait_for))
            while not args.wait_for.exists(): time.sleep(30)
            if args.wait_for.read_text().strip() != '0': raise RuntimeError('Initial scheduler failed; inspect its log')
        status('selecting_in_context_hyperparameters')
        payload = select()
        update_plan(payload)
        status('selected', selections=[{k:v for k,v in r.items() if k != 'grid'} for r in payload['selections']])
        if args.select_only: return
        env = dict(os.environ, EVAL_HUMAN='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline')
        with open(AUDIT/'selected_plan.txt', 'w') as handle:
            subprocess.run(['bash', 'paper.sh'], env=dict(env, DRY_RUN='1'), stdout=handle, stderr=subprocess.STDOUT, check=True)
        status('training_selected_trials', log='logs/paper/in_context_selected_20260920.log')
        with open(ROOT/'logs/paper/in_context_selected_20260920.log', 'w') as handle:
            subprocess.run(['bash', 'paper.sh'], env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        status('regenerating_notebook_and_paper_assets')
        published = regenerate()
        assert original == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}, 'Paper source changed during refresh'
        status('complete', paper_assets=published, selections=str(SELECTION.relative_to(ROOT)), paper_source_unchanged=True)
    except Exception as exc:
        status('failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
