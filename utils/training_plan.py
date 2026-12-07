"""Validation-first paper experiment plans; no model or dataset loading at import time."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re

from utils.run_naming import build_run_name, parse_normalizer

MODALITIES = ('text', 'multimodal')
MODELS = {'text': 'sentence-transformers/all-mpnet-base-v2',
          'multimodal': 'sentence-transformers/clip-ViT-B-32'}
EASY_LEVELS = (10, 20, 40)
MSE_V_LEVELS = (20, 40, 80)
V_LEVELS = (10, 20, 40, 80)
# NV-Retriever's own ablation axes: the TopK-PercPos threshold (none = naive top-k) and the
# candidate window. The no-filter cell is window-independent, so it appears once.
NV_VARIANTS = ('k10_none', 'k10_p95', 'k10_p90', 'k10_p80',
               'k100_p95', 'k100_p90', 'k100_p80', 'k100_p70')
MAIN_SEEDS = (42, 43, 44)
GRADED = ('infonce-ours-v3', 'ours-mse-batched', 'siglip-v3')
RETIRED_INFONCE_STYLES = frozenset({'ours-infonce', 'ours-infonce-margin'})


def mining_settings(variant):
    """top_k, filter and relative_margin encoded by a mining variant name such as k10_p95."""
    match = re.fullmatch(r'k(\d+)_(none|p(\d+))', variant)
    if match is None:
        raise ValueError(f'Unsupported mining variant: {variant}')
    top_k, threshold = int(match[1]), match[3]
    if threshold is None:
        return {'top_k': top_k, 'filter': 'none', 'relative_margin': None}
    return {'top_k': top_k, 'filter': 'percpos', 'relative_margin': round(1 - int(threshold) / 100, 4)}


def mining_arguments(variant):
    settings = mining_settings(variant)
    arguments = ['--top-k', str(settings['top_k']), '--filter', settings['filter']]
    if settings['filter'] == 'percpos':
        arguments += ['--relative-margin', str(settings['relative_margin'])]
    return arguments


@dataclass(frozen=True)
class Condition:
    modality: str
    style: str
    V: int | float | None = None
    easy: int | None = None
    negs: str = 'labeled'
    mining: str = ''
    order: str = ''
    seed: int = 42
    split: str = 'val'
    variant: int | None = None
    alpha: float | None = None
    control: str | None = None

    @property
    def group(self):
        base = '|'.join((self.modality, self.style, self.negs, self.order))
        return base if self.alpha is None else base + f'|v{self.variant}|a{self.alpha}|{self.control}'

    def line(self):
        extras = [('easy', self.easy), ('negs', self.negs if self.negs != 'labeled' else None),
                  ('mining', self.mining or None), ('order', self.order or None),
                  ('seed', self.seed if self.seed != 42 else None), ('rephrase', 'in-context'),
                  ('split', 'val' if self.split == 'val' else None),
                  ('variant', self.variant), ('alpha', self.alpha), ('control', self.control)]
        value = parse_normalizer(self.V) if self.V is not None else '-'
        return f'{self.modality} {self.style} rephrased {value} ' + ','.join(
            f'{key}={value}' for key, value in extras if value is not None)

    def dataset(self, bases):
        base = str(bases[self.modality]) + '_rephrased-in-context'
        if self.negs != 'labeled':
            base += f'_{self.negs}-rephrased'
            if self.mining:
                base += '_' + self.mining
        return base

    def run_name(self, bases, note='paper'):
        config = {'model_name': MODELS[self.modality], 'training_style': self.style,
                  'dataset': self.dataset(bases)}
        return build_run_name(config, self.modality, 'rephrased', extra={
            'easy': self.easy, 'V': self.V, 'order': self.order or None,
            'variant': self.variant, 'alpha': self.alpha, 'control': self.control,
            'seed': self.seed if self.seed != 42 else None, 'note': note})


def read_conditions(path):
    text = Path(path).read_text()
    block = re.search(r'^CONDITIONS="\s*$(.*?)^"\s*$', text, re.M | re.S)
    rows = []
    for line in (block[1] if block else text).splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        if len(fields) != 5 or fields[0] not in MODALITIES:
            raise ValueError(f'Malformed condition: {line}')
        modality, style, kind, v, extra = fields
        if style in RETIRED_INFONCE_STYLES:
            raise ValueError(f'Retired InfoNCE style {style}; use infonce-ours-v3')
        tokens = {} if extra == '-' else dict(t.split('=', 1) for t in extra.split(','))
        if kind != 'rephrased' or tokens['rephrase'] != 'in-context':
            raise ValueError(f'Only the active in-context protocol is supported: {line}')
        unknown = set(tokens) - {'easy', 'negs', 'mining', 'order', 'seed', 'split', 'rephrase',
                                 'variant', 'alpha', 'control'}
        if unknown:
            raise ValueError(f'Unsupported condition options: {unknown}')
        rows.append(Condition(modality, style, None if v == '-' else parse_normalizer(v),
                              int(tokens['easy']) if 'easy' in tokens else None,
                              tokens['negs'] if 'negs' in tokens else 'labeled',
                              tokens['mining'] if 'mining' in tokens else '',
                              tokens['order'] if 'order' in tokens else '',
                              int(tokens['seed']) if 'seed' in tokens else 42,
                              tokens['split'] if 'split' in tokens else 'test',
                              int(tokens['variant']) if 'variant' in tokens else None,
                              float(tokens['alpha']) if 'alpha' in tokens else None,
                              tokens['control'] if 'control' in tokens else None))
    return list(dict.fromkeys(rows))


def write_conditions(path, rows):
    Path(path).write_text('# Generated validation-first training plan.\n' +
                          '\n'.join(c.line() for c in dict.fromkeys(rows)) + '\n')


def default_bases(paper_sh):
    source = Path(paper_sh).read_text()
    bases = {}
    for mod, var in [('text', 'TEXT_DATASET'), ('multimodal', 'IMG_DATASET')]:
        match = re.search(var + r'=\$\{' + var + r':-([^}]+)\}', source)
        if match is None:
            raise ValueError(f'Missing {var} default')
        bases[mod] = match[1]
    return bases


def initial_sweeps():
    rows = []
    for mod in MODALITIES:
        rows.extend(Condition(mod, 'infonce-mined', negs='mined', mining=v) for v in NV_VARIANTS)
        for style in GRADED:
            grid = ((e, v) for e in EASY_LEVELS for v in MSE_V_LEVELS) if style == 'ours-mse-batched' else (
                (None, v) for v in V_LEVELS)
            rows.extend(Condition(mod, style, v, e) for e, v in grid)
        for negs in (('labeled', 'baseline', 'baseline-v3') if mod == 'text' else ('labeled', 'baseline')):
            rows.extend(Condition(mod, 'mse-mined', v, e, negs) for e in EASY_LEVELS for v in MSE_V_LEVELS)
    return rows


def dependent_sweeps(winners):
    rows = []
    for mod in MODALITIES:
        nv = winners[f'{mod}|infonce-mined|mined|']['condition']['mining']
        rows.extend(Condition(mod, 'mse-mined', v, e, 'mined', nv)
                    for e in EASY_LEVELS for v in MSE_V_LEVELS)
    return rows


def select_winners(rows, models_root, bases, note='paper'):
    """Require every declared validation cell; select seed 42, never test metrics.

    Ties keep the first cell in the declared grid. Exact run names bind scores to
    dataset, loss, negative source, hparams, and seed instead of a loose directory search.
    """
    groups = {}
    for condition in rows:
        if condition.seed != 42 or condition.split != 'val':
            raise ValueError('Hyperparameter selection requires seed-42 validation rows')
        run = Path(models_root) / condition.run_name(bases, note)
        marker, path = run / 'final/modules.json', run / 'preds_val/meta.json'
        if not marker.is_file() or not path.is_file():
            raise ValueError(f'Incomplete validation sweep: {run}')
        if path.stat().st_mtime_ns < marker.stat().st_mtime_ns:
            raise ValueError(f'Stale validation predictions: {path}')
        meta = json.loads(path.read_text())
        args = meta['args']
        if (meta['split'] != 'validation' or args['query_kind'] != 'rephrased'
                or args['split_seed'] != 42 or meta['n_queries'] <= 0
                or Path(args['dataset']).resolve() != Path(condition.dataset(bases)).resolve()
                or Path(args['model_path']).resolve() != (run / 'final').resolve()):
            raise ValueError(f'Validation provenance does not match the planned run: {path}')
        metric = 'recall@5' if condition.modality == 'text' else 'recall@20'
        value = float(meta['metrics'][metric])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Invalid {metric} in {path}: {value}')
        from dataclasses import asdict
        groups.setdefault(condition.group, []).append({
            'condition': asdict(condition), 'metric': metric, 'recall': value, 'run_dir': str(run)})
    return {key: {**max(cells, key=lambda cell: cell['recall']), 'grid': cells}
            for key, cells in groups.items()}


def final_conditions(declared, winners):
    """All active model groups, at selected settings, with three seeds and both splits.

    Sweep winners at seed 42 are reused
    by the main stage; the other seeds are trained only after selection has completed.
    """
    groups = {}
    for row in declared:
        groups.setdefault(row.group, []).append(row)
    final = []
    for key, rows in groups.items():
        template = rows[0]
        if key in winners:
            template = Condition(**winners[key]['condition'])
        elif template.style in GRADED or template.style == 'mse-mined':
            raise ValueError(f'No validation winner for optimized model: {key}')
        if template.negs == 'mined':
            template = replace(template, mining=winners[f'{template.modality}|infonce-mined|mined|']['condition']['mining'])
        elif template.negs not in ('labeled', 'baseline', 'baseline-v3', 'baseline-bm25'):
            raise ValueError(f'Unsupported active negative strategy: {template.negs}')
        if template.negs in ('baseline-v3', 'baseline-bm25') and template.modality != 'text':
            raise ValueError('Baseline v3 and BM25 support text only')
        splits = ('val', 'test') if any(r.split == 'test' for r in rows) else ('val',)
        for seed in MAIN_SEEDS:
            final.extend(replace(template, seed=seed, split=split) for split in splits)
    return list(dict.fromkeys(final))
