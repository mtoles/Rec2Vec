"""Select image settings on validation recall@20 and update the declared full runs."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from utils.build_disjoint_images import WORK

GRADED = {'infonce-ours-v3', 'ours-mse-batched', 'siglip-v3'}


def condition_rows():
    block = re.search(r'^CONDITIONS="\s*$(.*?)^"\s*$', Path('paper.sh').read_text(), re.M | re.S)[1]
    return [line.split() for line in block.splitlines() if line.strip().startswith('multimodal ')]


def tokens_of(fields):
    return {} if fields[4] == '-' else dict(t.split('=', 1) for t in fields[4].split(','))


def group_of(fields):
    tokens = tokens_of(fields)
    negs = tokens['negs'] if 'negs' in tokens else 'labeled'
    order = tokens['order'] if 'order' in tokens else ''
    if fields[1] in GRADED:
        return fields[1], negs, order
    if fields[1] == 'infonce-mined' and negs == 'mined':
        return 'nv-mining', negs, order
    return None


def sweep_rows():
    return [f for f in condition_rows() if 'split=val' in f[4] and group_of(f) is not None
            and ('seed' not in tokens_of(f) or tokens_of(f)['seed'] == '42')]


def select():
    from utils.retrain_disjoint_images import commands_for_condition
    groups = defaultdict(list)
    for fields in sweep_rows():
        name, dataset, command = commands_for_condition(fields)
        path = Path('models') / name / 'preds_val/meta.json'
        meta = json.loads(path.read_text())
        assert meta['split'] == 'validation' and meta['args']['split_seed'] == 42
        assert meta['args']['dataset'] == dataset and meta['n_queries'] > 0
        groups[group_of(fields)].append({'fields': fields, 'model': name,
                                        'recall_at_20': meta['metrics']['recall@20']})
    winners = {key: max(values, key=lambda r: r['recall_at_20']) for key, values in groups.items()}
    assert len(winners) == 8, sorted(winners)
    payload = [{'group': list(key), 'winner': winners[key], 'grid': values} for key, values in groups.items()]
    (WORK / 'selection.json').write_text(json.dumps(payload, indent=2) + '\n')
    path = Path('paper.sh')
    original = path.read_text()
    backup = WORK / 'paper_before_selection.sh'
    if not backup.exists(): backup.write_text(original)
    lines = original.splitlines()
    for i, line in enumerate(lines):
        fields = line.split()
        if len(fields) != 5 or fields[0] != 'multimodal': continue
        tokens = tokens_of(fields)
        key = group_of(fields)
        if key not in winners: continue
        if 'split' in tokens and tokens['split'] == 'val' and ('seed' not in tokens or tokens['seed'] == '42'):
            continue
        best = winners[key]['fields']
        chosen = tokens_of(best)
        fields[3] = best[3]
        for name in ['easy', 'mining']:
            if name in chosen: tokens[name] = chosen[name]
        fields[4] = ','.join(k + '=' + v for k, v in tokens.items())
        lines[i] = ' '.join(fields)
    # Every NV control uses the same mining setting selected with InfoNCE.
    nv = tokens_of(winners['nv-mining', 'mined', '']['fields'])['mining']
    for i, line in enumerate(lines):
        fields = line.split()
        if len(fields) != 5 or fields[0] != 'multimodal': continue
        tokens = tokens_of(fields)
        if 'negs' not in tokens or tokens['negs'] != 'mined': continue
        if fields[1] == 'infonce-mined' and 'split' in tokens and tokens['split'] == 'val' and 'seed' not in tokens:
            continue
        tokens['mining'] = nv
        fields[4] = ','.join(k + '=' + v for k, v in tokens.items())
        lines[i] = ' '.join(fields)
    path.write_text('\n'.join(lines) + '\n')
    human_path = Path('analysis/migrations/in_context_20260920/human_conditions.csv')
    with human_path.open() as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames
        text_rows = [r for r in reader if r['modality'] == 'text']
    (WORK / 'human_conditions_before.csv').write_text(human_path.read_text())
    image_rows = []
    seen = set()
    for f in condition_rows():
        t = tokens_of(f)
        if 'split' in t and t['split'] == 'val': continue
        record = dict(zip(names, ['multimodal', f[1], f[2], '' if f[3] == '-' else f[3], f[4],
                                  t['negs'] if 'negs' in t else 'labeled', t['mining'] if 'mining' in t else '',
                                  t['seed'] if 'seed' in t else '42', 'in-context', t['order'] if 'order' in t else '']))
        key = tuple(record[n] for n in names)
        if key not in seen: image_rows.append(record); seen.add(key)
    with human_path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=names);writer.writeheader();writer.writerows(text_rows + image_rows)
    notebook = Path('analysis.ipynb')
    nb = json.loads(notebook.read_text())
    for cell in nb['cells']:
        source = ''.join(cell['source'])
        if 'HUMAN_SELECTED = ' not in source: continue
        for style in GRADED:
            fields = winners[style, 'labeled', '']['fields']
            t = tokens_of(fields)
            easy = int(t['easy']) if 'easy' in t else 20
            style_pattern = '(?:' + re.escape(repr(style)) + '|SIGLIP_V3_STYLE)' if style == 'siglip-v3' else re.escape(repr(style))
            pattern = r"(\('multimodal', " + style_pattern + r", 'rephrased'\): )\{'V': \d+, 'easy': \d+\}"
            source, count = re.subn(pattern, lambda m: m[1] + repr({'V': int(fields[3]), 'easy': easy}), source)
            assert count == 1, (style, count)
        cell['source'] = source.splitlines(True)
    notebook.write_text(json.dumps(nb, indent=1) + '\n')
    print(json.dumps([{'group': list(k), 'V': v['fields'][3], 'extras': v['fields'][4], 'recall_at_20': v['recall_at_20']}
                      for k,v in winners.items()], indent=2), flush=True)


if __name__ == '__main__':
    select()
