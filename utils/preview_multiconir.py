"""Render a standalone HTML preview of the first MultiConIR batch."""

import argparse
from difflib import SequenceMatcher
from html import escape
from pathlib import Path
import re

from utils.multiconir import iter_batches


def first_sentence(text):
    text = ' '.join(text.split())
    abbreviations = {'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'st.', 'jr.', 'sr.', 'vs.', 'e.g.', 'i.e.'}
    for match in re.finditer(r'''[.!?]["”’')\]]*\s+(?=[A-Z“"'])''', text):
        prefix = text[:match.start() + 1]
        last_word = prefix.rsplit(' ', 1)[-1]
        if last_word.casefold() in abbreviations or re.fullmatch(r'(?:[A-Za-z]\.)+', last_word):
            continue
        return text[:match.end()].strip()
    return text


def changed_passages(positive, negative):
    original, edited = positive.split(), negative.split()
    passages = []
    for group in SequenceMatcher(None, original, edited, autojunk=False).get_grouped_opcodes(n=5):
        parts = []
        for tag, start, end, new_start, new_end in group:
            before = escape(' '.join(original[start:end]))
            after = escape(' '.join(edited[new_start:new_end]))
            if tag == 'equal':
                parts.append(before)
            else:
                if before:
                    parts.append(f'<del>{before}</del>')
                if after:
                    parts.append(f'<ins>{after}</ins>')
        prefix = '… ' if group[0][1] > 0 else ''
        suffix = ' …' if group[-1][2] < len(original) else ''
        passages.append('<p>' + prefix + ' '.join(parts) + suffix + '</p>')
    return ''.join(passages)


def render(batch, dataset_path):
    rows = []
    for index, document in enumerate(batch['documents']):
        owner = index // 8
        distance = batch['query_distances'][owner][index]
        cells = [f'<td>{index + 1}</td>']
        if index % 8 == 0:
            cells.extend([
                f'<td rowspan="8">{escape(batch["family_ids"][owner])}</td>',
                f'<td rowspan="8" class="query">{escape(batch["queries"][owner])}</td>',
            ])
        role = 'Positive' if distance == 0 else 'Hard negative'
        changes = ('Reference document' if distance == 0 else
                   changed_passages(batch['documents'][owner * 8], document))
        cells.extend([
            f'<td>{role}</td>',
            f'<td class="distance">{distance}</td>',
            f'<td class="example">{escape(first_sentence(document))}</td>',
            f'<td class="changes">{changes}</td>',
        ])
        group = ' class="group-start"' if index % 8 == 0 else ''
        rows.append(f'<tr{group}>' + ''.join(cells) + '</tr>')
    html = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MultiConIR first batch</title>
<style>
:root{color-scheme:dark}
html,body{background:#111827;color:#f1f5f9}
body{margin:20px;font:14px/1.5 system-ui,sans-serif}
table{border-collapse:collapse;width:100%}caption{text-align:left;margin-bottom:12px}
th,td{border:1px solid #64748b;padding:10px;text-align:left;vertical-align:top;color:#f1f5f9;background:#111827}
th{background:#243244;position:sticky;top:0}td.query{width:23%}td.example{width:23%}td.changes{width:35%}
.distance{text-align:center}.group-start td{border-top:3px solid #888}
.changes p{margin:0 0 12px}.changes p:last-child{margin-bottom:0}
del{background:#4c1d24;color:#fecdd3;text-decoration:line-through}
ins{background:#123a2c;color:#bbf7d0;text-decoration:underline}
del,ins{padding:1px 2px;box-decoration-break:clone;-webkit-box-decoration-break:clone}
</style></head><body><table>
<caption><strong>First training batch: 4 queries, 32 documents.</strong>
Distance is the number of conditions violated for the query shown.
Changes compare each hard negative with its family's positive: <del>removed text</del>, <ins>added text</ins>.</caption>
<thead><tr><th>Slot</th><th>Category / family</th><th>Query</th>
<th>Role</th><th>Distance</th><th>Example: first sentence</th><th>Changed passages vs. positive</th></tr></thead>
<tbody>''' + '\n'.join(rows) + '</tbody></table></body></html>'
    styles = {
        'html': 'background-color:#111827!important;color:#f1f5f9!important;color-scheme:dark',
        'body': 'background-color:#111827!important;color:#f1f5f9!important',
        'table': 'background-color:#111827!important;color:#f1f5f9!important',
        'caption': 'background-color:#111827!important;color:#f1f5f9!important',
        'strong': 'color:#f1f5f9!important',
        'th': 'background-color:#243244!important;color:#f1f5f9!important;border:1px solid #64748b;padding:10px',
        'td': 'background-color:#111827!important;color:#f1f5f9!important;border:1px solid #64748b;padding:10px;vertical-align:top',
        'p': 'background-color:#111827!important;color:#f1f5f9!important',
        'del': 'background-color:#4c1d24!important;color:#fecdd3!important;text-decoration:line-through',
        'ins': 'background-color:#123a2c!important;color:#bbf7d0!important;text-decoration:underline',
    }
    for tag, style in styles.items():
        html = re.sub(rf'<{tag}(?=[\s>])', f'<{tag} style="{style}"', html)
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('dataset/processed/multiconir-60-20-20'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output if args.output is not None else Path('tmp/first_batch.html')
    batch = next(iter_batches(args.dataset))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(batch, args.dataset), encoding='utf-8')
    print(output.resolve())


if __name__ == '__main__':
    main()
