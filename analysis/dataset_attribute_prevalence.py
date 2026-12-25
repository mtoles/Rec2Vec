"""Download pinned annotations and plot document-level attribute frequencies."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
import textwrap
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PAVE_REVISION = '66a4cfd75087353d05471ae452a1a4a1fc9075af'
UDA_REVISION = 'f2da981b5d37c058345f27f23c7979eb44697f0c'
CUAD_REVISION = 'a3c393f5d103fd0c516374e4fdff676c8176dcb1'
MPST_REVISION = 'ee8774c4c8a9c7812856f14bdefecab8fe1576d3'
UDA_TABLES = {
    'Art': ('Art',), 'CSPaper': ('CSPaper',), 'Finan': ('Finan',),
    'Legal': ('Legal',), 'Player': ('player', 'team', 'manager', 'city'),
    'Med': ('disease', 'drug', 'institution'),
}
MISSING = {'', 'null', 'nan', 'n/a', 'na', 'none', 'unknown', 'not specified',
           'not mentioned', 'not available', 'not applicable', 'not disclosed', '-'}
COLORS = {'cuad': '#2864a0', 'wdc_pave': '#16826c', 'mpst': '#a75821',
          'uda_cspaper': '#7555a3'}


def source_urls():
    sources = {
        'cuad_master.csv': f'https://huggingface.co/datasets/theatticusproject/cuad/resolve/{CUAD_REVISION}/CUAD_v1/master_clauses.csv',
        'cuad_categories.csv': 'https://raw.githubusercontent.com/The-Atticus-Project/cuad/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/category_descriptions.csv',
        'mpst.csv': f'https://huggingface.co/datasets/cryptexcode/MPST/resolve/{MPST_REVISION}/mpst_full_data.csv',
    }
    for variant in ('wdc_normalized', 'wdc_with_all_attributes_normalized'):
        for split in ('train_large', 'test'):
            sources[f'{variant}_{split}.jsonl'] = (
                f'https://raw.githubusercontent.com/wbsg-uni-mannheim/wdc-pave/{PAVE_REVISION}'
                f'/data/processed_datasets/{variant}/{split}.jsonl')
    for domain, tables in UDA_TABLES.items():
        for table in tables:
            sources[f'uda_{domain}_{table}.csv'] = (
                f'https://raw.githubusercontent.com/BIT-DataLab/Bench-U/{UDA_REVISION}'
                f'/Data/{domain}/{table}.csv')
    return sources


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_sources(output):
    raw = output / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'sources.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    def download(item):
        name, url = item
        path = raw / name
        if path.exists():
            if name in previous and sha256(path) != previous[name]['sha256']:
                raise ValueError(f'Cached annotation file changed: {path}')
        else:
            temporary = path.with_suffix(path.suffix + '.part')
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as handle:
                shutil.copyfileobj(response, handle)
            temporary.replace(path)
        record = {'url': url, 'bytes': path.stat().st_size, 'sha256': sha256(path)}
        print(json.dumps({'downloaded': name, 'bytes': record['bytes']}), flush=True)
        return name, record

    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest = dict(pool.map(download, source_urls().items()))
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f'Malformed CSV rows: {path}')
        return rows, reader.fieldnames


def populated(value):
    return value.strip().casefold() not in MISSING


def dataset_summary(key, title, documents, attributes, note, unit='documents', extra=None):
    counts = Counter(dict.fromkeys(attributes, 0))
    for present in documents.values():
        counts.update(present)
    total = len(documents)
    if total == 0 or any(count > total for count in counts.values()):
        raise ValueError(f'Invalid document frequencies: {title}')
    ordered = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0].casefold()))
    rows = [{'attribute': attribute, 'documents_with_attribute': count,
             'total_documents': total, 'percent': 100 * count / total}
            for attribute, count in ordered]
    result = {'key': key, 'title': title, 'documents': total, 'attributes': len(rows),
              'mean_attributes_per_document': sum(counts.values()) / total,
              'unit': unit, 'note': note, 'rows': rows}
    if extra is not None:
        result.update(extra)
    return result


def cuad_summary(raw):
    rows, columns = read_csv(raw / 'cuad_master.csv')
    binary = [column for column in columns if column.endswith('Answer') and
              {row[column] for row in rows} == {'Yes', 'No'}]
    if len(rows) != 510 or len(binary) != 33 or len({r['Filename'] for r in rows}) != 510:
        raise ValueError('Unexpected CUAD release shape')
    names = {column: column.rsplit('-', 1)[0].strip() for column in binary}
    documents = {row['Filename']: {names[column] for column in binary if row[column] == 'Yes'}
                 for row in rows}
    return dataset_summary('cuad', 'CUAD — binary attributes', documents, names.values(),
        'A document has an attribute only when its human-written answer is Yes. '
        'All 33 binary fields have explicit Yes/No labels; other clause fields are excluded.',
        unit='contracts')


def pave_summary(raw, variant, key, title):
    records = []
    split_ids = []
    for split in ('train_large', 'test'):
        records_split = [json.loads(line) for line in
                         (raw / f'{variant}_{split}.jsonl').read_text().splitlines()]
        records.extend(records_split)
        split_ids.append({row['id'] for row in records_split})
    if len(records) != 1420 or len({r['id'] for r in records}) != 1420 or split_ids[0] & split_ids[1]:
        raise ValueError('Unexpected WDC-PAVE release shape or duplicate product IDs')
    documents, attributes = {}, set()
    categories = Counter()
    for row in records:
        present = set()
        for attribute, values in row['target_scores'].items():
            attributes.add(attribute)
            if any(populated(value) for value in values):
                present.add(attribute)
        documents[row['id']] = present
        categories[row['category']] += 1
    return dataset_summary(key, title, documents, attributes,
        'A field is present when at least one annotated value is not n/a. '
        'Each product counts once per attribute. Train_large + test; the smaller training subset is not added. '
        'Percentages use all 1,420 products, including categories where the field is inapplicable.',
        unit='products', extra={'category_counts': dict(categories), 'variant': variant})


def mpst_summary(raw):
    documents = {}
    tags = set()
    with (raw / 'mpst.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            identity = row['imdb_id']
            if identity in documents:
                raise ValueError('Duplicate MPST movie ID')
            present = {tag.strip() for tag in row['tags'].split(',')}
            if '' in present:
                raise ValueError('Missing MPST tag')
            documents[identity] = present
            tags.update(present)
    if len(documents) != 14828 or len(tags) != 71:
        raise ValueError('Unexpected MPST release shape')
    return dataset_summary('mpst', 'MPST — assigned semantic tags', documents, tags,
        'Counts assigned tags over all released train/dev/test movies. '
        'An unassigned tag is not treated as a confirmed negative.', unit='movies')


def uda_summary(raw, domain, tables):
    titles = {'Art': 'Art', 'CSPaper': 'CSPaper', 'Finan': 'Finance',
              'Legal': 'Legal', 'Player': 'Player', 'Med': 'Healthcare — labeled subset'}
    documents, attributes = {}, set()
    table_counts, excluded, raw_rows = {}, {}, 0
    for table in tables:
        rows, columns = read_csv(raw / f'uda_{domain}_{table}.csv')
        identity_column = 'pdf_filename' if domain == 'CSPaper' else ('id' if domain == 'Art' else 'ID')
        ignored = {identity_column, '', 'url', 'intro_url', 'Artwork_URL'}
        fields = [column for column in columns if column not in ignored]
        excluded[table] = [column for column in columns if column in ignored]
        table_ids = set()
        for row in rows:
            identity = (table, row[identity_column])
            if not populated(identity[1]):
                raise ValueError(f'Missing UDA document ID in {domain}/{table}')
            if identity not in documents:
                documents[identity] = set()
            for field in fields:
                attribute = f'{table}.{field}' if len(tables) > 1 else field
                attributes.add(attribute)
                if populated(row[field]):
                    documents[identity].add(attribute)
            table_ids.add(identity)
        table_counts[table] = {'annotation_rows': len(rows), 'unique_ids': len(table_ids)}
        raw_rows += len(rows)
    note = ('Counts populated fields, not whether their values are positive. No, False, and numeric zero '
            'count as populated; blank/unknown/null placeholders do not. IDs, row indices, and source URLs '
            'are excluded. Repeated rows for the same table/ID are merged by attribute presence.')
    if len(tables) > 1:
        note += ' Table-qualified field names; denominator is all released records across these entity tables.'
    if domain == 'CSPaper':
        note += ' There are 19 analyzed fields: the twentieth CSV column is the PDF filename.'
    if domain == 'Med':
        note += ' These are 300 labeled rows for 297 distinct table/IDs, not the 100,000-document raw corpus.'
    if domain == 'Legal':
        note += ' The released annotation CSV has 570 records, despite the README headline of 566 files.'
    if domain == 'Player':
        note += ' The four released tables contain 216 records, versus the README headline of 225 files.'
    return dataset_summary('uda_' + ('finance' if domain == 'Finan' else domain.lower()),
        'UDA-Bench — ' + titles[domain], documents, attributes, note,
        unit='labeled records' if domain in ('Med', 'Player') else 'documents',
        extra={'table_counts': table_counts, 'annotation_rows': raw_rows, 'excluded_columns': excluded})


def draw_chart(ax, dataset, compact=False):
    from matplotlib.ticker import PercentFormatter

    rows = dataset['rows'][:25]
    x = list(range(len(rows)))
    counts = [row['documents_with_attribute'] for row in rows]
    percentages = [row['percent'] for row in rows]
    color = COLORS[dataset['key']] if dataset['key'] in COLORS else '#7555a3'
    ax.bar(x, percentages, color=color, width=0.78, zorder=3)
    labels = ['\n'.join(textwrap.wrap(row['attribute'].replace('_', ' '), width=23)) for row in rows]
    ax.set_xticks(x, labels, rotation=60, ha='right', fontsize=8 if compact else 9)
    ax.set_xlim(-0.7, len(rows) - 0.3)
    ax.set_ylim(0, max(percentages) * 1.18 if max(percentages) > 0 else 1)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylabel('Percentage of ' + dataset['unit'])
    ax.set_xlabel('Attribute (sorted by document frequency)')
    ax.set_title(dataset['title'] + '\n' +
                 f"N = {dataset['documents']:,} {dataset['unit']} · top {len(rows)} of {dataset['attributes']} attributes",
                 fontsize=13 if compact else 16, pad=17)
    ax.grid(axis='y', color='#dddddd', zorder=0)
    ax.spines[['top']].set_visible(False)
    secondary = ax.secondary_yaxis('right', functions=(
        lambda percent: percent * dataset['documents'] / 100,
        lambda count: count * 100 / dataset['documents']))
    secondary.set_ylabel('Number of ' + dataset['unit'])
    for index, (percentage, count) in enumerate(zip(percentages, counts)):
        ax.text(index, percentage + ax.get_ylim()[1] * 0.018,
                f'{percentage:.1f}%\n{count:,}', ha='center', va='bottom',
                fontsize=7 if compact else 8, color='black')


def build_report(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    csv.field_size_limit(sys.maxsize)
    raw = output / 'raw'
    datasets = [cuad_summary(raw),
        pave_summary(raw, 'wdc_with_all_attributes_normalized', 'wdc_pave',
                     'WDC-PAVE — all attributes, normalized'),
        uda_summary(raw, 'CSPaper', UDA_TABLES['CSPaper']), mpst_summary(raw)]
    for domain in ('Art', 'Legal', 'Finan', 'Player', 'Med'):
        datasets.append(uda_summary(raw, domain, UDA_TABLES[domain]))
    datasets.append(pave_summary(raw, 'wdc_normalized', 'wdc_pave_normalization_only',
                                  'WDC-PAVE — normalization-only subset of attributes'))
    plt.rcParams.update({'text.color': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black',
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white', 'font.family': 'DejaVu Sans'})
    with PdfPages(output / 'attribute_prevalence.pdf') as pdf:
        for dataset in datasets:
            fig, ax = plt.subplots(figsize=(19, 9))
            draw_chart(ax, dataset)
            fig.subplots_adjust(left=0.065, right=0.935, bottom=0.35, top=0.86)
            fig.text(0.065, 0.025, '\n'.join(textwrap.wrap(dataset['note'], 190)), fontsize=9)
            fig.savefig(output / f"{dataset['key']}.png", dpi=170)
            fig.savefig(output / f"{dataset['key']}.svg")
            pdf.savefig(fig)
            plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(30, 21))
    for ax, dataset in zip(axes.flat, datasets[:4]):
        draw_chart(ax, dataset, compact=True)
    fig.subplots_adjust(left=0.045, right=0.95, bottom=0.15, top=0.93, wspace=0.20, hspace=0.82)
    fig.suptitle('Document-level attribute prevalence', fontsize=23, y=0.985)
    fig.text(0.045, 0.018,
        'CUAD: explicit Yes labels. MPST: assigned tags. WDC-PAVE and UDA-Bench: populated fields.\n'
        'Bar annotations show percentage and document count. Percentages use each panel\'s full denominator.',
        fontsize=13)
    fig.savefig(output / 'overview.png', dpi=140)
    plt.close(fig)
    all_rows = []
    for dataset in datasets:
        for rank, row in enumerate(dataset['rows'], 1):
            all_rows.append({'dataset': dataset['key'], 'rank': rank, **row})
    with (output / 'attribute_counts.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (output / 'summary.json').write_text(json.dumps(datasets, indent=2, ensure_ascii=False) + '\n')
    write_html(output, datasets)
    print(json.dumps([{'dataset': d['key'], 'documents': d['documents'], 'attributes': d['attributes'],
                       'mean_attributes_per_document': d['mean_attributes_per_document']}
                      for d in datasets], indent=2), flush=True)


def write_html(output, datasets):
    parts = ['<!doctype html><html><head><meta charset="utf-8"><title>Dataset attribute prevalence</title>',
        '<style>body{font:16px system-ui,sans-serif;background:#fff;color:#111;max-width:1700px;'
        'margin:30px auto;padding:0 24px}img{width:100%;height:auto}table{border-collapse:collapse;'
        'margin:15px 0}td,th{border:1px solid #ccc;padding:6px 12px;text-align:right}'
        'td:first-child,th:first-child{text-align:left}a{color:#175698}section{margin:45px 0}'
        'details{margin-top:15px}p{line-height:1.5}</style></head><body>',
        '<h1>Document-level attribute prevalence</h1><p>Each bar counts distinct documents once. '
        'CUAD bars count positive binary labels; MPST bars count assigned tags. WDC-PAVE and UDA-Bench '
        'bars measure populated fields, which differs from a predicate being true.</p>',
        '<p><a href="attribute_prevalence.pdf">All plots as PDF</a> · '
        '<a href="attribute_counts.csv">Full attribute counts (CSV)</a> · '
        '<a href="sources.json">Pinned sources and SHA-256 hashes</a> · '
        '<a href="summary.json">Complete calculation metadata</a></p>',
        '<p>Missing-value markers for relational fields: ' + html.escape(', '.join(sorted(MISSING))) +
        '. Explicit No, False, and zero remain populated values.</p>',
        '<table><tr><th>Dataset</th><th>Documents / records</th><th>Attributes</th>'
        '<th>Mean present attributes</th></tr>']
    for dataset in datasets:
        parts.append(f'<tr><td><a href="#{dataset["key"]}">{html.escape(dataset["title"])}</a></td>'
            f'<td>{dataset["documents"]:,}</td><td>{dataset["attributes"]}</td>'
            f'<td>{dataset["mean_attributes_per_document"]:.2f}</td></tr>')
    parts.append('</table>')
    manifest = json.loads((output / 'sources.json').read_text())
    for dataset in datasets:
        key = dataset['key']
        image_data = base64.b64encode((output / f'{key}.png').read_bytes()).decode('ascii')
        parts.append(f'<section id="{key}"><h2>{html.escape(dataset["title"])}</h2>'
            f'<p>{html.escape(dataset["note"])}</p><img src="data:image/png;base64,{image_data}" alt="{html.escape(dataset["title"])}">'
            '<details><summary>Counts for all attributes</summary><table>'
            '<tr><th>Attribute</th><th>Count</th><th>Denominator</th><th>Percent</th></tr>')
        for row in dataset['rows']:
            parts.append(f'<tr><td>{html.escape(row["attribute"])}</td>'
                         f'<td>{row["documents_with_attribute"]:,}</td>'
                         f'<td>{row["total_documents"]:,}</td><td>{row["percent"]:.2f}%</td></tr>')
        parts.append('</table></details></section>')
    parts.append('<h2>Sources</h2><ul>')
    for name, record in manifest.items():
        parts.append(f'<li><a href="{html.escape(record["url"])}">{html.escape(name)}</a></li>')
    parts.append('</ul></body></html>')
    (output / 'index.html').write_text('\n'.join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp/dataset_attribute_prevalence')
    parser.add_argument('--download-only', action='store_true')
    args = parser.parse_args()
    download_sources(args.output)
    if not args.download_only:
        build_report(args.output)


if __name__ == '__main__':
    main()
