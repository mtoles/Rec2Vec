"""Plot batch distance distributions and show one annotated-document batch."""

import argparse
import html
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils.build_mpst_benchmark import batch_report
from utils.synthetic_attribute_protocol import load_rows, read


def report(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    name = html.escape(read(dataset / 'report.json')['dataset'])
    batches = np.load(dataset / 'train_batches.npz')
    summary = batch_report(batches)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    definitions = [('designated_negative_distances', 'Seven selected negatives per query'),
                   ('cross_query_distances', 'Other queries’ documents'),
                   ('all_query_document_distances', 'All 128 comparisons per batch')]
    for ax, (key, title) in zip(axes, definitions):
        histogram = summary[key]
        total = sum(histogram.values())
        x = [int(value) for value in histogram]
        percentages = [100 * count / total for count in histogram.values()]
        bars = ax.bar(x, percentages, color='#326a9b')
        ax.bar_label(bars, labels=[f'{value:.1f}%' for value in percentages], fontsize=8)
        ax.set(title=title, xlabel='Condition violations', ylabel='Comparisons (%)', ylim=(0, max(percentages) * 1.2))
        ax.set_xticks(range(11))
    fig.savefig(output / 'distance_distributions.png', dpi=170)
    fig.savefig(output / 'distance_distributions.pdf')
    plt.close(fig)
    rows = load_rows(dataset, 'train')
    sources = batches['sources'][0]
    negatives = batches['negatives'][0]
    candidates = np.concatenate((sources[:, None], negatives), axis=1).ravel()
    lines = [f'<!doctype html><meta charset="utf-8"><title>{name} first batch</title>',
             '<style>body{background:white;color:black;font:15px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:7px;text-align:left;vertical-align:top}th{background:#eee;color:black}img{max-width:100%}.positive{background:#e8f3e8;color:black}</style>',
             f'<h1>{name} batch distances</h1><img src="distance_distributions.png">',
             f'<p>Other queries’ documents at distance zero: {100 * summary["cross_query_zero_distance_fraction"]:.2f}%. '
             f'Mean deviation from target negative distance: {summary["mean_absolute_deviation_per_negative"]:.3f}.</p>',
             '<h2>First training batch</h2>']
    for index, source in enumerate(sources):
        row = rows[int(source)]
        lines.append(f'<p><b>Query {index + 1}:</b> {html.escape(row["query"])}</p>')
    lines.append('<table><tr><th>Role</th><th>Document</th><th>Text excerpt</th><th>Assigned attributes</th>'
                 + ''.join(f'<th>Distance to Q{index + 1}</th>' for index in range(4)) + '</tr>')
    for position, candidate in enumerate(candidates):
        row = rows[int(candidate)]
        query, slot = divmod(position, 8)
        role = f'Q{query + 1}: ' + ('source positive' if slot == 0 else f'negative; target distance {slot}')
        excerpt = row['text'][:250].rsplit(' ', 1)[0] + '…'
        lines.append('<tr' + (' class="positive"' if slot == 0 else '') + '>'
                     + ''.join('<td>' + html.escape(value) + '</td>' for value in
                               (role, row['title'], excerpt, ', '.join(row['attributes'])))
                     + ''.join(f'<td>{int(value)}</td>' for value in batches['distances'][0, :, position]) + '</tr>')
    lines.append('</table>')
    (output / 'index.html').write_text('\n'.join(lines))
    print(output / 'index.html', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.dataset, args.output)


if __name__ == '__main__':
    main()
