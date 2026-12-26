"""Prepare MPST for the matched graded-retrieval benchmark without training."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from utils.synthetic_attribute_protocol import digest, read, write
from utils.tagged_benchmark_data import (
    SPLITS, assign_splits, make_evaluation_families, make_queries, make_training_batches, merge_documents,
)


def histogram(values):
    counts = Counter(np.asarray(values).ravel().tolist())
    return {str(distance): counts[distance] for distance in sorted(counts)}


def batch_report(batches):
    values = batches['distances']
    own = np.arange(32)[None, :] // 8 == np.arange(4)[:, None]
    source = np.zeros((4, 32), dtype=bool)
    source[np.arange(4), np.arange(4) * 8] = True
    hard = own & ~source
    cross = values[:, ~own]
    errors = batches['assignment_error']
    return {'batches': len(values), 'padded_queries': int(batches['padding_queries']),
            'source_positive_distances': histogram(values[:, source]),
            'designated_negative_distances': histogram(values[:, hard]),
            'cross_query_distances': histogram(cross), 'all_query_document_distances': histogram(values),
            'cross_query_zero_distance_fraction': float((cross == 0).mean()),
            'mean_absolute_deviation_per_negative': float(errors.sum() / (28 * len(values))),
            'batches_with_exact_ideal_distances': int((errors == 0).sum()),
            'slot_distance_histograms': {str(slot + 1): histogram(batches['negative_distances'][:, :, slot])
                                         for slot in range(7)}}


def build(raw, token_report, output, conflict_policy, seed=42):
    if output.exists():
        raise FileExistsError(output)
    with raw.open(newline='', encoding='utf-8-sig') as handle:
        source = list(csv.DictReader(handle))
    documents = [dict(id=row['imdb_id'], title=row['title'], text=row['plot_synopsis'],
                      attributes=sorted({tag.strip() for tag in row['tags'].split(',')})) for row in source]
    vocabulary = sorted({label for row in documents for label in row['attributes']})
    documents, deduplication = merge_documents(documents, conflict_policy)
    lengths = read(token_report)['lengths']
    overlength = [row for row in documents if max(lengths[identity] for identity in row['source_ids']) > 8192]
    documents = [row for row in documents if max(lengths[identity] for identity in row['source_ids']) <= 8192]
    documents = assign_splits(documents, seed)
    rows = make_queries(documents, vocabulary, 'movie', seed + 1)
    rows = [dict(row, document=row['title'] + '\n' + row['text']) for row in rows]
    output.mkdir(parents=True)
    write(output / 'attributes.json', vocabulary)
    for split in SPLITS:
        selected = [row for row in rows if row['split'] == split]
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{split}: {len(selected)} documents and queries', flush=True)
        if split == 'train':
            batches = make_training_batches(selected, vocabulary, seed)
            np.savez(output / 'train_batches.npz', **batches)
            write(output / 'batch_report.json', batch_report(batches))
        else:
            families = make_evaluation_families(selected, vocabulary, seed)
            np.savez(output / f'{split}_families.npz', **families)
    preview = []
    for split in SPLITS:
        selected = [row for row in rows if row['split'] == split]
        negatives = np.load(output / ('train_batches.npz' if split == 'train' else f'{split}_families.npz'))
        source_index = int(negatives['sources'][0, 0]) if split == 'train' else 0
        indices = negatives['negatives'][0, 0] if split == 'train' else negatives['negatives'][0]
        distances = negatives['negative_distances'][0, 0] if split == 'train' else negatives['negative_distances'][0]
        row = selected[source_index]
        preview.append({'split': split, 'query': row['query'], 'positive_title': row['title'],
                        'positive_excerpt': row['text'][:600], 'positive_attributes': row['attributes'],
                        'negatives': [dict(title=selected[int(index)]['title'], distance=int(distance),
                                           attributes=selected[int(index)]['attributes'])
                                      for index, distance in zip(indices, distances)]})
    write(output / 'preview.json', preview)
    names = [f'{split}.jsonl' for split in SPLITS] + ['attributes.json', 'train_batches.npz',
             'validation_families.npz', 'test_families.npz', 'batch_report.json', 'preview.json']
    report = {'dataset': 'MPST', 'item_type': 'movie', 'seed': seed, 'document_count': len(rows),
              'attribute_count': len(vocabulary), 'split_counts': dict(Counter(row['split'] for row in rows)),
              'source_csv_sha256': digest(raw), 'token_report_sha256': digest(token_report),
              'deduplication': deduplication, 'excluded_overlength_unique_documents': len(overlength),
              'closed_world': True, 'negative_labels': 'Unassigned tags assumed absent; not confirmed false.',
              'query': 'One unique conjunction per document; 1–5 assigned tags and 0–5 unassigned tags, each count sampled uniformly from feasible counts.',
              'split': 'Deduplicate normalized synopsis text before seeded 60/20/20 split. No query conjunction repeats across any split.',
              'batching': 'Four source queries, 32 distinct documents; joint minimum sum absolute deviation from distances 1–7 per query; distances known for all 128 comparisons.',
              'evaluation': 'All zero-distance corpus documents relevant; fixed source + ten nonmatching documents targeting distances 1–10 for local ranking metrics.',
              'code_sha256': {name: digest(Path(__file__).parent / name) for name in
                              ('build_mpst_benchmark.py', 'tagged_benchmark_data.py')},
              'sha256': {name: digest(output / name) for name in names}}
    write(output / 'report.json', report)
    print(json.dumps({'dataset': str(output), **report['split_counts'], 'batch_report': str(output / 'batch_report.json')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--token-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conflict-policy', choices=('union', 'exclude'), required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    build(args.raw, args.token_report, args.output, args.conflict_policy, args.seed)


if __name__ == '__main__':
    main()
