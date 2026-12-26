"""Shared preparation of full-text, annotated-document retrieval datasets."""

from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from utils.build_mpst_benchmark import batch_report
from utils.synthetic_attribute_protocol import digest, write
from utils.tagged_benchmark_data import (
    SPLITS, make_evaluation_families, make_queries, make_training_batches, merge_documents,
)


def grouped_splits(documents, seed):
    parents = list(range(len(documents)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for index, document in enumerate(documents):
        for group in document['split_groups']:
            if group in owners:
                parents[root(index)] = root(owners[group])
            owners[group] = index
    groups = {}
    for index, document in enumerate(documents):
        identity = root(index)
        if identity not in groups:
            groups[identity] = []
        groups[identity].append(document)
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    cumulative = np.r_[0, np.cumsum([len(group) for group in shuffled])]
    boundaries = [0, int(np.abs(cumulative - .6 * len(documents)).argmin()),
                  int(np.abs(cumulative - .8 * len(documents)).argmin()), len(shuffled)]
    result = [dict(document, split=split) for split, start, end in zip(SPLITS, boundaries, boundaries[1:])
              for group in shuffled[start:end] for document in group]
    ownership = {}
    for row in result:
        for group in row['split_groups']:
            if group in ownership and ownership[group] != row['split']:
                raise ValueError('A source entity crosses dataset splits')
            ownership[group] = row['split']
    return result


def prepare(documents, output, tokenizer, dataset_name, item_type, provenance, closed_world,
            conflict_policy='union', split_local_values=False, seed=42, attribute_vocabulary=None):
    if output.exists():
        raise FileExistsError(output)
    empty = [row for row in documents if not row['attributes']]
    documents = [row for row in documents if row['attributes']]
    source_groups = {row['id']: row['split_group'] for row in documents}
    documents, duplicates = merge_documents(documents, conflict_policy)
    for row in documents:
        row['split_groups'] = sorted({source_groups[identity] for identity in row['source_ids']})
        row['document'] = row['text']
    lengths = []
    for start in range(0, len(documents), 16):
        encoded = tokenizer([row['document'] for row in documents[start:start + 16]],
                            truncation=False, add_special_tokens=True)['input_ids']
        lengths.extend(map(len, encoded))
    for row, length in zip(documents, lengths):
        row['token_count'] = length
    overlength = [row for row in documents if row['token_count'] > 8192]
    documents = [row for row in documents if row['token_count'] <= 8192]
    rows = grouped_splits(documents, seed)
    counts = Counter(row['split'] for row in rows)
    output.mkdir(parents=True)
    inventory = {'dataset': dataset_name, 'item_type': item_type, 'seed': seed,
                 'closed_world': closed_world, 'source': provenance, 'deduplication': duplicates,
                 'excluded_without_positive_attributes': len(empty), 'excluded_overlength': len(overlength),
                 'excluded_overlength_ids': [row['source_ids'] for row in overlength],
                 'retained_documents': len(rows), 'split_counts': dict(counts),
                 'token_percentiles_before_filter': np.percentile(lengths, [0, 50, 90, 100]).tolist(),
                 'split_local_value_vocabulary': split_local_values,
                 'model_input': 'Original full document text; annotations are not appended; no truncation.',
                 'split': 'Seeded 60/20/20 at source-entity cluster boundaries after exact-text deduplication.'}
    if counts['train'] < 32 or counts['validation'] < 11 or counts['test'] < 11:
        write(output / 'unavailable.json', dict(inventory, reason='Too few retained documents for 32-document training batches and 11-document evaluation lists.'))
        print(json.dumps({'dataset': dataset_name, 'status': 'too_few_documents', 'splits': dict(counts)}), flush=True)
        return inventory
    vocabulary = (sorted({label for row in rows for label in row['attributes']})
                  if attribute_vocabulary is None else sorted(attribute_vocabulary))
    split_vocabularies = {split: sorted({label for row in rows if row['split'] == split for label in row['attributes']})
                          for split in SPLITS}
    rows = make_queries(rows, vocabulary, item_type, seed + 1,
                        query_vocabulary_by_split=split_vocabularies if split_local_values else None)
    write(output / 'attributes.json', vocabulary)
    write(output / 'split_query_vocabularies.json', split_vocabularies)
    preview = []
    for split in SPLITS:
        selected = [row for row in rows if row['split'] == split]
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        if split == 'train':
            batches = make_training_batches(selected, vocabulary, seed)
            np.savez(output / 'train_batches.npz', **batches)
            write(output / 'batch_report.json', batch_report(batches))
            indices = batches['negatives'][0, 0]
            source_index = int(batches['sources'][0, 0])
            distances = batches['negative_distances'][0, 0]
        else:
            family = make_evaluation_families(selected, vocabulary, seed)
            np.savez(output / f'{split}_families.npz', **family)
            indices, source_index, distances = family['negatives'][0], 0, family['negative_distances'][0]
        source = selected[source_index]
        preview.append({'split': split, 'query': source['query'], 'positive_title': source['title'],
                        'positive_attributes': source['attributes'], 'positive_excerpt': source['text'][:400],
                        'negatives': [dict(title=selected[int(index)]['title'], distance=int(distance),
                                           attributes=selected[int(index)]['attributes'])
                                      for index, distance in zip(indices, distances)]})
    write(output / 'preview.json', preview)
    files = [f'{split}.jsonl' for split in SPLITS] + ['attributes.json', 'split_query_vocabularies.json',
             'train_batches.npz', 'validation_families.npz', 'test_families.npz', 'batch_report.json', 'preview.json']
    inventory.update(attribute_count=len(vocabulary), document_count=len(rows),
                     source_ids_disjoint_across_splits=True, query_conjunctions_unique=True,
                     code_sha256={name: digest(Path(__file__).parent / name) for name in
                                   ('prepare_tagged_dataset.py', 'tagged_benchmark_data.py')},
                     sha256={name: digest(output / name) for name in files})
    write(output / 'report.json', inventory)
    print(json.dumps({'dataset': dataset_name, 'status': 'ready', 'splits': dict(counts), 'attributes': len(vocabulary)}), flush=True)
    return inventory
