"""Sample training documents while preserving the parent's complete evaluation splits."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np

from utils.build_mpst_benchmark import batch_report
from utils.synthetic_attribute_protocol import digest, load_rows, read, write


def sample_indices(size, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError('Require a training fraction strictly between zero and one')
    count = round(size * fraction)
    if count < 32:
        raise ValueError('The training subset must support 32 distinct documents per batch')
    return np.sort(np.random.default_rng(seed).choice(size, count, replace=False))


def build(parent, parent_work, output, fraction=.1, seed=42):
    if output.exists():
        raise FileExistsError(output)
    parent_report = read(parent / 'report.json')
    rows = load_rows(parent, 'train')
    indices = sample_indices(len(rows), fraction, seed)
    selected = [rows[int(index)] for index in indices]
    vocabulary = read(parent / 'attributes.json')
    producer = parent_work / 'source/utils/tagged_benchmark_data.py'
    specification = importlib.util.spec_from_file_location('parent_tagged_protocol', producer)
    protocol = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(protocol)
    batches = protocol.make_training_batches(selected, vocabulary, seed)
    output.mkdir(parents=True)
    with (output / 'train.jsonl').open('w') as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    np.savez(output / 'train_batches.npz', **batches)
    write(output / 'batch_report.json', batch_report(batches))
    write(output / 'training_subset.json', {'seed': seed, 'fraction': fraction,
                                           'parent_indices': indices.tolist(), 'source_ids': [row['id'] for row in selected]})
    unchanged = ('attributes.json', 'validation.jsonl', 'test.jsonl', 'validation_families.npz', 'test_families.npz')
    for name in unchanged:
        shutil.copy2(parent / name, output / name)
        if digest(output / name) != digest(parent / name):
            raise ValueError(f'Parent evaluation file changed: {name}')
    files = [*unchanged, 'train.jsonl', 'train_batches.npz', 'batch_report.json', 'training_subset.json']
    splits = dict(parent_report['split_counts'], train=len(selected))
    report = {'dataset': 'MPST — 10% training subset', 'item_type': 'movie', 'seed': seed,
              'parent_dataset': str(parent.resolve()), 'parent_report_sha256': digest(parent / 'report.json'),
              'parent_work': str(parent_work.resolve()), 'parent_batch_producer_sha256': digest(producer),
              'training_fraction_requested': fraction, 'training_fraction_actual': len(selected) / len(rows),
              'document_count': sum(splits.values()), 'split_counts': splits,
              'attribute_count': len(vocabulary), 'closed_world': parent_report['closed_world'],
              'design': 'Sample only parent training movies. Preserve their queries and positive labels. '
                        'Rebuild negatives using only the subset and the parent frozen batch implementation. '
                        'Keep validation/test documents, queries and evaluation families byte-identical. '
                        'Every model starts from the original pretrained encoder.',
              'code_sha256': digest(__file__), 'sha256': {name: digest(output / name) for name in files}}
    write(output / 'report.json', report)
    print(json.dumps({'dataset': str(output), 'split_counts': splits, 'training_batches': len(batches['sources'])}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--parent-work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fraction', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    build(args.parent, args.parent_work, args.output, args.fraction, args.seed)


if __name__ == '__main__':
    main()
