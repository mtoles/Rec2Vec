"""Retain one GOLD image pair per positive and jointly build its distinct-category-matched baseline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from baseline_hard_negs import build
from utils.image_split import garment_id, verify_image_splits
from utils.retrain_baseline_v3 import digest
from utils.retrain_paper import save_json, verify_dataset

SOURCE = 'dataset/processed/deepfashion-inshop-image-triplets_hf_20000_disjoint_rephrased-in-context'
DEFAULT_BASE = 'dataset/processed/deepfashion-inshop-image-triplets_hf_20000_disjoint_paired'
PROTOCOL = 'image-paired-v1'


def verify_pairs(gold, baseline, hashes):
    verify_image_splits(gold)
    verify_image_splits(baseline)
    if gold.column_names != baseline.column_names or len(gold) != len(baseline):
        raise ValueError('Image GOLD/baseline rows or schema differ')
    hard, easy, owners = Counter(), Counter(), {}
    for original, control in zip(gold, baseline):
        key = original['positive_product_id']
        is_easy = original['negative_example_source'] == 'random'
        (easy if is_easy else hard)[key] += 1
        for row in (original, control):
            for name in ('positive_example', 'negative_example'):
                identity = hashes[row[name]]
                if owners.setdefault(identity, row['split']) != row['split']:
                    raise ValueError('Image content overlaps splits')
            if not is_easy:
                if row['positive_category'] != row['negative_category']:
                    raise ValueError('Hard image negatives must share the positive category')
                if garment_id(row['positive_product_id']) == garment_id(row['negative_product_id']):
                    raise ValueError('A hard negative is a positive garment view/colorway')
                if hashes[row['positive_example']] == hashes[row['negative_example']]:
                    raise ValueError('A hard negative duplicates the positive image')
        if is_easy or original['split'] != 'train':
            if original != control:
                raise ValueError('Shared image easy or evaluation rows changed')
        else:
            if garment_id(original['negative_product_id']) == garment_id(control['negative_product_id']):
                raise ValueError('GOLD and baseline negatives use the same garment')
            if hashes[original['negative_example']] == hashes[control['negative_example']]:
                raise ValueError('GOLD and baseline negatives duplicate image content')
            for name in ('split', 'nl_query', 'rephrased_query', 'positive_example', 'positive_product_id'):
                if original[name] != control[name]:
                    raise ValueError(f'Image paired data changed {name}')
    if not hard or hard != easy or set(hard.values()) != {1}:
        raise ValueError('Expected exactly one hard and one easy image row per positive')
    return {'positives': len(hard), 'rows': len(gold), 'rows_by_split': dict(Counter(gold['split']))}


def build_datasets(source=SOURCE, base=DEFAULT_BASE, seed=42):
    from datasets import load_from_disk
    source = Path(source)
    gold_path = Path(str(base) + '_rephrased-in-context')
    baseline_path = Path(str(gold_path) + '_baseline-rephrased')
    if gold_path.exists() or baseline_path.exists():
        raise FileExistsError('Use a fresh paired-image dataset base')
    gold = load_from_disk(str(source))
    hashes = json.loads((source / 'image_hashes.json').read_text())
    baseline, baseline_report, records = build(gold, 'multimodal', 'rephrased', seed,
                                              version='paired', image_hashes=hashes)
    counts = verify_pairs(gold, baseline, hashes)
    report = dict(protocol=PROTOCOL, source=str(source), source_fingerprint=gold._fingerprint,
                  source_states={name: digest(source / name) for name in ('state.json', 'dataset_info.json', 'image_hashes.json')},
                  seed=seed, **counts, training_pairs=len(records), original_negative_eligible=False,
                  gold_preserved=True, shared_evaluation=True, hard_negatives_per_positive=1,
                  sampling='Two distinct same-category random images, excluding positive and GOLD garment/pixel identities')
    def save(dataset, path):
        dataset.save_to_disk(str(path))
        save_json(path / 'image_hashes.json', hashes)
        save_json(path / 'paired_image_report.json', report)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(save, dataset, path) for dataset, path in ((gold, gold_path), (baseline, baseline_path))]
        for task in tasks:
            task.result()
    baseline_report.update(protocol=PROTOCOL, input=str(gold_path), output=str(baseline_path))
    save_json(baseline_path / 'baseline_report.json', baseline_report)
    with (baseline_path / 'baseline_rows.jsonl').open('w') as handle:
        for row in records.values():
            handle.write(json.dumps(row) + '\n')
    verify_dataset(baseline_path, 'baseline_report.json', gold_path)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=SOURCE)
    parser.add_argument('--base', default=DEFAULT_BASE)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    build_datasets(args.source, args.base, args.seed)


if __name__ == '__main__':
    main()
