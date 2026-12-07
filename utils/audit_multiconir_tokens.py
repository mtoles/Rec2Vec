"""Measure MultiConIR token lengths and hard negatives hidden by truncation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer


def audit(dataset, model, limit):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer.model_max_length = 10 ** 9
    families = load_from_disk(str(dataset / 'families')).to_list()
    summary = {}
    for split in ('train', 'validation', 'test'):
        selected = [row for row in families if row['split'] == split]
        queries = tokenizer([row['rephrased_query'] for row in selected], truncation=False)['input_ids']
        texts = [text for row in selected for text in [row['positive_example'], *row['hard_negatives']]]
        documents = tokenizer(texts, truncation=False)['input_ids']
        hidden = []
        for index, family in enumerate(selected):
            positive = documents[index * 11]
            for distance in range(1, 11):
                negative = documents[index * 11 + distance]
                if positive[:limit - 1] == negative[:limit - 1]:
                    hidden.append({'family_id': family['family_id'], 'distance': distance})
        summary[split] = {
            'families': len(selected), 'documents': len(documents),
            'max_query_tokens': max(map(len, queries)), 'max_document_tokens': max(map(len, documents)),
            'queries_over_limit': sum(len(ids) > limit for ids in queries),
            'documents_over_limit': sum(len(ids) > limit for ids in documents),
            'document_length_buckets': dict(Counter(((len(ids) - 1) // limit + 1) * limit for ids in documents)),
            'positive_negative_pairs_identical_after_truncation': len(hidden),
            'hidden_pairs': hidden,
        }
    return {'model': model, 'limit': limit, 'splits': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--model', default='sentence-transformers/all-mpnet-base-v2')
    parser.add_argument('--limit', type=int, default=512)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.dataset, args.model, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({side: {key: value for key, value in record.items() if key != 'hidden_pairs'}
                      for side, record in report['splits'].items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
