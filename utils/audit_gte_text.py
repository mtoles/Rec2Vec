"""Check the existing text datasets against the pinned GTE context window."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    model = plan['model']
    tokenizer = AutoTokenizer.from_pretrained(model['snapshot'], local_files_only=True)
    reports = []
    for path_string in sorted(set(row['dataset'] for row in plan['jobs'])):
        path = Path(path_string)
        dataset = load_from_disk(str(path))
        splits = dataset['split']
        fingerprints = {}
        for name in ('state.json', 'dataset_info.json'):
            fingerprints[name] = digest(path / name)
        state = json.loads((path / 'state.json').read_text())
        for item in state['_data_files']:
            fingerprints[item['filename']] = digest(path / item['filename'])
        report = {'dataset': str(path), 'rows': len(dataset), 'splits': dict(Counter(splits)),
                  'sources': dict(Counter(dataset['negative_example_source'])),
                  'sha256': fingerprints, 'columns': {}}
        for column in ('rephrased_query', 'positive_example', 'negative_example'):
            texts = dataset[column]
            sides = {side: set() for side in set(splits)}
            for side, value in zip(splits, texts):
                sides[side].add(' '.join(value.casefold().split()))
            for left in sides:
                for right in sides:
                    if left < right and sides[left] & sides[right]:
                        raise ValueError(f'{path}: {column} overlaps {left}/{right}')
            unique = sorted(set(texts))
            lengths = []
            for start in range(0, len(unique), 256):
                batch = tokenizer(unique[start:start + 256], truncation=False, padding=False,
                                  return_attention_mask=False, return_token_type_ids=False)
                lengths.extend(map(len, batch['input_ids']))
            report['columns'][column] = {
                'unique_texts': len(unique), 'max_tokens': max(lengths),
                'over_limit': sum(length > model['max_length'] for length in lengths)}
        documents = {side: set() for side in set(splits)}
        for column in ('positive_example', 'negative_example'):
            for side, value in zip(splits, dataset[column]):
                documents[side].add(' '.join(value.casefold().split()))
        for left in documents:
            for right in documents:
                if left < right and documents[left] & documents[right]:
                    raise ValueError(f'{path}: document overlap {left}/{right}')
        reports.append(report)
        print(json.dumps({key: report[key] for key in ('dataset', 'rows', 'splits', 'columns')}), flush=True)
    output = {'plan_sha256': digest(args.plan), 'model': model, 'datasets': reports,
              'no_truncation': all(column['over_limit'] == 0
                                   for report in reports for column in report['columns'].values())}
    destination = args.plan.parent / 'token_audit.json'
    destination.write_text(json.dumps(output, indent=2) + '\n')
    if not output['no_truncation']:
        raise ValueError('GTE context overflow: choose a long-document policy before training')


if __name__ == '__main__':
    main()
