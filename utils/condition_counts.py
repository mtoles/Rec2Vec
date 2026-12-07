"""Recover stated condition counts from stored feature lists and BM25 generation records."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[1]
FEATURE_KEYS = ('selected_pos_features', 'selected_common_features',
                'selected_neg_features', 'selected_neither_features')


def stated_counts(row):
    return (len(row[FEATURE_KEYS[0]]) + len(row[FEATURE_KEYS[1]]),
            len(row[FEATURE_KEYS[2]]) + len(row[FEATURE_KEYS[3]]))


@lru_cache(maxsize=2)
def bm25_recorded_counts(journal, expected_sha256):
    counts = {}
    digest = hashlib.sha256()
    with Path(journal).open('rb') as handle:
        for line in handle:
            digest.update(line)
            group = json.loads(line)
            if any(pair['status'] != 'ok' for pair in group['pairs']):
                continue
            for pair in group['pairs']:
                key = pair['rephrased_query'], pair['nl_query']
                value = stated_counts(pair)
                if key in counts and counts[key] != value:
                    raise ValueError(f'Ambiguous BM25 feature counts for {key!r}')
                counts[key] = value
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f'BM25 generation records changed: {journal}')
    return counts


def original_condition_counts(dataset_path, wanted_queries):
    """Match every requested query to its recorded required/excluded feature counts."""
    dataset_path = Path(dataset_path)
    dataset = load_from_disk(str(dataset_path))
    have_lists = all(key in dataset.column_names for key in FEATURE_KEYS)
    columns = ['rephrased_query', 'nl_query'] + (list(FEATURE_KEYS) if have_lists else [])
    recorded = None
    if not have_lists:
        report = json.loads((dataset_path / 'bm25_report.json').read_text())
        journal = ROOT / Path(report['candidate_manifest']).parent / 'generated.jsonl'
        recorded = bm25_recorded_counts(str(journal), report['generated_sha256'])
    selected = {}
    for row in dataset.select_columns(columns):
        query = row['rephrased_query']
        if query not in wanted_queries:
            continue
        value = stated_counts(row) if have_lists else recorded[query, row['nl_query']]
        if query in selected and selected[query] != value:
            raise ValueError(f'Ambiguous original conditions for {query!r}')
        selected[query] = value
    if set(selected) != wanted_queries:
        raise ValueError(f'{dataset_path}: {len(wanted_queries - selected.keys())} queries unmatched')
    return selected
