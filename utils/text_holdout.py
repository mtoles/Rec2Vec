"""Keep annotated text products out of training and validation in every role."""

from collections import Counter
from pathlib import Path

from utils.esci_candidates import filter_processed_dataset, pair_key

HUMAN_SOURCE = Path('dataset/processed/feature-distance-dataset_gemini-2.5-flash_1000000_nolek_human-combined')


def human_targets(humans):
    return set(humans['positive_id']), set(humans['positive_example'])


def verify_text_holdout(dataset, humans):
    ids, documents = human_targets(humans)
    human_queries = {q.strip().casefold() for q in humans['human_query'] if q.strip()}
    columns = ['split', 'positive_id', 'negative_id', 'positive_example', 'negative_example',
               'nl_query', 'rephrased_query']
    for row in dataset.select_columns(columns):
        if row['split'] == 'test':
            continue
        if ({row['positive_id'], row['negative_id']} & ids
                or {row['positive_example'], row['negative_example']} & documents):
            raise ValueError(f"Human text product in {row['split']}: {row['positive_id']}/{row['negative_id']}")
        if {row[c].strip().casefold() for c in ('nl_query', 'rephrased_query')} & human_queries:
            raise ValueError(f"Human text query in {row['split']}")


def reserve_human_products(dataset, humans):
    ids, documents = human_targets(humans)
    columns = ['split', 'original_query', 'nl_query', 'positive_id', 'negative_id',
               'positive_example', 'negative_example']
    rows = dataset.select_columns(columns).to_list()
    excluded = {pair_key(row) for row in rows if row['split'] != 'test' and (
        {row['positive_id'], row['negative_id']} & ids
        or {row['positive_example'], row['negative_example']} & documents)}
    kept = dataset.select([i for i, row in enumerate(rows) if pair_key(row) not in excluded])
    result, candidates = filter_processed_dataset(kept)
    verify_text_holdout(result, humans)
    report = {'human_fingerprint': humans._fingerprint, 'reserved_products': len(ids),
              'reserved_documents': len(documents), 'input_rows': len(dataset),
              'output_rows': len(result), 'excluded_query_pairs': len(excluded),
              'input_rows_by_split': dict(Counter(dataset['split'])),
              'output_rows_by_split': dict(Counter(result['split'])),
              'candidate_filter': candidates,
              'rule': 'Remove non-test query pairs touching human targets in any role, then require two S/I candidates.'}
    return result, report
