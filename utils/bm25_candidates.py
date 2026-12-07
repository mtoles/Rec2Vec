"""Freeze split-local top-five BM25 candidates without S/I eligibility or labels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from utils.retrain_paper import save_json

DEFAULT_COHORT = 'dataset/processed/feature-distance-dataset_gemini-2.5-flash_1000000_nolek_candidates2_humanholdout_rephrased-in-context'
DEFAULT_WORK = Path('dataset/bm25-top5-paired')
DEFAULT_BASE = 'dataset/processed/feature-distance-bm25-top5-paired_gemini-2.5-flash'
PROTOCOL = 'bm25-one-pair-v2'
SPLITS = ('train', 'validation', 'test')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16)


def selected_candidates(group, seed=42):
    candidates = [c['product_id'] for c in group['candidates']]
    if len(candidates) != 5 or len(set(candidates)) != 5:
        raise ValueError('Expected five distinct BM25 candidates')
    rng = random.Random(stable_seed(seed, group['group_id'], 'gold-baseline'))
    return tuple(rng.sample(candidates, 2))


def write_jsonl(path, rows):
    with Path(path).open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


class BM25:
    """Okapi BM25, positive Robertson IDF, lowercase Unicode word tokens."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.vectorizer = CountVectorizer(token_pattern=r'(?u)\b\w+\b', dtype=np.float32)
        counts = self.vectorizer.fit_transform(documents).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log1p((counts.shape[0] - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        counts.data = (idf[counts.indices] * counts.data * (k1 + 1)
                       / (counts.data + norm[rows])).astype(np.float32)
        self.weights = counts.tocsc()

    def scores(self, query):
        tokens = self.vectorizer.transform([query])
        return (self.weights @ tokens.T).toarray().ravel()

    def ranked(self, query, eligible, excluded=()):
        scores = self.scores(query)
        ids = np.flatnonzero(eligible)
        if excluded:
            ids = ids[~np.isin(ids, list(excluded))]
        positive = ids[scores[ids] > 0]
        order = np.lexsort((positive, -scores[positive]))
        ranked = np.concatenate((positive[order], ids[scores[ids] == 0]))
        for i in ranked:
            yield int(i), float(scores[i])


def load_esci(n_rows):
    from datasets import Dataset, concatenate_datasets, config
    roots = list((Path(config.HF_DATASETS_CACHE) / 'tasksource___esci').glob('*/0.0.0/*/esci-train-00000-of-*.arrow'))
    if len(roots) != 1:
        raise ValueError(f'Expected one cached ESCI revision, found {roots}')
    paths = sorted(roots[0].parent.glob('esci-train-*.arrow'))
    data = concatenate_datasets([Dataset.from_file(str(path)) for path in paths])
    data = data.select(range(min(n_rows, len(data))))
    frame = data.select_columns(['query', 'query_id', 'product_id', 'product_title',
                                 'product_text', 'product_locale']).to_pandas()
    return frame[frame.product_locale.eq('us')], [str(path) for path in paths]


def catalog_components(frame):
    """Unite every product ID with all its text versions and identical-text aliases."""
    parent, text_owner, products = {}, {}, {}

    def root(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    for row in frame[['product_id', 'product_title', 'product_text']].itertuples(index=False):
        pid, title, text = row
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'Empty product document: {pid}')
        parent.setdefault(pid, pid)
        products.setdefault(pid, {'product_id': pid, 'product_title': title, 'product_text': text})
        owner = text_owner.setdefault(text, pid)
        a, b = root(pid), root(owner)
        if a != b:
            parent[max(a, b)] = min(a, b)
    roots = {pid: root(pid) for pid in parent}
    documents = {text: roots[pid] for text, pid in text_owner.items()}
    return products, roots, documents


_SEARCH = None


def select_candidates(row):
    from langdetect import detect
    index, sides, catalog, canonical, roots, index_of, products, english = _SEARCH
    query, positive_id = row['original_query'], row['positive_id']
    excluded = {roots[positive_id]}
    ranked = index.ranked(query, sides == row['split'], {index_of[pid] for pid in excluded})
    chosen = []
    for i, score in ranked:
        if i not in english:
            text = catalog[i]['product_text']
            english[i] = any(c.isalpha() for c in text) and detect(text) == 'en'
        if english[i]:
            chosen.append({'product_id': canonical[i], 'score': score})
            if len(chosen) == 5:
                break
    if len(chosen) != 5:
        raise ValueError(f'Fewer than five eligible English documents for {query}')
    positive = dict(products[positive_id], product_text=row['positive_example'])
    group_id = hashlib.sha256(json.dumps([row['split'], query, positive_id]).encode()).hexdigest()[:20]
    return {'group_id': group_id, 'split': row['split'], 'original_query': query,
            'item': row['item'], 'positive_product': positive,
            'positive_component': roots[positive_id],
            'excluded_positive_components': sorted(excluded), 'candidates': chosen}


def prepare(work, cohort_path=DEFAULT_COHORT, n_rows=1000000, seed=42, workers=16):
    from datasets import load_from_disk
    from langdetect import DetectorFactory
    from utils.leakage_split import assign_side
    from utils.text_holdout import HUMAN_SOURCE, human_targets

    work = Path(work)
    if (work / 'candidates.jsonl').exists():
        raise FileExistsError(f'Candidate manifest already exists: {work}; use a new directory')
    work.mkdir(parents=True, exist_ok=True)
    print('Loading ESCI and fixed positive cohort', flush=True)
    frame, source_files = load_esci(n_rows)
    products, roots, documents = catalog_components(frame)
    cohort = load_from_disk(str(cohort_path))
    cols = ['split', 'original_query', 'positive_id', 'positive_example', 'item']
    groups = {}
    for row in cohort.select_columns(cols):
        key = (row['split'], row['original_query'], row['positive_id'])
        if key in groups and groups[key]['positive_example'] != row['positive_example']:
            raise ValueError(f'Inconsistent positive text in cohort: {key}')
        groups.setdefault(key, row)
    humans = load_from_disk(str(HUMAN_SOURCE))
    human_ids, human_docs = human_targets(humans)
    human_components = {roots[pid] for pid in human_ids if pid in roots}
    human_components.update(documents[doc] for doc in human_docs if doc in documents)
    component_sides = defaultdict(set)
    query_sides = defaultdict(set)
    for row in groups.values():
        component_sides[roots[row['positive_id']]].add(row['split'])
        query_sides[row['original_query'].strip().casefold()].add(row['split'])
    priority = {s: i for i, s in enumerate(SPLITS)}
    assignment = {component: ('test' if component in human_components else
                              min(sides, key=priority.__getitem__))
                  for component, sides in component_sides.items()}
    for component in set(roots.values()):
        if component not in assignment:
            assignment[component] = ('test' if component in human_components
                                     else assign_side(component, seed, 0.1, 0.1))
    retained, dropped = [], Counter()
    for key, row in sorted(groups.items()):
        component = roots[row['positive_id']]
        if row['split'] != assignment[component]:
            dropped['positive_alias_split_conflict_or_human_holdout'] += 1
        elif row['split'] != min(query_sides[row['original_query'].strip().casefold()], key=priority.__getitem__):
            dropped['query_case_alias_split_conflict'] += 1
        else:
            retained.append(row)
    # Keep the same selected positive descriptions for prompt construction.
    canonical = sorted(set(roots.values()))
    index_of = {pid: i for i, pid in enumerate(canonical)}
    catalog = [dict(products[pid], split=assignment[pid]) for pid in canonical]
    print(f'Indexing {len(catalog):,} canonical catalog documents; {len(retained):,} positive groups', flush=True)
    index = BM25([row['product_text'] for row in catalog])
    sides = np.array([row['split'] for row in catalog])
    DetectorFactory.seed = seed
    global _SEARCH
    _SEARCH = (index, sides, catalog, canonical, roots, index_of, products, {})
    candidates = []
    with Pool(workers) as pool:
        for candidate in pool.imap(select_candidates, retained, chunksize=16):
            candidates.append(candidate)
            if len(candidates) % 1000 == 0:
                print(f'BM25 groups {len(candidates):,}/{len(retained):,}', flush=True)
    write_jsonl(work / 'catalog.jsonl', catalog)
    write_jsonl(work / 'candidates.jsonl', candidates)
    report = {'seed': seed, 'top_k': 5, 'retrieval_query': 'original ESCI query',
              'cohort': str(cohort_path), 'cohort_fingerprint': cohort._fingerprint,
              'human_fingerprint': humans._fingerprint, 'source_files': source_files,
              'source_rows_limit': n_rows, 'us_rows': len(frame), 'product_ids': len(products),
              'canonical_documents': len(catalog), 'catalog_split_counts': dict(Counter(sides)),
              'input_groups': len(groups), 'groups': len(candidates),
              'groups_by_split': dict(Counter(r['split'] for r in candidates)),
              'candidate_pairs': len(candidates) * 5, 'generation_pairs': len(candidates),
              'protocol': PROTOCOL, 'dropped_groups': dict(dropped),
              'zero_score_candidates': sum(c['score'] == 0 for g in candidates for c in g['candidates']),
              'groups_with_zero_score_candidates': sum(any(c['score'] == 0 for c in g['candidates']) for g in candidates),
              'bm25': {'k1': 1.5, 'b': 0.75, 'idf': 'log(1+(N-df+0.5)/(df+0.5))',
                       'tokenization': 'lowercase Unicode words, including one-character words; no stemming or stop list',
                       'statistics': 'whole canonical US catalog', 'tie_break': 'canonical product ID'},
              'eligibility': 'Same split; English; exclude only chosen positive component; zero-score ties use product ID',
              'split_rule': 'Pin positive components to existing splits, reserve human products in test; hash remaining components 80/10/10',
              'cohort_note': 'Existing positive cohort retained; its historical S/I eligibility is not reapplied. No relevance labels used for retrieval.',
              'catalog_sha256': digest(work / 'catalog.jsonl'),
              'candidates_sha256': digest(work / 'candidates.jsonl')}
    save_json(work / 'candidate_report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--cohort', default=DEFAULT_COHORT)
    parser.add_argument('--source-rows', type=int, default=1000000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    prepare(args.work, args.cohort, args.source_rows, args.seed, args.workers)


if __name__ == '__main__':
    main()
