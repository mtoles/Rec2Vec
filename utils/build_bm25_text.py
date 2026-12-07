"""Build paired GOLD/baseline datasets using one sampled top-five negative per positive.

Prepare candidates with utils.bm25_candidates first. --generate makes paid API calls;
--reuse-generated-from selects the required pairs from an existing generation journal.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from multiprocessing import Pool
from pathlib import Path
import random

from utils.bm25_candidates import (DEFAULT_BASE, DEFAULT_WORK, PROTOCOL, SPLITS, digest,
                                   read_jsonl, selected_candidates, stable_seed, write_jsonl)
from utils.retrain_paper import save_json, verify_dataset


def generate_group(task):
    from preprocess_text import get_common_and_differentiating_features, generate_example
    from rephrase_dataset import rephrase_query
    from utils.retry import get_cost_summary, reset_cost_tracking

    group, negative, baseline_id, model, examples, seed = task
    random.seed(stable_seed(seed, group['group_id'], negative['product_id']))
    reset_cost_tracking()
    features = get_common_and_differentiating_features(group['positive_product'], negative, model)
    pair = {'negative_id': negative['product_id'], 'feature_cost': get_cost_summary(),
            'rephrase_cost': {'total_api_calls': 0, 'total_tokens_used': 0, 'total_cost': 0.0}}
    if any(f is None for f in features) or not (features[1] or features[2]):
        pair['status'] = 'feature_generation_failed'
    else:
        query = generate_example(group['item'], *features, max_distance=10)
        reset_cost_tracking()
        rephrased = rephrase_query(query['nl_query'], group['positive_product']['product_text'], model, examples)
        pair['rephrase_cost'] = get_cost_summary()
        if rephrased is None or not rephrased.strip():
            pair['status'] = 'rephrasing_failed'
        else:
            pair.update(status='ok', **query, rephrased_query=rephrased)
    return {'group_id': group['group_id'], 'baseline_negative_id': baseline_id, 'pairs': [pair]}


def generation_config(work, model, seed):
    return {'protocol': PROTOCOL, 'model': model, 'seed': seed, 'thinking_budget': 0, 'temperature': 1.0,
            'candidates_sha256': digest(work / 'candidates.jsonl'),
            'catalog_sha256': digest(work / 'catalog.jsonl'),
            'style_examples_sha256': digest('human_study/in_context_examples_text.json'),
            'source_hashes': {p: digest(p) for p in ('preprocess_text.py', 'rephrase_dataset.py',
                             'utils/query_render.py', 'utils/retry.py', 'utils/build_bm25_text.py',
                             'utils/bm25_candidates.py')}}


def generate(work, groups, catalog, model, workers, seed, limit):
    from rephrase_dataset import load_examples
    from utils.retry import GEMINI_THINKING_BUDGET, GEMINI_TEMPERATURE

    if GEMINI_THINKING_BUDGET != 0 or GEMINI_TEMPERATURE != 1.0:
        raise ValueError('The matched protocol requires thinking=0, temperature=1.0')
    config = generation_config(work, model, seed)
    manifest = work / 'generation_config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('Generation config changed; use a new candidate directory')
    save_json(manifest, config)
    journal = work / 'generated.jsonl'
    completed = read_jsonl(journal) if journal.exists() else []
    done = {r['group_id'] for r in completed}
    if len(done) != len(completed):
        raise ValueError('Duplicate generation journal entries')
    pending = [g for g in groups if g['group_id'] not in done]
    if limit:
        pending = pending[:limit]
    examples = load_examples('human_study/in_context_examples_text.json')
    tasks = []
    for group in pending:
        gold_id, baseline_id = selected_candidates(group, seed)
        negative = {k: catalog[gold_id][k] for k in ('product_id', 'product_title', 'product_text')}
        tasks.append((group, negative, baseline_id, model, examples, seed))
    print(f'Generating {len(pending):,} pairs; {len(done):,} already recorded', flush=True)
    with journal.open('a') as handle, Pool(workers) as pool:
        for result in pool.imap_unordered(generate_group, tasks, chunksize=1):
            handle.write(json.dumps(result, ensure_ascii=False) + '\n')
            handle.flush()
            completed.append(result)
            if len(completed) % 100 == 0:
                progress = {'completed_groups': len(completed), 'total_groups': len(groups), **cost_totals(completed)}
                save_json(work / 'generation_progress.json', progress)
                print(json.dumps(progress), flush=True)
    save_json(work / 'generation_progress.json', {'completed_groups': len(completed),
              'total_groups': len(groups), **cost_totals(completed)})


def reuse_generated(work, source, groups, model, seed):
    config = generation_config(work, model, seed)
    original = json.loads((source / 'generation_config.json').read_text())
    for key in ('model', 'seed', 'thinking_budget', 'temperature', 'candidates_sha256',
                'catalog_sha256', 'style_examples_sha256'):
        if original[key] != config[key]:
            raise ValueError(f'Cached generation differs in {key}')
    for name in ('preprocess_text.py', 'rephrase_dataset.py', 'utils/query_render.py', 'utils/retry.py'):
        if original['source_hashes'][name] != config['source_hashes'][name]:
            raise ValueError(f'Cached query generation code differs: {name}')
    if (work / 'generated.jsonl').exists():
        raise FileExistsError('Generation journal already exists')
    previous = read_jsonl(source / 'generated.jsonl')
    by_id = {r['group_id']: r for r in previous}
    if len(by_id) != len(previous) or set(by_id) != {g['group_id'] for g in groups}:
        raise ValueError('Cached journal must contain each candidate group exactly once')
    records = []
    for group in groups:
        gold_id, baseline_id = selected_candidates(group, seed)
        pairs = [p for p in by_id[group['group_id']]['pairs'] if p['negative_id'] == gold_id]
        if len(pairs) != 1:
            raise ValueError(f'Missing or duplicate cached pair for {group["group_id"]}: {gold_id}')
        records.append({'group_id': group['group_id'], 'baseline_negative_id': baseline_id, 'pairs': pairs})
    write_jsonl(work / 'generated.jsonl', records)
    save_json(work / 'generation_config.json', config)
    save_json(work / 'generation_reuse.json', {'source': str(source), 'selected_pairs': len(records),
              'source_generated_sha256': digest(source / 'generated.jsonl'), 'new_api_calls': 0,
              'selection': 'Sample before inspecting cached generation success; never replace failed selections'})
    print(f'Reused {len(records):,} selected pairs; no new API calls', flush=True)


def cost_totals(records):
    costs = [p[k] for r in records for p in r['pairs'] for k in ('feature_cost', 'rephrase_cost')]
    return {k: sum(c[k] for c in costs) for k in ('total_api_calls', 'total_tokens_used', 'total_cost')}


def build_rows(groups, catalog, results, seed=42, human_queries=()):
    by_id = {r['group_id']: r for r in results}
    if len(by_id) != len(results) or set(by_id) != {g['group_id'] for g in groups}:
        raise ValueError('Generation journal must contain each candidate group exactly once')
    kept, dropped = [], Counter()
    for group in groups:
        result = by_id[group['group_id']]
        gold_id, baseline_id = selected_candidates(group, seed)
        if (len(result['pairs']) != 1 or result['pairs'][0]['negative_id'] != gold_id
                or result['baseline_negative_id'] != baseline_id):
            raise ValueError(f'Expected exactly one preselected GOLD pair and its distinct baseline: {group["group_id"]}')
        pair = result['pairs'][0]
        texts = [group['positive_product']['product_text'], catalog[gold_id]['product_text'],
                 catalog[baseline_id]['product_text']]
        if len(set(texts)) != 3:
            raise ValueError('GOLD, baseline and positive must be different documents')
        if pair['status'] != 'ok':
            dropped['selected_pair_generation_failed'] += 1
        elif group['split'] != 'test' and any(pair[k].strip().casefold() in human_queries
                                            for k in ('nl_query', 'rephrased_query')):
            dropped['human_query_overlap'] += 1
        else:
            kept.append(group)
    positives = defaultdict(set)
    for group in kept:
        pair = by_id[group['group_id']]['pairs'][0]
        positives[group['split'], pair['rephrased_query']].add(group['positive_product']['product_text'])
    valid = []
    for group in kept:
        pair = by_id[group['group_id']]['pairs'][0]
        documents = {catalog[c['product_id']]['product_text'] for c in group['candidates']}
        if documents & positives[group['split'], pair['rephrased_query']]:
            dropped['candidate_is_positive_for_colliding_generated_query'] += 1
        else:
            valid.append(group)
    components = {pid: pid for pid in catalog}
    components.update({g['positive_product']['product_id']: g['positive_component'] for g in valid})
    pools = defaultdict(dict)
    for group in valid:
        positive = group['positive_product']
        pools[group['split']][positive['product_id']] = positive['product_text']
        for candidate in group['candidates']:
            pools[group['split']][candidate['product_id']] = catalog[candidate['product_id']]['product_text']
    pool_ids = {s: sorted(pool) for s, pool in pools.items()}
    gold, baseline, replacements = [], [], []
    for group in valid:
        gold_id, baseline_id = selected_candidates(group, seed)
        pair = by_id[group['group_id']]['pairs'][0]
        pid = group['positive_product']['product_id']
        pos_text = group['positive_product']['product_text']
        candidate_ids = [c['product_id'] for c in group['candidates']]
        banned_text = {pos_text} | {catalog[n]['product_text'] for n in candidate_ids}
        banned_text |= positives[group['split'], pair['rephrased_query']]
        banned_components = {group['positive_component'], *candidate_ids}
        if not any(components[item] not in banned_components and text not in banned_text
                   for item, text in pools[group['split']].items()):
            raise ValueError(f'No eligible easy negative in {group["split"]}')
        rng = random.Random(stable_seed(seed, group['group_id'], gold_id, 'easy'))
        easy_id = rng.choice(pool_ids[group['split']])
        while pools[group['split']][easy_id] in banned_text or components[easy_id] in banned_components:
            easy_id = rng.choice(pool_ids[group['split']])
        shared = {'group_id': group['group_id'], 'original_query': group['original_query'],
                  'nl_query': pair['nl_query'], 'rephrased_query': pair['rephrased_query'], 'item': pair['item'],
                  'positive_example': pos_text, 'positive_id': pid, 'split': group['split']}
        hard = dict(shared, negative_id=gold_id, negative_example=catalog[gold_id]['product_text'],
                    negative_example_source='bm25', query_distance=float(pair['query_distance']))
        easy = dict(shared, negative_id=easy_id, negative_example=pools[group['split']][easy_id],
                    negative_example_source='random', query_distance=None)
        control = hard
        if group['split'] == 'train':
            control = dict(shared, negative_id=baseline_id, negative_example=catalog[baseline_id]['product_text'],
                           negative_example_source='baseline', query_distance=None)
            replacements.append({'row': len(gold), 'group_id': group['group_id'],
                                 'construction_negative_id': gold_id,
                                 'selected_negative_id': baseline_id, 'candidate_count': 4})
        gold.extend([hard, easy])
        baseline.extend([control, easy])
    if not gold or set(r['split'] for r in gold) != set(SPLITS):
        raise ValueError('Expected nonempty train, validation, and test data')
    verify_rows(gold)
    verify_rows(baseline)
    report = {'protocol': PROTOCOL, 'candidate_groups': len(groups), 'retained_groups': len(valid),
              'dropped_groups': dict(dropped), 'rows_by_split': dict(Counter(r['split'] for r in gold)),
              'rows': len(gold), 'training_comparisons_replaced': len(replacements),
              'candidate_count': 5, 'baseline_alternatives': 4, 'hard_negatives_per_positive': 1,
              'easy_negatives_per_query': 1, 'original_negative_eligible': False,
              'selection': 'Uniform ordered sample of two distinct top-five candidates per positive group',
              'split_integrity': 'Product IDs and document texts disjoint; identical GOLD/baseline validation and test rows',
              'item_source': 'Frozen item from existing positive cohort; no item extraction API calls'}
    return gold, baseline, replacements, report


def verify_rows(rows):
    from utils.leakage_split import verify
    verify(rows)
    documents = {s: {r[k] for r in rows if r['split'] == s
                     for k in ('positive_example', 'negative_example')} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if documents[a] & documents[b]:
                raise ValueError(f'Document text leak between {a} and {b}')
    for row in rows:
        if row['positive_id'] == row['negative_id'] or row['positive_example'] == row['negative_example']:
            raise ValueError('Positive used as negative')


def finalize(work, base, groups, catalog, seed):
    from datasets import Dataset, load_from_disk
    from utils.text_holdout import HUMAN_SOURCE, verify_text_holdout

    gold_path = Path(str(base) + '_rephrased-in-context')
    baseline_path = Path(str(gold_path) + '_baseline-bm25-rephrased')
    if gold_path.exists() or baseline_path.exists():
        raise FileExistsError('Output already exists; choose a fresh --base to finalize again')
    config = json.loads((work / 'generation_config.json').read_text())
    if config['protocol'] != PROTOCOL or config['seed'] != seed:
        raise ValueError('Generation journal does not use the paired BM25 protocol/seed')
    humans = load_from_disk(str(HUMAN_SOURCE))
    results = read_jsonl(work / 'generated.jsonl')
    human_queries = {q.strip().casefold() for q in humans['human_query'] if q.strip()}
    rows, control, replacements, report = build_rows(groups, catalog, results, seed, human_queries)
    gold, baseline = Dataset.from_list(rows), Dataset.from_list(control)
    verify_text_holdout(gold, humans)
    verify_text_holdout(baseline, humans)
    report.update(candidate_manifest=str(work / 'candidates.jsonl'), seed=seed,
                  candidates_sha256=digest(work / 'candidates.jsonl'),
                  generation_config_sha256=digest(work / 'generation_config.json'),
                  generated_sha256=digest(work / 'generated.jsonl'), **cost_totals(results))
    def save_dataset(dataset, path):
        dataset.save_to_disk(str(path))
        save_json(path / 'bm25_report.json', report)
        save_json(path / 'human_holdout_report.json', {'human_fingerprint': humans._fingerprint,
                  'rule': 'Reserve human product IDs and text aliases in test before BM25 retrieval', 'verified': True})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(save_dataset, dataset, path) for dataset, path in ((gold, gold_path), (baseline, baseline_path))]
        for future in futures:
            future.result()
    save_json(baseline_path / 'baseline_report.json', dict(report, input=str(gold_path),
              output=str(baseline_path), version='bm25', n_selected_original=0))
    write_jsonl(baseline_path / 'baseline_rows.jsonl', replacements)
    verify_dataset(baseline_path, 'baseline_report.json', gold_path)
    save_json(work / 'dataset_report.json', dict(report, gold=str(gold_path), baseline=str(baseline_path)))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--base', default=DEFAULT_BASE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate', action='store_true')
    mode.add_argument('--reuse-generated-from', type=Path)
    parser.add_argument('--limit-groups', type=int, default=0, help='Generate a bounded pilot; do not finalize')
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--model', default='gemini-2.5-flash')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.workers < 1 or args.limit_groups < 0 or (args.limit_groups and not args.generate):
        parser.error('Workers must be positive; a positive limit requires --generate')
    with (args.work / 'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        groups = read_jsonl(args.work / 'candidates.jsonl')
        catalog = {r['product_id']: r for r in read_jsonl(args.work / 'catalog.jsonl')}
        report = json.loads((args.work / 'candidate_report.json').read_text())
        if (report['candidates_sha256'] != digest(args.work / 'candidates.jsonl')
                or report['catalog_sha256'] != digest(args.work / 'catalog.jsonl') or report['seed'] != args.seed):
            raise ValueError('Candidate manifest changed')
        if args.reuse_generated_from:
            reuse_generated(args.work, args.reuse_generated_from, groups, args.model, args.seed)
        if args.generate:
            generate(args.work, groups, catalog, args.model, args.workers, args.seed, args.limit_groups)
        if not args.limit_groups:
            finalize(args.work, args.base, groups, catalog, args.seed)


if __name__ == '__main__':
    main()
