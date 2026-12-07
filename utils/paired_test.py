"""Evaluate GOLD and baseline-selected negatives for the same held-out queries."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
import random
from pathlib import Path
import time

import pandas as pd

from utils.bm25_candidates import selected_candidates, stable_seed
from utils.distance_labels import EASY_NEGATIVE_SOURCE
from utils.evaluate_untrained import verify_population
from utils.graded_ndcg import FAMILIES, pair_ndcg
from utils.image_split import garment_id

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'analysis/paired_test'
FEATURES = ('selected_pos_features', 'selected_common_features', 'selected_neg_features', 'selected_neither_features')


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def image_candidates(pool, positive_ids, construction_id, hashes):
    forbidden = {garment_id(pid) for pid in positive_ids} | {garment_id(construction_id)}
    forbidden_hashes = {hashes[item['path']] for item in pool if garment_id(item['id']) in forbidden}
    candidates = [item for item in pool if garment_id(item['id']) not in forbidden
                  and hashes[item['path']] not in forbidden_hashes]
    return candidates


def pick_image(pool, positive_ids, construction_id, hashes, seed):
    candidates = image_candidates(pool, positive_ids, construction_id, hashes)
    if not candidates:
        raise ValueError('No distinct same-category held-out image alternative')
    return random.Random(seed).choice(candidates)


def prepare(output, models_file):
    from datasets import load_from_disk
    output.mkdir(parents=True, exist_ok=True)
    models = pd.read_csv(models_file, sep='\t')
    specs = models.to_dict('records')
    for row in json.loads((ROOT / 'models/untrained-table2-20261106/summary.json').read_text()):
        if row['subdir'] == 'preds':
            specs.append({'modality': row['modality'], 'style': 'untrained', 'negs': 'untrained',
                          'seed': None, 'run_dir': str(Path(row['prediction_dir']).parent)})
    for index, spec in enumerate(specs):
        meta = json.loads((Path(spec['run_dir']) / 'preds/meta.json').read_text())
        spec['model_path'] = meta['args']['model_path']
        spec['key'] = f"{index:03d}-{spec['modality']}-{spec['style']}-{spec['negs']}-{spec['seed']}"
    references, eligibility = {}, {}
    for modality in ('text', 'multimodal'):
        spec = next(s for s in specs if s['modality'] == modality and s['negs'] == 'labeled')
        prediction = Path(spec['run_dir']) / 'preds'
        references[modality] = prediction
        meta = json.loads((prediction / 'meta.json').read_text())
        dataset_path = Path(meta['args']['dataset'])
        ds = load_from_disk(str(dataset_path))
        queries = {q['query_id']: q for q in read_jsonl(prediction / 'queries.jsonl')}
        field = 'text' if modality == 'text' else 'image_path'
        corpus = {r['corpus_id']: r[field] for r in read_jsonl(prediction / 'corpus.jsonl')}
        wanted = {q['query'] for q in queries.values()}
        id_col = 'negative_id' if modality == 'text' else 'negative_product_id'
        needed = ['split', 'rephrased_query', 'positive_example', 'negative_example', id_col,
                  'positive_id' if modality == 'text' else 'positive_product_id',
                  'negative_example_source']
        needed += ['group_id'] if modality == 'text' else ['positive_category', 'negative_category'] + list(FEATURES)
        test_rows = [r for r in ds.select_columns(needed) if r['split'] == 'test']
        lookup = {}
        for r in test_rows:
            if r['negative_example_source'] != EASY_NEGATIVE_SOURCE and r['rephrased_query'] in wanted:
                key = (r['rephrased_query'], r['positive_example'], r['negative_example'])
                if key in lookup:
                    raise ValueError('Duplicate construction pair')
                lookup[key] = r
        if modality == 'text':
            report = json.loads((dataset_path / 'bm25_report.json').read_text())
            work = ROOT / Path(report['candidate_manifest']).parent
            if digest(work / 'generated.jsonl') != report['generated_sha256']:
                raise ValueError('GOLD generation records changed')
            generated = {r['group_id']: r for r in read_jsonl(work / 'generated.jsonl')}
            groups = {r['group_id']: r for r in read_jsonl(work / 'candidates.jsonl') if r['split'] == 'test'}
            catalog = {r['product_id']: r for r in read_jsonl(work / 'catalog.jsonl') if r['split'] == 'test'}
        else:
            hashes = json.loads((dataset_path / 'image_hashes.json').read_text())
            by_path = {}
            for r in test_rows:
                for prefix in ('positive', 'negative'):
                    path = r[prefix + '_example']
                    item = {'path': path, 'id': r[prefix + '_product_id'], 'category': r[prefix + '_category']}
                    if path in by_path and item != by_path[path]:
                        raise ValueError('Conflicting held-out image metadata')
                    by_path[path] = item
            pools = defaultdict(list)
            for path, item in sorted(by_path.items()):
                pools[item['category']].append(item)
        pairs, excluded = [], []
        for triplet in read_jsonl(prediction / 'triplets.jsonl'):
            if triplet['negative_example_source'] == EASY_NEGATIVE_SOURCE:
                continue
            query = queries[triplet['query_id']]
            positive = corpus[triplet['positive_corpus_id']]
            gold = corpus[triplet['negative_corpus_id']]
            row = lookup[query['query'], positive, gold]
            if modality == 'text':
                record = generated[row['group_id']]
                gold_id, baseline_id = selected_candidates(groups[row['group_id']], seed=42)
                if gold_id != row[id_col] or record['baseline_negative_id'] != baseline_id:
                    raise ValueError('Frozen alternative selection differs')
                features = record['pairs'][0]
                baseline = catalog[baseline_id]['product_text']
                category = None
            else:
                features = row
                positive_ids = {by_path[corpus[cid]]['id'] for cid in query['positive_corpus_ids']}
                if not image_candidates(pools[row['positive_category']], positive_ids, row[id_col], hashes):
                    excluded.append({'query_id': triplet['query_id'], 'category': row['positive_category'],
                                     'reason': 'no distinct same-category held-out garment'})
                    continue
                selected = pick_image(pools[row['positive_category']], positive_ids, row[id_col], hashes,
                                      stable_seed(42, row['positive_product_id'], query['query'], 'baseline-test'))
                baseline_id, baseline, category = selected['id'], selected['path'], selected['category']
            if baseline == positive or baseline == gold:
                raise ValueError('Alternative duplicates positive or construction negative')
            want = features[FEATURES[0]] + features[FEATURES[1]]
            avoid = features[FEATURES[2]] + features[FEATURES[3]]
            if not 0 < triplet['query_distance'] <= len(want) + len(avoid):
                raise ValueError('Invalid construction violation count')
            pairs.append({'query_id': triplet['query_id'], 'positive_corpus_id': triplet['positive_corpus_id'],
                          'gold_corpus_id': triplet['negative_corpus_id'], 'query': query['query'],
                          'positive': positive, 'gold': gold, 'baseline': baseline,
                          'baseline_id': baseline_id, 'category': category, 'want': want, 'avoid': avoid,
                          'd_gold': triplet['query_distance'], 'V_eval': len(want) + len(avoid)})
        if len(pairs) + len(excluded) != len(queries):
            raise ValueError('Expected one construction pair per held-out query')
        path = output / f'{modality}_pairs.json'
        if path.exists() and json.loads(path.read_text()) != pairs:
            raise ValueError('Frozen paired evaluation changed; use a new output directory')
        save(path, pairs)
        eligibility[modality] = {'original_queries': len(queries), 'eligible': len(pairs), 'excluded': excluded}
        print(f'{modality}: {len(pairs)} frozen pairs, {len(excluded)} ineligible queries', flush=True)
    for spec in specs:
        verify_population(references[spec['modality']], Path(spec['run_dir']) / 'preds')
    save(output / 'models.json', specs)
    save(output / 'preparation.json', {'seed': 42, 'models': len(specs), 'eligibility': eligibility,
         'text_selection': 'Previously frozen second top-five BM25 candidate, selected before query generation',
         'image_selection': 'Same-category image from test split, excluding all query-positive and construction-negative garments and pixel duplicates',
         'pairs_sha256': {m: digest(output / f'{m}_pairs.json') for m in references}})


def ask_attributes(modality, product, image, features):
    from google import genai
    from google.genai import types
    from label_mined_negs import render_prompt, validate_response
    from utils.retry import _track_api_cost
    prompt = render_prompt(modality, product, features)
    parts = [prompt]
    if image is not None:
        mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}
        parts.append(types.Part.from_bytes(data=Path(image).read_bytes(), mime_type=mime[Path(image).suffix.lower()]))
    client = genai.Client(api_key=os.environ['GEMINI_API_KEY'], http_options=types.HttpOptions(
        timeout=60000, retry_options=types.HttpRetryOptions(attempts=1)))
    with client:
        for attempt in range(3):
            response = client.models.generate_content(model='gemini-2.5-flash', contents=parts,
                config=types.GenerateContentConfig(temperature=0, max_output_tokens=8192,
                    response_mime_type='application/json', thinking_config=types.ThinkingConfig(thinking_budget=0)))
            usage = response.usage_metadata
            input_tokens = usage.prompt_token_count or 0
            output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            _track_api_cost(input_tokens, output_tokens, 'gemini-2.5-flash')
            if response.text and validate_response(len(features))(response.text):
                return json.loads(response.text)['has']
    return None


def label(output, modality, workers, limit):
    from label_mined_negs import distance_of
    from utils.retry import get_cost_summary
    pairs = json.loads((output / f'{modality}_pairs.json').read_text())
    path = output / f'{modality}_labels.jsonl'
    labels = {r['query_id']: r for r in read_jsonl(path)} if path.exists() else {}
    todo = [r for r in pairs if r['query_id'] not in labels or labels[r['query_id']]['has'] is None]
    if limit:
        todo = todo[:limit]
    pairs_hash = digest(output / f'{modality}_pairs.json')
    def work(row):
        product = row['baseline'] if modality == 'text' else f"Category: {row['category']}"
        image = row['baseline'] if modality == 'multimodal' else None
        has = ask_attributes(modality, product, image, row['want'] + row['avoid'])
        distance = distance_of(row['want'], row['avoid'], has) if has is not None else None
        return {'query_id': row['query_id'], 'has': has, 'd_baseline': distance,
                'baseline_id': row['baseline_id'], 'model': 'gemini-2.5-flash',
                'pairs_sha256': pairs_hash}
    start = time.monotonic()
    with path.open('a') as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, row) for row in todo]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            labels[result['query_id']] = result
            handle.write(json.dumps(result) + '\n')
            handle.flush()
            if index % 25 == 0 or index == len(todo):
                print(json.dumps({'modality': modality, 'done': index, 'todo': len(todo),
                                  'seconds': round(time.monotonic() - start, 1), 'failed': sum(r['has'] is None for r in labels.values())}), flush=True)
    print(json.dumps(get_cost_summary()), flush=True)


def score(output, shard, shards, device):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from train import encode_documents
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.08, device)
    specifications = json.loads((output / 'models.json').read_text())
    for index, spec in enumerate(specifications):
        if index % shards != shard:
            continue
        modality = spec['modality']
        pair_path = output / f'{modality}_pairs.json'
        prediction = Path(spec['run_dir']) / 'preds'
        signature = {'pairs_sha256': digest(pair_path), 'old_triplets_sha256': digest(prediction / 'triplets.jsonl'),
                     'model_path': spec['model_path'], 'model_mtime': json.loads((prediction / 'meta.json').read_text())['model_mtime']}
        destination = output / 'scores' / f"{spec['key']}.json"
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():
            if json.loads(destination.read_text())['signature'] != signature:
                raise ValueError('Stale paired scores; archive before rerunning')
            continue
        start = time.monotonic()
        pairs = json.loads(pair_path.read_text())
        model = SentenceTransformer(spec['model_path'], device=device, trust_remote_code=modality == 'multimodal')
        model.eval()
        batch = 32
        with torch.inference_mode():
            query = F.normalize(model.encode([r['query'] for r in pairs], batch_size=batch, convert_to_tensor=True,
                                             show_progress_bar=False).float(), dim=1)
            positive = F.normalize(encode_documents(model, [r['positive'] for r in pairs], modality, batch, False).float(), dim=1)
            alternative = F.normalize(encode_documents(model, [r['baseline'] for r in pairs], modality, batch, False).float(), dim=1)
            sim_pos = (query * positive).sum(-1).cpu().tolist()
            sim_neg = (query * alternative).sum(-1).cpu().tolist()
        old = {r['query_id']: r for r in read_jsonl(prediction / 'triplets.jsonl') if r['negative_example_source'] != EASY_NEGATIVE_SOURCE}
        errors = [abs(value - old[row['query_id']]['sim_pos']) for row, value in zip(pairs, sim_pos)]
        if max(errors) > 1e-4:
            raise ValueError(f"Reloaded positive scores differ from original predictions: {max(errors)}")
        scores = [{'query_id': r['query_id'], 'sim_pos': round(p, 5), 'sim_baseline': round(n, 5)}
                  for r, p, n in zip(pairs, sim_pos, sim_neg)]
        save(destination, {'spec': spec, 'signature': signature, 'max_positive_score_error': max(errors),
                           'seconds': time.monotonic() - start, 'scores': scores})
        print(f"{spec['key']}: {len(scores)} pairs, {time.monotonic() - start:.1f}s", flush=True)
        del model, query, positive, alternative
        torch.cuda.empty_cache()


def balanced_ndcg(sim_pos, sim_gold, sim_baseline, d_gold, d_baseline, conditions):
    gold = pair_ndcg(sim_pos, sim_gold, d_gold, conditions)
    baseline = pair_ndcg(sim_pos, sim_baseline, d_baseline, conditions)
    return gold, baseline, (gold + baseline) / 2


def publish(output, figure_dir, work_dir, models=None):
    specs = json.loads((output / 'models.json').read_text())
    if models is not None:
        current = set(models[models['query_kind'].astype(str) == 'rephrased-ic']['run_dir'])
        expected = {s['run_dir'] for s in specs if s['style'] != 'untrained'}
        if current != expected:
            raise ValueError('Cached paired evaluation does not cover the current pipeline models')
    inputs, pairs_by_modality, grades = [], {}, {}
    for modality in ('text', 'multimodal'):
        pair_path = output / f'{modality}_pairs.json'
        pairs = json.loads(pair_path.read_text())
        labels = {r['query_id']: r for r in read_jsonl(output / f'{modality}_labels.jsonl')}
        if set(labels) != {r['query_id'] for r in pairs}:
            raise ValueError(f'Incomplete alternative labels for {modality}')
        for row in pairs:
            label = labels[row['query_id']]
            if label['has'] is None or label['pairs_sha256'] != digest(pair_path):
                raise ValueError('Failed or stale attribute judgments; finish labeling before publishing')
            if label['baseline_id'] != row['baseline_id'] or len(label['has']) != row['V_eval']:
                raise ValueError('Attribute judgment does not match its alternative and conditions')
            raw = sum(not h for h in label['has'][:len(row['want'])]) + sum(label['has'][len(row['want']):])
            if raw != label['d_baseline']:
                raise ValueError('Violation count differs from recorded attribute judgments')
        pairs_by_modality[modality], grades[modality] = pairs, labels
    records, pair_records = [], []
    for spec in specs:
        modality = spec['modality']
        scores_path = output / 'scores' / f"{spec['key']}.json"
        stored = json.loads(scores_path.read_text())
        prediction = Path(spec['run_dir']) / 'preds'
        signature = stored['signature']
        if signature['pairs_sha256'] != digest(output / f'{modality}_pairs.json') or signature['old_triplets_sha256'] != digest(prediction / 'triplets.jsonl'):
            raise ValueError('Paired scores have stale inputs')
        if signature['model_path'] != spec['model_path']:
            raise ValueError('Paired scores refer to a different model')
        marker = Path(spec['model_path']) / 'modules.json'
        if marker.exists() and abs(marker.stat().st_mtime - signature['model_mtime']) > 1:
            raise ValueError('Paired scores refer to an earlier checkpoint')
        scores = {r['query_id']: r for r in stored['scores']}
        pairs = pairs_by_modality[modality]
        if set(scores) != {r['query_id'] for r in pairs}:
            raise ValueError('Paired model scores do not match the common evaluation subset')
        old = {r['query_id']: r for r in read_jsonl(prediction / 'triplets.jsonl') if r['negative_example_source'] != EASY_NEGATIVE_SOURCE}
        values, wins = [], []
        metadata = {key: spec[key] for key in ('modality', 'style', 'negs', 'seed', 'run_dir')}
        for row in pairs:
            baseline_d = grades[modality][row['query_id']]['d_baseline']
            original, alternative = old[row['query_id']], scores[row['query_id']]
            gold, baseline, balanced = balanced_ndcg(original['sim_pos'], original['sim_neg'],
                alternative['sim_baseline'], row['d_gold'], baseline_d, row['V_eval'])
            values.append((gold, baseline, balanced))
            if baseline_d > 0:
                wins.append((int(original['sim_pos'] > original['sim_neg']),
                             int(original['sim_pos'] > alternative['sim_baseline'])))
            pair_records.append({**metadata, 'query_id': row['query_id'], 'V_eval': row['V_eval'],
                'd_gold': row['d_gold'], 'd_baseline': baseline_d, 'gold_ndcg': gold,
                'baseline_ndcg': baseline, 'balanced_ndcg': balanced})
        if not wins:
            raise ValueError('No strict-negative pairs for win-rate comparison')
        records.append({**metadata, 'n_pairs': len(values), 'n_strict_negative_pairs': len(wins),
            'zero_violation_alternatives': len(values) - len(wins),
            **{name: sum(v[i] for v in values) / len(values) for i, name in enumerate(
                ('gold_ndcg', 'baseline_ndcg', 'balanced_ndcg'))},
            'gold_win_valid': sum(w[0] for w in wins) / len(wins),
            'baseline_win_valid': sum(w[1] for w in wins) / len(wins),
            'balanced_win_valid': sum(sum(w) / 2 for w in wins) / len(wins)})
        inputs.append({'scores': str(scores_path), 'sha256': digest(scores_path)})
    runs = pd.DataFrame(records)
    work_dir, figure_dir = Path(work_dir), Path(figure_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(work_dir / 'paired_ndcg_runs.csv', index=False)
    pd.DataFrame(pair_records).to_csv(work_dir / 'paired_ndcg_pairs.csv', index=False)
    summary = runs.groupby(['modality', 'style', 'negs']).agg(
        gold_mean=('gold_ndcg', 'mean'), gold_low=('gold_ndcg', 'min'), gold_high=('gold_ndcg', 'max'),
        baseline_mean=('baseline_ndcg', 'mean'), baseline_low=('baseline_ndcg', 'min'), baseline_high=('baseline_ndcg', 'max'),
        balanced_mean=('balanced_ndcg', 'mean'), balanced_low=('balanced_ndcg', 'min'), balanced_high=('balanced_ndcg', 'max'),
        n=('gold_ndcg', 'size'), n_pairs=('n_pairs', 'first'),
        gold_win=('gold_win_valid', 'mean'), baseline_win=('baseline_win_valid', 'mean'),
        balanced_win=('balanced_win_valid', 'mean')).reset_index()
    summary.to_csv(work_dir / 'paired_ndcg_summary.csv', index=False)
    def cells(style, negs):
        result = []
        for modality in ('text', 'multimodal'):
            hit = summary[(summary['modality'] == modality) & (summary['style'] == style) & summary['negs'].isin(negs)]
            if len(hit) != 1:
                raise ValueError(f'Missing or duplicate table entry: {modality}/{style}/{negs}')
            row = hit.iloc[0]
            if row['n'] != (1 if style == 'untrained' else 3):
                raise ValueError('Incomplete seed coverage')
            for source in ('gold', 'baseline', 'balanced'):
                mean = row[source + '_mean']
                value = f"{mean:.4f}"
                modality_rows = summary[summary['modality'] == modality]
                if style != 'untrained':
                    family = next((plain, graded) for _, plain, graded in FAMILIES if style in (plain, graded))
                    family_best = modality_rows[modality_rows['style'].isin(family)][source + '_mean'].max()
                    if math.isclose(mean, family_best, rel_tol=0, abs_tol=1e-12):
                        value = r'\underline{' + value + '}'
                column_best = modality_rows[source + '_mean'].max()
                if math.isclose(mean, column_best, rel_tol=0, abs_tol=1e-12):
                    value = r'\textbf{' + value + '}'
                if row['n'] > 1:
                    value += r'\,{\tiny[' + f"{row[source + '_low']:.4f}--{row[source + '_high']:.4f}" + ']}'
                result.append(value)
        return result
    lines = [r'\begingroup', r'\color{red}', r'\scriptsize', r'\setlength{\tabcolsep}{5pt}',
             r'\begin{tabular}{llrrr}', r'\toprule']
    for offset, modality in [(0, 'Text'), (3, 'Image')]:
        lines += [r'\multicolumn{5}{c}{' + modality + r' nDCG@2} \\',
                  r'Loss & Group & GOLD-selected & Baseline-selected & 50/50 \\', r'\midrule',
                  '-- & Untrained & ' + ' & '.join(cells('untrained', ['untrained'])[offset:offset + 3]) + r' \\', r'\midrule']
        for family, plain, graded in FAMILIES:
            for index, (name, style, negs) in enumerate([
                ('Baseline', plain, ['baseline', 'baseline-bm25']), ('NV-Retriever', plain, ['mined']),
                ('GOLD mined', plain, ['labeled']), ('GOLD reweighted (ours)', graded, ['labeled'])]):
                values = cells(style, negs)[offset:offset + 3]
                lines.append(f"{family if index == 0 else ''} & {name} & " + ' & '.join(values) + r' \\')
            lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\endgroup']
    (figure_dir / 'graded_ndcg_table.tex').write_text('\n'.join(lines) + '\n')
    audit = {'preparation': json.loads((output / 'preparation.json').read_text()),
        'models': len(specs), 'gain': 'positive 1, negative 1-d/V_eval; linear gain',
        'balanced': 'Mean of GOLD and baseline nDCG for each query, then mean over queries and seeds',
        'baseline_labels': 'Gemini 2.5 Flash per-attribute judgments, temperature 0; raw unclipped violation counts',
        'missing_evidence_policy': 'Existing pipeline convention: an attribute not stated or not determinable is judged absent',
        'zero_violations': {m: sum(r['d_baseline'] == 0 for r in grades[m].values()) for m in grades},
        'win_rates': 'Both sources evaluated on common subset with baseline d > 0; ties are losses',
        'label_sha256': {m: digest(output / f'{m}_labels.jsonl') for m in grades}, 'scores': inputs}
    save(work_dir / 'paired_ndcg_audit.json', audit)
    print(summary.to_string(index=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'label', 'score', 'publish'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--figure-dir', default='paper/figs')
    parser.add_argument('--work-dir', default='analysis/figs')
    parser.add_argument('--models', default='analysis/figs/main_results_models.tsv')
    parser.add_argument('--modality', choices=['text', 'multimodal'], default='text')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output, args.models)
    elif args.stage == 'label':
        label(args.output, args.modality, args.workers, args.limit)
    elif args.stage == 'publish':
        publish(args.output, args.figure_dir, args.work_dir)
    else:
        score(args.output, args.shard, args.shards, args.device)


if __name__ == '__main__':
    main()
