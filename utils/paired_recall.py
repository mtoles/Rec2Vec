"""Full-corpus recall for GOLD, baseline and fixed 50/50 held-out candidate pools."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import pandas as pd

from utils.graded_ndcg import FAMILIES
from utils.paired_test import DEFAULT_OUTPUT, digest, read_jsonl, save

SOURCES = ('gold', 'baseline', 'mixed')


def mixed_sources(query_ids, seed=42):
    ordered = sorted(query_ids)
    if len(ordered) % 2:
        raise ValueError('An exact 50/50 corpus requires an even number of queries')
    selected = set(random.Random(seed).sample(ordered, len(ordered) // 2))
    return {qid: ('gold' if qid in selected else 'baseline') for qid in ordered}


def query_recall(retrieved, relevant, candidates):
    available = set(relevant) & (candidates if isinstance(candidates, set) else set(candidates))
    if not available:
        raise ValueError('No relevant document in evaluation corpus')
    return len(set(retrieved) & available) / len(available)


def prepare(output):
    specs = json.loads((output / 'models.json').read_text())
    for modality in ('text', 'multimodal'):
        spec = next(s for s in specs if s['modality'] == modality and s['negs'] == 'labeled')
        prediction = Path(spec['run_dir']) / 'preds'
        pairs = json.loads((output / f'{modality}_pairs.json').read_text())
        labels = {r['query_id']: r for r in read_jsonl(output / f'{modality}_labels.jsonl')}
        eligible = {r['query_id'] for r in pairs}
        queries = {r['query_id']: r for r in read_jsonl(prediction / 'queries.jsonl') if r['query_id'] in eligible}
        field = 'text' if modality == 'text' else 'image_path'
        original = {r['corpus_id']: r[field] for r in read_jsonl(prediction / 'corpus.jsonl')}
        triplets = [r for r in read_jsonl(prediction / 'triplets.jsonl') if r['query_id'] in eligible]
        base = list(dict.fromkeys([original[cid] for q in queries.values() for cid in q['positive_corpus_ids']]
                    + [original[r['negative_corpus_id']] for r in triplets if r['negative_example_source'] == 'random']))
        mixture = mixed_sources(eligible)
        corpora = {'gold': list(dict.fromkeys(base + [r['gold'] for r in pairs])),
                   'baseline': list(dict.fromkeys(base + [r['baseline'] for r in pairs])),
                   'mixed': list(dict.fromkeys(base + [r[mixture[r['query_id']]] for r in pairs]))}
        documents = list(dict.fromkeys(doc for source in SOURCES for doc in corpora[source]))
        index = {doc: i for i, doc in enumerate(documents)}
        records = []
        for pair in pairs:
            qid = pair['query_id']
            label = labels[qid]
            if label['has'] is None or label['pairs_sha256'] != digest(output / f'{modality}_pairs.json'):
                raise ValueError('Incomplete or stale baseline relevance labels')
            relevant = {original[cid] for cid in queries[qid]['positive_corpus_ids']}
            if label['d_baseline'] == 0:
                relevant.add(pair['baseline'])
            records.append({'query_id': qid, 'query': pair['query'], 'positive': index[pair['positive']],
                            'relevant': sorted(index[doc] for doc in relevant), 'mixed_source': mixture[qid]})
        plan = {'modality': modality, 'cutoff': 5 if modality == 'text' else 20, 'seed': 42,
                'documents': documents, 'queries': records,
                'corpora': {s: [index[doc] for doc in corpora[s]] for s in SOURCES},
                'pairs_sha256': digest(output / f'{modality}_pairs.json'),
                'labels_sha256': digest(output / f'{modality}_labels.jsonl'),
                'relevance_policy': 'Original judged positives plus zero-violation baseline alternatives, intersected with each candidate corpus; all other documents retain the existing nonrelevant/unjudged treatment'}
        path = output / f'{modality}_recall_plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('Frozen recall plan changed; archive old results before rebuilding')
        save(path, plan)
        print(modality, len(records), 'queries;', {s: len(c) for s, c in corpora.items()}, flush=True)


def score(output, shard, shards, device):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from train import encode_documents
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.08, device)
    specs = json.loads((output / 'models.json').read_text())
    destination = output / 'recall_scores'
    destination.mkdir(exist_ok=True)
    for i, spec in enumerate(specs):
        if i % shards != shard:
            continue
        modality = spec['modality']
        plan_path = output / f'{modality}_recall_plan.json'
        signature = {'plan_sha256': digest(plan_path), 'model_path': spec['model_path'],
                     'model_mtime': json.loads((Path(spec['run_dir']) / 'preds/meta.json').read_text())['model_mtime']}
        path = destination / f"{spec['key']}.json"
        if path.exists():
            if json.loads(path.read_text())['signature'] != signature:
                raise ValueError('Stale recall scores; archive before rerunning')
            continue
        start = time.monotonic()
        plan = json.loads(plan_path.read_text())
        model = SentenceTransformer(spec['model_path'], device=device, trust_remote_code=modality == 'multimodal')
        model.eval()
        with torch.inference_mode():
            queries = F.normalize(model.encode([q['query'] for q in plan['queries']], batch_size=32,
                convert_to_tensor=True, show_progress_bar=False).float(), dim=1)
            documents = F.normalize(encode_documents(model, plan['documents'], modality, 32, False).float(), dim=1)
            similarities = queries @ documents.T
            positive = (queries * documents[[q['positive'] for q in plan['queries']]]).sum(-1).cpu().tolist()
            per_query = [{'query_id': q['query_id']} for q in plan['queries']]
            metrics = {}
            for source in SOURCES:
                candidates = plan['corpora'][source]
                candidate_tensor = torch.tensor(candidates, device=device)
                values, local_ids = similarities[:, candidate_tensor].topk(plan['cutoff'], dim=1)
                retrieved = candidate_tensor[local_ids].cpu().tolist()
                scores = values.cpu().tolist()
                corpus = set(candidates)
                for j, q in enumerate(plan['queries']):
                    per_query[j][source] = {'recall': query_recall(retrieved[j], q['relevant'], corpus),
                        'top_k': [[doc, round(value, 5)] for doc, value in zip(retrieved[j], scores[j])]}
                metrics[source] = sum(r[source]['recall'] for r in per_query) / len(per_query)
        old = {r['query_id']: r for r in read_jsonl(Path(spec['run_dir']) / 'preds/triplets.jsonl')
               if r['negative_example_source'] != 'random'}
        errors = [abs(p - old[q['query_id']]['sim_pos']) for q, p in zip(plan['queries'], positive)]
        if max(errors) > 1e-4:
            raise ValueError('Reloaded positive scores differ from saved predictions')
        save(path, {'spec': spec, 'signature': signature, 'metrics': metrics, 'queries': per_query,
                    'max_positive_score_error': max(errors), 'seconds': time.monotonic() - start})
        print(spec['key'], metrics, f'{time.monotonic() - start:.1f}s', flush=True)
        del model, queries, documents, similarities
        torch.cuda.empty_cache()


def publish(output, table_path, work_dir, models=None):
    specs = json.loads((output / 'models.json').read_text())
    if models is not None:
        current = set(models[models['query_kind'].astype(str) == 'rephrased-ic']['run_dir'])
        if current != {s['run_dir'] for s in specs if s['style'] != 'untrained'}:
            raise ValueError('Recall cache does not cover the current pipeline models')
    plans = {m: json.loads((output / f'{m}_recall_plan.json').read_text()) for m in ('text', 'multimodal')}
    for modality, plan in plans.items():
        if plan['pairs_sha256'] != digest(output / f'{modality}_pairs.json') or plan['labels_sha256'] != digest(output / f'{modality}_labels.jsonl'):
            raise ValueError('Recall plan has stale pairs or relevance judgments')
    records = []
    for spec in specs:
        saved = json.loads((output / 'recall_scores' / f"{spec['key']}.json").read_text())
        modality = spec['modality']; plan = plans[modality]
        if saved['signature']['plan_sha256'] != digest(output / f'{modality}_recall_plan.json'):
            raise ValueError('Stale recall plan')
        marker = Path(spec['model_path']) / 'modules.json'
        if marker.exists() and abs(marker.stat().st_mtime - saved['signature']['model_mtime']) > 1:
            raise ValueError('Recall cache refers to an earlier checkpoint')
        if [r['query_id'] for r in saved['queries']] != [q['query_id'] for q in plan['queries']]:
            raise ValueError('Recall query populations differ')
        for source in SOURCES:
            candidate_set = set(plan['corpora'][source])
            values = [query_recall([item[0] for item in r[source]['top_k']], q['relevant'], candidate_set)
                      for r, q in zip(saved['queries'], plan['queries'])]
            if any(abs(v - r[source]['recall']) > 1e-12 for v, r in zip(values, saved['queries'])):
                raise ValueError('Recall differs from saved rankings')
            mean = sum(values) / len(values)
            if abs(mean - saved['metrics'][source]) > 1e-12:
                raise ValueError('Recall summary differs from saved rankings')
            records.append({**{key: spec[key] for key in ('modality', 'style', 'negs', 'seed', 'run_dir')},
                            'source': source, 'recall': mean, 'n_queries': len(values),
                            'n_corpus': len(plan['corpora'][source]), 'cutoff': plan['cutoff']})
    frame = pd.DataFrame(records)
    summary = frame.groupby(['modality', 'style', 'negs', 'source']).agg(
        mean=('recall', 'mean'), low=('recall', 'min'), high=('recall', 'max'), n=('recall', 'size')).reset_index()
    work_dir = Path(work_dir)
    frame.to_csv(work_dir / 'paired_recall_runs.csv', index=False)
    summary.to_csv(work_dir / 'paired_recall_summary.csv', index=False)
    def cells(modality, style, negs):
        out = []
        for source in SOURCES:
            hit = summary[(summary.modality == modality) & (summary['style'] == style)
                          & summary.negs.isin(negs) & (summary.source == source)]
            if len(hit) != 1:
                raise ValueError('Missing or duplicate recall table entry')
            row = hit.iloc[0]
            if row['n'] != (1 if style == 'untrained' else 3):
                raise ValueError('Incomplete recall seed coverage')
            value = f"{row['mean']:.3f}"
            column = summary[(summary.modality == modality) & (summary.source == source)]
            if style != 'untrained':
                family = next((a, b) for _, a, b in FAMILIES if style in (a, b))
                best = column[column['style'].isin(family)]['mean'].max()
                if math.isclose(row['mean'], best, rel_tol=0, abs_tol=1e-12):
                    value = r'\underline{' + value + '}'
            if math.isclose(row['mean'], column['mean'].max(), rel_tol=0, abs_tol=1e-12):
                value = r'\textbf{' + value + '}'
            if row['n'] > 1:
                value += r'\,{\tiny[' + f"{row['low']:.3f}--{row['high']:.3f}" + ']}'
            out.append(value)
        return ' & '.join(out)
    lines = ['% BEGIN PAIRED RECALL', r'\par\medskip', r'\begingroup', r'\color{red}', r'\scriptsize',
             r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llrrr}', r'\toprule']
    for modality, title in [('text', 'Text Recall@5'), ('multimodal', 'Image Recall@20')]:
        lines += [r'\multicolumn{5}{c}{New candidate corpora: ' + title + r'} \\',
                  r'Loss & Group & GOLD-selected & Baseline-selected & 50/50 mixed \\', r'\midrule',
                  '-- & Untrained & ' + cells(modality, 'untrained', ['untrained']) + r' \\', r'\midrule']
        for family, plain, graded in FAMILIES:
            for i, (name, style, negs) in enumerate([
                ('Baseline', plain, ['baseline', 'baseline-bm25']), ('NV-Retriever', plain, ['mined']),
                ('GOLD mined', plain, ['labeled']), ('GOLD reweighted (ours)', graded, ['labeled'])]):
                lines.append((family if i == 0 else '') + ' & ' + name + ' & ' + cells(modality, style, negs) + r' \\')
            lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\endgroup', '% END PAIRED RECALL']
    path = Path(table_path)
    path.write_text('\n'.join(lines) + '\n')
    save(work_dir / 'paired_recall_audit.json', {
        'models': len(specs), 'seed': 42, 'mixed': 'Exactly half the query pairs contribute their GOLD candidate and half their baseline candidate, before corpus deduplication; not an average of recall scores',
        'relevance_policy': plans['text']['relevance_policy'],
        'corpora': {m: {s: len(p['corpora'][s]) for s in SOURCES} for m, p in plans.items()},
        'queries': {m: len(p['queries']) for m, p in plans.items()},
        'plan_sha256': {m: digest(output / f'{m}_recall_plan.json') for m in plans}})
    print(summary.to_string(index=False), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'score', 'publish'])
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare(args.output)
    elif args.stage == 'score':
        score(args.output, args.shard, args.shards, args.device)
    else:
        publish(args.output, 'paper/figs/paired_recall_table.tex', 'analysis/figs')


if __name__ == '__main__':
    main()
