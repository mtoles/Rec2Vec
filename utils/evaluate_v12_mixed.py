"""Score v12 checkpoints on the paper's frozen mixed test corpus and judgments."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from utils.paired_recall import query_recall
from utils.paired_test import digest, read_jsonl, save
from utils.training_plan import Condition


def prepare(work, paper, all_seeds=False, extra_training_runs=()):
    work.mkdir(parents=True, exist_ok=True)
    training = work.parent
    specs = []
    stages = ['text_trial1', 'multimodal_trial1']
    if all_seeds:
        stages += ['text_four_more', 'multimodal_four_more']
    training_runs = [training, *[Path(path) for path in extra_training_runs]]
    for training_run in training_runs:
        config = json.loads((training_run / 'config.json').read_text())
        for stage in stages:
            completed = json.loads((training_run / stage / 'complete.json').read_text())
            for raw in completed['conditions']:
                condition = Condition(**raw)
                run = Path(config['models_root']) / condition.run_name(config['bases'], config['note'])
                marker = run / 'final/modules.json'
                if not marker.is_file():
                    raise ValueError(f'Missing model checkpoint: {run}')
                loss = json.loads((run / 'unit_bf16_loss.json').read_text())
                if loss['score_scale'] != 20 or loss['compute_dtype'] != 'bfloat16':
                    raise ValueError('Expected the s=20 bf16 experiment')
                specs.append(dict(key=f'{len(specs):03d}-{condition.modality}',
                                  **raw, run_dir=str(run), model_path=str(run / 'final'),
                                  model_mtime_ns=marker.stat().st_mtime_ns))
    if len({s['model_path'] for s in specs}) != len(specs):
        raise ValueError('A checkpoint appears more than once in the evaluation manifest')
    inputs = {}
    for modality in ('text', 'multimodal'):
        for kind in ('recall_plan.json', 'pairs.json', 'labels.jsonl'):
            path = paper / f'{modality}_{kind}'
            inputs[str(path.resolve())] = digest(path)
        plan = json.loads((paper / f'{modality}_recall_plan.json').read_text())
        if (plan['pairs_sha256'] != digest(paper / f'{modality}_pairs.json')
                or plan['labels_sha256'] != digest(paper / f'{modality}_labels.jsonl')):
            raise ValueError('Paper plan differs from its frozen pairs or judgments')
    manifest = dict(split='test', corpus='existing paper 50/50 mixed', paper=str(paper.resolve()),
                    input_hashes=inputs, models=specs,
                    winrate_policy='Paper paired 50/50 average on queries with baseline distance > 0; ties lose',
                    recall_policy='Existing frozen mixed corpus and original plus zero-violation relevance labels')
    path = work / 'manifest.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if 'previous_manifest_sha256' in previous:
            manifest['previous_manifest_sha256'] = previous['previous_manifest_sha256']
        if previous != manifest:
            unchanged = all(previous[k] == manifest[k] for k in (
                'split', 'corpus', 'paper', 'input_hashes', 'winrate_policy', 'recall_policy'))
            if not unchanged or previous['models'] != specs[:len(previous['models'])]:
                raise ValueError('Evaluation inputs or existing models changed')
            if len(specs) <= len(previous['models']):
                raise ValueError('Evaluation model coverage cannot shrink')
            hashes = list(previous['previous_manifest_sha256']) if 'previous_manifest_sha256' in previous else []
            hashes.append(digest(path))
            manifest['previous_manifest_sha256'] = hashes
            archive = work / 'old' / datetime.now(timezone.utc).strftime('coverage_%Y%m%dT%H%M%SZ')
            archive.mkdir(parents=True)
            artifacts = [path, work / 'complete.json', work / 'status.json']
            artifacts += list(work.glob('*_results.csv')) + list(work.glob('*_summary.csv'))
            artifacts += list(work.glob('*_inverse_V.png')) + list(work.glob('*_inverse_V.pdf'))
            for artifact in artifacts:
                if artifact.exists():
                    shutil.move(str(artifact), archive / artifact.name)
    save(path, manifest)
    print(json.dumps({'models': len(specs), 'split': 'test', 'corpus': manifest['corpus']}), flush=True)


def verify_score(saved, spec, manifest, manifest_hash):
    hashes = [manifest_hash]
    if 'previous_manifest_sha256' in manifest:
        hashes += manifest['previous_manifest_sha256']
    if (saved['spec'] != spec or saved['signature']['manifest_sha256'] not in hashes
            or saved['signature']['model_mtime_ns'] != spec['model_mtime_ns']):
        raise ValueError('Stale evaluation output; checkpoint or evaluation inputs differ')


def reuse_scores(work, source):
    manifest = json.loads((work / 'manifest.json').read_text())
    previous = json.loads((source / 'manifest.json').read_text())
    for key in ('split', 'corpus', 'paper', 'input_hashes', 'winrate_policy', 'recall_policy'):
        if manifest[key] != previous[key]:
            raise ValueError('Cached evaluation uses different data or metric definitions')
    previous_specs = {spec['model_path']: spec for spec in previous['models']}
    destination = work / 'scores'
    destination.mkdir(exist_ok=True)
    reused = 0
    for spec in manifest['models']:
        target = destination / f"{spec['key']}.json"
        if target.exists() or spec['model_path'] not in previous_specs:
            continue
        old_spec = previous_specs[spec['model_path']]
        if {k: v for k, v in spec.items() if k != 'key'} != {k: v for k, v in old_spec.items() if k != 'key'}:
            raise ValueError('Cached checkpoint metadata differs')
        old_path = source / 'scores' / f"{old_spec['key']}.json"
        if not old_path.is_file():
            continue
        saved = json.loads(old_path.read_text())
        verify_score(saved, old_spec, previous, digest(source / 'manifest.json'))
        saved['reused_from'] = dict(path=str(old_path.resolve()), sha256=digest(old_path))
        saved['spec'] = spec
        saved['signature'] = dict(manifest_sha256=digest(work / 'manifest.json'),
                                  model_mtime_ns=spec['model_mtime_ns'])
        save(target, saved)
        reused += 1
    print(json.dumps({'reused_scores': reused, 'source': str(source)}), flush=True)


def pair_metrics(positive, gold, baseline, strict, mixture):
    if not (len(positive) == len(gold) == len(baseline) == len(strict) == len(mixture)):
        raise ValueError('Pair scores and evaluation populations differ')
    indices = [i for i, valid in enumerate(strict) if valid]
    if not indices:
        raise ValueError('No strictly negative baseline alternatives')
    gold_wins = [int(positive[i] > gold[i]) for i in indices]
    baseline_wins = [int(positive[i] > baseline[i]) for i in indices]
    mixed_wins = [g if mixture[i] == 'gold' else b
                  for i, g, b in zip(indices, gold_wins, baseline_wins)]
    return dict(winrate=sum(g + b for g, b in zip(gold_wins, baseline_wins)) / (2 * len(indices)),
                gold_winrate=sum(gold_wins) / len(indices),
                baseline_winrate=sum(baseline_wins) / len(indices),
                mixed_winrate=sum(mixed_wins) / len(indices), n_strict_pairs=len(indices))


def score(work, shard, shards, device):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from train import encode_documents

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.08, device)
    manifest = json.loads((work / 'manifest.json').read_text())
    manifest_hash = digest(work / 'manifest.json')
    for path, expected in manifest['input_hashes'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen paper evaluation inputs changed')
    paper = Path(manifest['paper'])
    destination = work / 'scores'
    destination.mkdir(exist_ok=True)
    for index, spec in enumerate(manifest['models']):
        if index % shards != shard:
            continue
        marker = Path(spec['model_path']) / 'modules.json'
        if marker.stat().st_mtime_ns != spec['model_mtime_ns']:
            raise ValueError('Checkpoint changed after evaluation was prepared')
        path = destination / f"{spec['key']}.json"
        signature = dict(manifest_sha256=manifest_hash, model_mtime_ns=spec['model_mtime_ns'])
        if path.exists():
            verify_score(json.loads(path.read_text()), spec, manifest, manifest_hash)
            continue
        started = time.monotonic()
        modality = spec['modality']
        plan = json.loads((paper / f'{modality}_recall_plan.json').read_text())
        pairs = {r['query_id']: r for r in json.loads((paper / f'{modality}_pairs.json').read_text())}
        labels = {r['query_id']: r for r in read_jsonl(paper / f'{modality}_labels.jsonl')}
        document_ids = {doc: i for i, doc in enumerate(plan['documents'])}
        queries = plan['queries']
        model = SentenceTransformer(spec['model_path'], device=device, trust_remote_code=modality == 'multimodal')
        model.eval()
        with torch.inference_mode():
            query_embeddings = F.normalize(model.encode([q['query'] for q in queries], batch_size=32,
                convert_to_tensor=True, show_progress_bar=False).float(), dim=1)
            documents = F.normalize(encode_documents(model, plan['documents'], modality, 32, False).float(), dim=1)
            similarities = query_embeddings @ documents.T
            candidates = plan['corpora']['mixed']
            candidate_tensor = torch.tensor(candidates, device=device)
            values, local_ids = similarities[:, candidate_tensor].topk(plan['cutoff'], dim=1)
            retrieved = candidate_tensor[local_ids].cpu().tolist()
            values = values.cpu().tolist()
            positions = torch.arange(len(queries), device=device)
            positive = similarities[positions, [q['positive'] for q in queries]].cpu().tolist()
            gold = similarities[positions, [document_ids[pairs[q['query_id']]['gold']] for q in queries]].cpu().tolist()
            baseline = similarities[positions, [document_ids[pairs[q['query_id']]['baseline']] for q in queries]].cpu().tolist()
        candidates_set = set(candidates)
        per_query = [dict(query_id=q['query_id'],
                          recall=query_recall(ids, q['relevant'], candidates_set),
                          top_k=[[doc, value] for doc, value in zip(ids, scores)],
                          sim_positive=p, sim_gold=g, sim_baseline=b)
                     for q, ids, scores, p, g, b in zip(queries, retrieved, values, positive, gold, baseline)]
        strict = [labels[q['query_id']]['d_baseline'] > 0 for q in queries]
        metrics = pair_metrics(positive, gold, baseline, strict, [q['mixed_source'] for q in queries])
        metrics.update(recall=sum(r['recall'] for r in per_query) / len(per_query),
                       n_queries=len(queries), n_corpus=len(candidates), cutoff=plan['cutoff'])
        save(path, dict(spec=spec, signature=signature, metrics=metrics, queries=per_query,
                        seconds=time.monotonic() - started))
        print(json.dumps(dict(key=spec['key'], **metrics, seconds=round(time.monotonic() - started, 1))), flush=True)
        del model, query_embeddings, documents, similarities
        torch.cuda.empty_cache()


def export(work):
    manifest = json.loads((work / 'manifest.json').read_text())
    signature = digest(work / 'manifest.json')
    rows = []
    for spec in manifest['models']:
        saved = json.loads((work / 'scores' / f"{spec['key']}.json").read_text())
        verify_score(saved, spec, manifest, signature)
        rows.append(dict(modality=spec['modality'], style=spec['style'], alpha=spec['alpha'], V=spec['V'],
                         seed=spec['seed'], negs=spec['negs'], split='test', corpus='paper_50_50_mixed',
                         **saved['metrics'], run_dir=spec['run_dir']))
    for modality in ('text', 'multimodal'):
        selected = [r for r in rows if r['modality'] == modality]
        with (work / f'{modality}_results.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
            writer.writeheader()
            writer.writerows(selected)
    save(work / 'complete.json', dict(models=len(rows), split='test', corpus=manifest['corpus']))
    print(json.dumps({'exported_models': len(rows), 'output': str(work)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', 'export', 'run'))
    parser.add_argument('--work', type=Path, default=Path('logs/retrain/v12-s20-bf16/paper_mixed_eval'))
    parser.add_argument('--paper', type=Path, default=Path('analysis/paired_test'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--gpus', default='0 2 4 6')
    parser.add_argument('--extra-training-run', action='append', type=Path, default=[])
    parser.add_argument('--reuse-evaluation', action='append', type=Path, default=[])
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.work, args.paper, args.all_seeds, args.extra_training_run)
    elif args.stage == 'score':
        score(args.work, args.shard, args.shards, args.device)
    elif args.stage == 'run':
        prepare(args.work, args.paper, args.all_seeds, args.extra_training_run)
        for source in args.reuse_evaluation:
            reuse_scores(args.work, source)
        model_count = len(json.loads((args.work / 'manifest.json').read_text())['models'])
        save(args.work / 'status.json', dict(phase='running', models=model_count))
        workers = []
        handles = []
        gpus = args.gpus.split()
        if not gpus:
            raise ValueError('Supply at least one GPU')
        for shard, gpu in enumerate(gpus):
            handle = (args.work / f'shard_{shard}.log').open('a')
            handles.append(handle)
            command = [sys.executable, '-B', '-u', '-m', 'utils.evaluate_v12_mixed', 'score',
                       '--work', str(args.work), '--shard', str(shard), '--shards', str(len(gpus)),
                       '--device', f'cuda:{gpu}']
            workers.append(subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT))
        codes = [worker.wait() for worker in workers]
        for handle in handles:
            handle.close()
        if any(codes):
            save(args.work / 'status.json', dict(phase='failed', exitcodes=codes))
            raise RuntimeError(f'Evaluation workers failed: {codes}')
        export(args.work)
        save(args.work / 'status.json', dict(phase='complete', models=model_count))
    else:
        export(args.work)


if __name__ == '__main__':
    main()
