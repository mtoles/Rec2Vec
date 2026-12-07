"""Re-evaluate completed image hybrids at additional recall cutoffs."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from utils.hybrid import WEIGHTS
from utils.paired_test import digest, read_jsonl, save
from utils.run_hybrid import ROOT, check_endpoint, notify, progress, verify_model_pair


CUTOFFS = (5, 10)
DEFAULT_WORK = ROOT / 'logs/hybrid/mined_vs_reweighted/multimodal'


def verify_inputs(work):
    manifest = json.loads((work / 'manifest.json').read_text())
    for path, expected in {**manifest['input_hashes'], **manifest['implementation_hashes']}.items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen hybrid inputs or inference implementation changed')
    if manifest['modality'] != 'multimodal' or manifest['anchor'] != 'mined':
        raise ValueError('Expected the mined-versus-reweighted image experiment')
    for spec in [*manifest['models'], *manifest['anchors'].values()]:
        if (Path(spec['model_path']) / 'modules.json').stat().st_mtime_ns != spec['model_mtime_ns']:
            raise ValueError('Source checkpoint changed')
    return manifest


def prepare(work):
    import pandas as pd
    from utils.evaluate_v12_mixed import verify_score
    from utils.paired_recall import query_recall

    original = verify_inputs(work)
    source = Path(original['source'])
    source_manifest = json.loads((source / 'manifest.json').read_text())
    source_hash = digest(source / 'manifest.json')
    if source_hash != original['source_manifest_sha256']:
        raise ValueError('Source evaluation manifest changed')
    plan = json.loads((Path(original['paper']) / 'multimodal_recall_plan.json').read_text())
    candidates = set(plan['corpora']['mixed'])
    records = {cutoff: [] for cutoff in CUTOFFS}
    controls = [s for s in source_manifest['models'] if s['modality'] == 'multimodal' and s['alpha'] == 0]
    if len(controls) != 10:
        raise ValueError('Expected five seeds for each reference condition')
    for spec in controls:
        saved = json.loads((source / 'scores' / f"{spec['key']}.json").read_text())
        verify_score(saved, spec, source_manifest, source_hash)
        if [q['query_id'] for q in saved['queries']] != [q['query_id'] for q in plan['queries']]:
            raise ValueError('Reference query populations differ')
        for cutoff in CUTOFFS:
            values = [query_recall([doc for doc, score in result['top_k'][:cutoff]], query['relevant'], candidates)
                      for result, query in zip(saved['queries'], plan['queries'])]
            records[cutoff].append(dict(alpha=0, V=spec['V'], style=spec['style'], negs=spec['negs'],
                seed=spec['seed'], winrate=saved['metrics']['winrate'], recall=sum(values) / len(values)))
    for cutoff in CUTOFFS:
        destination = work / f'recall_at_{cutoff}'
        destination.mkdir(exist_ok=True)
        reference = destination / 'reference_results.csv'
        content = pd.DataFrame(records[cutoff]).to_csv(index=False)
        if reference.exists() and reference.read_text() != content:
            raise ValueError('Reference results changed; archive the previous evaluation')
        reference.write_text(content)
        manifest = dict(original, recall_cutoff=cutoff, reference_results=str(reference),
                        reference_results_sha256=digest(reference),
                        parent_hybrid_work=str(work), parent_manifest_sha256=digest(work / 'manifest.json'),
                        cutoff_implementation_sha256=digest(Path(__file__)))
        path = destination / 'manifest.json'
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError('Recall-cutoff evaluation inputs changed')
        save(path, manifest)


def recall_from_rankings(retrieved, evaluation, cutoff):
    import torch

    rows = torch.arange(retrieved.shape[1], device=retrieved.device)[None, :, None]
    relevant = evaluation.relevant[rows, retrieved[:, :, :cutoff]]
    return relevant.sum(dim=2) / evaluation.relevant_counts[None, :]


def export_condition(work, method, spec, retrieved, original, evaluation, elapsed):
    import numpy as np
    import torch

    tensor = torch.as_tensor(retrieved, device=evaluation.candidates.device, dtype=torch.long)
    for cutoff in CUTOFFS:
        destination = work / f'recall_at_{cutoff}' / method
        destination.mkdir(exist_ok=True)
        signature = digest(destination.parent / 'manifest.json')
        per_recall = recall_from_rankings(tensor, evaluation, cutoff).cpu().numpy()
        rows = [dict(w=weight, winrate=original['metrics'][i]['winrate'],
                     recall=float(per_recall[i].astype('float64').mean()))
                for i, weight in enumerate(WEIGHTS)]
        npz_path = destination / f"{spec['key']}.npz"
        temporary = npz_path.with_suffix('.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, weights=np.array(WEIGHTS), recall=per_recall)
        temporary.replace(npz_path)
        save(destination / f"{spec['key']}.json", dict(manifest_sha256=signature, method=method,
            spec=spec, baseline=original['baseline'], recall_cutoff=cutoff, metrics=rows, seconds=elapsed))


def worker(work, method, shard, shards, device):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from utils.hybrid import Evaluation, average_parameters, average_scores, encode_scores

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    manifest = verify_inputs(work)
    signature = digest(work / 'manifest.json')
    for cutoff in CUTOFFS:
        target = json.loads((work / f'recall_at_{cutoff}/manifest.json').read_text())
        if (target['cutoff_implementation_sha256'] != digest(Path(__file__))
                or digest(Path(target['reference_results'])) != target['reference_results_sha256']):
            raise ValueError('Recall-cutoff implementation or reference results changed')
    paper = Path(manifest['paper'])
    plan = json.loads((paper / 'multimodal_recall_plan.json').read_text())
    if plan['cutoff'] != 20:
        raise ValueError('Expected the frozen Recall@20 plan')
    pairs = {r['query_id']: r for r in json.loads((paper / 'multimodal_pairs.json').read_text())}
    labels = {r['query_id']: r for r in read_jsonl(paper / 'multimodal_labels.jsonl')}
    evaluation = Evaluation(plan, pairs, labels, device)
    source = Path(manifest['source'])
    cache = work / 'retrieval_rankings' / method
    cache.mkdir(parents=True, exist_ok=True)
    local = [spec for i, spec in enumerate(manifest['models']) if i % shards == shard]
    for seed in manifest['seeds']:
        conditions = [s for s in local if s['seed'] == seed]
        if not conditions:
            continue
        baseline = manifest['anchors'][str(seed)]
        model = SentenceTransformer(baseline['model_path'], device=device, trust_remote_code=True).float().eval()
        baseline_scores = encode_scores(model, plan)
        check_endpoint(baseline_scores, baseline, evaluation, source)
        baseline_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        for spec in conditions:
            started = time.monotonic()
            original_path = work / method / f"{spec['key']}.json"
            original = json.loads(original_path.read_text())
            if original['manifest_sha256'] != signature or original['spec'] != spec:
                raise ValueError('Stale source hybrid results')
            ranking_path = cache / f"{spec['key']}.npz"
            metadata_path = ranking_path.with_suffix('.json')
            metadata = dict(parent_manifest_sha256=signature, spec=spec, method=method,
                            cutoff=20, implementation_sha256=digest(Path(__file__)))
            if ranking_path.exists():
                if json.loads(metadata_path.read_text()) != metadata:
                    raise ValueError('Stale retrieval ranking cache')
                with np.load(ranking_path) as stored:
                    retrieved = stored['retrieved']
            else:
                verify_model_pair(baseline, spec)
                score_path = work / 'full_scores' / f"{spec['key']}.npy"
                if json.loads(score_path.with_suffix('.json').read_text()) != dict(manifest_sha256=signature, spec=spec):
                    raise ValueError('Stale full-score cache')
                gold_scores = torch.from_numpy(np.load(score_path)).to(device)
                check_endpoint(gold_scores, spec, evaluation, source)
                if method == 'parameter_averaging':
                    gold_model = SentenceTransformer(spec['model_path'], device=device, trust_remote_code=True).float().eval()
                    gold_state = {name: value.detach().clone() for name, value in gold_model.state_dict().items()}
                    target = gold_model.state_dict()
                with np.load(work / method / f"{spec['key']}.npz") as stored:
                    old_recall, old_wins = stored['recall'], stored['winrate']
                    if stored['query_ids'].tolist() != [q['query_id'] for q in plan['queries']]:
                        raise ValueError('Source hybrid query populations differ')
                rankings = []
                for index, weight in enumerate(WEIGHTS):
                    if weight == 0:
                        scores = baseline_scores
                    elif weight == 1:
                        scores = gold_scores
                    elif method == 'score_averaging':
                        scores = average_scores(baseline_scores, gold_scores, weight)
                    else:
                        average_parameters(target, baseline_state, gold_state, weight)
                        scores = encode_scores(gold_model, plan)
                    local_ids = scores[:, evaluation.candidates].topk(20, dim=1).indices
                    ids = evaluation.candidates[local_ids]
                    positive = scores[evaluation.rows, evaluation.positive]
                    gold = scores[evaluation.rows, evaluation.gold]
                    alternative = scores[evaluation.rows, evaluation.baseline]
                    wins = ((positive > gold).float() + (positive > alternative).float()) / 2
                    np.testing.assert_allclose(wins.cpu().numpy(), old_wins[index], atol=0, rtol=0)
                    recall = recall_from_rankings(ids[None, :, :], evaluation, 20)[0]
                    np.testing.assert_allclose(recall.cpu().numpy(), old_recall[index], atol=1e-7, rtol=0)
                    rankings.append(ids.cpu().numpy().astype('int32'))
                retrieved = np.array(rankings)
                temporary = ranking_path.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    np.savez_compressed(handle, retrieved=retrieved, weights=np.array(WEIGHTS),
                                        query_ids=np.array([q['query_id'] for q in plan['queries']]))
                temporary.replace(ranking_path)
                save(metadata_path, metadata)
                del gold_scores, scores
                if method == 'parameter_averaging':
                    del gold_model, gold_state, target
            elapsed = time.monotonic() - started
            export_condition(work, method, spec, retrieved, original, evaluation, elapsed)
            print(json.dumps(dict(method=method, key=spec['key'], cutoffs=list(CUTOFFS),
                                  seconds=round(time.monotonic() - started, 1))), flush=True)
        del model, baseline_state, baseline_scores
        torch.cuda.empty_cache()


def run(args):
    work = args.work.resolve()
    with (work / 'recall_cutoffs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(work)
        log_root = work / 'recall_cutoff_evaluation'
        log_root.mkdir(exist_ok=True)
        for method in ('score_averaging', 'parameter_averaging'):
            progress(log_root, method, models=600, cutoffs=list(CUTOFFS))
            processes, handles = [], []
            for shard, gpu in enumerate(args.gpus):
                handle = (log_root / f'{method}-worker-{shard}.log').open('a')
                command = [sys.executable, '-B', '-u', '-m', 'utils.evaluate_hybrid_cutoffs', 'worker',
                           '--work', str(work), '--method', method, '--shard', str(shard),
                           '--shards', str(len(args.gpus)), '--device', f'cuda:{gpu}']
                handles.append(handle)
                processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
            codes = [process.wait() for process in processes]
            for handle in handles:
                handle.close()
            if any(code != 0 for code in codes):
                progress(log_root, 'failed', method=method, exitcodes=codes)
                notify(args.thread, f'Image hybrid Recall@5/10 evaluation failed in {method}. Inspect {log_root}; do not restart.')
                raise RuntimeError(f'Recall-cutoff workers failed: {codes}')
            for cutoff in CUTOFFS:
                destination = work / f'recall_at_{cutoff}'
                subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.plot_hybrid', '--work', str(destination),
                                '--method', method], cwd=ROOT, check=True)
            notify(args.thread, f'Requested image hybrid {method} Recall@5 and Recall@10 evaluations and plots completed. '
                   f'Verify complete.json under {work}/recall_at_5/{method} and {work}/recall_at_10/{method}. '
                   'Show actual PNG paths for metrics versus w and win rate versus recall at both cutoffs. '
                   'Each has 120 settings, five seeds, and 31 w values on the existing paper 50/50 TEST corpus. '
                   'Do not select a winner or change ongoing evaluation.')
        progress(log_root, 'complete', models=600, methods=2, cutoffs=list(CUTOFFS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--gpus', nargs='+', type=int, default=list(range(8)))
    parser.add_argument('--thread')
    parser.add_argument('--method', choices=('score_averaging', 'parameter_averaging'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.action == 'run':
        run(args)
    else:
        if args.method is None:
            parser.error('--method is required for workers')
        worker(args.work.resolve(), args.method, args.shard, args.shards, args.device)


if __name__ == '__main__':
    main()
