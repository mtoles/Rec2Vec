"""Evaluate additional hybrid recall cutoffs and cache deeper retrieval rankings."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from utils.evaluate_hybrid_cutoffs import recall_from_rankings
from utils.hybrid import WEIGHTS
from utils.paired_test import digest, read_jsonl, save
from utils.run_hybrid import ROOT, check_endpoint, notify, progress, verify_model_pair


DEFAULT_WORK = ROOT / 'logs/hybrid/mined_vs_reweighted/text'


def inputs(work, device):
    from utils.hybrid import Evaluation

    manifest = json.loads((work / 'manifest.json').read_text())
    for path, expected in {**manifest['input_hashes'], **manifest['implementation_hashes']}.items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen hybrid inputs or inference implementation changed')
    if manifest['modality'] not in ('text', 'multimodal') or manifest['anchor'] != 'mined':
        raise ValueError('Expected a mined-versus-reweighted experiment')
    modality = manifest['modality']
    paper = Path(manifest['paper'])
    plan = json.loads((paper / f'{modality}_recall_plan.json').read_text())
    if plan['cutoff'] != (5 if modality == 'text' else 20):
        raise ValueError('Unexpected frozen recall plan cutoff')
    pairs = {r['query_id']: r for r in json.loads((paper / f'{modality}_pairs.json').read_text())}
    labels = {r['query_id']: r for r in read_jsonl(paper / f'{modality}_labels.jsonl')}
    return manifest, plan, Evaluation(plan, pairs, labels, device)


def prepare(work, device, cutoff, rank_depth):
    import numpy as np
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer
    from utils.hybrid import encode_scores

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    parent, plan, evaluation = inputs(work, device)
    if not 0 < cutoff <= rank_depth <= len(plan['corpora']['mixed']):
        raise ValueError('Invalid recall cutoff or cached ranking depth')
    target = work / f'recall_at_{cutoff}'
    target.mkdir(exist_ok=True)
    cache = work / 'control_full_scores'
    cache.mkdir(exist_ok=True)
    source = Path(parent['source'])
    source_manifest = json.loads((source / 'manifest.json').read_text())
    if digest(source / 'manifest.json') != parent['source_manifest_sha256']:
        raise ValueError('Source evaluation manifest changed')
    controls = [s for s in source_manifest['models'] if s['modality'] == parent['modality'] and s['alpha'] == 0]
    if len(controls) != 10:
        raise ValueError('Expected two five-seed reference conditions')
    rows = []
    for spec in controls:
        marker = Path(spec['model_path']) / 'modules.json'
        if marker.stat().st_mtime_ns != spec['model_mtime_ns']:
            raise ValueError('Reference checkpoint changed')
        path = cache / f"{spec['key']}.npy"
        metadata = dict(parent_manifest_sha256=digest(work / 'manifest.json'), spec=spec)
        if not path.exists():
            for previous in sorted(work.glob(f"recall_at_*/control_full_scores/{spec['key']}.npy")):
                if json.loads(previous.with_suffix('.json').read_text()) != metadata:
                    raise ValueError('Stale reusable reference score cache')
                path.hardlink_to(previous)
                save(path.with_suffix('.json'), metadata)
                break
        if path.exists():
            if json.loads(path.with_suffix('.json').read_text()) != metadata:
                raise ValueError('Stale reference score cache')
            scores = torch.from_numpy(np.load(path)).to(device)
        else:
            model = SentenceTransformer(spec['model_path'], device=device,
                                        trust_remote_code=parent['modality'] == 'multimodal').float().eval()
            scores = encode_scores(model, plan)
            check_endpoint(scores, spec, evaluation, source)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.save(handle, scores.cpu().numpy())
            temporary.replace(path)
            save(path.with_suffix('.json'), metadata)
            del model
        metrics, _, _ = check_endpoint(scores, spec, evaluation, source)
        ids = evaluation.candidates[scores[:, evaluation.candidates].topk(rank_depth, dim=1).indices]
        recall = recall_from_rankings(ids[None, :, :], evaluation, cutoff)[0]
        rows.append(dict(alpha=0, V=spec['V'], style=spec['style'], negs=spec['negs'], seed=spec['seed'],
                         winrate=metrics['winrate'], recall=recall.double().mean().item()))
        print(json.dumps(dict(reference=spec['key'], recall_cutoff=cutoff)), flush=True)
        del scores
    reference = target / 'reference_results.csv'
    content = pd.DataFrame(rows).to_csv(index=False)
    if reference.exists() and reference.read_text() != content:
        raise ValueError('Reference results changed; archive the previous evaluation')
    reference.write_text(content)
    manifest = dict(parent, recall_cutoff=cutoff, cached_rank_depth=rank_depth, reference_results=str(reference),
                    reference_results_sha256=digest(reference), parent_hybrid_work=str(work),
                    parent_manifest_sha256=digest(work / 'manifest.json'),
                    cutoff_implementation_sha256=digest(Path(__file__)))
    path = target / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Recall evaluation inputs changed')
    save(path, manifest)


def worker(work, method, shard, shards, device, cutoff, rank_depth):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from utils.hybrid import average_parameters, average_scores, encode_scores

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    parent, plan, evaluation = inputs(work, device)
    target = work / f'recall_at_{cutoff}'
    signature = digest(work / 'manifest.json')
    manifest = json.loads((target / 'manifest.json').read_text())
    if (manifest['cutoff_implementation_sha256'] != digest(Path(__file__))
            or manifest['reference_results_sha256'] != digest(Path(manifest['reference_results']))):
        raise ValueError('Recall implementation or reference results changed')
    output = target / method
    output.mkdir(exist_ok=True)
    cache = work / f'retrieval_rankings_top{rank_depth}' / method
    cache.mkdir(parents=True, exist_ok=True)
    local = [spec for i, spec in enumerate(parent['models']) if i % shards == shard]
    for seed in parent['seeds']:
        conditions = [s for s in local if s['seed'] == seed]
        if not conditions:
            continue
        baseline = parent['anchors'][str(seed)]
        baseline_scores = torch.from_numpy(np.load(work / 'control_full_scores' / f"{baseline['key']}.npy")).to(device)
        if method == 'parameter_averaging':
            model = SentenceTransformer(baseline['model_path'], device=device,
                                        trust_remote_code=parent['modality'] == 'multimodal').float().eval()
            baseline_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        for spec in conditions:
            started = time.monotonic()
            original = json.loads((work / method / f"{spec['key']}.json").read_text())
            if original['manifest_sha256'] != signature or original['spec'] != spec:
                raise ValueError('Stale source hybrid results')
            path = cache / f"{spec['key']}.npz"
            metadata = dict(parent_manifest_sha256=signature, spec=spec, method=method,
                            cutoff=rank_depth, implementation_sha256=digest(Path(__file__)))
            with np.load(work / method / f"{spec['key']}.npz") as stored:
                old_recall, old_wins = stored['recall'], stored['winrate']
                strict, query_ids = stored['strict'], stored['query_ids']
                if query_ids.tolist() != [q['query_id'] for q in plan['queries']]:
                    raise ValueError('Source hybrid query populations differ')
            if path.exists():
                if json.loads(path.with_suffix('.json').read_text()) != metadata:
                    raise ValueError('Stale retrieval ranking cache')
                with np.load(path) as stored:
                    rankings = stored['retrieved']
            else:
                verify_model_pair(baseline, spec)
                if (Path(spec['model_path']) / 'modules.json').stat().st_mtime_ns != spec['model_mtime_ns']:
                    raise ValueError('Checkpoint changed')
                score_path = work / 'full_scores' / f"{spec['key']}.npy"
                if json.loads(score_path.with_suffix('.json').read_text()) != dict(manifest_sha256=signature, spec=spec):
                    raise ValueError('Stale full-score cache')
                gold_scores = torch.from_numpy(np.load(score_path)).to(device)
                if method == 'parameter_averaging':
                    gold_model = SentenceTransformer(spec['model_path'], device=device,
                                                     trust_remote_code=parent['modality'] == 'multimodal').float().eval()
                    gold_state = {name: value.detach().clone() for name, value in gold_model.state_dict().items()}
                    state = gold_model.state_dict()
                values = []
                for index, weight in enumerate(WEIGHTS):
                    if weight == 0:
                        scores = baseline_scores
                    elif weight == 1:
                        scores = gold_scores
                    elif method == 'score_averaging':
                        scores = average_scores(baseline_scores, gold_scores, weight)
                    else:
                        average_parameters(state, baseline_state, gold_state, weight)
                        scores = encode_scores(gold_model, plan)
                    _, recall, wins = evaluation.measure(scores)
                    np.testing.assert_allclose(recall.cpu().numpy(), old_recall[index], atol=1e-7, rtol=0)
                    np.testing.assert_allclose(wins.cpu().numpy(), old_wins[index], atol=0, rtol=0)
                    ids = evaluation.candidates[scores[:, evaluation.candidates].topk(rank_depth, dim=1).indices]
                    values.append(ids.cpu().numpy().astype('int32'))
                rankings = np.array(values)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    np.savez_compressed(handle, retrieved=rankings, weights=np.array(WEIGHTS), query_ids=query_ids)
                temporary.replace(path)
                save(path.with_suffix('.json'), metadata)
                del scores, gold_scores
                if method == 'parameter_averaging':
                    del gold_model, gold_state, state
            recall = recall_from_rankings(torch.as_tensor(rankings, device=device, dtype=torch.long), evaluation, cutoff).cpu().numpy()
            rows = [dict(w=weight, winrate=original['metrics'][i]['winrate'],
                         recall=float(recall[i].astype('float64').mean())) for i, weight in enumerate(WEIGHTS)]
            npz_path = output / f"{spec['key']}.npz"
            temporary = npz_path.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, recall=recall, winrate=old_wins, weights=np.array(WEIGHTS),
                                    strict=strict, query_ids=query_ids)
            temporary.replace(npz_path)
            elapsed = time.monotonic() - started
            save(output / f"{spec['key']}.json", dict(manifest_sha256=digest(target / 'manifest.json'), method=method,
                 spec=spec, baseline=baseline, recall_cutoff=cutoff, metrics=rows, seconds=elapsed))
            print(json.dumps(dict(method=method, key=spec['key'], seconds=round(elapsed, 1))), flush=True)
        del baseline_scores
        if method == 'parameter_averaging':
            del model, baseline_state
        torch.cuda.empty_cache()


def run(args):
    work = args.work.resolve()
    log_root = work / f'recall{args.cutoff}_evaluation'
    log_root.mkdir(exist_ok=True)
    with (log_root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress(log_root, 'reference_inference', models=10)
        prepare(work, f'cuda:{args.gpus[0]}', args.cutoff, args.rank_depth)
        modality = json.loads((work / 'manifest.json').read_text())['modality']
        for method in ('score_averaging', 'parameter_averaging'):
            if method == 'parameter_averaging':
                for predecessor in args.after:
                    progress(log_root, 'waiting_for_previous_evaluation', path=str(predecessor))
                    with predecessor.open('a') as previous:
                        fcntl.flock(previous, fcntl.LOCK_EX)
            progress(log_root, method, models=600, cutoff=args.cutoff)
            gpus = args.gpus[:2] if method == 'score_averaging' else args.gpus
            processes, handles = [], []
            for shard, gpu in enumerate(gpus):
                handle = (log_root / f'{method}-worker-{shard}.log').open('a')
                command = [sys.executable, '-B', '-u', '-m', 'utils.evaluate_hybrid_recall', 'worker',
                           '--work', str(work), '--method', method, '--shard', str(shard),
                           '--shards', str(len(gpus)), '--device', f'cuda:{gpu}',
                           '--cutoff', str(args.cutoff), '--rank-depth', str(args.rank_depth)]
                handles.append(handle)
                processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
            codes = [process.wait() for process in processes]
            for handle in handles:
                handle.close()
            if any(code != 0 for code in codes):
                progress(log_root, 'failed', method=method, exitcodes=codes)
                notify(args.thread, f'{modality} hybrid Recall@{args.cutoff} {method} failed. Inspect {log_root}; do not restart.')
                raise RuntimeError(f'Recall workers failed: {codes}')
            destination = work / f'recall_at_{args.cutoff}'
            subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.plot_hybrid', '--work', str(destination),
                            '--method', method], cwd=ROOT, check=True)
            notify(args.thread, f'Requested {modality} hybrid Recall@{args.cutoff} {method} evaluation and plots completed. '
                   f'Verify {destination}/{method}/complete.json and show actual PNG paths for metrics versus w '
                   'and win rate versus recall. There are 120 settings, five seeds and 31 w values on the existing '
                   'paper 50/50 TEST corpus. Do not select a winner or change ongoing evaluation.')
        progress(log_root, 'complete', methods=2, models=600, cutoff=args.cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--gpus', nargs='+', type=int, default=list(range(8)))
    parser.add_argument('--after', type=Path, nargs='*', default=[])
    parser.add_argument('--cutoff', type=int, default=25)
    parser.add_argument('--rank-depth', type=int, default=100)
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
        worker(args.work.resolve(), args.method, args.shard, args.shards, args.device, args.cutoff, args.rank_depth)


if __name__ == '__main__':
    main()
