"""Evaluate hybrids on the existing paper 50/50 test corpus without training."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from utils.hybrid import WEIGHTS
from utils.paired_test import digest, read_jsonl, save


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'logs/retrain/v12-s20-bf16/paper_mixed_eval'
DEFAULT_WORK = ROOT / 'logs/hybrid/mined_vs_reweighted'


def prepare(source, work, modality, anchor):
    from utils.evaluate_v12_mixed import verify_score

    source_manifest = json.loads((source / 'manifest.json').read_text())
    source_hash = digest(source / 'manifest.json')
    models = [s for s in source_manifest['models'] if s['modality'] == modality]
    anchors = [s for s in models if (s['negs'] != 'labeled' if anchor == 'baseline'
                                   else s['negs'] == 'labeled' and s['alpha'] == 0)]
    baselines = {s['seed']: s for s in anchors}
    gold = [s for s in models if s['negs'] == 'labeled' and s['alpha'] > 0]
    seeds = sorted(baselines)
    if seeds != [42, 43, 44, 45, 46] or len(anchors) != 5 or len(gold) != 600:
        raise ValueError('Expected five anchor seeds and 600 reweighted checkpoints')
    settings = {(s['alpha'], s['V']) for s in gold}
    if len(settings) != 120 or len({(s['alpha'], s['V'], s['seed']) for s in gold}) != 600:
        raise ValueError('Incomplete or duplicate reweighted grid')
    for path, expected in source_manifest['input_hashes'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen evaluation inputs changed')
    for spec in models:
        marker = Path(spec['model_path']) / 'modules.json'
        if marker.stat().st_mtime_ns != spec['model_mtime_ns']:
            raise ValueError('Source checkpoint changed')
        saved = json.loads((source / 'scores' / f"{spec['key']}.json").read_text())
        verify_score(saved, spec, source_manifest, source_hash)
    anchor_label = 'baseline' if anchor == 'baseline' else 'unweighted mined'
    manifest = dict(name='hybrid', modality=modality, anchor=anchor, split='test', corpus=source_manifest['corpus'],
                    paper=source_manifest['paper'], source=str(source), source_manifest_sha256=source_hash,
                    input_hashes=source_manifest['input_hashes'], seeds=seeds, weights=list(WEIGHTS),
                    implementation_hashes={str(ROOT / name): digest(ROOT / name) for name in
                                           ('utils/hybrid.py', 'utils/run_hybrid.py')},
                    averaging_dtype='float32', inference_dtype='float32',
                    score_rule=f'w * reweighted gold cosine similarity + (1-w) * {anchor_label} cosine similarity',
                    parameter_rule=f'w * reweighted gold parameters + (1-w) * {anchor_label} parameters, followed by cosine retrieval',
                    winrate_policy=source_manifest['winrate_policy'], recall_policy=source_manifest['recall_policy'],
                    anchors={str(seed): spec for seed, spec in baselines.items()}, models=gold)
    work.mkdir(parents=True, exist_ok=True)
    path = work / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Hybrid inputs changed; archive existing outputs before a new experiment')
    save(path, manifest)
    return manifest


def reuse_full_scores(work, previous):
    old = json.loads((previous / 'manifest.json').read_text())
    current = json.loads((work / 'manifest.json').read_text())
    if old['modality'] != current['modality']:
        return
    if old['input_hashes'] != current['input_hashes']:
        raise ValueError('Cannot reuse scores from different evaluation inputs')
    old_specs = {s['key']: s for s in old['models']}
    destination = work / 'full_scores'
    destination.mkdir(exist_ok=True)
    count = 0
    for spec in current['models']:
        path = previous / 'full_scores' / f"{spec['key']}.npy"
        target = destination / path.name
        if not path.exists() or target.exists():
            continue
        if old_specs[spec['key']] != spec:
            raise ValueError('Reused full scores refer to a different checkpoint')
        metadata = json.loads(path.with_suffix('.json').read_text())
        if metadata != dict(manifest_sha256=digest(previous / 'manifest.json'), spec=spec):
            raise ValueError('Stale source full-score cache')
        target.hardlink_to(path)
        save(target.with_suffix('.json'), dict(manifest_sha256=digest(work / 'manifest.json'), spec=spec))
        count += 1
    print(json.dumps(dict(reused_full_scores=count, source=str(previous), destination=str(work))), flush=True)


def source_scores(source, spec):
    return json.loads((source / 'scores' / f"{spec['key']}.json").read_text())


def check_endpoint(scores, spec, evaluation, source):
    import numpy as np

    saved = source_scores(source, spec)
    metrics, recall, wins = evaluation.measure(scores)
    np.testing.assert_allclose(recall.cpu().numpy(), [q['recall'] for q in saved['queries']], atol=1e-7, rtol=0)
    for metric in ('recall', 'winrate'):
        np.testing.assert_allclose(metrics[metric], saved['metrics'][metric], atol=1e-7, rtol=0)
    for name, ids in (('positive', evaluation.positive), ('gold', evaluation.gold),
                      ('baseline', evaluation.baseline)):
        actual = scores[evaluation.rows, ids].cpu().numpy()
        np.testing.assert_allclose(actual, [q[f'sim_{name}'] for q in saved['queries']], atol=3e-5, rtol=0)
    return metrics, recall, wins


def verify_model_pair(baseline, gold):
    filenames = ['modules.json', 'sentence_bert_config.json', 'tokenizer.json', 'tokenizer_config.json']
    if baseline['modality'] == 'text':
        filenames += ['1_Pooling/config.json']
    else:
        filenames += ['processor_config.json']
    for filename in filenames:
        if digest(Path(baseline['model_path']) / filename) != digest(Path(gold['model_path']) / filename):
            raise ValueError(f'Incompatible model configuration: {filename}')


def worker(work, method, shard, shards, device):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from utils.hybrid import Evaluation, average_parameters, average_scores, encode_scores

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    manifest = json.loads((work / 'manifest.json').read_text())
    manifest_hash = digest(work / 'manifest.json')
    for path, expected in {**manifest['input_hashes'], **manifest['implementation_hashes']}.items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen evaluation inputs changed')
    source, paper = Path(manifest['source']), Path(manifest['paper'])
    modality = manifest['modality']
    plan = json.loads((paper / f'{modality}_recall_plan.json').read_text())
    pairs = {r['query_id']: r for r in json.loads((paper / f'{modality}_pairs.json').read_text())}
    labels = {r['query_id']: r for r in read_jsonl(paper / f'{modality}_labels.jsonl')}
    evaluation = Evaluation(plan, pairs, labels, device)
    output = work / method
    output.mkdir(exist_ok=True)
    cache = work / 'full_scores'
    cache.mkdir(exist_ok=True)
    local = [s for index, s in enumerate(manifest['models']) if index % shards == shard]
    for seed in manifest['seeds']:
        conditions = [s for s in local if s['seed'] == seed]
        if not conditions:
            continue
        baseline = manifest['anchors'][str(seed)]
        baseline_model = SentenceTransformer(baseline['model_path'], device=device,
                                            trust_remote_code=modality == 'multimodal').float().eval()
        baseline_scores = encode_scores(baseline_model, plan)
        baseline_result = check_endpoint(baseline_scores, baseline, evaluation, source)
        baseline_state = {k: v.detach().clone() for k, v in baseline_model.state_dict().items()}
        for spec in conditions:
            path = output / f"{spec['key']}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['manifest_sha256'] != manifest_hash or saved['method'] != method:
                    raise ValueError('Stale hybrid result')
                if not (output / f"{spec['key']}.npz").is_file():
                    raise ValueError('Missing hybrid query results')
                continue
            started = time.monotonic()
            verify_model_pair(baseline, spec)
            marker = Path(spec['model_path']) / 'modules.json'
            if marker.stat().st_mtime_ns != spec['model_mtime_ns']:
                raise ValueError('Source checkpoint changed')
            gold_model = SentenceTransformer(spec['model_path'], device=device,
                                            trust_remote_code=modality == 'multimodal').float().eval()
            score_cache = cache / f"{spec['key']}.npy"
            metadata = cache / f"{spec['key']}.json"
            if score_cache.exists():
                if json.loads(metadata.read_text()) != dict(manifest_sha256=manifest_hash, spec=spec):
                    raise ValueError('Stale full-score cache')
                gold_scores = torch.from_numpy(np.load(score_cache)).to(device)
            else:
                gold_scores = encode_scores(gold_model, plan)
                check_endpoint(gold_scores, spec, evaluation, source)
                temporary = score_cache.with_suffix('.tmp')
                with temporary.open('wb') as handle:
                    np.save(handle, gold_scores.cpu().numpy())
                temporary.replace(score_cache)
                save(metadata, dict(manifest_sha256=manifest_hash, spec=spec))
            gold_result = check_endpoint(gold_scores, spec, evaluation, source)
            if method == 'parameter_averaging':
                gold_state = {k: v.detach().clone() for k, v in gold_model.state_dict().items()}
                target = gold_model.state_dict()
            rows, recalls, wins = [], [], []
            for weight in WEIGHTS:
                if weight == 0:
                    metrics, per_recall, per_win = baseline_result
                elif weight == 1:
                    metrics, per_recall, per_win = gold_result
                else:
                    if method == 'score_averaging':
                        scores = average_scores(baseline_scores, gold_scores, weight)
                    else:
                        average_parameters(target, baseline_state, gold_state, weight)
                        scores = encode_scores(gold_model, plan)
                    metrics, per_recall, per_win = evaluation.measure(scores)
                    del scores
                rows.append(dict(w=weight, **metrics))
                recalls.append(per_recall.cpu().numpy())
                wins.append(per_win.cpu().numpy())
            npz_path = output / f"{spec['key']}.npz"
            temporary = npz_path.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, weights=np.array(WEIGHTS), recall=np.array(recalls),
                                    winrate=np.array(wins), strict=evaluation.strict.cpu().numpy(),
                                    query_ids=np.array([q['query_id'] for q in plan['queries']]))
            temporary.replace(npz_path)
            save(path, dict(manifest_sha256=manifest_hash, method=method, spec=spec, baseline=baseline,
                            metrics=rows, seconds=time.monotonic() - started))
            print(json.dumps(dict(method=method, key=spec['key'], seed=seed, alpha=spec['alpha'],
                                  V=spec['V'], seconds=round(time.monotonic() - started, 1))), flush=True)
            del gold_model, gold_scores
            if method == 'parameter_averaging':
                del gold_state, target
        del baseline_model, baseline_state, baseline_scores
        torch.cuda.empty_cache()


def progress(work, phase, **details):
    payload = dict(phase=phase, updated_at=datetime.now(timezone.utc).isoformat(), **details)
    save(work / 'status.json', payload)
    print(json.dumps(payload), flush=True)


def notify(thread, message):
    if thread:
        subprocess.run(['codex', 'queue', '--thread', thread, '--message', message, '--resume'], check=True)


def run(args):
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifests = {}
        for modality in args.modalities:
            destination = work / modality
            manifests[modality] = prepare(args.source.resolve(), destination, modality, args.anchor)
            for previous in args.reuse_scores_from:
                reuse_full_scores(destination, previous.resolve())
        for method in ('score_averaging', 'parameter_averaging'):
            for modality in args.modalities:
                destination = work / modality
                manifest = manifests[modality]
                output = destination / method
                output.mkdir(exist_ok=True)
                progress(work, method, modality=modality, conditions=len(manifest['models']), weights=len(WEIGHTS))
                progress(destination, method, conditions=len(manifest['models']), weights=len(WEIGHTS))
                processes, handles = [], []
                for shard, gpu in enumerate(args.gpus):
                    handle = (output / f'worker-{shard}.log').open('a')
                    command = [sys.executable, '-B', '-u', '-m', 'utils.run_hybrid', 'worker',
                               '--work', str(destination), '--method', method, '--shard', str(shard),
                               '--shards', str(len(args.gpus)), '--device', f'cuda:{gpu}']
                    handles.append(handle)
                    processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
                codes = [process.wait() for process in processes]
                for handle in handles:
                    handle.close()
                if any(code != 0 for code in codes):
                    progress(work, 'failed', method=method, modality=modality, exitcodes=codes)
                    notify(args.thread, f'Hybrid {modality} {method} failed. Inspect {output}/worker-*.log; report without restarting.')
                    raise RuntimeError(f'Hybrid {modality} {method} workers failed: {codes}')
                subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.plot_hybrid', '--work', str(destination),
                                '--method', method], cwd=ROOT, check=True)
                progress(destination, method + '_complete', conditions=len(manifest['models']), weights=len(WEIGHTS))
                notify(args.thread, f'Requested {modality} mined-versus-reweighted hybrid {method} completed. '
                       f'Verify {output}/complete.json and show actual PNG paths from {output}. '
                       'w=0 is unweighted GOLD mining; w=1 is reweighted GOLD. These are 120 settings, five seeds, '
                       'w=-1.5 to 1.5 in 0.1 steps on the existing paper 50/50 TEST corpus. Do not select a winner '
                       'or change ongoing hybrid evaluation.')
        progress(work, 'complete', methods=2, modalities=args.modalities, conditions=600, weights=31)
        save(work / 'complete.json', dict(methods=2, modalities=args.modalities,
             settings_per_modality=120, seeds=5, weights=31, split='test'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--gpus', nargs='+', type=int, default=list(range(8)))
    parser.add_argument('--modalities', nargs='+', choices=('text', 'multimodal'), default=['text', 'multimodal'])
    parser.add_argument('--anchor', choices=('baseline', 'mined'), default='mined')
    parser.add_argument('--reuse-scores-from', nargs='*', type=Path, default=[])
    parser.add_argument('--thread')
    parser.add_argument('--method', choices=('score_averaging', 'parameter_averaging'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.action == 'worker':
        if args.method is None:
            parser.error('--method is required for workers')
        worker(args.work.resolve(), args.method, args.shard, args.shards, args.device)
    else:
        run(args)


if __name__ == '__main__':
    main()
