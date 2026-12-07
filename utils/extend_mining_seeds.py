"""Extend matched unweighted mining controls and test improvement over training seeds."""

import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from utils.paired_test import digest, save
from utils.training_plan import Condition, write_conditions

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'logs/retrain/v12-s20-bf16'
HYBRID = ROOT / 'logs/hybrid/mined_vs_reweighted'
DEFAULT_WORK = ROOT / 'logs/retrain/mining-21seeds'
METRICS = ('triple_complete', 'pairwise_precision')
NEW_SEEDS = tuple(range(47, 63))
ALL_SEEDS = tuple(range(42, 63))

TRAIN_STAGE = '''
import json
from pathlib import Path
import sys
from utils.paired_test import digest
from utils.retrain_signed_v12 import verify_sources
from utils.retrain_v12_bf16 import verify_models
from utils.retrain_paper import run_phase, save_json
from utils.training_plan import read_conditions
work = Path(sys.argv[1])
config = json.loads((work / 'config.json').read_text())
verify_sources(Path.cwd())
for path, expected in config['dataset_states'].items():
    if digest(Path(path)) != expected:
        raise ValueError('Frozen training dataset changed: ' + path)
rows = read_conditions(work / 'extra_seeds.tsv')
run_phase('extra_seeds', rows, config, work)
verify_models(rows, config)
save_json(work / 'training_complete.json', dict(models=len(rows), seeds=list(range(47, 63))))
'''


def conditions():
    rows = []
    for seed in NEW_SEEDS:
        for modality in ('text', 'multimodal'):
            rows.extend((Condition(modality, 'infonce-2b-s20-bf16', V=1, alpha=0., seed=seed,
                                   negs='baseline-bm25' if modality == 'text' else 'baseline'),
                         Condition(modality, 'infonce-v12-s20-bf16', V=1, alpha=0., seed=seed)))
    return rows


def exact_p_greater(differences):
    differences = np.asarray(differences)
    if differences.ndim != 1 or not len(differences) or not np.issubdtype(differences.dtype, np.integer):
        raise ValueError('Expected a nonempty vector of integer matched-seed win differences')
    if len(differences) > 21:
        raise ValueError('Exact enumeration supports at most 21 seed pairs')
    observed = differences.sum()
    nonzero = differences[differences != 0].astype(np.int64)
    total, exceed = 1 << len(nonzero), 0
    for start in range(0, total, 65536):
        numbers = np.arange(start, min(start + 65536, total), dtype=np.uint32)
        bits = ((numbers[:, None] >> np.arange(len(nonzero), dtype=np.uint32)) & 1).astype(np.int8)
        values = (2 * bits - 1) @ nonzero
        exceed += int(np.count_nonzero(values >= observed))
    return exceed / total



def win_counts(scores, strict):
    from utils.evaluate_hybrid_ordering import ordering_metrics

    metrics = ordering_metrics(scores, strict)
    selected = scores[strict]
    positive_hard = selected[:, :1] > selected[:, 1:3]
    hard_easy = selected[:, 1:3] > selected[:, 3:4]
    counts = dict(triple_complete=int((positive_hard & hard_easy).sum()),
                  pairwise_precision=int(positive_hard.sum()))
    denominator = 2 * int(strict.sum())
    if counts['triple_complete'] / denominator != metrics['triple_complete']:
        raise ValueError('Triple count differs from metric definition')
    if counts['pairwise_precision'] / denominator != metrics['winrate']:
        raise ValueError('Pairwise count differs from metric definition')
    return dict(counts=counts, denominator=denominator,
                metrics={name: counts[name] / denominator for name in METRICS})


def prepare(work):
    work.mkdir(parents=True, exist_ok=True)
    original = json.loads((ORIGINAL / 'config.json').read_text())
    frozen = json.loads((ORIGINAL / 'source/source_manifest.json').read_text())
    if original['sources'] != frozen:
        raise ValueError('Original source manifest differs from its training configuration')
    source = work / 'source'
    source.mkdir(exist_ok=True)
    for relative, expected in frozen['hashes'].items():
        old, target = ORIGINAL / 'source' / relative, source / relative
        if digest(old) != expected:
            raise ValueError('Original frozen source changed: ' + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != expected:
                raise ValueError('Extension source differs: ' + relative)
        else:
            shutil.copy2(old, target)
    for name in ('.venv', 'dataset', 'logs', 'models', 'human_study'):
        target = source / name
        if not target.is_symlink():
            target.symlink_to(ROOT / name, target_is_directory=True)
        if target.resolve() != (ROOT / name).resolve():
            raise ValueError('Unexpected source link: ' + name)
    save(source / 'source_manifest.json', frozen)
    config = dict(original, run_id=work.name, models_root=str(ROOT / 'models' / work.name),
                  gpus='0 1 2 3 4 5 6 7', jobs_per_gpu=2)
    config_path = work / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Extension config changed')
    save(config_path, config)
    shutil.copy2(ORIGINAL / 'paper.sh', work / 'paper.sh')
    write_conditions(work / 'extra_seeds.tsv', conditions())
    old_manifest = json.loads((ORIGINAL / 'paper_mixed_eval/manifest.json').read_text())
    specs = []
    for spec in old_manifest['models']:
        if spec['alpha'] == 0:
            specs.append(dict(spec, origin='existing'))
    if len(specs) != 20:
        raise ValueError('Expected 20 existing control checkpoints')
    for condition in conditions():
        run = Path(config['models_root']) / condition.run_name(config['bases'], config['note'])
        specs.append(dict(key=f'new-{condition.modality}-{condition.negs}-{condition.seed}', **asdict(condition),
                          run_dir=str(run), model_path=str(run / 'final'), origin='new'))
    inputs = {}
    for modality in ('text', 'multimodal'):
        for path in (HYBRID / modality / 'manifest.json', HYBRID / modality / 'ordering/manifest.json'):
            inputs[str(path)] = digest(path)
        frozen_ordering = json.loads((HYBRID / modality / 'ordering/manifest.json').read_text())
        if frozen_ordering['query_ids'] != [q['query_id'] for q in json.loads(
                (Path(old_manifest['paper']) / f'{modality}_recall_plan.json').read_text())['queries']]:
            raise ValueError('Existing ordering query population differs')
    inputs.update(old_manifest['input_hashes'])
    manifest = dict(models=specs, existing_seeds=list(range(42, 47)), new_seeds=list(NEW_SEEDS),
        all_seeds=list(ALL_SEEDS), training_source_sha256=digest(source / 'source_manifest.json'),
        training_config_sha256=digest(config_path), input_hashes=inputs,
        test='Exact one-sided matched-seed sign-flip permutation test; alternative mining > baseline',
        primary_population='21 matched training seeds on the fixed existing test query population',
        secondary_population='16 new seeds, reported separately from the exploratory original five',
        metrics=list(METRICS), implementation_sha256=digest(Path(__file__)))
    path = work / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Extension manifest changed; use a new work directory')
    save(path, manifest)
    print(json.dumps(dict(phase='prepared', new_models=64, total_models=84, seeds=21)), flush=True)


def verify_inputs(work):
    manifest = json.loads((work / 'manifest.json').read_text())
    if manifest['implementation_sha256'] != digest(Path(__file__)):
        raise ValueError('Extension evaluator changed')
    for path, expected in manifest['input_hashes'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen evaluation input changed: ' + path)
    return manifest


def evaluate(work, shard, shards, device):
    import torch
    from sentence_transformers import SentenceTransformer
    from utils.evaluate_hybrid_ordering import candidate_scores, encode_candidates

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    manifest = verify_inputs(work)
    signature = digest(work / 'manifest.json')
    output = work / 'scores'
    output.mkdir(exist_ok=True)
    for index, spec in enumerate(manifest['models']):
        if index % shards != shard:
            continue
        path = output / f"{spec['key']}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['manifest_sha256'] != signature or saved['spec'] != spec:
                raise ValueError('Stale extension evaluation')
            continue
        modality = spec['modality']
        parent = HYBRID / modality
        frozen = json.loads((parent / 'ordering/manifest.json').read_text())
        ids, strict = np.array(frozen['candidate_ids']), np.array(frozen['strict'])
        plan = json.loads((Path(json.loads((parent / 'manifest.json').read_text())['paper']) /
                           f'{modality}_recall_plan.json').read_text())
        if spec['origin'] == 'existing':
            score_path = parent / 'control_full_scores' / f"{spec['key']}.npy"
            old_metadata = json.loads(score_path.with_suffix('.json').read_text())
            old_spec = {k: v for k, v in spec.items() if k != 'origin'}
            if old_metadata != dict(parent_manifest_sha256=digest(parent / 'manifest.json'), spec=old_spec):
                raise ValueError('Stale existing control scores')
            scores = candidate_scores(score_path, ids)
        else:
            if not (Path(spec['model_path']) / 'modules.json').is_file():
                raise ValueError('Missing new checkpoint')
            sys.path.insert(0, str(work / 'source'))
            model = SentenceTransformer(spec['model_path'], device=device,
                                        trust_remote_code=modality == 'multimodal').float().eval()
            scores = encode_candidates(model, plan, ids)
            del model
        result = win_counts(scores, strict)
        np.savez_compressed(path.with_suffix('.npz'), scores=scores, strict=strict,
                            query_ids=np.array(frozen['query_ids']))
        save(path, dict(spec=spec, manifest_sha256=signature, **result))
        print(json.dumps(dict(phase='evaluated', modality=modality, seed=spec['seed'], negs=spec['negs'])), flush=True)


def compare(work):
    manifest = verify_inputs(work)
    signature = digest(work / 'manifest.json')
    data, records = {}, []
    for spec in manifest['models']:
        saved = json.loads((work / 'scores' / f"{spec['key']}.json").read_text())
        if saved['manifest_sha256'] != signature or saved['spec'] != spec:
            raise ValueError('Stale comparison input')
        group = 'mining' if spec['negs'] == 'labeled' else 'baseline'
        key = spec['modality'], group, spec['seed']
        if key in data:
            raise ValueError('Duplicate seed')
        data[key] = saved
    for modality in ('text', 'multimodal'):
        for label, seeds in (('all_21', ALL_SEEDS), ('new_16', NEW_SEEDS)):
            denominators = {data[modality, group, seed]['denominator'] for seed in seeds for group in ('mining', 'baseline')}
            if len(denominators) != 1:
                raise ValueError('Query population changed across models')
            denominator = denominators.pop()
            for metric in METRICS:
                mining = np.array([data[modality, 'mining', seed]['counts'][metric] for seed in seeds])
                baseline = np.array([data[modality, 'baseline', seed]['counts'][metric] for seed in seeds])
                differences = mining - baseline
                records.append(dict(modality=modality, population=label, metric=metric, seeds=list(seeds),
                    mining_pct=100 * float(mining.mean()) / denominator,
                    baseline_pct=100 * float(baseline.mean()) / denominator,
                    mean_delta_pp=100 * float(differences.mean()) / denominator,
                    seed_deltas_pp=(100 * differences / denominator).tolist(),
                    p_one_sided_mining_greater=exact_p_greater(differences)))
    result = dict(test=manifest['test'], multiple_comparisons='Unadjusted p-values for four separate comparisons', primary_population=manifest['primary_population'],
                  secondary_population=manifest['secondary_population'], manifest_sha256=signature, results=records)
    save(work / 'comparison.json', result)
    import pandas as pd
    pd.DataFrame(records).to_csv(work / 'comparison.csv', index=False)
    print(json.dumps(result), flush=True)


def run(work):
    prepare(work)
    config = json.loads((work / 'config.json').read_text())
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    with (work / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(work / 'status.json', dict(phase='training', new_models=64, parallel_jobs=16))
        subprocess.run([config['python'], '-B', '-u', '-c', TRAIN_STAGE, str(work)], cwd=work / 'source', env=env, check=True)
        save(work / 'status.json', dict(phase='evaluation', models=84))
        handles, processes = [], []
        for shard in range(8):
            handle = (work / f'evaluation-{shard}.log').open('a')
            handles.append(handle)
            processes.append(subprocess.Popen([config['python'], '-B', '-u', '-m', 'utils.extend_mining_seeds',
                'evaluate', '--work', str(work), '--shard', str(shard), '--shards', '8', '--device', f'cuda:{shard}'],
                cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in processes]
        for handle in handles:
            handle.close()
        if any(codes):
            raise RuntimeError(f'Evaluation workers failed: {codes}')
        compare(work)
        save(work / 'status.json', dict(phase='complete', new_models=64, total_models=84, seeds=21))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'evaluate', 'compare'))
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    work = args.work.resolve()
    if args.action == 'prepare':
        prepare(work)
    elif args.action == 'run':
        run(work)
    elif args.action == 'evaluate':
        evaluate(work, args.shard, args.shards, args.device)
    else:
        compare(work)


if __name__ == '__main__':
    main()
