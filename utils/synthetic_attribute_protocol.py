"""Frozen batches and graded retrieval evaluation for literal attributes."""

import hashlib
import json
from pathlib import Path

import numpy as np

from utils.synthetic_attributes import ATTRIBUTES, SPLITS, distance_matrix, validate


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45, 46)
MARGINS = (.125, .25, .5, 1.)
NORMALIZERS = (20, 40, 80)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(dataset, split):
    report = read(dataset / 'report.json')
    path = dataset / f'{split}.jsonl'
    if digest(path) != report['sha256'][path.name]:
        raise ValueError('Dataset split changed')
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_batches(rows, seed=42):
    if len(rows) % 4:
        raise ValueError('Training size must be divisible by four')
    states = np.array([row['states'] for row in rows], dtype=np.int16)
    distances = distance_matrix(states, states)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows)).reshape(-1, 4)
    negatives = []
    for queries in order:
        used = set(map(int, queries))
        batch = []
        for query in queries:
            permutation = rng.permutation(len(rows))
            ranked = permutation[np.argsort(distances[query, permutation], kind='stable')]
            selected = []
            for index in ranked:
                if distances[query, index] > 0 and int(index) not in used:
                    selected.append(int(index))
                    used.add(int(index))
                if len(selected) == 7:
                    break
            if len(selected) != 7:
                raise ValueError('Insufficient distinct nonmatching candidates')
            batch.extend(selected)
        negatives.append(batch)
    return order, np.array(negatives, dtype=np.int64)


def ndcg(scores, distances, condition_counts):
    scores, distances = np.asarray(scores), np.asarray(distances)
    counts = np.asarray(condition_counts)
    if (scores.shape != distances.shape or scores.ndim != 2 or len(counts) != len(scores)
            or not np.isfinite(scores).all() or not np.all(counts > 0)
            or not np.all((distances >= 0) & (distances <= counts[:, None]))):
        raise ValueError('Invalid NDCG inputs')
    discounts = 1 / np.log2(np.arange(scores.shape[1]) + 2)
    result = []
    for score, distance, count in zip(scores, distances, counts):
        gains = count - distance.astype(np.float64)
        order = np.argsort(-score, kind='stable')
        ranked_gains, ranked_scores = gains[order], score[order]
        starts = np.r_[0, np.flatnonzero(ranked_scores[1:] != ranked_scores[:-1]) + 1]
        lengths = np.diff(np.r_[starts, len(score)])
        averaged_gains = np.repeat(np.add.reduceat(ranked_gains, starts) / lengths, lengths)
        ideal = np.sort(gains)[::-1] @ discounts
        if ideal <= 0:
            raise ValueError('Nonpositive ideal DCG')
        result.append(float(averaged_gains @ discounts / ideal))
    return np.array(result)


def prepare(work, dataset):
    if work.exists():
        plan = read(work / 'plan.json')
        if plan['dataset'] != str(dataset):
            raise ValueError('Experiment uses another dataset')
        for path, expected in plan['frozen_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'Frozen experiment file changed: {path}')
        return plan
    rows = {split: load_rows(dataset, split) for split in SPLITS}
    validate([row for split in SPLITS for row in rows[split]])
    work.mkdir(parents=True)
    (work / 'jobs').mkdir()
    (work / 'configs').mkdir()
    query_indices, negative_indices = make_batches(rows['train'])
    np.savez(work / 'batches.npz', queries=query_indices, negatives=negative_indices)
    reference = read(ROOT / 'logs/retrain/multiconir-standard-losses-20261222/configs/mse-mined_e10_v20_seed42.json')
    recipes = ([{'method': 'MSE', 'margin': margin, 'V': None, 'cell': f'mse_m{margin:g}'}
                for margin in MARGINS]
               + [{'method': 'MSE-GOLD', 'margin': 0., 'V': value, 'cell': f'gold_v{value}'}
                  for value in NORMALIZERS])
    files = [dataset / 'report.json', *[dataset / f'{split}.jsonl' for split in SPLITS],
             work / 'batches.npz']
    source_files = ('utils/synthetic_attributes.py', 'utils/synthetic_attribute_protocol.py',
                    'utils/synthetic_attribute_training.py', 'utils/run_synthetic_attribute_experiment.py',
                    'utils/synthetic_attribute_probes.py', 'utils/graded_losses.py',
                    'utils/multiconir_training.py')
    files.extend(ROOT / path for path in source_files)
    hashes = {str(path): digest(path) for path in files}
    configs = []
    model_root = ROOT / 'models' / work.name
    for recipe in recipes:
        for seed in SEEDS:
            name = f'{recipe["cell"]}_seed{seed}'
            config = dict(recipe, name=name, seed=seed, work=str(work), dataset=str(dataset),
                          output=str(model_root / name), frozen_hashes=hashes,
                          model_name=reference['model_name'], model_revision=reference['model_revision'],
                          package_versions=reference['package_versions'],
                          epochs=1, learning_rate=2e-5, weight_decay=0., warmup_steps=round(len(query_indices) * .1),
                          max_grad_norm=1., optimizer_steps=len(query_indices), batch_seed=42,
                          max_length=reference['max_length'], bf16_encoder=True, cpu_threads=2,
                          wandb_project='Rec2Vec', wandb_group=work.name,
                          wandb_entity='mattslab', wandb_mode='offline')
            path = work / 'configs' / f'{name}.json'
            write(path, config)
            configs.append(str(path))
    hashes_with_configs = dict(hashes)
    hashes_with_configs.update({path: digest(path) for path in configs})
    plan = dict(dataset=str(dataset), work=str(work), configs=configs, recipes=recipes, seeds=list(SEEDS),
                frozen_hashes=hashes_with_configs, attributes=list(ATTRIBUTES),
                selection='Highest mean validation NDCG across five seeds per method; declared grid order breaks ties.',
                evaluation='Full split corpus; linear gain = number of query conditions minus distance; untruncated tie-averaged NDCG.',
                training='Four source queries, four positives and 28 designated nearest nonmatching documents; no duplicate document within a batch.',
                loss='Existing margin MSE; half weight on designated negatives, half on other non-source candidates. Exact normalized distances everywhere for GOLD; constant margins on all nonmatches for MSE; zero targets for all matches.',
                grid='Existing easy/V grid has four distinct binary margins; fully measured GOLD has only three distinct V values.',
                probes='Separate linear logistic classifiers per attribute; binary and ternary; train-only scaling; C in [0.1, 1, 10] selected per attribute on validation accuracy; frozen final encoders.',
                primary_outcomes=['ndcg', 'binary_probe_accuracy'], secondary_outcomes=['ternary_probe_accuracy'],
                statistics='Paired seed-level one-sided t tests (GOLD > MSE), two-sided 95% t intervals; Holm correction across three outcomes. Exact paired sign-flip p values also reported. Seed inference is conditional on this dataset split.',
                status='prepared')
    write(work / 'plan.json', plan)
    return plan
