"""Validation-selected linear probes and paired seed-level comparisons."""

import argparse
import csv
import itertools
from pathlib import Path
import warnings

import numpy as np
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from utils.synthetic_attributes import ATTRIBUTES, SPLITS
from utils.synthetic_attribute_protocol import SEEDS, digest, load_rows, read, write


def fit_probes(output, dataset):
    marker = output / 'probes.json'
    embedding_paths = [output / f'{split}_documents.npy' for split in SPLITS]
    hashes = {str(path): digest(path) for path in embedding_paths}
    if marker.exists():
        result = read(marker)
        if result['embedding_sha256'] != hashes:
            raise ValueError('Embeddings changed after probing')
        return result
    warnings.filterwarnings('error', category=ConvergenceWarning)
    embeddings = {split: np.load(output / f'{split}_documents.npy') for split in SPLITS}
    states = {split: np.array([row['states'] for row in load_rows(dataset, split)]) for split in SPLITS}
    scaler = StandardScaler().fit(embeddings['train'])
    features = {split: scaler.transform(embeddings[split]) for split in SPLITS}
    if any(not np.isfinite(features[split]).all() for split in SPLITS):
        raise ValueError('Nonfinite probe input')
    predictions, parameters = {}, {'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_}
    rows = []
    result = {'embedding_sha256': hashes, 'probe_type': 'Linear logistic regression; C selected per attribute on validation; no refit on validation.'}
    for mode in ('binary', 'ternary'):
        targets = {split: ((states[split] == 1).astype(int) if mode == 'binary' else states[split] + 1)
                   for split in SPLITS}
        correct = []
        predicted = []
        for index, attribute in enumerate(ATTRIBUTES):
            best_score, selected, classifier = -1., None, None
            for value in (.1, 1., 10.):
                candidate = LogisticRegression(C=value, solver='lbfgs', max_iter=1000, tol=1e-4)
                candidate.fit(features['train'], targets['train'][:, index])
                score = candidate.score(features['validation'], targets['validation'][:, index])
                if score > best_score:
                    best_score, selected, classifier = score, value, candidate
            prediction = classifier.predict(features['test'])
            valid = prediction == targets['test'][:, index]
            majority = np.bincount(targets['train'][:, index]).argmax()
            majority_accuracy = float(np.mean(targets['test'][:, index] == majority))
            rows.append({'mode': mode, 'attribute': attribute, 'C': selected,
                         'validation_accuracy': best_score, 'test_accuracy': float(valid.mean()),
                         'majority_accuracy': majority_accuracy})
            correct.append(valid)
            predicted.append(prediction)
            parameters[f'{mode}_{attribute}_coef'] = classifier.coef_
            parameters[f'{mode}_{attribute}_intercept'] = classifier.intercept_
            parameters[f'{mode}_{attribute}_classes'] = classifier.classes_
        predictions[f'{mode}_correct'] = np.stack(correct, axis=1)
        predictions[f'{mode}_predictions'] = np.stack(predicted, axis=1)
        result[f'{mode}_accuracy'] = float(predictions[f'{mode}_correct'].mean())
    np.savez(output / 'probe_predictions.npz', **predictions)
    np.savez(output / 'probe_parameters.npz', **parameters)
    result['attributes'] = rows
    write(marker, result)
    print(f'Probes complete: {output.name}: binary={result["binary_accuracy"]:.6f}, ternary={result["ternary_accuracy"]:.6f}', flush=True)
    return result


def paired_statistics(baseline, gold):
    delta = np.asarray(gold, dtype=float) - np.asarray(baseline, dtype=float)
    if delta.shape != (len(SEEDS),) or not np.isfinite(delta).all():
        raise ValueError('Expected five finite paired seed results')
    mean, deviation = float(delta.mean()), float(delta.std(ddof=1))
    if deviation == 0:
        p_value, low, high = (0. if mean > 0 else 1.), mean, mean
    else:
        p_value = float(stats.ttest_1samp(delta, popmean=0, alternative='greater').pvalue)
        half_width = float(stats.t.ppf(.975, len(delta) - 1) * deviation / np.sqrt(len(delta)))
        low, high = mean - half_width, mean + half_width
    flips = np.array(list(itertools.product((-1, 1), repeat=len(delta)))) @ delta / len(delta)
    exact_p = float(np.mean(flips >= mean - 1e-15))
    return {'mean_delta': mean, 'ci95_low': low, 'ci95_high': high,
            'p_one_sided_t': p_value, 'p_one_sided_sign_flip': exact_p,
            'paired_deltas': delta.tolist()}


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values, kind='stable')
    adjusted = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    result = np.empty(len(values))
    result[order] = np.minimum(adjusted, 1.)
    return result


def report(work):
    selection = read(work / 'selection_before_test.json')
    methods = {}
    seed_rows = []
    for method in ('MSE', 'MSE-GOLD'):
        outputs = []
        for config_path in selection[method]['configs']:
            config = read(config_path)
            output = Path(config['output'])
            if read(output / 'selected_complete.json')['config_sha256'] != digest(config_path):
                raise ValueError('Selected test result changed')
            probe = read(output / 'probes.json')
            row = {'method': method, 'seed': config['seed'], 'cell': config['cell'],
                   'ndcg': read(output / 'test.json')['ndcg'],
                   'binary_accuracy': probe['binary_accuracy'], 'ternary_accuracy': probe['ternary_accuracy']}
            seed_rows.append(row)
            outputs.append(output)
        methods[method] = outputs
    comparisons = {}
    metrics = ('ndcg', 'binary_accuracy', 'ternary_accuracy')
    for metric in metrics:
        baseline = [row[metric] for row in seed_rows if row['method'] == 'MSE']
        gold = [row[metric] for row in seed_rows if row['method'] == 'MSE-GOLD']
        comparisons[metric] = dict(paired_statistics(baseline, gold), baseline_mean=float(np.mean(baseline)),
                                   baseline_sd=float(np.std(baseline, ddof=1)), gold_mean=float(np.mean(gold)),
                                   gold_sd=float(np.std(gold, ddof=1)))
    for metric, adjusted in zip(metrics, holm([comparisons[key]['p_one_sided_t'] for key in metrics])):
        comparisons[metric]['p_holm'] = float(adjusted)
    attribute_results = []
    for mode in ('binary', 'ternary'):
        correct = {method: np.stack([np.load(path / 'probe_predictions.npz')[f'{mode}_correct'].mean(axis=0)
                                    for path in methods[method]]) for method in methods}
        for index, attribute in enumerate(ATTRIBUTES):
            attribute_results.append(dict(mode=mode, attribute=attribute,
                baseline_mean=float(correct['MSE'][:, index].mean()),
                gold_mean=float(correct['MSE-GOLD'][:, index].mean()),
                **paired_statistics(correct['MSE'][:, index], correct['MSE-GOLD'][:, index])))
    for row, adjusted in zip(attribute_results, holm([row['p_one_sided_t'] for row in attribute_results])):
        row['p_holm_40_attributes'] = float(adjusted)
    untrained = read(work / 'untrained/probes.json')
    result = {'selection': selection, 'comparisons': comparisons, 'seed_results': seed_rows,
              'attribute_comparisons': attribute_results,
              'untrained': {'ndcg': read(work / 'untrained/test.json')['ndcg'],
                            'binary_accuracy': untrained['binary_accuracy'], 'ternary_accuracy': untrained['ternary_accuracy']},
              'statistics': read(work / 'plan.json')['statistics']}
    write(work / 'results.json', result)
    with (work / 'seed_results.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    lines = ['| Metric | Original GTE | MSE | MSE-GOLD | GOLD − MSE (pp), 95% CI | Holm p |',
             '|---|---:|---:|---:|---:|---:|']
    for metric in metrics:
        row = comparisons[metric]
        lines.append(f'| {metric} | {100 * result["untrained"][metric]:.3f} | '
                     f'{100 * row["baseline_mean"]:.3f} ± {100 * row["baseline_sd"]:.3f} | '
                     f'{100 * row["gold_mean"]:.3f} ± {100 * row["gold_sd"]:.3f} | '
                     f'{100 * row["mean_delta"]:+.3f} [{100 * row["ci95_low"]:+.3f}, {100 * row["ci95_high"]:+.3f}] | '
                     f'{row["p_holm"]:.4g} |')
    lines.extend(['', 'Scores are percentages; ± is seed SD. CIs are paired seed-level t intervals.',
                  'One-sided t tests assume independent seed effects with approximately normal differences; five seeds give limited evidence.',
                  'Holm correction covers the three aggregate endpoints; per-attribute tests form a separate exploratory family of 40.',
                  'Exact seed sign-flip p values are in results.json. Inference is conditional on this synthetic dataset and split.'])
    (work / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    fit_probes(args.output, args.dataset)


if __name__ == '__main__':
    main()
