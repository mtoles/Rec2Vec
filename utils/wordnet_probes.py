"""Embed a separate corpus and fit balanced linear attribute probes."""

import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from utils.synthetic_attribute_protocol import digest, load_rows, read, write
from utils.wordnet_attribute_splits import PARTITIONS


def classification_metrics(target, prediction, classes):
    target, prediction = np.asarray(target), np.asarray(prediction)
    if (target.shape != prediction.shape or target.ndim != 1
            or not np.isin(target, np.arange(classes)).all()
            or not np.isin(prediction, np.arange(classes)).all()):
        raise ValueError('Invalid probe labels or predictions')
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (target, prediction), 1)
    support = confusion.sum(axis=1)
    if (support == 0).any():
        raise ValueError('Every probe test class must be represented')
    diagonal = confusion.diagonal()
    return {'accuracy': float(diagonal.sum() / confusion.sum()),
            'balanced_accuracy': float(np.mean(diagonal / support)),
            'macro_f1': float(np.mean(2 * diagonal / (support + confusion.sum(axis=0)))),
            'confusion': confusion.tolist()}


def encode(config_path, dataset, reference):
    from utils.synthetic_attribute_training import check_config, checkpoint_hashes, embed, load_model, model_digest
    config = read(config_path)
    check_config(config)
    output = Path(config['work']) / 'untrained' if reference else Path(config['output'])
    marker = output / 'probe_embeddings_complete.json'
    identity = {'config_sha256': digest(config_path), 'probe_report_sha256': digest(dataset / 'report.json'),
                'reference': reference, 'code_sha256': digest(__file__)}
    if marker.exists():
        cached = read(marker)
        if cached['identity'] != identity:
            raise ValueError('Probe embedding inputs changed')
        for name, expected in cached['sha256'].items():
            if digest(output / name) != expected:
                raise ValueError('Cached probe embeddings changed')
        return
    if not reference:
        complete = read(output / 'complete.json')
        if complete['config_sha256'] != digest(config_path) or checkpoint_hashes(output) != complete['checkpoint_sha256']:
            raise ValueError('Selected checkpoint changed before probing')
    model = load_model(config, None if reference else output / 'final')
    if reference:
        if model_digest(model) != read(Path(config['work']) / 'training_audit.json')['initial_encoder_sha256']:
            raise ValueError('Reference encoder differs from initial trained encoders')
    for split in PARTITIONS:
        rows = load_rows(dataset, split)
        values = embed(model, [row['document'] for row in rows], config)
        np.save(output / f'probe_{split}_embeddings.npy', values)
        print(f'Probe embeddings: {output.name}: {split}: {len(rows)}', flush=True)
    write(marker, {'identity': identity,
                   'sha256': {f'probe_{split}_embeddings.npy': digest(output / f'probe_{split}_embeddings.npy') for split in PARTITIONS}})


def fit(output, dataset):
    marker = output / 'probes.json'
    embedding_marker = read(output / 'probe_embeddings_complete.json')
    identity = {'embedding_marker_sha256': digest(output / 'probe_embeddings_complete.json'),
                'probe_report_sha256': digest(dataset / 'report.json'), 'code_sha256': digest(__file__)}
    if marker.exists():
        if read(marker)['identity'] != identity:
            raise ValueError('Probe inputs changed')
        return
    if embedding_marker['identity']['probe_report_sha256'] != identity['probe_report_sha256']:
        raise ValueError('Embeddings came from another probe corpus')
    for name, expected in embedding_marker['sha256'].items():
        if digest(output / name) != expected:
            raise ValueError('Probe embeddings changed before fitting')
    warnings.filterwarnings('error', category=ConvergenceWarning)
    groups = read(dataset / 'attributes.json')
    rows = {split: load_rows(dataset, split) for split in PARTITIONS}
    embeddings = {split: np.load(output / f'probe_{split}_embeddings.npy', mmap_mode='r') for split in PARTITIONS}
    focus = {split: np.array([row['focal_attribute'] for row in rows[split]]) for split in PARTITIONS}
    state = {split: np.array([row['focal_state'] for row in rows[split]]) for split in PARTITIONS}
    attributes, parameters = [], {}
    predictions = {mode: [] for mode in ('binary', 'ternary')}
    targets_saved = {mode: [] for mode in ('binary', 'ternary')}
    for index, group in enumerate(groups):
        selected = {split: np.flatnonzero(focus[split] == index) for split in PARTITIONS}
        scaler = StandardScaler().fit(embeddings['train'][selected['train']])
        features = {split: scaler.transform(embeddings[split][selected[split]]) for split in PARTITIONS}
        parameters[f'attr{index}_mean'] = scaler.mean_
        parameters[f'attr{index}_scale'] = scaler.scale_
        for mode in ('binary', 'ternary'):
            target = {split: ((state[split][selected[split]] == 1).astype(int) if mode == 'binary'
                              else state[split][selected[split]] + 1) for split in PARTITIONS}
            classes = 2 if mode == 'binary' else 3
            best, classifier, selected_c = -1., None, None
            for value in (.1, 1., 10.):
                candidate = LogisticRegression(C=value, class_weight='balanced', solver='lbfgs', max_iter=1000, tol=1e-4)
                candidate.fit(features['train'], target['train'])
                score = classification_metrics(target['validation'], candidate.predict(features['validation']), classes)['balanced_accuracy']
                if score > best:
                    best, classifier, selected_c = score, candidate, value
            predicted = classifier.predict(features['test'])
            metrics = classification_metrics(target['test'], predicted, classes)
            attributes.append(dict(attribute_index=index, synset=group['synset'], attribute_partition=group['attribute_partition'],
                                   mode=mode, C=selected_c, validation_balanced_accuracy=best, **metrics))
            predictions[mode].append(predicted)
            targets_saved[mode].append(target['test'])
            parameters[f'attr{index}_{mode}_coef'] = classifier.coef_
            parameters[f'attr{index}_{mode}_intercept'] = classifier.intercept_
            parameters[f'attr{index}_{mode}_classes'] = classifier.classes_
        if index % 50 == 0:
            print(f'Probed {index + 1}/{len(groups)} attributes: {output.name}', flush=True)
    np.savez(output / 'probe_predictions.npz',
             **{f'{mode}_predictions': np.stack(predictions[mode]) for mode in predictions},
             **{f'{mode}_targets': np.stack(targets_saved[mode]) for mode in targets_saved})
    np.savez(output / 'probe_parameters.npz', **parameters)
    summaries = {}
    for partition in (*PARTITIONS, 'all'):
        for mode in ('binary', 'ternary'):
            subset = [row for row in attributes if row['mode'] == mode and (partition == 'all' or row['attribute_partition'] == partition)]
            summaries[f'{partition}_{mode}'] = {metric: float(np.mean([row[metric] for row in subset]))
                                                for metric in ('accuracy', 'balanced_accuracy', 'macro_f1')}
    write(marker, {'identity': identity, 'attributes': attributes, 'summaries': summaries,
                   'protocol': 'Per-attribute train-only scaling; class-balanced logistic regression; C selected on validation balanced accuracy; frozen encoder.'})
    print(f'Probes complete: {output.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--mode', choices=('embed', 'fit'), required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference', action='store_true')
    args = parser.parse_args()
    if args.mode == 'embed':
        if args.config is None:
            raise ValueError('Embedding requires an encoder config')
        encode(args.config, args.dataset, args.reference)
    else:
        if args.output is None:
            raise ValueError('Probe fitting requires an output directory')
        fit(args.output, args.dataset)


if __name__ == '__main__':
    main()
