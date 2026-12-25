"""Queue frozen-encoder probes and report paired retrieval and probe results."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from utils.run_synthetic_attribute_experiment import environment
from utils.synthetic_attribute_protocol import ROOT, SEEDS, digest, read, write
from utils.synthetic_attribute_probes import holm, paired_statistics


METRICS = (
    ('ndcg', 'Retrieval NDCG: all', 'primary'),
    ('ndcg_synonyms', 'Retrieval NDCG: held-out synonyms', 'secondary'),
    ('ndcg_attributes', 'Retrieval NDCG: held-out attributes', 'secondary'),
    ('train_binary_balanced_accuracy', 'Binary balanced accuracy: seen attributes', 'secondary'),
    ('test_binary_balanced_accuracy', 'Binary balanced accuracy: held-out attributes', 'primary'),
    ('train_ternary_balanced_accuracy', 'Three-state balanced accuracy: seen attributes', 'secondary'),
    ('test_ternary_balanced_accuracy', 'Three-state balanced accuracy: held-out attributes', 'primary'),
    ('train_binary_macro_f1', 'Binary macro F1: seen attributes', 'secondary'),
    ('test_binary_macro_f1', 'Binary macro F1: held-out attributes', 'secondary'),
    ('train_ternary_macro_f1', 'Three-state macro F1: seen attributes', 'secondary'),
    ('test_ternary_macro_f1', 'Three-state macro F1: held-out attributes', 'secondary'),
)


def results_for(output, seen_condition="unseen_synonyms"):
    retrieval = read(output / 'test.json')
    probe = read(output / 'probes.json')['summaries']
    result = {'ndcg': retrieval['ndcg'], 'ndcg_synonyms': retrieval['by_condition'][seen_condition],
              'ndcg_attributes': retrieval['by_condition']['unseen_attributes']}
    for partition in ('train', 'test'):
        for mode in ('binary', 'ternary'):
            for metric in ('balanced_accuracy', 'macro_f1'):
                result[f'{partition}_{mode}_{metric}'] = probe[f'{partition}_{mode}'][metric]
    return result


def report(work):
    selection = read(work / 'selection_before_test.json')
    direct = 'negative_word' in read(Path(read(work / 'plan.json')['dataset']) / 'attributes.json')[0]
    seen_condition = 'seen_attributes' if direct else 'unseen_synonyms'
    metrics = tuple((key, 'Retrieval NDCG: seen attributes' if direct and key == 'ndcg_synonyms' else label, family)
                    for key, label, family in METRICS)
    seed_rows = []
    for method in ('MSE', 'MSE-GOLD'):
        for path in selection[method]['configs']:
            config = read(path)
            output = Path(config['output'])
            if read(output / 'selected_complete.json')['config_sha256'] != digest(path):
                raise ValueError('Selected encoder configuration changed')
            seed_rows.append(dict(method=method, seed=config['seed'], cell=config['cell'], **results_for(output, seen_condition)))
    reference = results_for(work / 'untrained', seen_condition)
    comparisons = {}
    for key, label, family in metrics:
        baseline = [row[key] for row in seed_rows if row['method'] == 'MSE']
        gold = [row[key] for row in seed_rows if row['method'] == 'MSE-GOLD']
        comparisons[key] = dict(paired_statistics(baseline, gold), label=label, family=family,
                                baseline_mean=float(np.mean(baseline)), baseline_sd=float(np.std(baseline, ddof=1)),
                                gold_mean=float(np.mean(gold)), gold_sd=float(np.std(gold, ddof=1)))
    for family in ('primary', 'secondary'):
        keys = [key for key, _, category in metrics if category == family]
        for field in ('p_one_sided_t', 'p_one_sided_sign_flip'):
            for key, value in zip(keys, holm([comparisons[key][field] for key in keys])):
                comparisons[key][field + '_holm'] = float(value)
    write(work / 'results.json', {'selection': selection, 'seed_rows': seed_rows, 'reference': reference,
                                 'comparisons': comparisons, 'probe_plan_sha256': digest(work / 'probe_plan.json')})
    lines = ['| Metric | Original GTE | MSE | MSE-GOLD | Δ pp [95% CI] | Holm p (t) | Holm p (exact) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key, label, family in metrics:
        row = comparisons[key]
        lines.append(f'| {label}' + (' †' if family == 'primary' else '')
                     + f' | {100 * reference[key]:.2f} | {100 * row["baseline_mean"]:.2f} ± {100 * row["baseline_sd"]:.2f}'
                     + f' | {100 * row["gold_mean"]:.2f} ± {100 * row["gold_sd"]:.2f}'
                     + f' | {100 * row["mean_delta"]:+.2f} [{100 * row["ci95_low"]:+.2f}, {100 * row["ci95_high"]:+.2f}]'
                     + f' | {row["p_one_sided_t_holm"]:.4g} | {row["p_one_sided_sign_flip_holm"]:.4g} |')
    lines.extend(['', 'Scores are percentages; ± is seed SD. Five paired seeds, one epoch. Encoder settings selected by overall validation NDCG.',
                  '† Three primary endpoints form one Holm family; remaining endpoints form a separate exploratory family.',
                  'Tests are one-sided for GOLD > MSE. CIs use paired seed-level t intervals and assume approximately normal seed differences.',
                  'Exact sign-flip inference is also shown; with five seeds its unadjusted minimum p is 1/32.',
                  'Probe encoders are frozen; per-attribute regularization is selected on validation balanced accuracy.',
                  ('Held-out attributes were absent from encoder fine-tuning; probes use fixed vocabulary and unseen contexts. ' if direct else 'Held out refers to fine-tuning and probe vocabulary, not to GTE pretraining. ') + 'Inference is conditional on these datasets.'])
    (work / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'logs/retrain/wordnet-mse-synonyms-20261223')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset/processed/wordnet-synonyms-min6-probes-200-v1')
    args = parser.parse_args()
    work, dataset = args.work.resolve(), args.dataset.resolve()
    while not (work / 'retrieval_complete.json').exists() or not (dataset / 'report.json').exists():
        print('Waiting for retrieval selection and the independent probe corpus.', flush=True)
        time.sleep(5)
    direct = 'negative_word' in read(dataset / 'attributes.json')[0]
    metrics = tuple((key, 'Retrieval NDCG: seen attributes' if direct and key == 'ndcg_synonyms' else label, family)
                    for key, label, family in METRICS)
    selection = read(work / 'selection_before_test.json')
    configs = [path for cell in selection.values() for path in cell['configs']]
    jobs = [(path, False) for path in configs] + [(configs[0], True)]
    plan = {'corpus': str(dataset), 'corpus_report_sha256': digest(dataset / 'report.json'),
            'selection_sha256': digest(work / 'selection_before_test.json'), 'seeds': list(SEEDS),
            'code_sha256': {name: digest(ROOT / 'utils' / name) for name in
                            ('wordnet_probes.py', 'run_wordnet_probes.py', 'wordnet_probe_data.py', 'direct_antonym_probe_data.py')},
            'endpoints': [list(item) for item in metrics],
            'package_versions': {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-learn')},
            'tests': 'One-sided paired seed t tests and exact sign flips; primary and secondary Holm families.',
            'probe_selection': 'Class-balanced logistic regression; C=.1,1,10; select validation balanced accuracy independently per attribute and mode.'}
    plan_path = work / 'probe_plan.json'
    if plan_path.exists():
        previous = read(plan_path)
        if previous != plan:
            raise ValueError('Probe plan changed after freezing')
    write(plan_path, plan)

    def launch_embed(item):
        index, (path, reference) = item
        config = read(path)
        name = 'untrained' if reference else config['name']
        command = [sys.executable, '-B', '-u', '-m', 'utils.wordnet_probes', '--mode', 'embed',
                   '--dataset', str(dataset), '--config', path]
        if reference:
            command.append('--reference')
        with (work / 'jobs' / f'{name}_probe_embeddings.log').open('w') as handle:
            subprocess.run(command, cwd=ROOT, env=dict(environment(), CUDA_VISIBLE_DEVICES=str(index % 8)),
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
        print(f'Probe embeddings complete: {name}', flush=True)
    write(work / 'probe_status.json', {'phase': 'embedding', 'jobs': len(jobs)})
    with ThreadPoolExecutor(max_workers=24) as executor:
        list(executor.map(launch_embed, enumerate(jobs)))

    def launch_fit(output):
        command = [sys.executable, '-B', '-u', '-m', 'utils.wordnet_probes', '--mode', 'fit',
                   '--dataset', str(dataset), '--output', str(output)]
        env = dict(environment(), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with (work / 'jobs' / f'{output.name}_probes.log').open('w') as handle:
            subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        print(f'Probes complete: {output.name}', flush=True)
    outputs = [Path(read(path)['output']) for path in configs] + [work / 'untrained']
    write(work / 'probe_status.json', {'phase': 'fitting', 'jobs': len(outputs)})
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(launch_fit, outputs))
    report(work)
    write(work / 'probe_status.json', {'status': 'complete'})
    write(work / 'complete.json', {'trained_models': 35, 'selected_models': 10, 'probed_models': 11,
                                  'seeds': list(SEEDS), 'probe_plan_sha256': digest(plan_path)})
    write(work / 'status.json', {'status': 'complete'})


if __name__ == '__main__':
    main()
