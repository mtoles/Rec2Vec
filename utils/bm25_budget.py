"""Estimate BM25 generation/training from saved queries, API totals, and completed runs."""

import argparse
from dataclasses import asdict
from datetime import datetime
import heapq
import json
from pathlib import Path
import random
import re
import statistics
from unittest.mock import patch

from utils.bm25_candidates import DEFAULT_COHORT, DEFAULT_WORK, read_jsonl, selected_candidates
from utils.retrain_paper import save_json
from utils.retrain_bm25 import bm25_plan, nv_mse_sweep
from utils.training_plan import default_bases, final_conditions

RAW = Path('dataset/feature-distance-dataset_gemini-2.5-flash_1000000_fixed_distance.jsonl')


def feature_prompt(positive, negative):
    from preprocess_text import get_common_and_differentiating_features
    with patch('preprocess_text.retry_with_fallback', return_value=None) as capture:
        get_common_and_differentiating_features(positive, negative, 'gemini-2.5-flash')
    return capture.call_args.kwargs['messages'][0]['content']


def historical(sample_size, out):
    from datasets import load_from_disk
    from google.genai.local_tokenizer import LocalTokenizer
    from rephrase_dataset import REPHRASE_PROMPT, load_examples, style_block
    tokenizer = LocalTokenizer('gemini-2.5-flash')
    count = lambda text: tokenizer.count_tokens(text).total_tokens
    rng = random.Random(42)
    sample = []
    for i, line in enumerate(RAW.open()):
        if i < sample_size:
            sample.append(json.loads(line))
        else:
            slot = rng.randrange(i + 1)
            if slot < sample_size:
                sample[slot] = json.loads(line)
    feature_inputs, feature_outputs = [], []
    for r in sample:
        feature_inputs.append(count(feature_prompt(r['positive_product'], r['hard_neg_product'])))
        feature_outputs.append(count(json.dumps({'common_features': r['full_common_features'],
                     'unique_features_a': r['full_unique_pos_features'],
                     'unique_features_b': r['full_unique_neg_features'],
                     'neither_features': r['full_neither_features']})))
    log = Path('logs/rephrase/text_in-context.log').read_text()
    totals = re.search(r'api calls: (\d+)\s+tokens: ([\d,]+)\s+cost: \$([\d.]+)', log)
    calls, tokens, cost = int(totals[1]), int(totals[2].replace(',', '')), float(totals[3])
    n_queries = int(re.search(r'wrote (\d+) rows', log)[1]) // 2
    # Solve the recorded total tokens/cost at the historical rates.
    output_tokens = (cost * 1000000 - 0.30 * tokens) / (2.50 - 0.30)
    input_tokens = tokens - output_tokens
    old_path = 'dataset/processed/feature-distance-dataset_gemini-2.5-flash_1000000_nolek_rephrased-in-context'
    old = load_from_disk(old_path)
    unique = {}
    for row in old.select_columns(['nl_query', 'positive_example', 'rephrased_query']):
        unique.setdefault(row['nl_query'], row)
    rephrase_sample = rng.sample(list(unique.values()), sample_size)
    block = style_block(load_examples('human_study/in_context_examples_text.json'))
    local_inputs = [count(REPHRASE_PROMPT.format(query=r['nl_query'],
                    product_description=r['positive_example'], style_block=block)) for r in rephrase_sample]
    local_outputs = [count(json.dumps({'rephrased_query': r['rephrased_query']})) for r in rephrase_sample]
    timings = {}
    for path in Path('logs/retrain/baseline-v3/jobs').glob('*.train.log'):
        matches = re.findall(r"'train_runtime': '?([0-9.]+)", path.read_text())
        if matches:
            style = path.name.split('__')[2]
            timings.setdefault(style, []).append(float(matches[-1]))
    phases = []
    for line in Path('logs/retrain/baseline-v3/runner.log').read_text().splitlines():
        if line.startswith('{"phase":'):
            phases.append(json.loads(line))
    start = next(p['updated_at'] for p in phases if p['phase'] == 'v3_margin_mse_validation_sweep')
    end = next(p['updated_at'] for p in phases if p['phase'] == 'complete')
    training = {'run': 'baseline-v3', 'models': sum(map(len, timings.values())),
                'train_rows': 250922, 'gpus': 8, 'jobs_per_gpu': 2,
                'wall_seconds': (datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds(),
                'runtime_seconds_by_style': {s: {'n': len(v), 'mean': statistics.mean(v), 'min': min(v), 'max': max(v)}
                                             for s, v in timings.items()}}
    report = {'sample_size': sample_size, 'raw_rows': i+1, 'raw_source': str(RAW),
              'feature_input_tokens_mean': statistics.mean(feature_inputs),
              'feature_output_tokens_mean': statistics.mean(feature_outputs),
              'feature_output_tokens_sd': statistics.stdev(feature_outputs),
              'feature_cost_status': 'Estimated locally from saved successful feature outputs; original billed usage not retained',
              'rephrase_log': 'logs/rephrase/text_in-context.log', 'rephrase_queries': n_queries,
              'rephrase_api_calls': calls, 'rephrase_tokens': tokens, 'rephrase_cost_usd': cost,
              'rephrase_cost_per_query_usd': cost/n_queries,
              'rephrase_input_tokens_per_query': input_tokens/n_queries,
              'rephrase_output_tokens_per_query': output_tokens/n_queries,
              'local_input_token_calibration': input_tokens/n_queries/statistics.mean(local_inputs),
              'local_output_token_calibration': output_tokens/n_queries/statistics.mean(local_outputs),
              'training': training}
    save_json(out, report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def estimate(work, evidence, output, sample_size):
    from google.genai.local_tokenizer import LocalTokenizer
    groups = read_jsonl(work / 'candidates.jsonl')
    catalog = {r['product_id']: r for r in read_jsonl(work / 'catalog.jsonl')}
    tokenizer = LocalTokenizer('gemini-2.5-flash')
    rng = random.Random(42)
    pairs = [(g, next(c for c in g['candidates'] if c['product_id'] == selected_candidates(g)[0]))
             for g in groups]
    sample = rng.sample(pairs, min(len(pairs), sample_size))
    inputs = []
    for group, candidate in sample:
        doc = catalog[candidate['product_id']]
        negative = {k: doc[k] for k in ('product_id', 'product_title', 'product_text')}
        inputs.append(tokenizer.count_tokens(feature_prompt(group['positive_product'], negative)).total_tokens)
    input_tokens = statistics.mean(inputs) * evidence['local_input_token_calibration']
    output_tokens = evidence['feature_output_tokens_mean'] * evidence['local_output_token_calibration']
    feature_per_pair = (input_tokens*0.30 + output_tokens*2.50) / 1000000
    feature_cost = feature_per_pair * len(pairs)
    rephrase_cost = evidence['rephrase_cost_per_query_usd'] * len(pairs)
    train_rows = 2 * sum(g['split']=='train' for g in groups)
    declared, sweeps = bm25_plan()
    placeholders = {c.group: {'condition': asdict(c)} for c in reversed(sweeps)}
    dependent = nv_mse_sweep(placeholders)
    placeholders.update({c.group: {'condition': asdict(c)} for c in reversed(dependent)})
    main = final_conditions(declared, placeholders)
    bases = default_bases('paper.sh')
    trained = {c.run_name(bases) for c in sweeps + dependent}
    new_main = {c.run_name(bases): c for c in main if c.run_name(bases) not in trained}
    runtime = evidence['training']['runtime_seconds_by_style']
    style_proxy = {'infonce-ours-v3': 'infonce-mined', 'siglip-v3': 'siglip-mined',
                   'ours-mse-batched': 'mse-mined', 'ours-cosent': 'cosent'}
    durations = []
    stage_seconds = []
    scale = train_rows / evidence['training']['train_rows']
    for stage in (sweeps, dependent, list(new_main.values())):
        slots = [0.0]*16
        for c in stage:
            style = style_proxy[c.style] if c.style in style_proxy else c.style
            seconds = runtime[style]['mean']*scale
            durations.append(seconds)
            earliest = heapq.heappop(slots)
            heapq.heappush(slots, earliest+seconds)
        stage_seconds.append(max(slots))
    # Empirical full-phase overhead: inference, loading, startup, and scheduler imbalance.
    historical_training_sum = sum(x['mean']*x['n'] for x in runtime.values())
    training_hours = sum(durations)/3600
    elapsed_hours = sum(stage_seconds)/3600
    measured_full_run_scaled = evidence['training']['wall_seconds']/3600 * len(durations)/20 * scale
    estimate = {'pairs': len(pairs), 'training_rows_before_generation_failures': train_rows,
                'feature_generation_usd': feature_cost, 'rephrasing_usd': rephrase_cost,
                'item_extraction_usd': 0.0, 'base_total_usd': feature_cost+rephrase_cost,
                'with_25_percent_contingency_usd': 1.25*(feature_cost+rephrase_cost),
                'training_models': len(durations), 'training_process_hours': training_hours,
                'training_phase_floor_hours_16_slots': elapsed_hours,
                'full_run_projection_hours': measured_full_run_scaled,
                'full_run_planning_range_hours': [0.8*measured_full_run_scaled, 1.3*measured_full_run_scaled]}
    report = {'estimate': estimate, 'historical_evidence': evidence,
              'new_pair_input_sample_size': len(inputs), 'new_pair_input_tokens_mean_calibrated': input_tokens,
              'feature_output_tokens_mean_calibrated': output_tokens,
              'gemini_price_usd_per_million': {'input': 0.30, 'output': 2.50},
              'pricing_source': 'https://ai.google.dev/gemini-api/docs/pricing#gemini-2.5-flash',
              'assumptions': ['One successful feature call and rephrase per pair; retries covered by a 25% planning allowance, not a spending cap',
                              'Thinking disabled; reuse existing item extraction',
                              'Local token counts calibrated against measured historical rephrasing totals; feature usage is an estimate',
                              'All candidate pairs succeed; failed groups lower retained training size',
                              'Training uses eight H100 GPUs, two jobs per GPU; graded runtime uses corresponding ungraded timing',
                              'No GPU dollar estimate: local hourly billing rate is unknown']}
    save_json(output / 'budget.json', report)
    lines = ['BM25 experiment budget', '',
             f'Frozen candidates: {len(groups):,} groups; one sampled pair per group = {len(pairs):,} generated queries.',
             f'Feature generation: ${feature_cost:.2f} estimated from saved feature outputs and current pair prompts.',
             f'Rephrasing: ${rephrase_cost:.2f}, projected from measured ${evidence["rephrase_cost_usd"]:.4f} / {evidence["rephrase_queries"]:,} queries.',
             f'Total: ${feature_cost+rephrase_cost:.2f}; plan ${1.25*(feature_cost+rephrase_cost):.2f} with 25% allowance.', '',
             f'Training: {len(durations)} new models; eight H100 GPUs, two jobs per GPU.',
             f'Projected full run: {measured_full_run_scaled:.1f} hours, based on the completed 20-model v3 run.',
             'GPU dollars are not estimated without the node billing rate.', '',
             'Original feature API token totals are unavailable. Feature estimates use local Gemini token counts',
             'on actual saved outputs and sampled new prompts, calibrated to the recorded rephrasing usage.',
             'The contingency is a planning allowance, not an enforced spend limit.']
    (output / 'budget.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(estimate, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--output', type=Path, default=Path('logs/bm25-top5-paired'))
    parser.add_argument('--sample-size', type=int, default=2000)
    parser.add_argument('--history-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'historical_budget_evidence.json'
    evidence = json.loads(path.read_text()) if path.exists() else historical(args.sample_size, path)
    if not args.history_only:
        estimate(args.work, evidence, args.output, args.sample_size)


if __name__ == '__main__':
    main()
