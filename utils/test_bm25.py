"""BM25 ranking, alias isolation, and experiment matching invariants."""

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from utils.bm25_candidates import BM25, PROTOCOL, catalog_components, selected_candidates
from utils.build_bm25_text import build_rows, reuse_generated, verify_rows
from utils.retrain_bm25 import (bm25_plan, nv_dataset_jobs, nv_mse_sweep,
                                train_and_evaluate, verify_bm25_protocol, verify_evaluation_isolation)
from utils.training_plan import EASY_LEVELS, MSE_V_LEVELS, NV_VARIANTS, final_conditions


def fixture(seed=42):
    groups, catalog, results = [], {}, []
    for split in ('train', 'validation', 'test'):
        for n in range(3):
            gid = f'{split}-{n}'
            candidates = []
            pairs = []
            for rank in range(5):
                pid = f'{gid}-negative-{rank}'
                catalog[pid] = {'product_id': pid, 'product_title': pid, 'product_text': pid, 'split': split}
                candidates.append({'product_id': pid, 'score': float(5-rank)})
                pairs.append({'negative_id': pid, 'status': 'ok', 'nl_query': f'{gid} query {rank}',
                              'rephrased_query': f'{gid} rephrased {rank}', 'item': gid, 'query_distance': rank+1})
            groups.append({'group_id': gid, 'split': split, 'original_query': gid,
                           'positive_product': {'product_id': gid, 'product_title': gid, 'product_text': gid},
                           'positive_component': gid,
                           'candidates': candidates})
            gold_id, baseline_id = selected_candidates(groups[-1], seed)
            results.append({'group_id': gid, 'baseline_negative_id': baseline_id,
                            'pairs': [p for p in pairs if p['negative_id'] == gold_id]})
    return groups, catalog, results


class BM25Tests(unittest.TestCase):
    def test_scores_match_hand_calculation_and_exclusions(self):
        docs = ['red red shirt', 'red shirt', 'blue cotton shirt', 'unrelated']
        model = BM25(docs)
        avgdl = sum(len(d.split()) for d in docs)/len(docs)
        idf = math.log(1 + (4-2+0.5)/(2+0.5))
        expected = [idf*2*2.5/(2+1.5*(0.25+0.75*3/avgdl)),
                    idf*2.5/(1+1.5*(0.25+0.75*2/avgdl)), 0, 0]
        np.testing.assert_allclose(model.scores('RED'), expected, rtol=1e-6)
        ranked = model.ranked('red shirt', np.array([True, True, False, True]), {0})
        self.assertEqual([i for i, _ in ranked], [1, 3])
        self.assertEqual(list(model.ranked('no-overlap', np.ones(4, dtype=bool))), [(i, 0.0) for i in range(4)])

    def test_all_text_versions_and_aliases_share_component_without_labels(self):
        frame = pd.DataFrame([('a', 'a', 'first text'), ('a', 'a', 'second text'),
                              ('b', 'b', 'second text'), ('c', 'c', 'third text')],
                             columns=['product_id', 'product_title', 'product_text'])
        _, roots, documents = catalog_components(frame)
        self.assertEqual(roots['a'], roots['b'])
        self.assertEqual(documents['first text'], documents['second text'])
        self.assertNotEqual(roots['a'], roots['c'])

    def test_one_sampled_pair_per_positive_and_identical_evaluation(self):
        groups, catalog, results = fixture()
        gold, baseline, replacements, _ = build_rows(groups, catalog, results)
        self.assertEqual(len(gold), 18)
        self.assertEqual(len(replacements), 3)
        for before, after in zip(gold, baseline):
            if before['split'] != 'train' or before['negative_example_source'] == 'random':
                self.assertEqual(before, after)
            else:
                self.assertNotEqual(before['negative_id'], after['negative_id'])
                self.assertNotEqual(before['negative_example'], after['negative_example'])
                self.assertEqual(after['negative_example_source'], 'baseline')
                self.assertIsNone(after['query_distance'])
                for key in ('nl_query', 'rephrased_query', 'positive_id', 'positive_example', 'split'):
                    self.assertEqual(before[key], after[key])
        for group in groups:
            rows = [r for r in gold if r['original_query'] == group['original_query']]
            hard_ids = {r['negative_id'] for r in rows if r['negative_example_source']=='bm25'}
            self.assertEqual(hard_ids, {selected_candidates(group)[0]})
            self.assertEqual(sum(r['negative_example_source']=='random' for r in rows), 1)
            if group['split'] == 'train':
                other = [r for r in baseline if r['group_id'] == group['group_id'] and r['negative_example_source'] == 'baseline']
                self.assertEqual([r['negative_id'] for r in other], [selected_candidates(group)[1]])
        self.assertEqual(build_rows(groups, catalog, list(reversed(results)))[0:3], (gold, baseline, replacements))

    def test_easy_negative_excludes_other_text_versions_of_positive(self):
        for seed in range(20):
            groups, catalog, results = fixture(seed)
            first, alias = groups[0], groups[1]
            alias['positive_component'] = first['positive_component']
            aliases = {first['positive_product']['product_id'], alias['positive_product']['product_id']}
            rows = build_rows(groups, catalog, results, seed)[0]
            for row in rows:
                if row['positive_id'] in aliases and row['negative_example_source'] == 'random':
                    self.assertNotIn(row['negative_id'], aliases)

    def test_failed_selected_pair_drops_both_matched_rows_without_resampling(self):
        groups, catalog, results = fixture()
        results[0]['pairs'][0] = {'negative_id': results[0]['pairs'][0]['negative_id'], 'status': 'feature_generation_failed'}
        gold, _, _, report = build_rows(groups, catalog, results)
        self.assertEqual(report['dropped_groups']['selected_pair_generation_failed'], 1)
        self.assertEqual(len(gold), 16)
        self.assertFalse(any(r['original_query'] == groups[0]['original_query'] for r in gold))
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            build_rows(groups, catalog, results[:-1])

    def test_selection_is_reproducible_and_covers_distinct_candidates(self):
        group = fixture()[0][0]
        sampled = [selected_candidates(group, seed) for seed in range(200)]
        self.assertEqual(sampled, [selected_candidates(group, seed) for seed in range(200)])
        self.assertEqual(len(set(sampled)), 20)
        self.assertTrue(all(gold != baseline for gold, baseline in sampled))

    def test_legacy_five_pair_data_and_duplicate_selected_rows_are_rejected(self):
        import pyarrow as pa
        groups, catalog, results = fixture()
        rows, _, _, report = build_rows(groups, catalog, results)
        verify_bm25_protocol(pa.Table.from_pylist(rows), report)
        for bad in ({}, dict(report, protocol='old-five-pairs')):
            with self.assertRaisesRegex(ValueError, 'Rebuild BM25'):
                verify_bm25_protocol(pa.Table.from_pylist(rows), bad)
        with self.assertRaisesRegex(ValueError, 'exactly one hard'):
            verify_bm25_protocol(pa.Table.from_pylist(rows + rows[:2]), dict(report, rows=len(rows)+2))
        results[0]['pairs'] *= 5
        with self.assertRaisesRegex(ValueError, 'exactly one preselected'):
            build_rows(groups, catalog, results)

    def test_cached_generation_selects_once_without_success_bias_or_new_calls(self):
        groups, catalog, results = fixture()
        legacy = []
        for group in groups:
            pair = results[len(legacy)]['pairs'][0]
            legacy.append({'group_id': group['group_id'], 'pairs': [dict(pair, negative_id=c['product_id'])
                                                                  for c in group['candidates']]})
        chosen = selected_candidates(groups[0])[0]
        next(p for p in legacy[0]['pairs'] if p['negative_id'] == chosen)['status'] = 'feature_generation_failed'
        config = dict(protocol=PROTOCOL, model='test', seed=42, thinking_budget=0, temperature=1.0,
                      candidates_sha256='candidates', catalog_sha256='catalog', style_examples_sha256='styles',
                      source_hashes={name: 'hash' for name in ('preprocess_text.py', 'rephrase_dataset.py',
                                                              'utils/query_render.py', 'utils/retry.py')})
        with tempfile.TemporaryDirectory() as directory:
            work, source = Path(directory)/'new', Path(directory)/'old'
            work.mkdir(); source.mkdir()
            (source/'generation_config.json').write_text(json.dumps(config))
            journal = '\n'.join(json.dumps(r) for r in legacy)+'\n'
            (source/'generated.jsonl').write_text(journal)
            with patch('utils.build_bm25_text.generation_config', return_value=config):
                reuse_generated(work, source, groups, 'test', 42)
            selected = [json.loads(line) for line in (work/'generated.jsonl').read_text().splitlines()]
            self.assertTrue(all(len(r['pairs']) == 1 for r in selected))
            self.assertEqual(selected[0]['pairs'][0]['negative_id'], chosen)
            self.assertEqual(selected[0]['pairs'][0]['status'], 'feature_generation_failed')
            gold, baseline, _, report = build_rows(groups, catalog, selected)
            self.assertEqual(len(gold), 16)
            self.assertEqual(len(baseline), 16)
            self.assertEqual(report['dropped_groups']['selected_pair_generation_failed'], 1)
            self.assertEqual(json.loads((work/'generation_reuse.json').read_text())['new_api_calls'], 0)
            self.assertEqual((source/'generated.jsonl').read_text(), journal)

    def test_cross_split_text_alias_is_rejected(self):
        groups, catalog, results = fixture()
        rows = build_rows(groups, catalog, results)[0]
        changed = deepcopy(rows)
        next(r for r in changed if r['split']=='validation')['negative_example'] = rows[0]['positive_example']
        with self.assertRaisesRegex(ValueError, 'Document text leak'):
            verify_rows(changed)

    def test_generated_query_case_alias_cannot_leak_across_splits(self):
        import pyarrow as pa
        groups, catalog, results = fixture()
        rows = build_rows(groups, catalog, results)[0]
        verify_evaluation_isolation(pa.Table.from_pylist(rows))
        row = next(r for r in rows if r['split'] == 'validation')
        row['rephrased_query'] = rows[0]['nl_query'].upper()
        with self.assertRaisesRegex(ValueError, 'generated query overlap'):
            verify_evaluation_isolation(pa.Table.from_pylist(rows))

    def test_validation_plan_is_independent_and_text_only(self):
        declared, sweep = bm25_plan()
        self.assertEqual(len(sweep), 43)
        self.assertTrue(all(c.modality=='text' and c.seed==42 and c.split=='val' for c in sweep))
        winners = {c.group: {'condition': asdict(c)} for c in reversed(sweep)}
        winners.update({c.group: {'condition': asdict(c)} for c in nv_mse_sweep(winners)})
        main = final_conditions(declared, winners)
        self.assertEqual(len(main), 96)
        self.assertEqual(len({(c.style,c.negs,c.seed) for c in main}), 48)
        self.assertEqual({c.negs for c in main}, {'labeled', 'baseline-bm25', 'mined'})

    def test_nv_plan_reselects_mining_and_mse_on_bm25_validation(self):
        declared, first = bm25_plan(nv_only=True)
        self.assertEqual([c.mining for c in first], list(NV_VARIANTS))
        self.assertTrue(all(c.modality == 'text' and c.seed == 42 and c.split == 'val'
                            and c.negs == 'mined' for c in first))
        winners = {first[-1].group: {'condition': asdict(first[-1])}}
        second = nv_mse_sweep(winners)
        self.assertEqual({c.mining for c in second}, {NV_VARIANTS[-1]})
        self.assertEqual({(c.easy, c.V) for c in second},
                         {(e, v) for e in EASY_LEVELS for v in MSE_V_LEVELS})
        winners[second[-1].group] = {'condition': asdict(second[-1])}
        main = final_conditions(declared, winners)
        self.assertEqual(len(main), 24)
        self.assertEqual({c.mining for c in main}, {NV_VARIANTS[-1]})
        self.assertEqual({c.seed for c in main}, {42, 43, 44})
        self.assertEqual({c.split for c in main}, {'val', 'test'})
        self.assertEqual({(c.easy, c.V) for c in main if c.style == 'mse-mined'}, {(40, 80)})
        bases = {'text': '/new-bm25', 'multimodal': '/image'}
        self.assertEqual(len({c.run_name(bases) for c in first + second + main}), 27)
        self.assertTrue(all(c.dataset(bases).startswith('/new-bm25_rephrased-in-context_mined-')
                            for c in first + second + main))

    def test_nv_mining_jobs_use_new_text_base_and_existing_protocol(self):
        config = dict(bases={'text': '/new-bm25', 'multimodal': '/image'}, python='python', gpus='4 6')
        jobs = nv_dataset_jobs(config)
        self.assertEqual(len(jobs), 8)
        for path, report, cmd in jobs:
            self.assertTrue(path.startswith('/new-bm25_rephrased-in-context_mined-'))
            self.assertEqual(cmd[4], '/new-bm25_rephrased-in-context_baseline-bm25-rephrased')
            self.assertEqual(cmd[cmd.index('--output-dir') + 1], path)
            self.assertEqual(report, 'mining_report.json')
            self.assertEqual(cmd[cmd.index('--top-k') + 1], path.split('_mined-rephrased_k')[1].split('_')[0])
            self.assertEqual(cmd[cmd.index('--fallback') + 1], 'weakest')
            self.assertEqual(cmd[cmd.index('--encode-devices') + 1:cmd.index('--output-dir')], ['cuda:0', 'cuda:1'])

    def test_nv_orchestration_finishes_validation_before_any_test_evaluation(self):
        declared, first = bm25_plan(nv_only=True)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            config = dict(bases={'text': str(work / 'bm25'), 'multimodal': str(work / 'image')},
                          models_root=str(work / 'models'), note='bm25', nv_only=True)
            calls = []

            def phase(name, rows, config, work):
                calls.append(name)
                if name == 'main':
                    self.assertTrue((work / 'selection.json').is_file())
                    self.assertEqual({c.mining for c in rows}, {NV_VARIANTS[-1]})
                    self.assertEqual({(c.easy, c.V) for c in rows if c.style == 'mse-mined'}, {(40, 80)})
                    self.assertEqual({c.seed for c in rows}, {42, 43, 44})
                    self.assertEqual({c.negs for c in rows}, {'mined'})
                    return
                for index, c in enumerate(rows):
                    self.assertEqual((c.split, c.seed), ('val', 42))
                    run = Path(config['models_root']) / c.run_name(config['bases'], config['note'])
                    (run / 'final').mkdir(parents=True)
                    (run / 'final/modules.json').write_text('[]')
                    (run / 'preds_val').mkdir()
                    meta = dict(split='validation', n_queries=10,
                                args=dict(query_kind='rephrased', split_seed=42,
                                          dataset=c.dataset(config['bases']), model_path=str(run / 'final')),
                                metrics={'recall@5': (index + 1) / 10})
                    (run / 'preds_val/meta.json').write_text(json.dumps(meta))

            with patch('utils.retrain_bm25.run_phase', side_effect=phase), \
                 patch('utils.retrain_bm25.summarize_nv') as summary:
                train_and_evaluate(config, work, declared, first)
            self.assertEqual(calls, ['initial_sweeps', 'dependent_sweeps', 'main'])
            summary.assert_called_once()
            self.assertEqual(json.loads((work / 'status.json').read_text())['phase'], 'complete')
            self.assertEqual(json.loads((work / 'analysis_profile.json').read_text())['bases'], config['bases'])


if __name__ == '__main__':
    unittest.main()
