import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from utils.training_plan import (Condition, EASY_LEVELS, MSE_V_LEVELS, NV_VARIANTS,
                                 dependent_sweeps, final_conditions, initial_sweeps,
                                 mining_settings, read_conditions, select_winners, write_conditions)
from utils.retrain_paper import dataset_jobs, execute, verify_dataset

ROOT = Path(__file__).resolve().parents[1]


def predictions(rows, root, bases, scores=None):
    for index, c in enumerate(rows):
        run = root / c.run_name(bases)
        (run / 'final').mkdir(parents=True, exist_ok=True)
        (run / 'final/modules.json').write_text('[]')
        (run / 'preds_val').mkdir(exist_ok=True)
        meta = {'split': 'validation', 'n_queries': 10,
                'args': {'query_kind': 'rephrased', 'split_seed': 42,
                         'dataset': c.dataset(bases), 'model_path': str(run / 'final')},
                'metrics': {'recall@5': scores[index] if scores else 0.5,
                            'recall@20': scores[index] if scores else 0.5}}
        (run / 'preds_val/meta.json').write_text(json.dumps(meta))


class TrainingPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / 'models'
        self.bases = {m: str(self.root / m) for m in ('text', 'multimodal')}

    def winners(self, rows):
        predictions(rows, self.models, self.bases)
        return select_winners(rows, self.models, self.bases)

    def test_complete_margin_grid_for_each_negative_source_and_modality(self):
        first = initial_sweeps()
        winners = self.winners(first)
        second = dependent_sweeps(winners)
        for mod in self.bases:
            for negs in (('labeled', 'baseline', 'baseline-v3', 'mined') if mod == 'text' else ('labeled', 'baseline', 'mined')):
                grid = {(r.easy, r.V) for r in first + second
                        if r.modality == mod and r.style == 'mse-mined' and r.negs == negs}
                self.assertEqual(grid, {(e, v) for e in EASY_LEVELS for v in MSE_V_LEVELS})
        self.assertEqual({min(e / v, 1) for e in EASY_LEVELS for v in MSE_V_LEVELS},
                         {0.125, 0.25, 0.5, 1.0})

    def test_incomplete_wrong_split_wrong_dataset_and_stale_sweeps_fail(self):
        rows = initial_sweeps()[:2]
        predictions(rows[:1], self.models, self.bases)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            select_winners(rows, self.models, self.bases)
        predictions(rows, self.models, self.bases, [0.1, 0.9])
        run = self.models / rows[1].run_name(self.bases)
        path = run / 'preds_val/meta.json'
        original = json.loads(path.read_text())
        for mutation in ('split', 'dataset', 'score'):
            meta = json.loads(json.dumps(original))
            if mutation == 'split': meta['split'] = 'test'
            if mutation == 'dataset': meta['args']['dataset'] += '_old'
            if mutation == 'score': meta['metrics']['recall@5'] = float('nan')
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                select_winners(rows, self.models, self.bases)
        path.write_text(json.dumps(original))
        timestamp = path.stat().st_mtime + 10
        os.utime(run / 'final/modules.json', (timestamp, timestamp))
        with self.assertRaisesRegex(ValueError, 'Stale'):
            select_winners(rows, self.models, self.bases)

    def test_selection_uses_validation_and_deterministic_grid_ties(self):
        rows = initial_sweeps()[:3]
        predictions(rows, self.models, self.bases, [0.1, 0.8, 0.8])
        run = self.models / rows[0].run_name(self.bases)
        (run / 'preds').mkdir()
        (run / 'preds/meta.json').write_text(json.dumps({'metrics': {'recall@5': 1.0}}))
        winner = select_winners(rows, self.models, self.bases)[rows[0].group]
        self.assertEqual(winner['condition']['mining'], rows[1].mining)
        with self.assertRaisesRegex(ValueError, 'seed-42'):
            select_winners([Condition('text', 'mse-mined', 20, 10, seed=43)], self.models, self.bases)

    def test_new_mining_and_easy_winners_feed_dependent_searches(self):
        first = initial_sweeps()
        scores = [0.99 if c.mining == NV_VARIANTS[-1] or (c.easy == 40 and c.V == 80) else 0.1 for c in first]
        predictions(first, self.models, self.bases, scores)
        winners = select_winners(first, self.models, self.bases)
        rows = dependent_sweeps(winners)
        self.assertTrue(all(c.mining == NV_VARIANTS[-1] for c in rows))
        self.assertEqual(len(rows), 18)
        self.assertEqual({c.negs for c in rows}, {'mined'})
        self.assertEqual(winners['text|ours-mse-batched|labeled|']['condition']['easy'], 40)

    def test_every_active_model_group_gets_selected_main_seeds(self):
        declared = read_conditions(ROOT / 'paper.sh')
        first = initial_sweeps()
        winners = self.winners(first)
        second = dependent_sweeps(winners)
        winners.update(self.winners(second))
        main = final_conditions(declared, winners)
        self.assertEqual({r.group for r in main}, {r.group for r in declared})
        for group in {r.group for r in main}:
            self.assertEqual({r.seed for r in main if r.group == group}, {42, 43, 44})
        for row in main:
            if row.group in winners:
                chosen = winners[row.group]['condition']
                self.assertEqual((row.easy, row.V), (chosen['easy'], chosen['V']))
        self.assertEqual(len({r.run_name(self.bases) for r in main}), 108)
        self.assertEqual(len({r.run_name(self.bases) for r in first + second + main}), 206)
        self.assertEqual(len(first), 95)
        for path, report, command in dataset_jobs(self.bases, 'python'):
            if report == 'mining_report.json':
                settings = mining_settings(path.split('_mined-rephrased_')[1])
                self.assertEqual(command[command.index('--top-k') + 1], str(settings['top_k']))
                self.assertEqual(command[command.index('--filter') + 1], settings['filter'])
                self.assertEqual('--relative-margin' in command, settings['filter'] == 'percpos')
                self.assertEqual(command[command.index('--skip-survivors') + 1], '0')
        self.assertEqual({r.negs for r in declared}, {'labeled', 'baseline', 'baseline-v3', 'mined'})
        self.assertFalse({'mse', 'infonce'} & {r.style for r in declared})
        expected = {f'{mod}|{style}|{negs}|' for mod in self.bases
                    for style, negs in [(s, n) for s in ('infonce-mined', 'siglip-mined', 'mse-mined', 'cosent')
                                       for n in ('labeled', 'baseline', 'mined')]
                    + [(s, 'labeled') for s in ('infonce-ours-v3', 'siglip-v3', 'ours-mse-batched', 'ours-cosent')]}
        expected.update(f'text|{style}|baseline-v3|' for style in ('infonce-mined', 'siglip-mined', 'mse-mined', 'cosent'))
        self.assertEqual({r.group for r in declared}, expected)
        self.assertEqual(len(main), len(set(main)))
        winners.pop('text|mse-mined|baseline|')
        with self.assertRaisesRegex(ValueError, 'No validation winner'):
            final_conditions(declared, winners)

    def test_retired_infonce_cli_config_and_loss_rejected(self):
        import contextlib
        import io
        import sys
        from train import build_loss, load_config, parse_args
        from utils import graded_losses
        self.assertFalse(hasattr(graded_losses, 'GradedInfoNCELoss'))
        self.assertFalse(hasattr(graded_losses, 'MarginInfoNCELoss'))
        self.assertIsInstance(build_loss(None, 'infonce-ours-v3', easy_label=1.0),
                              graded_losses.GradedExponentialInfoNCELoss)
        config = self.root / 'config.yaml'
        for style in ('ours-infonce', 'ours-infonce-margin'):
            with self.subTest(style=style):
                with patch.object(sys, 'argv', ['train.py', '--modality', 'text', '--training-style', style]):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        parse_args()
                    self.assertEqual(error.exception.code, 2)
                config.write_text(f'training_style: {style}\n')
                with patch.object(sys, 'argv', ['train.py', '--modality', 'text', '--config', str(config)]):
                    args = parse_args()
                with self.assertRaisesRegex(ValueError, 'Retired InfoNCE.*infonce-ours-v3'):
                    load_config(args, 'rephrased')
                with self.assertRaisesRegex(ValueError, 'Invalid training style'):
                    build_loss(None, style, easy_label=1.0)

    def test_retired_infonce_conditions_rejected(self):
        from utils.paper_analysis import parse_conditions
        table = self.root / 'conditions.tsv'
        for style in ('ours-infonce', 'ours-infonce-margin'):
            with self.subTest(style=style):
                write_conditions(table, [Condition('text', style, 20)])
                for reader in (read_conditions, parse_conditions):
                    with self.assertRaisesRegex(ValueError, 'Retired InfoNCE.*infonce-ours-v3'):
                        reader(table)
        active = [Condition('text', 'infonce-ours-v3', 20), Condition('text', 'infonce-mined')]
        write_conditions(table, active)
        self.assertEqual(read_conditions(table), active)
        self.assertEqual(parse_conditions(table)['style'].tolist(), [c.style for c in active])

    def test_scheduler_rejects_retired_infonce_even_with_checkpoint(self):
        table = self.root / 'conditions.tsv'
        env = dict(os.environ, PAPER_ROOT=str(ROOT), PAPER_CONDITIONS_FILE=str(table),
                   TEXT_DATASET=self.bases['text'], MODELS_ROOT=str(self.models), NOTE='paper',
                   LOG_DIR=str(self.root / 'logs'), DRY_RUN='1', EVAL_HUMAN='0', ONLY='', SMOKE='0')
        env.pop('PAPER_SNAPSHOT', None)
        for style in ('ours-infonce', 'ours-infonce-margin'):
            with self.subTest(style=style):
                row = Condition('text', style, 20)
                Path(row.dataset(self.bases)).mkdir(exist_ok=True)
                checkpoint = self.models / row.run_name(self.bases) / 'final'
                checkpoint.mkdir(parents=True)
                (checkpoint / 'modules.json').write_text('[]')
                write_conditions(table, [row])
                result = subprocess.run(['bash', str(ROOT / 'paper.sh')], cwd=ROOT, env=env,
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f'retired InfoNCE style {style}; use infonce-ours-v3', result.stderr)

    def test_resolved_file_roundtrip_and_notebook_profile(self):
        from utils.paper_analysis import parse_conditions, human_conditions, active_dataset_bases
        table = self.root / 'conditions.tsv'
        rows = [Condition('text', 'mse-mined', 80, 40, 'baseline', split='test'),
                Condition('text', 'mse-mined', 20, 10, 'baseline')]
        write_conditions(table, rows)
        self.assertEqual(read_conditions(table), rows)
        profile = self.root / 'profile.json'
        profile.write_text(json.dumps({'models_root': str(self.models), 'note': 'paper', 'bases': self.bases,
                                       'conditions': str(table), 'selection': 'test.json', 'mixed_mining': {}}))
        with patch.dict(os.environ, {'PAPER_ANALYSIS_PROFILE': str(profile)}, clear=True):
            self.assertEqual(parse_conditions().V.to_list(), [80, 20])
            self.assertEqual(human_conditions().V.to_list(), [80])
            self.assertEqual(active_dataset_bases(), {'text': 'text', 'multimodal': 'multimodal'})

    def test_additional_profile_keeps_baseline_versions_and_selection_separate(self):
        from utils.paper_analysis import discover_profile_runs, human_conditions, parse_conditions
        primary = Condition('text', 'mse-mined', 20, 10, 'baseline', split='test')
        v3 = Condition('text', 'mse-mined', 40, 10, 'baseline-v3', split='test')
        sweep = Condition('text', 'mse-mined', 80, 10, 'baseline-v3')
        profiles = []
        for name, rows in [('v2', [primary]), ('v3', [v3, sweep])]:
            table = self.root / (name + '.tsv')
            write_conditions(table, rows)
            models = self.root / name
            for row in rows:
                (models / row.run_name(self.bases)).mkdir(parents=True)
            profile = self.root / (name + '.json')
            profile.write_text(json.dumps(dict(models_root=str(models), note='paper', bases=self.bases,
                                               conditions=str(table), selection='selection.json')))
            profiles.append(profile)
        env = {'PAPER_ANALYSIS_PROFILE': str(profiles[0]),
               'PAPER_ANALYSIS_EXTRA_PROFILES': str(profiles[1])}
        with patch.dict(os.environ, env, clear=True):
            combined = parse_conditions()
            self.assertEqual(len(combined), 3)
            main = human_conditions()
            self.assertEqual(dict(zip(main.negs, main.V)), {'baseline': 20, 'baseline-v3': 40})
            runs = discover_profile_runs()
            self.assertEqual(len(runs), 3)
            for row in runs.itertuples():
                self.assertEqual(Path(row.run_dir).parent.name, 'v3' if row.negs == 'baseline-v3' else 'v2')
            self.assertEqual(len(parse_conditions(self.root / 'v2.tsv')), 1)

    def test_modality_profiles_isolate_text_experiments_and_keep_image_nv(self):
        from utils.paper_analysis import active_dataset_bases, discover_profile_runs, human_conditions
        profiles = {}
        for name, text_base, note in [('bm25', 'bm25', 'bm25'), ('old', 'legacy', 'paper')]:
            bases = dict(self.bases, text=str(self.root / text_base))
            rows = [Condition('text', 'infonce-mined', split='test'),
                    Condition('text', 'untrained', split='test'),
                    Condition('multimodal', 'infonce-mined', negs='mined', split='test')]
            if name == 'old':
                rows.append(Condition('text', 'infonce-mined', negs='mined', split='test'))
            table = self.root / (name + '.tsv')
            write_conditions(table, rows)
            models = self.root / name
            for row in rows:
                (models / row.run_name(bases, note)).mkdir(parents=True)
            profile = self.root / (name + '.json')
            profile.write_text(json.dumps(dict(models_root=str(models), note=note, bases=bases,
                                               conditions=str(table), selection='selection.json')))
            profiles[name] = str(profile)
        active = self.root / 'active.json'
        active.write_text(json.dumps({'modality_profiles': {'text': profiles['bm25'],
                                                           'multimodal': profiles['old']},
                                      'exclude_styles': ['untrained'],
                                      'reference_profiles': [{'path': profiles['old'],
                                                              'modalities': ['text'], 'negs': ['mined']}]}))
        with patch.dict(os.environ, {'PAPER_ANALYSIS_PROFILE': str(active)}, clear=True):
            self.assertEqual(active_dataset_bases()['text'], 'bm25')
            conditions = human_conditions()
            self.assertEqual(list(zip(conditions.modality, conditions.negs)),
                             [('text', 'labeled'), ('multimodal', 'mined'), ('text', 'mined')])
            runs = discover_profile_runs()
            self.assertEqual(len(runs), 3)
            self.assertEqual(runs[runs.modality == 'text'].note.tolist(), ['bm25', 'paper'])
            self.assertEqual(runs[runs.reference].negs.tolist(), ['mined'])
            self.assertEqual(runs[runs.modality == 'multimodal'].note.tolist(), ['paper'])

    def test_additional_profiles_reject_incompatible_datasets_and_duplicate_roots(self):
        from utils.training_profile import analysis_profiles
        profile = dict(models_root=str(self.models), note='paper', bases=self.bases,
                       conditions='conditions.tsv', selection='selection.json')
        primary, extra = self.root / 'primary.json', self.root / 'extra.json'
        primary.write_text(json.dumps(profile))
        extra.write_text(json.dumps(profile))
        env = {'PAPER_ANALYSIS_PROFILE': str(primary), 'PAPER_ANALYSIS_EXTRA_PROFILES': str(extra)}
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(ValueError, 'Duplicate model roots'):
                analysis_profiles()
            profile['models_root'] = str(self.root / 'other-models')
            profile['bases'] = dict(self.bases, text='different-dataset')
            extra.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, 'share the primary datasets'):
                analysis_profiles()

    def test_scheduler_override_has_same_names_and_does_not_launch_in_dry_run(self):
        row = Condition('text', 'mse-mined', 80, 40, 'baseline')
        Path(row.dataset(self.bases)).mkdir()
        table = self.root / 'conditions.tsv'
        write_conditions(table, [row])
        env = dict(os.environ, PAPER_ROOT=str(ROOT), PAPER_CONDITIONS_FILE=str(table),
                   TEXT_DATASET=self.bases['text'], MODELS_ROOT=str(self.models), NOTE='paper',
                   LOG_DIR=str(self.root / 'logs'), DRY_RUN='1', EVAL_HUMAN='0', ONLY='', SMOKE='0')
        env.pop('PAPER_SNAPSHOT', None)
        snapshot = self.root / 'paper.sh'
        snapshot.write_text((ROOT / 'paper.sh').read_text())
        result = subprocess.run(['bash', str(snapshot)], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(row.run_name(self.bases) + '@val', result.stdout)
        self.assertIn('without running anything', result.stdout)
        self.assertFalse((self.models / row.run_name(self.bases)).exists())

    def test_default_paper_entrypoint_plans_missing_datasets_without_training(self):
        run_id = 'test-plan-' + self.root.name
        import shutil
        self.addCleanup(shutil.rmtree, ROOT / 'logs/retrain' / run_id, True)
        env = dict(os.environ, RUN_ID=run_id, DRY_RUN='1', ONLY='', SMOKE='0',
                   EVAL_HUMAN='0', FORCE_TRAIN='0', FORCE_TEST='0')
        for key in ('PAPER_CONDITIONS_FILE', 'PAPER_SNAPSHOT', 'MODELS_ROOT',
                    'TEXT_DATASET', 'IMG_DATASET', 'NOTE'):
            env.pop(key, None)
        result = subprocess.run(['bash', 'paper.sh'], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['main_models'], 108)
        self.assertEqual(plan['total_unique_models'], 206)
        self.assertFalse((ROOT / 'models' / run_id).exists())
        self.assertFalse((ROOT / 'logs/retrain' / run_id / 'status.json').exists())

    def test_full_orchestration_resolves_both_searches_before_main(self):
        work = self.root / 'work';work.mkdir()
        config = {'bases': self.bases, 'models_root': str(self.models), 'note': 'paper',
                  'python': 'python', 'gpus': '0', 'jobs_per_gpu': 2}
        calls = []
        def fake_phase(name, rows, config, work):
            calls.append(name)
            if name != 'main':
                self.assertTrue(all(r.split == 'val' and r.seed == 42 for r in rows))
                predictions(rows, self.models, self.bases)
            else:
                self.assertTrue((work / 'selection.json').exists())
                self.assertEqual({r.seed for r in rows}, {42, 43, 44})
        with patch('utils.retrain_paper.ROOT', self.root), \
             patch('utils.retrain_paper.verify_human_holdout'), \
             patch('utils.retrain_paper.build_datasets', side_effect=lambda *args: calls.append('datasets')), \
             patch('utils.retrain_paper.run_phase', side_effect=fake_phase):
            execute(config, work, read_conditions(ROOT / 'paper.sh'))
        self.assertEqual(calls, ['datasets', 'initial_sweeps', 'dependent_sweeps', 'main'])
        self.assertTrue((self.root / 'analysis/active_training.json').exists())
        self.assertEqual(json.loads((work / 'status.json').read_text())['phase'], 'complete')

    def test_failed_main_does_not_publish_the_analysis_default(self):
        work = self.root / 'work';work.mkdir()
        config = {'bases': self.bases, 'models_root': str(self.models), 'note': 'paper',
                  'python': 'python', 'gpus': '0', 'jobs_per_gpu': 2}
        def fake_phase(name, rows, config, work):
            if name == 'main':
                raise RuntimeError('training failed')
            predictions(rows, self.models, self.bases)
        with patch('utils.retrain_paper.ROOT', self.root), \
             patch('utils.retrain_paper.verify_human_holdout'), \
             patch('utils.retrain_paper.build_datasets'), \
             patch('utils.retrain_paper.run_phase', side_effect=fake_phase):
            with self.assertRaisesRegex(RuntimeError, 'training failed'):
                execute(config, work, read_conditions(ROOT / 'paper.sh'))
        self.assertFalse((self.root / 'analysis/active_training.json').exists())

    def test_mining_reuse_checks_report_configuration(self):
        from datasets import Dataset
        base = self.root / 'base'
        variant = self.root / 'base_mined-rephrased_k10_p90'
        rows = [dict(split='train', nl_query='q', rephrased_query='q', positive_example='p',
                     negative_example='n', negative_example_source='Substitute')]
        Dataset.from_list(rows).save_to_disk(str(base))
        Dataset.from_list(rows).save_to_disk(str(variant))
        report = {'input': str(base), 'fallback': 'weakest', 'n_dropped_no_survivor': 0,
                  'filter': 'percpos', 'relative_margin': 0.1, 'skip_survivors': 0, 'top_k': 10}
        path = variant / 'mining_report.json'
        path.write_text(json.dumps(report))
        self.assertEqual(verify_dataset(variant, path.name, base), 1)
        report['relative_margin'] = 0.2
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, 'planned configuration'):
            verify_dataset(variant, path.name, base)

    def test_dataset_verification_rejects_changed_evaluation(self):
        from datasets import Dataset
        base = self.root / 'base';variant = self.root / 'variant'
        rows = [dict(split='train', nl_query='q1', rephrased_query='q1', positive_example='p1',
                     negative_example='n1', negative_example_source='Substitute'),
                dict(split='test', nl_query='q2', rephrased_query='q2', positive_example='p2',
                     negative_example='n2', negative_example_source='Substitute')]
        Dataset.from_list(rows).save_to_disk(str(base))
        Dataset.from_list(rows).save_to_disk(str(variant))
        (variant / 'baseline_report.json').write_text(json.dumps({'input': str(base)}))
        self.assertEqual(verify_dataset(variant, 'baseline_report.json', base), 2)
        rows[1]['negative_example'] = 'changed'
        Dataset.from_list(rows).save_to_disk(str(variant))
        with self.assertRaisesRegex(ValueError, 'Validation/test'):
            verify_dataset(variant, 'baseline_report.json', base)


if __name__ == '__main__':
    unittest.main()
