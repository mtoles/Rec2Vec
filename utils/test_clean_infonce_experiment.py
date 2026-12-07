from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset

from utils import retrain_clean_infonce as experiment
from utils import retrain_infonce_variants as previous_experiment
from utils.training_plan import Condition, V_LEVELS, final_conditions, write_conditions


class CleanInfoNCEExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def make_sources(self):
        (self.root / 'utils').mkdir()
        for relative, content in {'train.py': 'pass\n', 'utils/loss.py': 'scale = 20\n',
                                  'config.yaml': 'seed: 42\n', 'paper.sh': '#!/bin/bash\n',
                                  'source_manifest.json': '{}\n'}.items():
            (self.root / relative).write_text(content)

    def previous_fixture(self):
        previous = self.root / 'previous'
        previous.mkdir()
        bases = {modality: str(self.root / 'datasets' / modality) for modality in ('text', 'multimodal')}
        for base in bases.values():
            Dataset.from_dict({'query': ['query one', 'query two']}).save_to_disk(base + '_rephrased-in-context')
        states = experiment.resolved_hashes(experiment.dataset_states(bases))
        config = {'bases': bases, 'models_root': str(self.root / 'models'), 'note': 'reference-fixture',
                  'dataset_states': states, 'reference_hashes': {}, 'source_hashes': {'train.py': 'previous-source'}}

        def record(condition):
            run = Path(config['models_root']) / condition.run_name(bases, config['note'])
            (run / 'final').mkdir(parents=True)
            (run / 'final/modules.json').write_text('[]')
            (run / 'preds_val').mkdir()
            metadata = {'split': 'validation', 'n_queries': 2, 'n_corpus': 3,
                        'args': {'split_seed': 42, 'query_kind': 'rephrased',
                                 'dataset': condition.dataset(bases), 'model_path': str(run / 'final')},
                        'metrics': {'recall@5': 0.4, 'recall@20': 0.6}}
            (run / 'preds_val/meta.json').write_text(json.dumps(metadata))
            (run / 'preds').mkdir()
            (run / 'preds/meta.json').write_text('TEST OUTPUT MUST NEVER BE READ')
            return previous_experiment.validation_record(condition, config)

        original = [record(Condition(modality, style, V=value, seed=seed))
                    for modality in bases for style, value in (('infonce-mined', None), ('infonce-ours-v3', 20))
                    for seed in (42, 43, 44)]
        original_hashes = {str(Path(row['run_dir']) / 'preds_val/meta.json'):
                           experiment.digest(Path(row['run_dir']) / 'preds_val/meta.json') for row in original}
        config['reference_hashes'] = original_hashes
        screening = previous_experiment.screening_conditions()
        winners = {}
        for row in screening:
            if row.V is None or row.V == 40:
                winners[row.group] = {'condition': asdict(row), 'recall': 0.5}
        repeats = final_conditions(screening, winners)
        for condition in repeats:
            record(condition)
        (previous / 'config.json').write_text(json.dumps(config))
        (previous / 'references.json').write_text(json.dumps(original))
        (previous / 'selection.json').write_text(json.dumps(winners))
        write_conditions(previous / 'screening.tsv', screening)
        write_conditions(previous / 'seed_repeats.tsv', repeats)
        return previous, bases, original, original_hashes, states, repeats

    def test_plan_has66_screening_and36_new_repeats_without_test_or_v_for_control(self):
        screening = experiment.screening_conditions()
        self.assertEqual(len(screening), 66)
        self.assertEqual(len(set(screening)), 66)
        self.assertEqual({row.split for row in screening}, {'val'})
        self.assertEqual({row.seed for row in screening}, {42})
        self.assertEqual({row.negs for row in screening}, {'labeled'})
        winners = {}
        for modality in ('text', 'multimodal'):
            for index, style in enumerate(experiment.VARIANT_STYLES):
                rows = [row for row in screening if row.modality == modality and row.style == style]
                self.assertEqual({row.V for row in rows}, set(V_LEVELS))
                chosen = next(row for row in rows if row.V == V_LEVELS[index % 4])
                winners[chosen.group] = {'condition': asdict(chosen), 'recall': 0.5}
            control = [row for row in screening if row.modality == modality and row.style == experiment.PAIRWISE_CONTROL]
            self.assertEqual(len(control), 1)
            self.assertIsNone(control[0].V)
            winners[control[0].group] = {'condition': asdict(control[0]), 'recall': 0.5}
        repeats = final_conditions(screening, winners)
        self.assertEqual(len(repeats), 54)
        self.assertEqual(len(set(repeats) - set(screening)), 36)
        self.assertEqual(len(set(screening + repeats)), 102)
        self.assertEqual({row.split for row in repeats}, {'val'})
        for row in repeats:
            self.assertEqual(asdict(replace(row, seed=42)), winners[row.group]['condition'])
        for group in winners:
            self.assertEqual({row.seed for row in repeats if row.group == group}, {42, 43, 44})

    def test_source_hashes_cover_entrypoints_utils_config_scheduler_and_manifest(self):
        self.make_sources()
        (self.root / 'unrelated.log').write_text('first\n')
        with patch.object(experiment, 'ROOT', self.root):
            original = experiment.source_hashes()
            self.assertEqual(set(original), {'train.py', 'utils/loss.py', 'config.yaml', 'paper.sh', 'source_manifest.json'})
            (self.root / 'unrelated.log').write_text('changed\n')
            self.assertEqual(experiment.source_hashes(), original)
            for relative in original:
                with self.subTest(path=relative):
                    path = self.root / relative
                    contents = path.read_text()
                    path.write_text(contents + '\n')
                    self.assertNotEqual(experiment.source_hashes()[relative], original[relative])
                    path.write_text(contents)
            (self.root / 'utils/added.py').write_text('pass\n')
            self.assertIn('utils/added.py', experiment.source_hashes())

    def test_wait_gate_requires_complete_status_and_zero_exitcode(self):
        previous, work = self.root / 'previous', self.root / 'work'
        previous.mkdir()
        work.mkdir()
        for phase, code in (('validation_screening', None), ('complete', None),
                            ('validation_seed_repeats', 0), ('failed', None), ('complete', 1)):
            with self.subTest(phase=phase, exitcode=code):
                (previous / 'status.json').write_text(json.dumps({'phase': phase}))
                exit_path = previous / 'exitcode'
                if exit_path.exists():
                    exit_path.unlink()
                if code is not None:
                    exit_path.write_text(str(code))
                with patch.object(experiment.time, 'sleep') as sleep, self.assertRaises(ValueError):
                    experiment.wait_for_previous(previous, work, wait=False)
                sleep.assert_not_called()
        (previous / 'status.json').write_text(json.dumps({'phase': 'complete'}))
        (previous / 'exitcode').write_text('0')
        with patch.object(experiment.time, 'sleep') as sleep:
            experiment.wait_for_previous(previous, work, wait=False)
        sleep.assert_not_called()

    def test_wait_gate_polls_until_the_real_completion_files_exist(self):
        previous, work = self.root / 'previous', self.root / 'work'
        previous.mkdir()
        work.mkdir()
        (previous / 'status.json').write_text(json.dumps({'phase': 'validation_screening'}))

        def finish_previous(seconds):
            self.assertEqual(seconds, 15)
            self.assertEqual(json.loads((work / 'status.json').read_text())['phase'], 'waiting_for_previous')
            (previous / 'status.json').write_text(json.dumps({'phase': 'complete'}))
            (previous / 'exitcode').write_text('0')

        with patch.object(experiment.time, 'sleep', side_effect=finish_previous) as sleep:
            experiment.wait_for_previous(previous, work, wait=True)
        sleep.assert_called_once_with(15)

    def test_source_change_while_queued_is_rejected_before_any_model_job(self):
        self.make_sources()

        def mutate_source(*args):
            (self.root / 'utils/loss.py').write_text('scale = 40\n')

        with patch.object(experiment, 'ROOT', self.root), \
                patch('sys.argv', ['runner', '--run', '--wait-for-previous']), \
                patch.object(experiment, 'wait_for_previous', side_effect=mutate_source), \
                patch.object(experiment, 'run_phase') as run_phase:
            with self.assertRaisesRegex(ValueError, 'source changed while queued'):
                experiment.main()
        run_phase.assert_not_called()
        self.assertFalse((self.root / 'logs/retrain/infonce-v11-v18/config.json').exists())

    def test_reference_reuse_reads60_selected_and12_original_validation_records_only(self):
        previous, bases, original, original_hashes, states, _ = self.previous_fixture()
        read_paths = []
        original_text, original_bytes = Path.read_text, Path.read_bytes

        def read_text(path, *args, **kwargs):
            read_paths.append(path)
            return original_text(path, *args, **kwargs)

        def read_bytes(path, *args, **kwargs):
            read_paths.append(path)
            return original_bytes(path, *args, **kwargs)

        with patch.object(Path, 'read_text', read_text), patch.object(Path, 'read_bytes', read_bytes):
            records, hashes, sources = experiment.previous_references(previous, bases, original, original_hashes, states)
        self.assertEqual(len(records), 72)
        self.assertEqual(len({row['run_dir'] for row in records}), 72)
        self.assertEqual(records[-12:], original)
        self.assertEqual(sources, {'train.py': 'previous-source'})
        self.assertEqual(sum(path.name == 'meta.json' for path in set(read_paths)), 72)
        self.assertFalse(any('preds' in path.parts for path in read_paths))
        self.assertEqual(sum(Path(path).name == 'meta.json' for path in hashes), 72)

    def test_changed_dataset_payload_and_original_reference_hashes_are_rejected(self):
        previous, bases, original, original_hashes, states, _ = self.previous_fixture()
        Dataset.from_dict({'query': ['query new', 'query two']}).save_to_disk(bases['text'] + '_rephrased-in-context')
        changed_states = experiment.resolved_hashes(experiment.dataset_states(bases))
        self.assertNotEqual(changed_states, states)
        with self.assertRaisesRegex(ValueError, 'identical GOLD dataset paths and payloads'):
            experiment.previous_references(previous, bases, original, original_hashes, changed_states)
        changed_hashes = dict(original_hashes)
        changed_hashes[next(iter(changed_hashes))] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Original reference metadata changed'):
            experiment.previous_references(previous, bases, original, changed_hashes, states)

    def test_prior_repeats_must_match_selected_validation_conditions(self):
        previous, bases, original, original_hashes, states, repeats = self.previous_fixture()
        malformed = [repeats[:-1], [replace(repeats[0], split='test'), *repeats[1:]],
                     [replace(repeats[0], negs='mined'), *repeats[1:]]]
        graded = next(index for index, row in enumerate(repeats) if row.V is not None)
        changed_winner = list(repeats)
        changed_winner[graded] = replace(repeats[graded], V=10)
        malformed.append(changed_winner)
        for index, rows in enumerate(malformed):
            with self.subTest(malformed=index):
                write_conditions(previous / 'seed_repeats.tsv', rows)
                with self.assertRaisesRegex(ValueError, 'sixty matched validation runs'):
                    experiment.previous_references(previous, bases, original, original_hashes, states)


if __name__ == '__main__':
    unittest.main()
