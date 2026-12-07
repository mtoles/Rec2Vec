from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils import retrain_infonce_variants as experiment
from utils.infonce_variants import BINARY_CONTROL, DCL_CONTROL, V3_CONTROL, VARIANT_STYLES
from utils.training_plan import Condition, V_LEVELS, final_conditions, read_conditions, write_conditions


class InfoNCEExperimentPlanTests(unittest.TestCase):
    def test_screening_has_exact_grid_and_only_seed42_gold_validation(self):
        conditions = experiment.screening_conditions()
        self.assertEqual(len(conditions), 68)
        self.assertEqual(len(set(conditions)), 68)
        self.assertEqual({row.modality for row in conditions}, {'text', 'multimodal'})
        self.assertEqual({row.seed for row in conditions}, {42})
        self.assertEqual({row.split for row in conditions}, {'val'})
        self.assertEqual({row.negs for row in conditions}, {'labeled'})
        self.assertEqual({row.mining for row in conditions}, {''})
        self.assertEqual({row.easy for row in conditions}, {None})
        for modality in experiment.REFERENCE_RUNS:
            for style in (*VARIANT_STYLES, V3_CONTROL):
                self.assertEqual({row.V for row in conditions if row.modality == modality and row.style == style},
                                 set(V_LEVELS))
            for style in (BINARY_CONTROL, DCL_CONTROL):
                self.assertEqual([row.V for row in conditions if row.modality == modality and row.style == style],
                                 [None])

    def test_final_conditions_reuse_selected_seed42_and_add_only40_models(self):
        screening = experiment.screening_conditions()
        winners = {}
        for modality_index, modality in enumerate(experiment.REFERENCE_RUNS):
            for style_index, style in enumerate((*VARIANT_STYLES, V3_CONTROL, BINARY_CONTROL, DCL_CONTROL)):
                value = (V_LEVELS[(style_index + modality_index) % len(V_LEVELS)]
                         if style in (*VARIANT_STYLES, V3_CONTROL) else None)
                chosen = Condition(modality, style, V=value)
                winners[chosen.group] = {'condition': asdict(chosen), 'recall': 0.5}
        repeated = final_conditions(screening, winners)
        self.assertEqual(len(repeated), 60)
        self.assertEqual(len(set(repeated)), 60)
        self.assertEqual(len(set(repeated) - set(screening)), 40)
        self.assertEqual(len(set(screening + repeated)), 108)
        self.assertEqual({row.split for row in repeated}, {'val'})
        for group, winner in winners.items():
            rows = [row for row in repeated if row.group == group]
            self.assertEqual({row.seed for row in rows}, {42, 43, 44})
            for row in rows:
                self.assertEqual(asdict(replace(row, seed=42)), winner['condition'])
            self.assertIn(replace(rows[0], seed=42), screening)
        bases = {'text': '/fixtures/text', 'multimodal': '/fixtures/images'}
        self.assertEqual(len({row.run_name(bases, 'infonce-ablation') for row in screening + repeated}), 108)

    def test_condition_file_round_trip_keeps_validation_split_explicit(self):
        conditions = experiment.screening_conditions()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'screening.tsv'
            write_conditions(path, conditions)
            self.assertEqual(read_conditions(path), conditions)
            self.assertTrue(all('split=val' in line for line in path.read_text().splitlines()
                                if line and not line.startswith('#')))

    def test_validation_reader_refuses_test_before_accessing_files(self):
        with self.assertRaisesRegex(ValueError, 'validation only'):
            experiment.validation_record(Condition('text', BINARY_CONTROL, split='test'), {})

    def test_identity_verification_rejects_same_size_query_corpus_and_pair_changes(self):
        original = {
            'queries.jsonl': [{'query_id': 'q1', 'query': 'query one', 'positive_corpus_ids': ['p1']}],
            'corpus.jsonl': [{'corpus_id': 'p1', 'text': 'positive'},
                             {'corpus_id': 'n1', 'text': 'negative one'},
                             {'corpus_id': 'n2', 'text': 'negative two'}],
            'triplets.jsonl': [{'query_id': 'q1', 'positive_corpus_id': 'p1', 'negative_corpus_id': 'n1',
                               'negative_example_source': 'bm25', 'query_distance': 2,
                               'sim_pos': 0.8, 'sim_neg': 0.3}],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = [{'modality': 'text', 'run_dir': str(root / name), 'n_queries': 1, 'n_corpus': 3}
                       for name in ('reference', 'experiment')]
            for record in records:
                predictions = Path(record['run_dir']) / 'preds_val'
                predictions.mkdir(parents=True)
                for filename, rows in original.items():
                    (predictions / filename).write_text(''.join(json.dumps(row) + '\n' for row in rows))
            experiment.verify_evaluation_identities(records)
            altered = root / 'experiment/preds_val'
            changes = (('queries.jsonl', 'query', 'query two'),
                       ('corpus.jsonl', 'text', 'replaced'),
                       ('triplets.jsonl', 'negative_corpus_id', 'n2'))
            for filename, field, value in changes:
                with self.subTest(changed=filename):
                    rows = [dict(row) for row in original[filename]]
                    rows[0][field] = value
                    path = altered / filename
                    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                    self.assertEqual(len(path.read_text().splitlines()), len(original[filename]))
                    with self.assertRaisesRegex(ValueError, 'queries, corpus, or pairs differ'):
                        experiment.verify_evaluation_identities(records)
                    path.write_text(''.join(json.dumps(row) + '\n' for row in original[filename]))
            experiment.verify_evaluation_identities(records)

    def test_reference_reader_uses_only_validation_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected_bases = {modality: str(root / 'datasets' / modality) for modality in experiment.REFERENCE_RUNS}
            for modality, run_id in experiment.REFERENCE_RUNS.items():
                work = root / 'logs/retrain' / run_id
                work.mkdir(parents=True)
                selected_v = 20 if modality == 'text' else 80
                selected = Condition(modality, 'infonce-ours-v3', V=selected_v)
                selection = work / 'selection.json'
                selection.write_text(json.dumps({selected.group: {'condition': asdict(selected)}}))
                config = {'models_root': str(root / 'models' / run_id), 'note': 'reference-fixture',
                          'bases': expected_bases, 'selection': str(selection)}
                (work / 'analysis_profile.json').write_text(json.dumps(config))
                for style, value in (('infonce-mined', None), ('infonce-ours-v3', selected_v)):
                    for seed in (42, 43, 44):
                        condition = Condition(modality, style, V=value, seed=seed)
                        run = Path(config['models_root']) / condition.run_name(expected_bases, config['note'])
                        (run / 'final').mkdir(parents=True)
                        (run / 'final/modules.json').write_text('[]')
                        metadata = {'split': 'validation', 'n_queries': 10, 'n_corpus': 25,
                                    'args': {'split_seed': 42, 'query_kind': 'rephrased',
                                             'dataset': condition.dataset(expected_bases),
                                             'model_path': str(run / 'final')},
                                    'metrics': {'recall@5': 0.4, 'recall@20': 0.6}}
                        (run / 'preds_val').mkdir()
                        (run / 'preds_val/meta.json').write_text(json.dumps(metadata))
                        (run / 'preds').mkdir()
                        (run / 'preds/meta.json').write_text('TEST OUTPUT MUST NEVER BE READ')
            read_paths = []
            original_read_text, original_read_bytes = Path.read_text, Path.read_bytes

            def record_text(path, *args, **kwargs):
                read_paths.append(path)
                return original_read_text(path, *args, **kwargs)

            def record_bytes(path, *args, **kwargs):
                read_paths.append(path)
                return original_read_bytes(path, *args, **kwargs)

            with patch.object(experiment, 'ROOT', root), patch.object(Path, 'read_text', record_text), \
                    patch.object(Path, 'read_bytes', record_bytes):
                bases, records, hashes = experiment.reference_data()
            self.assertEqual(bases, expected_bases)
            self.assertEqual(len(records), 12)
            self.assertEqual(len(hashes), 16)
            self.assertFalse(any('preds' in path.parts for path in read_paths))
            self.assertEqual(sum(path.name == 'meta.json' for path in set(read_paths)), 12)
            for modality in experiment.REFERENCE_RUNS:
                rows = [record for record in records if record['modality'] == modality]
                self.assertEqual({record['seed'] for record in rows}, {42, 43, 44})
                self.assertEqual({record['style'] for record in rows}, {'infonce-mined', 'infonce-ours-v3'})
                metric, score = ('recall@5', 0.4) if modality == 'text' else ('recall@20', 0.6)
                self.assertEqual({(record['metric'], record['score']) for record in rows}, {(metric, score)})


if __name__ == '__main__':
    unittest.main()
