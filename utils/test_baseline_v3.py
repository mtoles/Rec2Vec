import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset

from utils.retrain_baseline_v3 import compare, execute, v3_plan
from utils.retrain_paper import verify_dataset
from utils.test_training_plan import predictions
from utils.training_plan import Condition, final_conditions, select_winners, write_conditions

ROOT = Path(__file__).resolve().parents[1]


class BaselineV3Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bases = {m: str(self.root / m) for m in ('text', 'multimodal')}

    def test_separate_sweep_selects_its_own_margin_and_only_v3_runs(self):
        declared, first = v3_plan(ROOT / 'paper.sh')
        self.assertEqual(len(first), 9)
        models = self.root / 'models'
        predictions(first, models, self.bases, [0.9 if c.easy == 20 and c.V == 80 else 0.5 for c in first])
        winners = select_winners(first, models, self.bases)
        main = final_conditions(declared, winners)
        self.assertEqual({(c.easy, c.V) for c in main if c.style == 'mse-mined'}, {(20, 80)})
        self.assertEqual({(c.modality, c.negs) for c in first + main}, {('text', 'baseline-v3')})
        self.assertEqual(len({c.run_name(self.bases) for c in main}), 12)
        self.assertEqual(len({c.run_name(self.bases) for c in first + main}), 20)

    def test_v3_reuse_rejects_original_ids_or_document_aliases(self):
        base = self.root / 'base'
        output = self.root / 'base_baseline-v3-rephrased'
        row = dict(split='train', nl_query='q', rephrased_query='q', positive_example='positive',
                   negative_id='n', negative_example='original', negative_example_source='Substitute')
        Dataset.from_list([row]).save_to_disk(str(base))
        for neg_id, doc in [('n', 'changed'), ('alias', 'original'), ('other', 'changed')]:
            Dataset.from_list([dict(row, negative_id=neg_id, negative_example=doc,
                                    negative_example_source='baseline')]).save_to_disk(str(output))
            (output / 'baseline_report.json').write_text(json.dumps({
                'input': str(base), 'version': 'v3', 'original_negative_eligible': False, 'n_selected_original': 0}))
            if neg_id == 'other':
                self.assertEqual(verify_dataset(output, 'baseline_report.json', base), 1)
            else:
                with self.assertRaisesRegex(ValueError, 'construction negative'):
                    verify_dataset(output, 'baseline_report.json', base)

    def test_execution_keeps_active_v2_profile_and_orders_comparison_after_main(self):
        declared, first = v3_plan(ROOT / 'paper.sh')
        config = dict(bases=self.bases, models_root=str(self.root / 'models'), note='paper',
                      python='python', gpus='0', jobs_per_gpu=2)
        calls = []
        def phase(name, rows, config, work):
            calls.append(name)
            if name == 'initial_sweeps':
                self.assertTrue(all(c.split == 'val' for c in rows))
                predictions(rows, Path(config['models_root']), self.bases)
            else:
                self.assertTrue((work / 'selection.json').exists())
        (self.root / 'analysis').mkdir()
        active = self.root / 'analysis/active_training.json'
        active.write_text('existing v2 profile')
        with patch('utils.retrain_paper.ROOT', self.root), \
             patch('utils.retrain_baseline_v3.verify_human_holdout'), \
             patch('utils.retrain_baseline_v3.build_datasets') as datasets, \
             patch('utils.retrain_baseline_v3.run_phase', side_effect=phase), \
             patch('utils.retrain_baseline_v3.compare', side_effect=lambda *args: calls.append('compare')):
            execute(config, self.root, declared, first, {})
        self.assertEqual(calls, ['initial_sweeps', 'main', 'compare'])
        self.assertEqual(len(datasets.call_args.args[0]), 1)
        self.assertIn('_baseline-v3-', datasets.call_args.args[0][0][0])
        self.assertEqual(active.read_text(), 'existing v2 profile')

    def test_comparison_rejects_mismatched_evaluation_and_reports_seed_deltas(self):
        from utils.retrain_baseline_v3 import STYLES
        main = [Condition('text', s, negs='baseline-v3', seed=n, split='test')
                for s in STYLES for n in (42, 43, 44)]
        old = [Condition('text', s, negs='baseline', seed=n, split='test')
               for s in STYLES for n in (42, 43, 44)]
        table = self.root / 'old.tsv'
        write_conditions(table, old)
        reference = dict(conditions=str(table))
        def meta(c, profile):
            score = 0.7 if c.negs == 'baseline' else 0.8
            return self.root / c.negs, dict(n_queries=1, n_corpus=2, n_test_rows=2,
                                          metrics={f'recall@{k}': score for k in (1, 5, 10, 20)})
        with patch('utils.retrain_baseline_v3.prediction_meta', side_effect=meta), \
             patch('utils.retrain_baseline_v3.evaluation_identity', return_value=(('same', [], []), 0.9)):
            compare(main, {}, reference, self.root)
        import csv
        with (self.root / 'comparison.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12)
        self.assertAlmostEqual(float(rows[0]['delta_recall@5_pp']), 10.0)
        with patch('utils.retrain_baseline_v3.prediction_meta', side_effect=meta), \
             patch('utils.retrain_baseline_v3.evaluation_identity', side_effect=[(('a', [], []), .9), (('b', [], []), .9)]):
            with self.assertRaisesRegex(ValueError, 'evaluation differs'):
                compare(main, {}, reference, self.root)

    def test_scheduler_reuses_two_slots_per_gpu_and_records_failure(self):
        source = (ROOT / 'paper.sh').read_text()
        scheduler = source[source.index('declare -A PID_GPU=()'):source.index('# Per-condition derivations')]
        helper = self.root / 'job.py'
        helper.write_text('''import fcntl, json, os, sys, time
from pathlib import Path
path, job = Path(sys.argv[1]), sys.argv[2]
def event(kind):
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps([kind, os.environ['CUDA_VISIBLE_DEVICES'], job]) + '\\n')
event('start')
time.sleep(0.3)
event('end')
sys.exit(7 if job == '3' else 0)
''')
        script = self.root / 'scheduler.sh'
        script.write_text('set -euo pipefail\nGPU_IDS=(0 1)\nJOBS_PER_GPU=2\n' + scheduler + '''
for job in {1..7}; do
  launch train "$job" "job $job" "$WORK/job-$job.log" "$PY" "$WORK/job.py" "$WORK/events" "$job"
done
drain
for key in "${!TRAIN_STATUS[@]}"; do
  echo "RESULT $key ${TRAIN_STATUS[$key]}"
done
''')
        result = subprocess.run(['bash', str(script)], env=dict(os.environ, WORK=str(self.root),
                                 PY=str(ROOT / '.venv/bin/python')), capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        active, peak, finished = dict.fromkeys(('0', '1'), 0), dict.fromkeys(('0', '1'), 0), set()
        for kind, gpu, job in map(json.loads, (self.root / 'events').read_text().splitlines()):
            active[gpu] += 1 if kind == 'start' else -1
            peak[gpu] = max(peak[gpu], active[gpu])
            self.assertTrue(0 <= active[gpu] <= 2)
            if kind == 'end': finished.add(job)
        self.assertEqual(peak, {'0': 2, '1': 2})
        self.assertEqual(active, {'0': 0, '1': 0})
        self.assertEqual(len(finished), 7)
        self.assertEqual(result.stdout.count('RESULT '), 7)
        self.assertIn('RESULT 3 FAILED(7)', result.stdout)

    def test_scheduler_validates_capacity_and_v3_names(self):
        table = self.root / 'conditions.tsv'
        row = Condition('text', 'mse-mined', 80, 40, 'baseline-v3')
        write_conditions(table, [row])
        Path(row.dataset(self.bases)).mkdir()
        env = dict(os.environ, PAPER_ROOT=str(ROOT), PAPER_CONDITIONS_FILE=str(table),
                   TEXT_DATASET=self.bases['text'], MODELS_ROOT=str(self.root / 'models'), NOTE='paper',
                   LOG_DIR=str(self.root / 'logs'), DRY_RUN='1', EVAL_HUMAN='0', ONLY='', SMOKE='0', GPUS='0 1')
        env.pop('PAPER_SNAPSHOT', None)
        for capacity in ('0', '-1', 'two', '2'):
            result = subprocess.run(['bash', str(ROOT / 'paper.sh')], env=dict(env, JOBS_PER_GPU=capacity),
                                    capture_output=True, text=True, timeout=20)
            if capacity != '2':
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('positive integer', result.stderr)
            else:
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('JOBS_PER_GPU=2', result.stdout)
                self.assertIn(row.run_name(self.bases) + '@val', result.stdout)


if __name__ == '__main__':
    unittest.main()
