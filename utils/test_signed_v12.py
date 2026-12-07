import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from datasets import Dataset
import torch
from torch.nn import functional as F

from utils.alpha_infonce import ALPHAS
from utils.retrain_signed_v12 import STAGES, conditions
from utils.signed_v12 import SIGNED_STYLE, SIGNED_V_VALUES, pack_raw_distance_labels, signed_v12_objective
from utils.training_plan import Condition, read_conditions, write_conditions


class SignedV12Tests(unittest.TestCase):
    def setUp(self):
        self.scores = (torch.rand(4, 8, generator=torch.Generator().manual_seed(42)) - 0.5).requires_grad_()
        self.labels = torch.tensor([[1.0, 1], [4.0, 1], [10.0, 1], [0.0, 0]])

    def test_full_grid_matches_weighted_denominator_in_value_and_gradient(self):
        for value in SIGNED_V_VALUES:
            for alpha in ALPHAS:
                with self.subTest(V=value, alpha=alpha):
                    losses = []
                    logits = self.scores * 20
                    for index in range(4):
                        weight = (1 + self.labels[index, 0].item() / abs(value)) ** (math.copysign(1, value) * alpha)
                        terms = [torch.exp(logits[index, candidate]) * (weight if candidate == 4 + index else 1)
                                 for candidate in range(8)]
                        losses.append(torch.log(torch.stack(terms).sum()) - logits[index, index])
                    expected = torch.stack(losses).mean()
                    actual = signed_v12_objective(self.scores, self.labels, alpha, value)
                    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
                    torch.testing.assert_close(torch.autograd.grad(actual, self.scores)[0],
                                               torch.autograd.grad(expected, self.scores)[0], atol=3e-6, rtol=3e-6)

    def test_zero_alpha_and_random_rows_reduce_to_ordinary_infonce(self):
        expected = F.cross_entropy(self.scores * 20, torch.arange(4))
        for value in SIGNED_V_VALUES:
            torch.testing.assert_close(signed_v12_objective(self.scores, self.labels, 0, value), expected)
            for alpha in ALPHAS:
                actual = signed_v12_objective(self.scores, torch.zeros_like(self.labels), alpha, value)
                torch.testing.assert_close(actual, expected)

    def test_sign_changes_hard_negative_repulsion_and_extremes_remain_finite(self):
        ordinary = F.cross_entropy(self.scores * 20, torch.arange(4))
        base = torch.autograd.grad(ordinary, self.scores)[0]
        for value in (0.25, 1, 40):
            positive = signed_v12_objective(self.scores, self.labels, 8, value)
            negative = signed_v12_objective(self.scores, self.labels, 8, -value)
            pos_gradient = torch.autograd.grad(positive, self.scores)[0]
            neg_gradient = torch.autograd.grad(negative, self.scores)[0]
            self.assertTrue(torch.isfinite(pos_gradient).all() and torch.isfinite(neg_gradient).all())
            for row in range(3):
                self.assertGreaterEqual(pos_gradient[row, row + 4], base[row, row + 4])
                self.assertLessEqual(neg_gradient[row, row + 4], base[row, row + 4])
        for value in (0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                signed_v12_objective(self.scores, self.labels, 1, value)

    def test_raw_distances_are_preserved_and_unmeasured_inputs_fail(self):
        dataset = Dataset.from_dict(dict(query_distance=[1, 4, 10, None],
                                         negative_example_source=['synthetic'] * 3 + ['random'],
                                         label=[0.0] * 4))
        packed = pack_raw_distance_labels(dataset)
        self.assertEqual(packed['label'], self.labels.tolist())
        self.assertEqual(packed['query_distance'], dataset['query_distance'])
        invalid = Dataset.from_dict(dict(query_distance=[None], negative_example_source=['mined']))
        with self.assertRaises(ValueError):
            pack_raw_distance_labels(invalid)

    def test_four_stage_plan_and_signed_fractional_names(self):
        rows = [c for _, modality, seeds in STAGES for c in conditions(modality, seeds)]
        self.assertEqual([len(conditions(mod, seeds)) for _, mod, seeds in STAGES], [85, 85, 340, 340])
        self.assertEqual(len(rows), 850)
        bases = dict(text='/data/text', multimodal='/data/images')
        self.assertEqual(len({c.run_name(bases, 'signed') for c in rows}), 850)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'conditions.tsv'
            write_conditions(path, rows)
            self.assertEqual(read_conditions(path), rows)
        positive = Condition('text', SIGNED_STYLE, V=0.25, alpha=2.0)
        negative = Condition('text', SIGNED_STYLE, V=-0.25, alpha=2.0)
        self.assertNotEqual(positive.run_name(bases), negative.run_name(bases))
        self.assertIn('__V-neg0.25__', negative.run_name(bases))

    def test_main_shell_preserves_negative_and_fractional_V(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            bases = {m: str(temporary / m) for m in ('text', 'multimodal')}
            for base in bases.values():
                Path(base + '_rephrased-in-context').mkdir()
            rows = [Condition('text', SIGNED_STYLE, V=value, alpha=0.5) for value in SIGNED_V_VALUES]
            path = temporary / 'conditions.tsv'
            write_conditions(path, rows)
            environment = dict(os.environ, PAPER_CONDITIONS_FILE=str(path), MODELS_ROOT=str(temporary / 'models'),
                               TEXT_DATASET=bases['text'], IMG_DATASET=bases['multimodal'],
                               NOTE='signed', DRY_RUN='1', GPUS='0', JOBS_PER_GPU='1', EVAL_HUMAN='0',
                               LOG_DIR=str(temporary / 'logs'), PAPER_ROOT=str(root), PAPER_SNAPSHOT='',
                               SMOKE='0', ONLY='', FORCE_TRAIN='0', FORCE_TEST='0')
            result = subprocess.run(['bash', str(root / 'paper.sh')], env=environment,
                                    capture_output=True, text=True, check=True)
            for row in rows:
                self.assertIn(row.run_name(bases, 'signed'), result.stdout)


if __name__ == '__main__':
    unittest.main()
