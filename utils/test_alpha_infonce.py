from dataclasses import replace
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from train import build_loss, name_extras
from utils.alpha_infonce import ALPHAS, ALPHA_STYLE, VERSIONS, alpha_infonce_objective
from utils.clean_infonce_variants import clean_infonce_objective
from utils.infonce_variants import infonce_objective
from utils.retrain_alpha_infonce import screening_conditions, repeated_conditions
from utils.run_naming import build_run_name
from utils.training_plan import Condition, read_conditions, write_conditions


class Embeddings(nn.Module):
    def forward(self, features):
        return features


class AlphaInfoNCETests(unittest.TestCase):
    def setUp(self):
        self.scores = (torch.rand(4, 8, generator=torch.Generator().manual_seed(42)) - 0.5).requires_grad_()
        self.labels = torch.tensor([[0.05, 1], [0.25, 1], [1.0, 1], [0.5, 0]])

    def test_alpha_one_recovers_original_value_and_gradient_for_every_variant(self):
        for version in VERSIONS:
            with self.subTest(version=version):
                if version == 3:
                    expected = infonce_objective(self.scores, self.labels, 'v3')
                elif version <= 10:
                    expected = infonce_objective(self.scores, self.labels, version)
                else:
                    expected = clean_infonce_objective(self.scores, self.labels, version)
                actual = alpha_infonce_objective(self.scores, self.labels, version, 1.0)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(torch.autograd.grad(actual, self.scores)[0],
                                           torch.autograd.grad(expected, self.scores)[0], atol=2e-6, rtol=2e-6)

    def test_sweep_values_and_gradients_are_finite_and_easy_rows_ignore_alpha(self):
        labels = self.labels.clone()
        labels[:, 1] = 0
        ordinary = F.cross_entropy(self.scores * 20, torch.arange(4))
        for version in VERSIONS:
            for alpha in ALPHAS:
                actual = alpha_infonce_objective(self.scores, self.labels, version, alpha)
                self.assertTrue(torch.isfinite(actual))
                self.assertTrue(torch.isfinite(torch.autograd.grad(actual, self.scores)[0]).all())
                if version != 9:
                    torch.testing.assert_close(alpha_infonce_objective(self.scores, labels, version, alpha), ordinary)

    def test_alpha_zero_is_independent_of_V_and_control(self):
        scaled = self.labels.clone()
        scaled[:, 0] /= 4
        for version in VERSIONS:
            torch.testing.assert_close(alpha_infonce_objective(self.scores, self.labels, version, 0.0),
                                       alpha_infonce_objective(self.scores, scaled, version, 0.0))
        with self.assertRaises(ValueError):
            alpha_infonce_objective(self.scores, self.labels, 14, -1)

    def test_mean_control_changes_only_measured_distances(self):
        features = [{'sentence_embedding': torch.randn(4, 5, requires_grad=True)} for _ in range(3)]
        expected_labels = self.labels.clone()
        expected_labels[:3, 0] = 0.2
        for version in VERSIONS:
            control = build_loss(Embeddings(), ALPHA_STYLE, alpha=2, variant=version, mean_distance=0.2)
            graded = build_loss(Embeddings(), ALPHA_STYLE, alpha=2, variant=version)
            torch.testing.assert_close(control(features, self.labels), graded(features, expected_labels))

    def test_plan_roundtrip_and_collision_free_names(self):
        rows = screening_conditions('multimodal')
        self.assertEqual(len(rows), 801)
        self.assertEqual(len(set(rows)), 801)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'conditions.tsv'
            write_conditions(path, rows)
            self.assertEqual(read_conditions(path), rows)
        bases = {'multimodal': '/data/images'}
        names = [c.run_name(bases, 'alpha') for c in rows]
        self.assertEqual(len(set(names)), len(rows))
        c = next(row for row in rows if row.alpha == 2.0 and row.control == 'mean')
        config = dict(model_name='sentence-transformers/clip-ViT-B-32', dataset=c.dataset(bases),
                      training_style=c.style, V=c.V, variant=c.variant, alpha=c.alpha,
                      control=c.control, seed=42, note='alpha')
        self.assertEqual(c.run_name(bases, 'alpha'), build_run_name(config, 'multimodal', 'rephrased', name_extras(config)))
        selection = {c.group: {'condition': {**c.__dict__}} for c in rows}
        repeated = repeated_conditions(selection)
        self.assertEqual(len(repeated), 675)
        self.assertEqual(len(set(repeated) - set(rows)), 450)
        self.assertTrue(all(replace(c, split='val') == c for c in repeated))

    def test_main_shell_preserves_alpha_names_in_dry_run(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            bases = {m: str(temporary / m) for m in ('text', 'multimodal')}
            for base in bases.values():
                Path(base + '_rephrased-in-context').mkdir()
            rows = [Condition('multimodal', ALPHA_STYLE, V=20, variant=14, alpha=alpha, control='mean')
                    for alpha in (0.5, 2.0)]
            path = temporary / 'conditions.tsv'
            write_conditions(path, rows)
            environment = dict(os.environ, PAPER_CONDITIONS_FILE=str(path), MODELS_ROOT=str(temporary / 'models'),
                               TEXT_DATASET=bases['text'], IMG_DATASET=bases['multimodal'],
                               NOTE='alpha', DRY_RUN='1', GPUS='0', JOBS_PER_GPU='1', EVAL_HUMAN='0',
                               LOG_DIR=str(temporary / 'logs'), PAPER_ROOT=str(root), PAPER_SNAPSHOT='',
                               SMOKE='0', ONLY='', FORCE_TRAIN='0', FORCE_TEST='0')
            result = subprocess.run(['bash', str(root / 'paper.sh')], env=environment,
                                    capture_output=True, text=True, check=True)
            for row in rows:
                self.assertIn(row.run_name(bases, 'alpha'), result.stdout)


if __name__ == '__main__':
    unittest.main()
