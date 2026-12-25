"""Check offline export, cache reuse, and refusal of incomplete selection metadata."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from utils.build_paper2 import generate, ROOT
from utils.core_results_table import METRICS, NAMES, ROW_ORDER


class Paper2BuildTests(unittest.TestCase):
    def inputs(self, directory):
        configs = []
        for seed in (42, 43, 44):
            path = directory / f'config_{seed}.json'
            path.write_text(json.dumps(dict(seed=seed)))
            configs.append(str(path))
        selected = {metric: dict(configs=configs) for metric in METRICS}
        selection = dict(gold={metric: dict(alpha=1, V=20) for metric in METRICS},
                         standard_losses={style: selected for style in ('cosent', 'mse-mined', 'siglip-mined')},
                         gold_losses={style: selected for style in ('ours-mse-batched', 'siglip-v3')})
        for filename, content in [('selection_before_test.json', selection),
                                  ('complete.json', dict(test_models=3)), ('report_provenance.json', {})]:
            (directory / filename).write_text(json.dumps(content))
        table = pd.DataFrame(60., index=ROW_ORDER, columns=METRICS)
        table.loc['InfoNCE'] = 80
        table.loc['InfoNCE-GOLD'] = 90
        table.loc['MSE-GOLD'] = 75
        table.index.name = 'method'
        results = directory / 'results.csv'
        table.to_csv(results)
        return results

    def test_export_and_reuse_without_rewriting(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            results = self.inputs(directory)
            output = directory / 'table.tex'
            generate(results, output)
            text = output.read_text()
            self.assertIn(r'\textbf{90.0}', text)
            self.assertIn(r'75.0 {\scriptsize (+15.0)}', text)
            self.assertLess(text.index('MSE &'), text.index('MSE-GOLD &'))
            modified = output.stat().st_mtime_ns
            generate(results, output)
            self.assertEqual(output.stat().st_mtime_ns, modified)

    def test_refuses_seed42_only_selection(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            results = self.inputs(directory)
            path = directory / 'selection_before_test.json'
            selection = json.loads(path.read_text())
            selection['standard_losses']['mse-mined'] = dict(configs=['seed42_only'])
            path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError, 'separately for each metric'):
                generate(results, directory / 'table.tex')

    def test_builder_imports_no_model_or_dataset_libraries(self):
        code = ('import sys; import utils.build_paper2; '
                'assert not {"torch", "datasets", "sentence_transformers"}.intersection(sys.modules)')
        subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, check=True)


if __name__ == '__main__':
    unittest.main()
