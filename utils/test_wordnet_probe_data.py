import random
import unittest

from utils.wordnet_probe_data import render_context


class WordNetProbeDataTest(unittest.TestCase):
    def test_context_variants_change_only_focal_fact(self):
        groups = [{'document_expressions': {split: [f'{split}{index}'] for split in ('train', 'validation', 'test')},
                   'expression_families': {f'{split}{index}': f'{split}{index}' for split in ('train', 'validation', 'test')}}
                  for index in range(10)]
        rows = render_context(groups, 0, [1, 2], [3], 'train', random.Random(943))
        self.assertEqual([row['focal_state'] for row in rows], [-1, 0, 1])
        self.assertIn('is not train0', rows[0]['document'])
        self.assertNotIn('train0', rows[1]['document'])
        self.assertIn('is train0', rows[2]['document'])
        for row in rows:
            self.assertTrue({1, 2} <= set(row['positive_attributes']))
            self.assertIn(3, row['negated_attributes'])
            self.assertIn('is train1', row['document'])
            self.assertIn('is train2', row['document'])
            self.assertIn('is not train3', row['document'])


if __name__ == '__main__':
    unittest.main()
