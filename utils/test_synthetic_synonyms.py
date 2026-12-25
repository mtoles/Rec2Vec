import random
import unittest

import numpy as np

from utils.build_synthetic_synonyms import SYNONYMS, preview_examples, rewrite, violated_conditions
from utils.synthetic_attributes import ATTRIBUTES, distance_matrix, generate


class SyntheticSynonymsTest(unittest.TestCase):
    def test_polarity_and_source_fields(self):
        rows, _ = generate(80, 42)
        rng = random.Random(47)
        for row in rows:
            rewritten = rewrite(row, rng)
            for key in row:
                if key != 'document':
                    self.assertEqual(row[key], rewritten[key])
            words = rewritten['document'].replace(';', '').replace('.', '').split()
            for attribute, state in zip(ATTRIBUTES, row['states']):
                if state == 0:
                    self.assertNotIn(attribute, rewritten['document_expressions'])
                    continue
                expression = rewritten['document_expressions'][attribute]
                self.assertEqual(words[words.index(expression) - 1], 'not' if state == -1 else 'is')
                if attribute in SYNONYMS:
                    self.assertNotIn(attribute, words)
                    self.assertIn(expression, SYNONYMS[attribute])

    def test_preview_has_actual_nearest_nonmatches(self):
        rows, _ = generate(80, 42)
        rng = random.Random(47)
        revised = [rewrite(row, rng) for row in rows]
        examples = preview_examples(revised, 48)
        train_states = [row['states'] for row in revised if row['split'] == 'train']
        for example in examples:
            states = example['positive']['states']
            distances = distance_matrix([states], train_states)[0]
            nearest = np.sort(distances[distances > 0])[:2].tolist()
            self.assertEqual([negative['distance'] for negative in example['hard_negatives']], nearest)
            for negative in example['hard_negatives']:
                violations = violated_conditions({'states': states}, negative)
                self.assertEqual(len(violations), negative['distance'])
                self.assertEqual(violations, negative['violated_conditions'])


if __name__ == '__main__':
    unittest.main()
