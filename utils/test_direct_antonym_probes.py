import random
import unittest

from utils.direct_antonym_probe_data import render_context


class DirectAntonymProbesTest(unittest.TestCase):
    def test_opposite_and_omission_have_separate_labels(self):
        groups = [dict(positive_word='hot', negative_word='cold'),
                  dict(positive_word='huge', negative_word='small'),
                  dict(positive_word='smooth', negative_word='rough')]
        rows = render_context(groups, 0, [1], [2], 'train', random.Random(943))
        self.assertEqual([row['focal_state'] for row in rows], [-1, 0, 1])
        self.assertIn('is cold', rows[0]['document'])
        self.assertNotIn('cold', rows[1]['document'])
        self.assertNotIn('hot', rows[1]['document'])
        self.assertIn('is hot', rows[2]['document'])
        for row in rows:
            self.assertIn('is huge', row['document'])
            self.assertIn('is rough', row['document'])
            self.assertNotIn('is not', row['document'])
            self.assertEqual(row['positive_attributes'], [0, 1] if row['focal_state'] == 1 else [1])
            self.assertEqual(row['negated_attributes'], [0, 2] if row['focal_state'] == -1 else [2])

    def test_repeated_surface_words_are_rejected(self):
        groups = [dict(positive_word='hot', negative_word='cold'),
                  dict(positive_word='hot', negative_word='cool')]
        self.assertIsNone(render_context(groups, 0, [1], [], 'test', random.Random(943)))


if __name__ == '__main__':
    unittest.main()
