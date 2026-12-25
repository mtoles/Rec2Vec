import unittest

import numpy as np

from utils.synthetic_attributes import ATTRIBUTES, SPLITS, distance_matrix, generate, validate


class SyntheticAttributesTest(unittest.TestCase):
    def test_distance_matches_condition_count(self):
        rng = np.random.default_rng(17)
        queries = rng.integers(-1, 2, size=(41, len(ATTRIBUTES)))
        documents = rng.integers(-1, 2, size=(53, len(ATTRIBUTES)))
        expected = np.array([
            [sum((query == 1 and document != 1) or (query == -1 and document == 1)
                 for query, document in zip(query_row, document_row))
             for document_row in documents]
            for query_row in queries
        ])
        np.testing.assert_array_equal(distance_matrix(queries, documents), expected)

    def test_absence_and_explicit_negation(self):
        query = [0] * len(ATTRIBUTES)
        query[0], query[1] = 1, -1
        documents = [[0] * len(ATTRIBUTES) for _ in range(4)]
        documents[0][0] = 1
        documents[1][0], documents[1][1] = 1, -1
        documents[2][0], documents[2][1] = 1, 1
        documents[3][0], documents[3][1] = -1, 1
        np.testing.assert_array_equal(distance_matrix([query], documents), [[0, 0, 1, 2]])

    def test_generation_split_and_text_consistency(self):
        rows, rejected = generate(1000, 42)
        validate(rows)
        repeated_rows, repeated_rejected = generate(1000, 42)
        self.assertEqual(rows, repeated_rows)
        self.assertEqual(rejected, repeated_rejected)
        self.assertEqual([sum(row['split'] == split for row in rows) for split in SPLITS],
                         [600, 200, 200])
        for row in rows:
            for attribute, state in zip(ATTRIBUTES, row['states']):
                for text in (row['document'], row['query']):
                    words = text.replace(';', '').replace(',', '').replace('.', '').split()
                    if state == 0:
                        self.assertNotIn(attribute, words)
                    else:
                        index = words.index(attribute)
                        self.assertEqual(words[index - 1], 'not' if state == -1 else 'is')


if __name__ == '__main__':
    unittest.main()
