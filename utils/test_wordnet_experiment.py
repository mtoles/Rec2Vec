import unittest

import numpy as np

from utils.build_wordnet_attribute_data import distances
from utils.run_wordnet_experiment import make_batches


class WordNetExperimentTest(unittest.TestCase):
    def test_batches_use_query_conditions_and_distinct_nonmatches(self):
        rng = np.random.default_rng(7)
        rows = []
        for _ in range(80):
            document = rng.integers(-1, 2, 20)
            document[0] = 1
            query = np.zeros(20, dtype=int)
            query[rng.choice(np.flatnonzero(document == 1))] = 1
            query[rng.choice(np.flatnonzero(document != 1), 3, replace=False)] = -1
            rows.append({'query_states': query.tolist(), 'document_states': document.tolist()})
        order, negative = make_batches(rows, 42)
        np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(80))
        all_distances = distances([row['query_states'] for row in rows], [row['document_states'] for row in rows])
        for query, candidates in zip(order, negative):
            self.assertEqual(len(set(np.r_[query, candidates])), 32)
            for index, source in enumerate(query):
                self.assertEqual(all_distances[source, source], 0)
                self.assertTrue(np.all(all_distances[source, candidates[7 * index:7 * (index + 1)]] > 0))


if __name__ == '__main__':
    unittest.main()
