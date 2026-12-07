import unittest

import numpy as np

from utils.paired_significance import sign_flip_many
from utils.significance import sign_flip_test


class PairedSignificanceTests(unittest.TestCase):
    def test_batched_tests_match_existing_clustered_test(self):
        clusters = np.array([0, 0, 1, 2, 2, 3])
        differences = np.array([[.1, -.2, .3, 0, .5, -.1], [-.3, .2, .1, -.4, .1, .2], [0, 0, 0, 0, 0, 0]])
        delta, greater, two = sign_flip_many(differences, clusters, n_perm=1000, chunk=200)
        for i, diff in enumerate(differences):
            expected = sign_flip_test(diff, clusters, n_perm=1000, chunk=200)
            np.testing.assert_allclose([delta[i], greater[i], two[i]], expected, atol=1e-12)
        self.assertEqual(greater[-1], 1)
        self.assertEqual(two[-1], 1)

    def test_invalid_data_is_rejected(self):
        with self.assertRaises(ValueError):
            sign_flip_many([[1, np.nan]], [0, 1])
        with self.assertRaises(ValueError):
            sign_flip_many([[1, 2]], [0])


if __name__ == '__main__':
    unittest.main()
