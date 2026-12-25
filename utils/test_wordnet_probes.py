import unittest

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from utils.wordnet_probes import classification_metrics


class WordNetProbeMetricsTest(unittest.TestCase):
    def test_metrics_match_sklearn(self):
        target = np.array([0, 0, 0, 1, 2, 2])
        prediction = np.array([0, 0, 1, 1, 1, 2])
        result = classification_metrics(target, prediction, 3)
        self.assertAlmostEqual(result['accuracy'], accuracy_score(target, prediction))
        self.assertAlmostEqual(result['balanced_accuracy'], balanced_accuracy_score(target, prediction))
        self.assertAlmostEqual(result['macro_f1'], f1_score(target, prediction, average='macro'))

    def test_majority_predictor_has_chance_balanced_accuracy(self):
        target = np.array([0] * 80 + [1] * 40)
        result = classification_metrics(target, np.zeros(len(target), dtype=int), 2)
        self.assertAlmostEqual(result['accuracy'], 2 / 3)
        self.assertEqual(result['balanced_accuracy'], .5)

    def test_missing_class_is_an_error(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 0], [0, 0], 2)


if __name__ == '__main__':
    unittest.main()
