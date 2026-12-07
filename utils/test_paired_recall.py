import unittest

from utils.paired_recall import mixed_sources, query_recall


class PairedRecallTests(unittest.TestCase):
    def test_mixture_is_exactly_balanced_and_independent_of_input_order(self):
        ids = list(range(20))
        selection = mixed_sources(ids)
        self.assertEqual(sum(v == 'gold' for v in selection.values()), 10)
        self.assertEqual(selection, mixed_sources(list(reversed(ids))))
        with self.assertRaises(ValueError):
            mixed_sources([0, 1, 2])

    def test_recall_counts_only_relevant_items_present_in_corpus(self):
        self.assertEqual(query_recall([2, 3], [1, 2], {1, 2, 3}), .5)
        self.assertEqual(query_recall([2, 3], [1, 2], {2, 3}), 1)
        self.assertEqual(query_recall([3], [1, 2], {1, 2, 3}), 0)

    def test_equally_relevant_alternative_is_not_counted_as_a_negative(self):
        self.assertEqual(query_recall([2, 1], [1, 2], {1, 2, 3}), 1)
        self.assertEqual(query_recall([2, 3], [1, 2], {1, 2, 3}), .5)
        with self.assertRaises(ValueError):
            query_recall([3], [1], {2, 3})


if __name__ == '__main__':
    unittest.main()
