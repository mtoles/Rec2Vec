import unittest

import numpy as np

from utils.build_wordnet_attribute_data import distances
from utils.wordnet_attribute_splits import PARTITIONS, eligible_groups, expression_families, spelling_family, split_inventory, signature_split


class WordNetAttributeTest(unittest.TestCase):
    def test_distances_match_literal_condition_counts(self):
        rng = np.random.default_rng(48)
        queries = rng.integers(-1, 2, (17, 296))
        documents = rng.integers(-1, 2, (23, 296))
        expected = [[sum((q == 1 and d != 1) or (q == -1 and d == 1) for q, d in zip(query, document))
                     for document in documents] for query in queries]
        np.testing.assert_array_equal(distances(queries, documents), expected)
        self.assertTrue(np.all(distances(queries, queries).diagonal() == 0))

    def test_lexical_components_and_spelling_variants_stay_together(self):
        groups = [
            {'synset': 'large', 'characteristic': 'large', 'meaning': 'size',
             'synonyms': ['large', 'big', 'huge', 'sizable', 'immense', 'colossal']},
            {'synset': 'bright', 'characteristic': 'bright', 'meaning': 'light',
             'synonyms': ['bright', 'radiant', 'luminous', 'brilliant', 'shiny', 'glossy']},
            {'synset': 'polished', 'characteristic': 'polished', 'meaning': 'surface',
             'synonyms': ['polished', 'smooth', 'glossy', 'bright-faced', 'lustrous', 'gleaming']},
            {'synset': 'colored', 'characteristic': 'colored', 'meaning': 'color',
             'synonyms': ['colored', 'coloured', 'multicolored', 'multicoloured',
                          'varicolored', 'varicoloured', 'painted', 'tinted']},
        ]
        result = split_inventory({'groups': groups}, 48)
        query = {group['expression_families'][group['query_expression']] for group in result}
        pools = {role: {group['expression_families'][word] for group in result for word in group['document_expressions'][role]}
                 for role in PARTITIONS}
        for role in PARTITIONS:
            self.assertFalse(query & pools[role])
            for other in PARTITIONS:
                if role != other:
                    self.assertFalse(pools[role] & pools[other])
            self.assertTrue(all(group['document_expressions'][role] for group in result))
        self.assertEqual(result[1]['attribute_partition'], result[2]['attribute_partition'])
        self.assertEqual(spelling_family('multi-coloured'), spelling_family('multicolored'))
        units = expression_families(groups)
        self.assertEqual(units[spelling_family('bright')], units[spelling_family('bright-faced')])

    def test_rejects_groups_without_four_distinct_expression_families(self):
        group = {'synset': 'slate-grey', 'characteristic': 'slate-grey', 'meaning': 'color',
                 'synonyms': ['slate-grey', 'slate-gray', 'slate grey', 'slate gray', 'slaty', 'slate-grayish']}
        selected, excluded = eligible_groups([group])
        self.assertEqual(selected, [])
        self.assertEqual(len(excluded), 1)

    def test_semantic_group_owner_ignores_clause_order(self):
        self.assertEqual(signature_split([3, 4, 2], 48), signature_split([2, 3, 4], 48))


if __name__ == '__main__':
    unittest.main()
