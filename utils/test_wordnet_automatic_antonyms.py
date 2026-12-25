from pathlib import Path
import random
import unittest

import nltk

from utils.wordnet_automatic_antonyms import candidates, rewrite


class AutomaticAntonymTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nltk.data.path.insert(0, Path('/tmp/rec2vec-wordnet-location').read_text())

    def test_direct_and_broader_paths(self):
        direct = candidates({'synset': 'clinker-built.a.01'})
        self.assertTrue(any(row['expression'] == 'carvel-built' and row['route'] == 'direct' for row in direct))
        broader = candidates({'synset': 'huge.s.01'})
        self.assertTrue(any(row['expression'] == 'small' and row['route'] == 'broader_adjective' for row in broader))

    def test_only_negative_facts_are_rewritten_and_vocabulary_role_is_respected(self):
        group = {'query_expression': 'huge', 'attribute_partition': 'train'}
        paths = [[path for path in candidates({'synset': 'huge.s.01'}) if path['expression'] == 'small'], []]
        units = {'small': 'small', 'immense': 'immense', 'scarlet': 'scarlet'}
        ownership = {'small': {'allowed': True, 'attribute_partition': 'train', 'synonym_partition': 'train'}}
        row = {'document': 'Thing: is not immense; is scarlet.', 'split': 'train', 'condition': 'familiar_attributes',
               'document_facts': [{'attribute_index': 0, 'state': -1, 'document_expression': 'immense'},
                                  {'attribute_index': 1, 'state': 1, 'document_expression': 'scarlet'}]}
        result = rewrite(row, [group, {}], paths, units, ownership, random.Random(61))
        self.assertEqual(result['document'], 'Thing: is small; is scarlet.')
        self.assertEqual(row['document'], 'Thing: is not immense; is scarlet.')
        self.assertEqual(result['document_facts'][0]['state'], -1)
        row['split'] = 'test'
        result = rewrite(row, [group, {}], paths, units, ownership, random.Random(61))
        self.assertEqual(result['document'], row['document'])
        self.assertFalse(result['antonym_replacements'])


if __name__ == '__main__':
    unittest.main()
