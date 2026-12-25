from pathlib import Path
import unittest

import nltk
from nltk.corpus import wordnet

from utils.wordnet_direct_inventory import inventory, negative_form


class DirectAntonymDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nltk.data.path.insert(0, Path('/tmp/rec2vec-wordnet-location').read_text())
        cls.groups, cls.selection = inventory(wordnet, 71)

    def test_every_retained_pair_is_direct_and_shares_its_dimension(self):
        self.assertEqual(self.selection['raw_direct_shared_attribute_pairs'], 286)
        self.assertEqual(self.selection['raw_attribute_nouns'], 249)
        self.assertEqual(len({tuple(group['pair']) for group in self.groups}), len(self.groups))
        for group in self.groups:
            positive = wordnet.synset(group['positive_synset'])
            negative = wordnet.synset(group['negative_synset'])
            shared = {noun.name() for noun in positive.attributes()} & {noun.name() for noun in negative.attributes()}
            self.assertIn(group['attribute_synset'], shared)
            links = [opposite for lemma in positive.lemmas()
                     if lemma.name().replace('_', ' ') == group['positive_word'] for opposite in lemma.antonyms()]
            self.assertTrue(any(link.synset() == negative and link.name().replace('_', ' ') == group['negative_word'] for link in links))

    def test_morphological_and_lexical_opposition_are_separated(self):
        self.assertTrue(negative_form('nonvolatile', 'volatile'))
        self.assertTrue(negative_form('unhappy', 'happy'))
        self.assertFalse(negative_form('hot', 'cold'))

    def test_dimension_qualified_values_have_distinct_surface_labels(self):
        values = [group[key].casefold() for group in self.groups for key in ('query_expression', 'negative_expression')]
        self.assertEqual(len(values), len(set(values)))
        durations = [group for group in self.groups if group['attribute_synset'] == 'duration.n.03']
        self.assertEqual(durations[0]['dimension'], 'duration')


if __name__ == '__main__':
    unittest.main()
