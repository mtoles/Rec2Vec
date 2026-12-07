import unittest
from datasets import Dataset
from train import prepare_dataset_for_trainer


class TrainerColumnTests(unittest.TestCase):
    def test_metadata_is_not_encoded_and_triplet_order_is_explicit(self):
        dataset = Dataset.from_dict({
            'group_id': ['group'], 'negative': ['n'], 'positive': ['p'],
            'anchor': ['q'], 'label': [0.25], 'future_metadata': ['metadata'],
        })
        prepared = prepare_dataset_for_trainer(dataset)
        self.assertEqual(prepared.column_names, ['anchor', 'positive', 'negative', 'label'])
        self.assertEqual(prepared[0], dict(anchor='q', positive='p', negative='n', label=0.25))
        self.assertIn('group_id', dataset.column_names)
        reversed_dataset = prepare_dataset_for_trainer(dataset, swap_pos_neg=True)
        self.assertEqual(reversed_dataset.column_names, ['anchor', 'negative', 'positive', 'label'])
        self.assertEqual(reversed_dataset['label'], prepared['label'])

    def test_pair_inputs_and_labels_are_preserved(self):
        dataset = Dataset.from_dict({'label': [1.0], 'sentence_B': ['p'],
                                     'sentence_A': ['q'], 'group_id': ['group']})
        prepared = prepare_dataset_for_trainer(dataset)
        self.assertEqual(prepared.column_names, ['sentence_A', 'sentence_B', 'label'])
        self.assertEqual(prepared[0], dict(sentence_A='q', sentence_B='p', label=1.0))

    def test_unlabeled_triplets_and_missing_inputs(self):
        dataset = Dataset.from_dict({'anchor': ['q'], 'positive': ['p'], 'negative': ['n']})
        self.assertEqual(prepare_dataset_for_trainer(dataset).to_dict(), dataset.to_dict())
        with self.assertRaises(ValueError):
            prepare_dataset_for_trainer(dataset.remove_columns('negative'))


if __name__ == '__main__':
    unittest.main()
