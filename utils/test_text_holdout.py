import unittest

from datasets import Dataset

from utils.test_baseline_sampling import easy_twin, text_row
from utils.text_holdout import reserve_human_products, verify_text_holdout


class TextHoldoutTests(unittest.TestCase):
    def test_all_roles_and_description_aliases_are_removed_with_easy_twins(self):
        rows = []
        safe = [text_row('safe', n, positive='safe-p') for n in ('a', 'b')]
        held = [text_row('held', n, side='test', positive='human') for n in ('h1', 'h2')]
        positive = [text_row('positive', n, positive='human') for n in ('a', 'b')]
        hard = [text_row('hard', n, side='validation', positive='v-p') for n in ('human', 'other')]
        easy = [text_row('easy', n, positive='e-p') for n in ('a', 'b')]
        alias = [dict(text_row('alias', n, positive='alias-id'), positive_example='doc human')
                 for n in ('a', 'b')]
        for row in safe + held + positive + hard + easy + alias:
            twin = easy_twin(row)
            if row['original_query'] == 'easy':
                twin.update(negative_id='human', negative_example='doc human')
            rows.extend([row, twin])
        dataset = Dataset.from_list(rows)
        humans = Dataset.from_list([dict(positive_id='human', positive_example='doc human', human_query='human query')])
        with self.assertRaisesRegex(ValueError, 'Human text product'):
            verify_text_holdout(dataset, humans)
        result, report = reserve_human_products(dataset, humans)
        self.assertEqual(result.to_list(), rows[:8])
        self.assertEqual(report['reserved_products'], 1)
        self.assertEqual(report['candidate_filter']['removed_groups'], 1)
        verify_text_holdout(result, humans)

    def test_exact_human_queries_are_rejected_even_with_different_products(self):
        row = text_row('query', 'a')
        row['rephrased_query'] = '  HUMAN QUERY '
        humans = Dataset.from_list([dict(positive_id='held', positive_example='held text', human_query='human query')])
        with self.assertRaisesRegex(ValueError, 'Human text query'):
            verify_text_holdout(Dataset.from_list([row]), humans)


if __name__ == '__main__':
    unittest.main()
