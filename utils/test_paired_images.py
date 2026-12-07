"""Paired image sampling, shared evaluation, and baseline-derived mining invariants."""

from dataclasses import asdict
import unittest

from datasets import Dataset

from baseline_hard_negs import build, draw
from utils.build_paired_images import verify_pairs
from utils.retrain_paired_images import image_mining_jobs, image_mse_sweep, image_plan
from utils.test_baseline_sampling import image_row
from utils.training_plan import NV_VARIANTS, final_conditions


def fixture():
    rows = []
    for side in ('train', 'validation', 'test'):
        for index in range(3):
            key = f'{side}-{index}'
            rows.append(image_row(key, key+'p_01', key+'n_01', side=side))
            rows.append(image_row(key, key+'p_01', key+'e_01', side=side,
                                  source='random', neg_category='skirts'))
    hashes = {r[k]: r[k] for r in rows for k in ('positive_example', 'negative_example')}
    return Dataset.from_list(rows), hashes


class PairedImageTests(unittest.TestCase):
    def test_two_distinct_same_category_negatives_and_shared_evaluation(self):
        gold, hashes = fixture()
        baseline, report, records = build(gold, 'multimodal', 'rephrased', version='paired', image_hashes=hashes)
        counts = verify_pairs(gold, baseline, hashes)
        self.assertEqual(counts['positives'], 9)
        self.assertEqual(counts['rows'], 18)
        self.assertEqual(report['n_selected_original'], 0)
        self.assertFalse(report['original_negative_eligible'])
        self.assertEqual(len(records), 3)
        repeated = build(gold, 'multimodal', 'rephrased', version='paired', image_hashes=hashes)
        self.assertEqual(records, repeated[2])
        for before, after in zip(gold, baseline):
            if before['split'] != 'train' or before['negative_example_source'] == 'random':
                self.assertEqual(before, after)
            else:
                self.assertEqual(after['negative_category'], before['positive_category'])
                self.assertNotEqual(after['negative_product_id'], before['negative_product_id'])
                self.assertEqual(after['negative_example_source'], 'baseline')
                self.assertIsNone(after['query_distance'])

    def test_views_colorways_and_duplicate_pixels_of_gold_negative_are_excluded(self):
        rows = [image_row('q', f'a_0{i+1}', negative)
                for i, negative in enumerate(('b_01', 'b_02', 'duplicate_01', 'c_01'))]
        hashes = {r[k]: r[k] for r in rows for k in ('positive_example', 'negative_example')}
        hashes['duplicate_01.jpg'] = hashes['b_01.jpg']
        dataset = Dataset.from_list(rows)
        for seed in range(12):
            selected = draw(dataset, 'multimodal', 'rephrased', seed, 'paired', hashes)[0]
            self.assertEqual(selected[0]['mined_id'], 'c_01')
            self.assertEqual(selected[1]['mined_id'], 'c_01')

    def test_no_distinct_negative_fails_without_reusing_gold(self):
        row = image_row('q', 'a_01', 'b_01')
        hashes = {row[k]: row[k] for k in ('positive_example', 'negative_example')}
        with self.assertRaisesRegex(ValueError, 'No distinct'):
            draw(Dataset.from_list([row]), 'multimodal', 'rephrased', version='paired', image_hashes=hashes)

    def test_pair_audit_rejects_duplicate_rows_reused_negatives_and_evaluation_changes(self):
        gold, hashes = fixture()
        baseline = build(gold, 'multimodal', 'rephrased', version='paired', image_hashes=hashes)[0]
        with self.assertRaisesRegex(ValueError, 'same garment'):
            verify_pairs(gold, gold, hashes)
        changed = baseline.to_list()
        changed[-1]['nl_query'] += ' changed'
        with self.assertRaisesRegex(ValueError, 'evaluation rows changed'):
            verify_pairs(gold, Dataset.from_list(changed), hashes)
        with self.assertRaisesRegex(ValueError, 'exactly one hard'):
            verify_pairs(Dataset.from_list(gold.to_list()+gold.to_list()[:2]),
                         Dataset.from_list(baseline.to_list()+baseline.to_list()[:2]), hashes)

    def test_nv_jobs_read_image_baseline_and_preserve_scheduler_destinations(self):
        config = dict(bases={'text':'text', 'multimodal':'image-paired'}, python='python', gpus='3 7')
        jobs = image_mining_jobs(config)
        self.assertEqual(len(jobs), 8)
        for path, report, command in jobs:
            self.assertEqual(command[4], 'image-paired_rephrased-in-context_baseline-rephrased')
            self.assertEqual(command[command.index('--output-dir')+1], path)
            self.assertEqual(command[command.index('--top-k')+1], path.split('_mined-rephrased_k')[1].split('_')[0])
            self.assertEqual(command[command.index('--modality')+1], 'multimodal')
            self.assertEqual(report, 'mining_report.json')

    def test_image_plan_selects_on_validation_and_retrains_all_three_seeds(self):
        declared, first = image_plan()
        winners = {c.group:{'condition':asdict(c)} for c in first}
        second = image_mse_sweep(winners)
        winners.update({c.group:{'condition':asdict(c)} for c in second})
        main = final_conditions(declared, winners)
        self.assertEqual(len(first+second),52)
        self.assertTrue(all(c.modality=='multimodal' and c.split=='val' and c.seed==42 for c in first+second))
        self.assertEqual(len(main),96)
        self.assertEqual({c.seed for c in main},{42,43,44})
        self.assertEqual({c.mining for c in main if c.negs=='mined'},{NV_VARIANTS[-1]})


if __name__ == '__main__':
    unittest.main()
