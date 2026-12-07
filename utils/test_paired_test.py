import json
import math
from pathlib import Path
import tempfile
import unittest

from utils.paired_test import balanced_ndcg, pick_image, read_jsonl


class PairedTestTests(unittest.TestCase):
    def test_jsonl_preserves_unicode_line_separators(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            rows = [{'text': 'alpha\u2028beta\u0085gamma'}, {'text': 'delta'}]
            path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
            self.assertEqual(read_jsonl(path), rows)

    def test_image_selection_excludes_garments_and_pixel_aliases(self):
        pool = [{'id': 'MEN_Tees_id_00000001_01', 'path': 'positive'},
                {'id': 'MEN_Tees_id_00000001_02', 'path': 'positive-view'},
                {'id': 'MEN_Tees_id_00000002_01', 'path': 'gold'},
                {'id': 'MEN_Tees_id_00000003_01', 'path': 'alias'},
                {'id': 'MEN_Tees_id_00000004_01', 'path': 'eligible'}]
        hashes = {'positive': 'a', 'positive-view': 'b', 'gold': 'c', 'alias': 'a', 'eligible': 'd'}
        result = pick_image(pool, {pool[0]['id']}, pool[2]['id'], hashes, 42)
        self.assertEqual(result['path'], 'eligible')
        self.assertEqual(result, pick_image(pool, {pool[0]['id']}, pool[2]['id'], hashes, 42))

    def test_balanced_metric_uses_equal_source_weight(self):
        gold, baseline, balanced = balanced_ndcg(1, 0, 2, 4, 4, 4)
        self.assertEqual(gold, 1)
        self.assertAlmostEqual(baseline, 1 / math.log2(3))
        self.assertEqual(balanced, (gold + baseline) / 2)

    def test_zero_violation_alternative_is_not_an_error(self):
        gold, baseline, balanced = balanced_ndcg(1, 0, 2, 1, 0, 4)
        self.assertEqual((gold, baseline, balanced), (1, 1, 1))

    def test_no_eligible_image_fails(self):
        pool = [{'id': 'MEN_Tees_id_00000001_01', 'path': 'positive'},
                {'id': 'MEN_Tees_id_00000002_01', 'path': 'gold'}]
        with self.assertRaises(ValueError):
            pick_image(pool, {pool[0]['id']}, pool[1]['id'], {'positive': 'a', 'gold': 'b'}, 42)


if __name__ == '__main__':
    unittest.main()
