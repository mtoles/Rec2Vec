import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from mine_hard_negs import query_embeddings


class MiningCacheTests(unittest.TestCase):
    def test_cache_preserves_embeddings_and_keys_query_and_encoding_inputs(self):
        model = Mock(max_seq_length=512)
        embeddings = torch.tensor([[0.25, 0.75], [0.8, 0.2]])
        model.encode.return_value = embeddings
        with tempfile.TemporaryDirectory() as directory, patch('mine_hard_negs.CACHE_DIR', directory):
            first = query_embeddings(model, ['a', 'b'], 'teacher', 'prefix ', 128, 'cpu')
            second = query_embeddings(model, ['a', 'b'], 'teacher', 'prefix ', 128, 'cpu')
            self.assertTrue(torch.equal(first, embeddings.half()))
            self.assertTrue(torch.equal(first, second))
            model.encode.assert_called_once_with(['prefix a', 'prefix b'], batch_size=128,
                                                  convert_to_tensor=True, normalize_embeddings=True,
                                                  show_progress_bar=True)
            query_embeddings(model, ['b', 'a'], 'teacher', 'prefix ', 128, 'cpu')
            query_embeddings(model, ['a', 'b'], 'teacher', 'different ', 128, 'cpu')
            model.max_seq_length = 256
            query_embeddings(model, ['a', 'b'], 'teacher', 'prefix ', 128, 'cpu')
            query_embeddings(model, ['a', 'b'], 'other', 'prefix ', 128, 'cpu')
            self.assertEqual(model.encode.call_count, 5)


if __name__ == '__main__':
    unittest.main()
