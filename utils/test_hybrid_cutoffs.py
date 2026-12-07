import unittest

import torch

from utils.evaluate_hybrid_cutoffs import recall_from_rankings
from utils.hybrid import Evaluation


class HybridCutoffTests(unittest.TestCase):
    def test_recall25_uses_relevant_documents_beyond_rank20(self):
        plan = dict(documents=[str(i) for i in range(100)], cutoff=20,
                    corpora={'mixed': list(range(100))},
                    queries=[dict(query_id='a', positive=24, relevant=[24])])
        evaluation = Evaluation(plan, {'a': dict(gold='0', baseline='1')},
                                {'a': dict(d_baseline=1)}, 'cpu')
        rankings = torch.arange(100)[None, None, :]
        self.assertEqual(recall_from_rankings(rankings, evaluation, 20).item(), 0)
        self.assertEqual(recall_from_rankings(rankings, evaluation, 25).item(), 1)

    def test_multiple_cutoffs_use_ranks_and_available_relevance(self):
        documents = [str(i) for i in range(25)]
        plan = dict(documents=documents, cutoff=20, corpora={'mixed': list(range(20))}, queries=[
            dict(query_id='a', positive=6, relevant=[6]),
            dict(query_id='b', positive=1, relevant=[1, 15, 24])])
        pairs = {qid: dict(gold='2', baseline='3') for qid in ('a', 'b')}
        labels = {qid: dict(d_baseline=1) for qid in ('a', 'b')}
        evaluation = Evaluation(plan, pairs, labels, 'cpu')
        rankings = torch.stack((torch.arange(20).repeat(2, 1), torch.arange(19, -1, -1).repeat(2, 1)))
        torch.testing.assert_close(recall_from_rankings(rankings, evaluation, 5),
                                   torch.tensor([[0., .5], [0., .5]]))
        torch.testing.assert_close(recall_from_rankings(rankings, evaluation, 10),
                                   torch.tensor([[1., .5], [0., .5]]))
        torch.testing.assert_close(recall_from_rankings(rankings, evaluation, 20),
                                   torch.ones(2, 2))
        self.assertEqual(plan['cutoff'], 20)


if __name__ == '__main__':
    unittest.main()
