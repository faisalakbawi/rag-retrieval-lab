from retrievallab.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_recall():
    assert recall_at_k([1, 3, None], 1) == 1 / 3
    assert recall_at_k([1, 3, None], 5) == 2 / 3
    assert recall_at_k([], 5) == 0.0


def test_mrr():
    assert mrr_at_k([1, 2, None], 10) == (1.0 + 0.5) / 3
    assert mrr_at_k([11], 10) == 0.0


def test_ndcg_single_relevant():
    assert ndcg_at_k([1], 10) == 1.0
    assert abs(ndcg_at_k([3], 10) - 0.5) < 1e-9  # 1/log2(4)
    assert ndcg_at_k([None], 10) == 0.0
