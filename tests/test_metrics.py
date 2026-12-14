import math

from src.evaluation.ranking import metrics_from_rank


def test_ranking_metrics():
    assert metrics_from_rank(0) == (1.0, 1.0, 1.0)
    ndcg, recall, mrr = metrics_from_rank(4)
    assert math.isclose(ndcg, 1 / math.log2(6))
    assert recall == 1.0
    assert mrr == 0.2
    assert metrics_from_rank(10) == (0.0, 0.0, 0.0)
