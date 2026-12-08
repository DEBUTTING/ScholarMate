import math

import pytest

from scripts.scholar_rerank_eval import latency, metrics


def test_metrics_distinguish_partial_evidence_coverage_and_rank():
    values = metrics(["irrelevant", "gold1", "other", "another", "gold2"], {"gold1", "gold2"})
    assert values["hit_at_1"] == 0
    assert values["recall_at_4"] == .5 and values["recall_at_5"] == 1
    assert values["mrr_at_5"] == .5 and values["all_evidence_at_5"] == 1
    assert values["ndcg_at_5"] == pytest.approx((1/math.log2(3) + 1/math.log2(6)) / (1 + 1/math.log2(3)))
    assert all(value == 0 for value in metrics(["missing"], {"gold1"}).values())


def test_latency_keeps_milliseconds_and_interpolates_p95():
    assert latency([100, 300, 200]) == {"mean_ms": 200, "median_ms": 200, "p95_ms": 290}
