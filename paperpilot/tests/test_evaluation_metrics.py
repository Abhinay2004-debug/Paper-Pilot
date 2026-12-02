from evaluation_metrics import (
    relevance_labels,
    precision_at_k,
    hit_rate_at_k,
    reciprocal_rank,
)


def test_relevance_labels():
    hits = [
        {"paper_id": "1", "text": "This paper discusses attention."},
        {"paper_id": "2", "text": "This paper discusses retrieval."},
    ]

    labels = relevance_labels(hits, "1", "attention")

    assert labels == [True, False]


def test_precision_at_k():
    labels = [True, False, True, False]

    assert precision_at_k(labels, 4) == 0.5


def test_hit_rate_at_k():
    labels = [False, True, False]

    assert hit_rate_at_k(labels, 2) == 1.0
    assert hit_rate_at_k(labels, 1) == 0.0


def test_reciprocal_rank():
    labels = [False, False, True]

    assert reciprocal_rank(labels) == 1 / 3


def test_reciprocal_rank_no_relevant_result():
    labels = [False, False, False]

    assert reciprocal_rank(labels) == 0.0