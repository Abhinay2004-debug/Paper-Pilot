"""Negative control for the production retrieval-relevance heuristic."""
import pytest

from evaluate import relevance_labels


@pytest.mark.xfail(strict=True, reason=(
    "Two generic answer words in the right paper are currently sufficient for "
    "relevance, even when none of the requested architecture values are present."
))
def test_generic_topic_overlap_is_not_answer_evidence():
    expected_answer = (
        "The model dimension is 512, with 8 parallel attention heads, "
        "6 layers, key and value dimensions of 64, and feed-forward size 2048."
    )
    hits = [{"paper_id": "1706.03762", "text": "The model uses parallel attention."}]
    assert relevance_labels(hits, "1706.03762", expected_answer) == [0]
