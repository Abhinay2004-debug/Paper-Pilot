from unittest.mock import Mock

import pytest

import ask
from retrieve import IndexNotFoundError


def test_missing_index_propagates_without_calling_llm(monkeypatch):
    error = IndexNotFoundError("Run ingestion first")
    retrieve_mock = Mock(side_effect=error)
    generate_mock = Mock()
    monkeypatch.setattr(ask, "retrieve", retrieve_mock)
    monkeypatch.setattr(ask, "generate", generate_mock)

    with pytest.raises(IndexNotFoundError, match="Run ingestion first"):
        ask.answer("What is RAG?", chunk_size=800)

    retrieve_mock.assert_called_once_with(
        "What is RAG?", k=ask.config.TOP_K, chunk_size=800
    )
    generate_mock.assert_not_called()


@pytest.mark.parametrize("distance, should_refuse", [
    (0.0, False),
    (0.619, False),
    (0.62, False),
    (0.621, True),
    (1.0, True),
])
def test_distance_gate_boundary(monkeypatch, distance, should_refuse):
    monkeypatch.setattr(ask.config, "MAX_DISTANCE", 0.62)
    hit = {"distance": distance, "title": "Paper", "page": 1, "text": "Evidence"}
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[hit]))
    generator = Mock(return_value="Generated answer")
    monkeypatch.setattr(ask, "generate", generator)

    result = ask.answer("A question", chunk_size=1200)

    assert result["hits"] == [hit]
    if should_refuse:
        assert result["answer"] == ask.NOT_FOUND
        generator.assert_not_called()
    else:
        assert result["answer"] == "Generated answer"
        generator.assert_called_once()


def test_no_hits_refuses_without_generation(monkeypatch):
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=[]))
    generator = Mock()
    monkeypatch.setattr(ask, "generate", generator)
    assert ask.answer("A question", chunk_size=1200)["answer"] == ask.NOT_FOUND
    generator.assert_not_called()
