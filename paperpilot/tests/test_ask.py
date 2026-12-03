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
