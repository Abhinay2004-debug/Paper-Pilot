from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chromadb.errors import NotFoundError

import config
import retrieve
from retrieve import IndexNotFoundError


@pytest.fixture(autouse=True)
def clear_vectorstore_cache():
    retrieve._vectorstore.cache_clear()
    yield
    retrieve._vectorstore.cache_clear()


@pytest.fixture
def db_dir(monkeypatch, tmp_path):
    path = tmp_path / "db"
    monkeypatch.setattr(config, "DB_DIR", path)
    return path


@pytest.fixture
def client_factory(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(retrieve.chromadb, "PersistentClient", factory)
    return factory


@pytest.fixture
def embeddings(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(retrieve, "_embeddings", factory)
    return factory


@pytest.fixture
def chroma(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(retrieve, "Chroma", factory)
    return factory


def test_missing_database_fails_before_loading_embeddings(
    db_dir, client_factory, embeddings, chroma
):
    with pytest.raises(IndexNotFoundError, match="python ingest.py --chunk 800"):
        retrieve.retrieve("question", chunk_size=800)

    client_factory.assert_not_called()
    embeddings.assert_not_called()
    chroma.assert_not_called()


def test_missing_collection_fails_with_ingest_command(
    db_dir, client_factory, embeddings, chroma
):
    db_dir.mkdir()
    client = client_factory.return_value
    client.get_collection.side_effect = NotFoundError("missing")

    with pytest.raises(IndexNotFoundError, match="papers_800.*not found"):
        retrieve.retrieve("question", chunk_size=800)

    client.get_collection.assert_called_once_with("papers_800")
    embeddings.assert_not_called()
    chroma.assert_not_called()


def test_empty_collection_fails_instead_of_returning_no_hits(
    db_dir, client_factory, embeddings, chroma
):
    db_dir.mkdir()
    collection = client_factory.return_value.get_collection.return_value
    collection.count.return_value = 0

    with pytest.raises(IndexNotFoundError, match="contains no chunks"):
        retrieve.retrieve("question", chunk_size=800)

    embeddings.assert_not_called()
    chroma.assert_not_called()


def test_existing_nonempty_collection_is_used_for_retrieval(
    db_dir, client_factory, embeddings, chroma
):
    db_dir.mkdir()
    client = client_factory.return_value
    client.get_collection.return_value.count.return_value = 1
    embedding_model = object()
    embeddings.return_value = embedding_model

    document = SimpleNamespace(
        page_content="Retrieval augmented generation context.",
        metadata={
            "paper_id": "2005.11401",
            "title": "Retrieval-Augmented Generation (RAG)",
            "page": 2,
            "source_url": "https://arxiv.org/abs/2005.11401",
        },
    )
    store = chroma.return_value
    store.similarity_search_with_score.return_value = [(document, 0.25)]

    hits = retrieve.retrieve("What is RAG?", k=4, chunk_size=800)

    assert hits == [{
        "text": "Retrieval augmented generation context.",
        "paper_id": "2005.11401",
        "title": "Retrieval-Augmented Generation (RAG)",
        "page": 2,
        "source_url": "https://arxiv.org/abs/2005.11401",
        "distance": 0.25,
    }]
    client_factory.assert_called_once_with(path=str(db_dir))
    chroma.assert_called_once_with(
        client=client,
        collection_name="papers_800",
        embedding_function=embedding_model,
        create_collection_if_not_exists=False,
    )
    store.similarity_search_with_score.assert_called_once_with(
        "What is RAG?", k=4
    )
