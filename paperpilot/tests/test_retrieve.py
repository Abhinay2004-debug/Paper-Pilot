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


def test_real_chroma_cosine_distance_is_not_similarity(monkeypatch, tmp_path):
    """Real Chroma + real LangChain wrapper; fixed vectors, no model downloads.

    This verifies the score convention, not semantic embedding quality or the
    user's absent persisted index.
    """
    from langchain_core.embeddings import Embeddings

    class FixedEmbeddings(Embeddings):
        vectors = {
            "same": [1.0, 0.0],
            "near": [0.8, 0.6],
            "orthogonal": [0.0, 1.0],
            "opposite": [-1.0, 0.0],
        }

        def embed_documents(self, texts):
            return [self.vectors[text] for text in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    path = tmp_path / "cosine_db"
    model = FixedEmbeddings()
    monkeypatch.setattr(config, "DB_DIR", path)
    monkeypatch.setattr(retrieve, "_embeddings", lambda: model)
    store = retrieve.Chroma(
        collection_name="papers_1200",
        embedding_function=model,
        persist_directory=str(path),
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.add_texts(
        texts=["same", "near", "orthogonal", "opposite"],
        ids=["a", "b", "c", "d"],
        metadatas=[{"paper_id": str(i)} for i in range(4)],
    )

    hits = retrieve.retrieve("query", k=4, chunk_size=1200)

    assert [hit["text"] for hit in hits] == ["same", "near", "orthogonal", "opposite"]
    assert [hit["distance"] for hit in hits] == pytest.approx([0.0, 0.2, 1.0, 2.0], abs=1e-5)


@pytest.mark.xfail(strict=True, reason=(
    "Existing collections are checked for existence/count, but their metric is "
    "not checked before distances are interpreted as cosine."
))
def test_existing_noncosine_index_should_be_rejected(monkeypatch, tmp_path):
    """A confirmed missing safeguard, NOT proof the user's index uses L2."""
    path = tmp_path / "l2_db"
    client = retrieve.chromadb.PersistentClient(path=str(path))
    collection = client.create_collection("papers_1200", metadata={"hnsw:space": "l2"})
    collection.add(ids=["one"], documents=["Evidence"], embeddings=[[1.0, 0.0]])
    monkeypatch.setattr(config, "DB_DIR", path)
    embedding = Mock()
    embedding.embed_query.return_value = [1.0, 0.0]
    monkeypatch.setattr(retrieve, "_embeddings", lambda: embedding)

    with pytest.raises(ValueError, match="cosine"):
        retrieve.retrieve("question", k=1, chunk_size=1200)


def _store_with_page():
    """Fake store holding one page split into three ordered chunks."""
    store = Mock()
    store.similarity_search_with_score.return_value = [(
        SimpleNamespace(page_content="MECHANISM chunk", metadata={
            "paper_id": "2212.10496", "title": "HyDE", "page": 4,
            "source_url": "u", "chunk_id": 1,
        }), 0.5556)]
    store.get.return_value = {
        "documents": ["PREMISE chunk", "MECHANISM chunk", "next chunk", "far chunk"],
        "metadatas": [
            {"paper_id": "2212.10496", "page": 4, "chunk_id": 0},
            {"paper_id": "2212.10496", "page": 4, "chunk_id": 1},
            {"paper_id": "2212.10496", "page": 4, "chunk_id": 2},
            {"paper_id": "2212.10496", "page": 4, "chunk_id": 3},
        ],
    }
    return store


def test_neighbour_radius_zero_is_the_default_and_leaves_hits_untouched(chroma, db_dir, client_factory, embeddings):
    db_dir.mkdir()
    client_factory.return_value.get_collection.return_value.count.return_value = 3
    chroma.return_value = _store_with_page()

    hits = retrieve.retrieve("why does HyDE work?", k=4, chunk_size=1200)

    assert hits[0]["text"] == "MECHANISM chunk"
    assert hits[0]["distance"] == 0.5556
    chroma.return_value.get.assert_not_called()


def test_neighbour_radius_one_rejoins_the_split_premise(chroma, db_dir, client_factory, embeddings):
    db_dir.mkdir()
    client_factory.return_value.get_collection.return_value.count.return_value = 3
    store = _store_with_page()
    chroma.return_value = store

    hits = retrieve.retrieve("why does HyDE work?", k=4, chunk_size=1200, neighbour_radius=1)

    assert "PREMISE chunk" in hits[0]["text"]
    assert "MECHANISM chunk" in hits[0]["text"]
    # chunk 2 is adjacent (|2-1| == 1) so it is included; chunk 3 is not
    assert "next chunk" in hits[0]["text"]
    assert "far chunk" not in hits[0]["text"]
    # chunks are rejoined in order, not in query order
    assert hits[0]["text"].index("PREMISE") < hits[0]["text"].index("MECHANISM")
    # the gate still sees the originally retrieved chunk's distance
    assert hits[0]["distance"] == 0.5556


def test_expansion_failure_degrades_to_the_plain_chunk(chroma, db_dir, client_factory, embeddings):
    db_dir.mkdir()
    client_factory.return_value.get_collection.return_value.count.return_value = 3
    store = _store_with_page()
    store.get.side_effect = ValueError("this store cannot get(where=...)")
    chroma.return_value = store

    hits = retrieve.retrieve("q", k=4, chunk_size=1200, neighbour_radius=1)

    assert hits[0]["text"] == "MECHANISM chunk"
    assert hits[0]["distance"] == 0.5556


def test_expansion_never_changes_the_gate_decision(monkeypatch):
    """A hit below MAX_DISTANCE must not become a refusal just because it was widened."""
    import ask
    widened = [{"text": "PREMISE + MECHANISM", "title": "HyDE", "page": 4,
                "paper_id": "2212.10496", "source_url": "u", "distance": 0.5556}]
    monkeypatch.setattr(ask, "retrieve", Mock(return_value=widened))
    monkeypatch.setattr(ask, "generate", Mock(return_value="grounded answer"))

    result = ask.answer("q", 1200, neighbour_radius=1)

    assert result["gate_refused"] is False
    assert result["neighbour_radius"] == 1
