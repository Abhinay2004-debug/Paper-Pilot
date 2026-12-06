"""Retrieve relevant chunks using LangChain's Chroma vector store."""
from functools import lru_cache

import chromadb
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

import config


class IndexNotFoundError(RuntimeError):
    """Raised when the requested chunk-size index is missing or empty."""


def _index_error(chunk_size: int, reason: str) -> IndexNotFoundError:
    return IndexNotFoundError(
        f"Cannot query chunk size {chunk_size}: {reason}. "
        f"Run `python ingest.py --chunk {chunk_size}` from the paperpilot "
        "directory before querying."
    )


@lru_cache(maxsize=1)
def _embeddings():
    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=None)
def _vectorstore(chunk_size: int):
    collection_name = f"papers_{chunk_size}"
    if not config.DB_DIR.is_dir():
        raise _index_error(
            chunk_size,
            f"Chroma database '{config.DB_DIR}' does not exist",
        )

    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    try:
        collection = client.get_collection(collection_name)
    except NotFoundError as error:
        raise _index_error(
            chunk_size,
            f"collection '{collection_name}' was not found in '{config.DB_DIR}'",
        ) from error

    if collection.count() == 0:
        raise _index_error(
            chunk_size,
            f"collection '{collection_name}' contains no chunks",
        )

    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=_embeddings(),
        create_collection_if_not_exists=False,
    )


def retrieve(question: str, k: int = config.TOP_K,
             chunk_size: int = config.DEFAULT_CHUNK_SIZE,
             neighbour_radius: int = 0) -> list[dict]:
    """Return top-k chunks, with smaller cosine distance indicating a closer match.

    neighbour_radius > 0 widens each hit to its neighbouring chunks on the same
    page. Gating still uses `distance` of the originally retrieved chunk, so the
    refusal threshold means the same thing; only the evidence shown to the
    generator grows.
    """
    store = _vectorstore(chunk_size)
    # similarity_search_with_score returns (Document, distance) for Chroma.
    results = store.similarity_search_with_score(question, k=k)

    hits = []
    for doc, distance in results:
        meta = doc.metadata
        text = doc.page_content
        if neighbour_radius > 0:
            widened = _neighbour_context(store, meta, neighbour_radius)
            if widened:
                text = widened
        hits.append({
            "text": text,
            "paper_id": meta.get("paper_id", ""),
            "title": meta.get("title", "Unknown title"),
            "page": meta.get("page", "?"),
            "source_url": meta.get("source_url", ""),
            "distance": float(distance),
        })
    return hits


def _neighbour_context(store, meta, radius: int) -> str | None:
    """Text of chunks within `radius` of this one, from the same page.

    Chunking splits a page into fixed-size windows, so a premise and the
    mechanism that answers a question can land in different windows with no
    window containing both. Retrieval then supplies half an argument and the
    generator correctly refuses. Re-joining adjacent windows restores the
    reasoning context without re-ingesting or changing the index.
    """
    chunk_id = meta.get("chunk_id")
    page = meta.get("page")
    if chunk_id is None or page in (None, "?"):
        return None

    where = {"$and": [
        {"paper_id": {"$eq": meta.get("paper_id", "")}},
        {"page": {"$eq": page}},
    ]}
    try:
        grabbed = store.get(where=where, include=["documents", "metadatas"])
    except Exception:  # store may not support get(where=...); degrade to no expansion
        return None

    documents = grabbed.get("documents") or []
    metadatas = grabbed.get("metadatas") or []
    spans = []
    for text, other in zip(documents, metadatas):
        other_id = (other or {}).get("chunk_id")
        if other_id is None:
            continue
        if abs(int(other_id) - int(chunk_id)) <= radius:
            spans.append((int(other_id), text))
    if not spans:
        return None
    return "\n".join(text for _, text in sorted(spans))
