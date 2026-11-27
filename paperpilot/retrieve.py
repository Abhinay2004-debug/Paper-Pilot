"""Retrieve relevant chunks using LangChain's Chroma vector store."""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

import config


@lru_cache(maxsize=1)
def _embeddings():
    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=None)
def _vectorstore(chunk_size: int):
    return Chroma(
        collection_name=f"papers_{chunk_size}",
        embedding_function=_embeddings(),
        persist_directory=str(config.DB_DIR),
    )


def retrieve(question: str, k: int = config.TOP_K,
             chunk_size: int = config.DEFAULT_CHUNK_SIZE) -> list[dict]:
    """Return top-k chunks, with smaller cosine distance indicating a closer match."""
    store = _vectorstore(chunk_size)
    # similarity_search_with_score returns (Document, distance) for Chroma.
    results = store.similarity_search_with_score(question, k=k)

    hits = []
    for doc, distance in results:
        meta = doc.metadata
        hits.append({
            "text": doc.page_content,
            "paper_id": meta.get("paper_id", ""),
            "title": meta.get("title", "Unknown title"),
            "page": meta.get("page", "?"),
            "source_url": meta.get("source_url", ""),
            "distance": float(distance),
        })
    return hits
