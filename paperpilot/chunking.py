"""LangChain-based text splitting helpers."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def make_text_splitter(chunk_size: int = config.DEFAULT_CHUNK_SIZE):
    """Create a recursive character splitter.

    Note: chunk_size and chunk_overlap are character counts, not word counts.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if config.CHUNK_OVERLAP >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than chunk_size")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )


def split_text(text: str, chunk_size: int = config.DEFAULT_CHUNK_SIZE) -> list[str]:
    """Split text into overlapping chunks."""
    if not text or not text.strip():
        return []
    return make_text_splitter(chunk_size).split_text(text)
