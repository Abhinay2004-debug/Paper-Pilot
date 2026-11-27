"""Parse PDFs -> LangChain Documents -> split -> embed -> Chroma.

Usage:
    python ingest.py
    python ingest.py --chunk 1200

Chunk size is measured in characters in this LangChain version.
"""
import argparse

import fitz
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

import config
from chunking import make_text_splitter

MIN_CHARS = 80


def main(chunk_size: int):
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDFs found in data/papers/. Run: python download.py")

    splitter = make_text_splitter(chunk_size)
    documents = []

    for pdf in pdfs:
        arxiv_id = pdf.stem
        title = config.PAPERS.get(arxiv_id, arxiv_id)

        with fitz.open(pdf) as pdf_doc:
            for page_no, page in enumerate(pdf_doc, start=1):
                text = page.get_text().strip()
                if not text:
                    continue
                page_doc = Document(
                    page_content=text,
                    metadata={
                        "paper_id": arxiv_id,
                        "title": title,
                        "page": page_no,
                        "source_url": f"https://arxiv.org/abs/{arxiv_id}",
                        "source_file": pdf.name,
                    },
                )
                for chunk_no, chunk in enumerate(splitter.split_documents([page_doc])):
                    if len(chunk.page_content.strip()) < MIN_CHARS:
                        continue
                    chunk.metadata["chunk_id"] = chunk_no
                    chunk.metadata["chunk_size"] = chunk_size
                    documents.append(chunk)

        print(f"Parsed {pdf.name}")

    if not documents:
        raise SystemExit("No usable text chunks were extracted from the PDFs.")

    print(f"Embedding and indexing {len(documents)} chunks (chunk size = {chunk_size} characters)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    # Use a separate collection for each chunk size.
    collection_name = f"papers_{chunk_size}"
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(config.DB_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Rebuild collection from scratch, matching the original project's behavior.
    vectorstore.delete_collection()
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(config.DB_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    ids = [
        f"{doc.metadata['paper_id']}-p{doc.metadata['page']}-c{i}"
        for i, doc in enumerate(documents)
    ]
    batch_size = 200
    for start in range(0, len(documents), batch_size):
        vectorstore.add_documents(
            documents=documents[start:start + batch_size],
            ids=ids[start:start + batch_size],
        )

    print(f"Indexed {len(documents)} chunks from {len(pdfs)} papers into '{collection_name}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int, default=config.DEFAULT_CHUNK_SIZE)
    main(parser.parse_args().chunk)
