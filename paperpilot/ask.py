"""Ask a question: retrieve -> build prompt -> generate grounded answer.

Usage:
    python ask.py "What is Retrieval-Augmented Generation?"
    python ask.py
    python ask.py --chunk 1200 "..."
"""
import argparse

from langchain_core.prompts import ChatPromptTemplate

import config
from llm import generate
from retrieve import retrieve

NOT_FOUND = "I couldn't find this in the documents."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a research assistant. Answer the question using only the "
     "context supplied. The context may be partial, split across excerpts, "
     "or worded differently from the question; combine relevant excerpts "
     "and answer when they contain enough information, even if the answer "
     "requires inference. Do not use outside knowledge. "
     "Only if none of the excerpts contain information relevant to the "
     "question, reply exactly: 'I couldn't find this in the documents.' "
     "Cite sources inline as [Title, p.X]. Be concise."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def build_messages(question: str, hits: list) -> list:
    """Build real chat messages while preserving the system instruction."""
    context = "\n\n".join(
        f"[{h['title']}, p.{h['page']}]\n{h['text']}" for h in hits
    )
    return PROMPT.format_messages(context=context, question=question)


def answer(question: str, chunk_size: int,
           k: int = config.TOP_K) -> dict:
    hits = retrieve(question, k=k, chunk_size=chunk_size)
    if not hits or hits[0]["distance"] > config.MAX_DISTANCE:
        return {"answer": NOT_FOUND, "hits": hits}

    return {"answer": generate(build_messages(question, hits)), "hits": hits}


def show(result: dict):
    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES RETRIEVED:")
    for hit in result["hits"]:
        print(
            f"  - {hit['title']}, p.{hit['page']} "
            f"(distance {hit['distance']:.3f}) {hit['source_url']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--chunk", type=int, default=config.DEFAULT_CHUNK_SIZE)
    args = parser.parse_args()

    if args.question:
        show(answer(args.question, args.chunk))
    else:
        while True:
            question = input("\nQuestion (blank to quit): ").strip()
            if not question:
                break
            show(answer(question, args.chunk))