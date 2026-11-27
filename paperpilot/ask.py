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
     "You are a research assistant. Answer using ONLY the context supplied. "
     "If the answer is not supported by the context, reply exactly: "
     "'I couldn't find this in the documents.' "
     "Cite sources inline as [Title, p.X]. Be concise."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def build_prompt(question: str, hits: list) -> str:
    context = "\n\n".join(
        f"[{h['title']}, p.{h['page']}]\n{h['text']}" for h in hits
    )
    # ChatPromptTemplate is used to format the prompt; llm.py invokes Gemini.
    messages = PROMPT.format_messages(context=context, question=question)
    return "\n\n".join(
        f"{message.type.upper()}:\n{message.content}" for message in messages
    )


def answer(question: str, chunk_size: int,
           k: int = config.TOP_K) -> dict:
    hits = retrieve(question, k=k, chunk_size=chunk_size)
    if not hits or hits[0]["distance"] > config.MAX_DISTANCE:
        return {"answer": NOT_FOUND, "hits": hits}

    return {"answer": generate(build_prompt(question, hits)), "hits": hits}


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
