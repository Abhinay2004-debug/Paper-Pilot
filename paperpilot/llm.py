"""Gemini generation through LangChain.

The model defaults to the low-cost Flash-Lite tier and can be overridden
with PAPERPILOT_MODEL in the environment or .env file.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

import config

load_dotenv()

MODEL_NAME = os.getenv("PAPERPILOT_MODEL", config.DEFAULT_GEMINI_MODEL)


@lru_cache(maxsize=1)
def _chat_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your local .env file.")

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=config.DEFAULT_TEMPERATURE,
        max_retries=2,   # a 429 is retried with backoff before surfacing
        timeout=120,
    )


def generate(messages) -> str:
    """Generate a response from LangChain messages or a plain prompt."""
    if isinstance(messages, str):
        from langchain_core.messages import HumanMessage
        messages = [HumanMessage(content=messages)]
    response = _chat_model().invoke(messages)

    content = response.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(parts).strip()
    return str(content).strip()