"""Gemini generation through LangChain, fixed to gemini-3.6-flash."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

load_dotenv()

MODEL_NAME = "gemini-3.6-flash"


@lru_cache(maxsize=1)
def _chat_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your local .env file.")

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        max_retries=2,
        timeout=120,
    )


def generate(prompt: str) -> str:
    """Generate a response using gemini-3.6-flash only."""
    response = _chat_model().invoke([HumanMessage(content=prompt)])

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
