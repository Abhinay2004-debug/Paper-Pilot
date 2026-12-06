"""Central settings for PaperPilot's LangChain implementation."""
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "papers"
DB_DIR = BASE_DIR / "db"

# Local Hugging Face embedding model
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Gemini generation model. Override with PAPERPILOT_MODEL in .env.
# Flash-Lite has a much larger free-tier daily quota than full Flash.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Generation temperature. 0.0 makes runs reproducible: at the library default
# (0.7) a single generation per question cannot be replicated, so pilot
# differences mix prompt effect with sampling noise.
DEFAULT_TEMPERATURE = 0.0

# LangChain RecursiveCharacterTextSplitter measures chunk_size in characters,
# not words. These defaults are starting points and should be evaluated.
DEFAULT_CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 4
MAX_DISTANCE = 0.62

PAPERS = {
    "1706.03762": "Attention Is All You Need",
    "1810.04805": "BERT",
    "2005.11401": "Retrieval-Augmented Generation (RAG)",
    "2004.04906": "Dense Passage Retrieval (DPR)",
    "1908.10084": "Sentence-BERT",
    "2201.11903": "Chain-of-Thought Prompting",
    "2210.03629": "ReAct",
    "2307.03172": "Lost in the Middle",
    "2307.09288": "Llama 2",
    "2310.11511": "Self-RAG",
    "2212.10496": "HyDE",
    "2309.15217": "RAGAS",
}