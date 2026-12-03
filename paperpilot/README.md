# PaperPilot — LangChain implementation

A LangChain-based RAG assistant over 12 arXiv research papers. 

## Architecture

PDFs -> PyMuPDF -> LangChain Documents -> RecursiveCharacterTextSplitter -> Hugging Face embeddings -> ChromaDB
Question -> Chroma retriever/search -> cosine-distance guard -> ChatPromptTemplate -> Gemini via ChatGoogleGenerativeAI -> answer and source details

## Important difference from the original implementation

The original project chunks by **words**. `RecursiveCharacterTextSplitter` in this version measures `chunk_size` and `chunk_overlap` in **characters**. The default is 1200 characters with 200 characters overlap. These values are starting points, not a direct one-to-one equivalent of 300 words / 50 words. Re-run evaluation to compare settings.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`. Generation defaults to `gemini-3.5-flash-lite`, which has a much larger free-tier daily quota. Set `PAPERPILOT_MODEL=gemini-3.6-flash` in `.env` when you want higher-quality answer spot checks. Do not commit `.env` or share your key.

Important: Gemini free-tier quota is tracked **per Google Cloud project, per model, per day** — creating another API key in the same project does not increase it. You do not need a new project for normal testing; use Flash-Lite for bulk runs and save full Flash for a few final checks.

Put the PDFs in `data/papers/`. The filenames should use the arXiv IDs, e.g. `1706.03762.pdf`.

```powershell
python download.py
python ingest.py
python ask.py "What is Retrieval-Augmented Generation?"
python evaluate.py

# Optional: small LLM-backed answer check (retrieval + OOS gate need no LLM)
python evaluate_answers.py --per-scope 5
```

To test another chunk size:
```powershell
python ingest.py --chunk 800
python evaluate.py --chunk 800
```

Each chunk size has its own Chroma collection. Ingestion rebuilds that collection from scratch. Querying a chunk size whose collection is missing or empty stops with an error that includes the required `python ingest.py --chunk ...` command; it does not return an empty retrieval result or a refusal.

## Notes

- Embeddings run locally using `sentence-transformers/all-MiniLM-L6-v2`.
- Gemini is used for answer generation. Retrieval and evaluation do not call Gemini.
- `MAX_DISTANCE=0.7` is a heuristic and must be tuned on labelled questions.
- `evaluate.py` checks a custom retrieval hit (expected paper ID + keyword) and out-of-scope threshold refusal; it does not measure final answer correctness or faithfulness.
- The code uses only `gemini-3.6-flash`; confirm that this exact model ID is available to your Google API account.
