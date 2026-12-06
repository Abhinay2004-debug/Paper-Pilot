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

Edit `.env` and set `GEMINI_API_KEY`. Generation defaults to the model ID in `config.DEFAULT_GEMINI_MODEL` (`gemini-3.5-flash-lite` currently). Override it with `PAPERPILOT_MODEL` using a model available to your account. Availability, pricing, and quotas must be checked with your provider. Do not commit `.env` or share your key.

Changing API keys does not necessarily provide more quota. Use small samples, respect provider limits, and resume later if rate-limited.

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
- Gemini is used for answer generation. Retrieval diagnostics and `evaluate.py` do not call Gemini; `evaluate_answers.py` does (except `--dry-run`).
- `MAX_DISTANCE=0.62` is the current heuristic. It is unchanged for the controlled prompt comparison; topic similarity is not proof of answerability.
- `evaluate.py` checks a custom retrieval hit (expected paper ID + keyword) and out-of-scope threshold refusal; it does not measure final answer correctness or faithfulness.
- Answers default to the evidence-sufficiency prompt (`evidence_v2`). Use `--prompt legacy_v1` to compare with the previous prompt. Neither prompt guarantees correctness.

## Results

Measured on 24 pilot questions (12 in-scope, one per paper, plus 12
out-of-scope), temperature 0, `k=8`, neighbour expansion on:

| Measure | Value |
| --- | --- |
| In-scope answered correctly | 10 / 12 |
| Out-of-scope correctly refused | 12 / 12 |
| Page-level recall@4 | 7 / 12 |

Full detail, including the two remaining in-scope failures and the theories
that were tested and rejected: [RESULTS.md](RESULTS.md).

Two things worth knowing before quoting any number in this repo:

- **`precision_at_k` / `mrr` / `hit_rate_at_k` in `evaluation_results.json` are
  lenient.** A chunk counts as relevant if it comes from the right paper and
  shares two words with the expected answer. Measured, a right-paper chunk
  passes that rule 74.5% of the time regardless of its content, so those
  metrics are reporting *"the retriever found the right paper"*. See
  [RESULTS.md](RESULTS.md).
- **`out_of_scope_refusal_rate` is gate-only.** It never calls the model. The
  end-to-end figure on the pilot is 12/12.

Of the 120 in-scope questions, 12 carry hand-verified page + verbatim quote
evidence. The rest have a prose `expected_answer` only; automatic labelling was
attempted and did not reach a usable accuracy. See [LABELLING.md](LABELLING.md).

## Compare grounding prompts

See [PROMPT_COMPARISON.md](PROMPT_COMPARISON.md) for the paired 24-question pilot, safe resume commands, quota cautions, manual review rubric, and provenance limitations. The benchmark and retrieval settings are intentionally held fixed. Historical answer files are not overwritten, and non-refusal is never treated as automatic correctness.
