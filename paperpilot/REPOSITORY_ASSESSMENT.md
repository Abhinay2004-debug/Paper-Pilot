# PaperPilot repository assessment

Assessment date: 2026-12-04. This is a review, not a new benchmark run or a change to the retrieval pipeline.

## Executive conclusion

PaperPilot is a sensible undergraduate academic project: a small, understandable, citation-producing research-paper RAG system with local retrieval and separate evaluation scripts. Its strongest improvement would be **more trustworthy evaluation and evidence-based abstention**, not more infrastructure.

The saved 8/80 result measures a cosine-distance gate, not end-to-end refusal. A small cross-encoder reranker is worth an optional experiment, but cannot be assumed to solve answerability. Keep dense retrieval; there is no demonstrated requirement for hybrid search, agents, graph retrieval, or fine-tuning.

## 1. What the existing evidence actually says

The tracked `evaluation_results.json` reports:

| Measure | Saved value | Interpretation |
|---|---:|---|
| In-scope questions | 120 | Ten per paper |
| Out-of-scope questions | 80 | Mostly difficult near-topic negatives |
| Precision@4 | 74.79% | Under a permissive paper-ID + word-overlap heuristic |
| Hit rate@4 | 96.67% (116/120) | At least one heuristically relevant chunk |
| MRR | 0.872 | Rank of first heuristically relevant chunk |
| OOS refusal | 10% (8/80) | Distance gate only; no generation involved |

`evaluate.py:146–173` retrieves one chunk and checks `distance > MAX_DISTANCE`. It does not call `ask.answer()` or inspect an LLM answer. The saved metrics also omit the threshold, embedding model, timestamp, and code revision, so the exact settings of that saved run cannot be established from the JSON alone. The current configured threshold is 0.62.

The tracked `answer_evaluation.jsonl` contains 20 successful answers: Q1–Q10 and oos_001–oos_010. On that sample:

- All ten OOS questions passed the distance gate.
- All ten nevertheless received the exact refusal from the generator.
- All ten in-scope questions received non-refusal answers, but this is not proof of complete correctness.
- Q8 explicitly answers the dataset part but says tokenization information is absent. This demonstrates why non-refusal and a retrieval hit do not establish complete answer quality.

This sample is encouraging but biased: all ten in-scope questions concern the Transformer, and all ten OOS questions concern Transformer/BERT scenarios. It cannot establish performance over the full benchmark.

## 2. Why the distance gate performs poorly

### Semantic similarity is not evidence sufficiency

`retrieve.py` correctly uses Chroma's returned distance as a distance, and ingestion explicitly creates a cosine collection. I found no obvious score-direction bug.

The real mismatch is conceptual. The closest passage to a question about “BERT fine-tuned with DPO” can be a genuine BERT passage, even though the corpus does not describe that experiment. A cosine embedding ranks topical proximity; it does not verify every condition or requested numerical detail.

The actual OOS distribution is:

- 60 hard negatives: familiar papers combined with unsupported experiments, later techniques, or missing details.
- 15 adjacent-topic questions.
- 5 unrelated questions.

Thus, 75% of the negative set is specifically designed to defeat topic matching. Low distance on these questions is unsurprising.

Concrete saved examples:

| Question | Nearest distance | Gate at current 0.62 | Saved generator |
|---|---:|---|---|
| oos_005: Transformer KV-cache overhead for 8192 tokens | 0.391 | Pass | Refuse |
| oos_006: BERT-Large fine-tuned with DPO | 0.417 | Pass | Refuse |
| oos_007: BERT NSP on LAION-5B | 0.399 | Pass | Refuse |

Those distances overlap ordinary in-scope distances. For example, Q3's nearest distance is about 0.516. No single distance threshold can accept Q3 while rejecting oos_005: lowering the threshold enough to reject the latter would reject the former too. This does not rule out a useful threshold; it rules out expecting perfect answerability separation from it.

**Do not raise `MAX_DISTANCE` to improve refusal.** Smaller distance means closer match, and refusal is `distance > threshold`; raising the threshold makes the gate more permissive. Lowering it increases refusal at the cost of rejecting supported questions. Calibrate on a development set, reporting both sides of that trade-off.

### The generation prompt has the same conceptual weakness

`ask.py:25–26` says to refuse only if *none* of the excerpts are relevant. A passage can be relevant without answering the question. The earlier instruction to answer when enough information exists is better, but the two formulations conflict at this boundary.

Prefer a rule such as:

> Use only the supplied excerpts. Answer the specific claim, comparison, experiment, or number requested only when the excerpts provide supporting evidence. Topic overlap alone is insufficient. Do not invent missing measurements or accept an unsupported premise. If the requested answer is not supported, reply exactly: “I couldn't find this in the documents.”

Allow paraphrasing and combining evidence, but not inferring an unreported benchmark number. Choose a consistent policy for multipart questions: either require all requested parts for a complete answer, or allow explicitly qualified partial answers and score them separately. A supported correction of a false premise should not be scored as hallucination merely because it is not the exact refusal string.

## 3. Are the questions unnecessarily difficult?

**Not generally.** The in-scope questions have a median length of 14 whitespace-separated words; OOS questions have a median of 18. Length is not the main problem. Many ordinary questions—BERT's pretraining tasks, the Transformer attention formula, the meaning of RAG—are appropriate.

However, the set mixes distinct tasks:

- Direct factual lookup.
- Multi-part answer assembly, such as Q3's six architecture dimensions and Q8's dataset plus tokenization.
- Mathematical formulas and table extraction.
- Cross-model comparison, such as Q11's BERT/GPT/ELMo comparison.
- Missing experiment detection and false-premise rejection.

The last two categories are substantially harder than finding a topical paragraph. Keep them, but label difficulty and report a separate challenge score. Do not simplify the benchmark merely to inflate results. For a clearly explained demo, a reasonable additional distribution is 50% direct lookup, 30% explanation/comparison, and 20% difficult multipart/math questions; this is a proposed design, not a universal standard.

### Concrete benchmark defects

1. **Stale metadata:** `eval_questions.json` declares 120 in-scope + 20 OOS = 140, but contains 120 + 80 = 200. Its schema still describes IDs Q1–Q140.
2. **Contaminated answers:** Q10, Q20, Q30, Q40, Q50, Q60, Q70, Q80, Q90, Q100, Q110, and Q120 have pasted section headings and introductions appended to their expected answers. This pollutes the word-overlap relevance heuristic.
3. **Questionable OOS label:** oos_067 asks about GQA and the MHA/MQA speed-quality trade-off. The local Llama 2 PDF explicitly discusses GQA on PDF pages 5–6 and compares MHA, MQA, and GQA in Appendix A.2.1 / Table 18, beginning on PDF page 47. This is a strong candidate for relabeling or rewriting after checking the exact required answer—not a valid “the corpus never covers GQA” negative.
4. **Corpus-wide scope matters:** oos_058 asks about SELF-RAG in ALFWorld. The ReAct paper covers ALFWorld, but that does not support results for SELF-RAG in ALFWorld. Its precise qualifier matters; neither finding nor failing to find the word ALFWorld resolves answerability.
5. **Distinguish mention from coverage:** the DPR PDF cites ColBERT in its bibliography, but a citation does not explain MaxSim. Likewise, the Llama 2 paper mentioning RoPE does not automatically provide the mathematical derivation demanded by oos_065.
6. **Inconsistent source IDs:** hard negatives use IDs such as `2310.11511.pdf`, while positive IDs omit `.pdf`. This does not cause the current gate result, because that gate ignores expected paper IDs, but will matter for future grouped analysis.

Audit negatives against all 12 PDFs. Add short source evidence and page annotations for positives. For negatives, record what essential requested information is missing, not just the broad topic.

## 4. Is reranking a good, simple improvement?

**Yes, as a bounded experiment—not as the first fix or a guaranteed OOS detector.**

Proposed optional pipeline:

```text
Question → existing dense search: 20 candidates
         → one small pretrained cross-encoder
         → best 4 passages
         → evidence-sufficiency prompt → answer/refusal
```

A starting candidate is `cross-encoder/ms-marco-MiniLM-L-6-v2`. It requires no training, no new database, and no second search system. Instantiate it once, score question/passage pairs in a batch, and make reranking switchable so the baseline remains reproducible. Measure CPU latency on the actual machine rather than promising a particular response time.

Potential benefits:

- Better ordering of close topical matches.
- Better selection of the passages that address the specific question.
- A larger candidate pool may recover evidence outside the initial four results.

Limitations:

- It cannot recover a passage outside its candidate set.
- One reranking stage cannot ensure all pieces of a multipart answer are selected.
- Relevance training is not the same as answerability training; hard negatives may still score well.
- Scores are model-specific, not calibrated probabilities. They cannot be compared with cosine distance or thresholded using 0.62.
- It adds model loading, memory, and inference work. Keep it only if held-out gains justify these costs.

Important implementation trap: after reranking, `hits[0]` is the best cross-encoder hit, not necessarily the smallest-distance hit. Do not leave the existing distance gate assuming otherwise. Either apply the distance guard to the dense results before reranking, or explicitly use the minimum dense distance; store `rerank_score` separately. Use the same decision logic in answering and evaluation.

The saved baseline already has 116/120 heuristic hits, leaving only four additional hits under that specific metric. Reranking may improve rank, evidence completeness, and grounded answers more than it improves this near-ceiling hit rate. The heuristic itself must be fixed before making strong claims.

## 5. Use LangChain selectively

The repository already uses LangChain where it adds useful integration:

- `Document` and source metadata.
- `RecursiveCharacterTextSplitter`.
- `HuggingFaceEmbeddings` and Chroma integration.
- `ChatPromptTemplate` and `ChatGoogleGenerativeAI`.

Keep these. They improve consistency and reduce provider integration code; they do not inherently make embedding or generation faster.

Keep ordinary Python for metrics, threshold sweeps, JSONL persistence, deterministic splits, and a small reranking loop. A direct `sentence_transformers.CrossEncoder` is likely simpler here than introducing extra LangChain wrapper packages just for reranking. LangChain is useful abstraction, not an efficiency requirement for every operation. No LangGraph, agent framework, hybrid retriever, or graph database is needed.

## 6. Evaluation and engineering priorities

### First: make the result trustworthy

1. Clean metadata, pasted answer headings, and reviewed scope labels. Add difficulty/category labels consistently.
2. Retain the original benchmark for comparison; version corrected labels and document changes rather than silently comparing unlike datasets.
3. Use a fixed stratified development/test split, preserving paper and OOS category coverage where feasible. Keep near-duplicate questions together. Tune thresholds only on development questions; use held-out questions for the final claim.
4. Report gate acceptance/refusal separately from final answer correctness/refusal, and report OOS categories separately.
5. Replace or supplement the current two-word-overlap heuristic with manually checked evidence spans/pages and small answer checklists. For multipart questions, check each requested fact.
6. Save per-question scores, settings, embedding/generation model IDs, threshold, code revision, benchmark version, and latency. The existing aggregate result is insufficient for later diagnosis.

### Second: improve the smallest component that fails

7. Tighten evidence-sufficiency instructions and test a balanced sample covering every paper and negative category. Manually score correct, partial, unsupported, appropriate refusal, and false refusal.
8. Run threshold analysis on the development split. Do not choose a value from the saved 20-answer sample or promise a particular score in advance.
9. Compare baseline, prompt-only improvement, and prompt + optional reranking. Include a dense top-20 candidate coverage check to understand whether reranking has useful evidence to select.
10. Keep reranking only if held-out evidence quality or grounded answer quality improves at acceptable latency. Hybrid search is not currently justified by the evidence.

### Other small fixes

- `evaluate.py` defines a two-answer-term relevance function, but `evaluation_metrics.py` defines a different exact-keyword function. Existing relevance tests exercise the latter, not the production evaluation heuristic. Consolidate this logic and test the function actually used.
- Add refusal boundary tests, empty-result tests, prompt-grounding tests, and optional reranker-ordering tests. Mock-based tests should not download models or call Gemini.
- `evaluate_answers.py` samples the first questions per scope, which produces the narrow saved sample. Use a seeded sample spanning papers/categories. Resume keys currently depend only on question ID, so they can skip needed re-evaluation after changing model, prompt, threshold, or reranker; separate outputs or key records by run configuration.
- Pin tested dependencies or maintain a lock file. The README references a missing `.env.example`, mentions 0.7 although config uses 0.62, and contradicts its own model-override explanation. Verify model availability and quota claims against the actual account rather than assuming them.
- Keep PyMuPDF initially. Page-wise extraction preserves citations but can break equations, tables, and cross-page evidence. Inspect representative failures before adding a more complex parser.
- I reproduced splitting without embedding: 294 PDF pages produce 1,111 retained chunks at 1,200 characters / 200 overlap; median chunk length is 1,158 characters. This is a manageable corpus. Character limits are not token limits: inspect the embedding tokenizer's effective limit and actual truncation before changing chunk size. A token-aware LangChain splitter is an option only if this check identifies a real issue.

## 7. Academic-project assessment

For an undergraduate mini-project/capstone: **yes, with stronger evaluation**. The corpus, metadata, local embeddings, grounded generation, refusal logic, tests, and controlled experiments provide meaningful engineering and evaluation work. A defensible focus would be:

> Evidence-grounded question answering and abstention over NLP research papers: evaluating distance thresholds and lightweight reranking.

A standard RAG implementation alone is not a novel research contribution. A carefully audited hard-negative benchmark, failure analysis, controlled ablations, and latency/quality trade-offs make a much better academic submission than adding advanced technologies without a demonstrated need. Twelve papers are sufficient for a bounded prototype; do not claim broad-domain generalization.

## Verification and limits

I inspected source code, all question texts, tracked retrieval/answer outputs, and targeted passages in the local PDFs. I reproduced chunk statistics and ran the lightweight test subset:

```text
PYTHONPATH=paperpilot .venv/bin/python -m pytest \
  paperpilot/tests/test_chunking.py \
  paperpilot/tests/test_evaluation_metrics.py -q
8 passed
```

I did not rerun embeddings, Chroma retrieval, Gemini generation, or a reranker benchmark. The checkout has no built Chroma index or installed embedding model, and model-host/API access is restricted in this environment. All performance figures above are explicitly from tracked outputs, not fresh results. Retrieval/answer integration tests were not run as part of this lightweight subset. No runtime pipeline, benchmark labels, or saved result files were changed by this assessment.
